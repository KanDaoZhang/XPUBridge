"""Benchmark the installed CLI on exported, commit-pinned Git trees."""

import argparse
import collections
import importlib.metadata
import json
import math
import os
import re
import shlex
import stat
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path, PurePosixPath

import yaml

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "src"


def command(argv, cwd, *, check=True, timeout=300):
    env = {
        **os.environ,
        "PYTHONUTF8": "1",
        "PYTHONIOENCODING": "utf-8",
        "PYTHONDONTWRITEBYTECODE": "1",
        "GIT_TERMINAL_PROMPT": "0",
    }
    env["PYTHONPATH"] = os.pathsep.join((str(SOURCE), env.get("PYTHONPATH", "")))
    result = subprocess.run(
        [str(x) for x in argv],
        cwd=cwd,
        env=env,
        capture_output=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
    )
    if check and result.returncode:
        raise ValueError(
            f"{Path(str(argv[0])).name} exit={result.returncode}: {(result.stderr or result.stdout)[-4000:]}"
        )
    return result


def git_dir(path):
    dot = path / ".git"
    if dot.is_dir():
        return dot
    if dot.is_file():
        text = dot.read_text().strip()
        if text.startswith("gitdir: "):
            return (path / text[8:]).resolve()
    if (path / "HEAD").is_file() and (path / "objects").is_dir():
        return path
    raise ValueError(f"not a Git clone: {path}")


def export_target(target, local, work):
    commit, subset = target["commit"], target.get("subdir", ".")
    if (
        not re.fullmatch("[0-9a-f]{40}", commit)
        or PurePosixPath(subset).is_absolute()
        or ".." in PurePosixPath(subset).parts
    ):
        raise ValueError("targets must pin a full commit and a relative subdirectory")
    if local is None:
        db = work / "upstream.git"
        command(["git", "init", "--bare", db], work)
        command(["git", f"--git-dir={db}", "fetch", "--depth=1", target["url"], commit], work)
        origin = "git fetch"
    else:
        db = git_dir(local.resolve())
        origin = "local clone"
    git = ["git", f"--git-dir={db}"]
    resolved = command([*git, "rev-parse", "--verify", commit + "^{commit}"], work).stdout.strip()
    if resolved != commit:
        raise ValueError(f"commit mismatch: expected {commit}, got {resolved}")
    tree = commit + ("^{tree}" if subset == "." else ":" + subset)
    tree_id = command([*git, "rev-parse", tree], work).stdout.strip()
    archive = work / "snapshot.zip"
    command([*git, "archive", "--format=zip", f"--output={archive}", tree_id], work)
    root = work / "source"
    root.mkdir()
    with zipfile.ZipFile(archive) as z:
        for entry in z.infolist():
            member = PurePosixPath(entry.filename)
            if member.is_absolute() or ".." in member.parts or stat.S_ISLNK(entry.external_attr >> 16):
                raise ValueError(f"unsupported archive entry: {entry.filename}")
            z.extract(entry, root)
    shallow = command([*git, "rev-parse", "--is-shallow-repository"], work).stdout.strip() == "true"
    return root, {
        "source": origin,
        "shallow": shallow,
        "commit": resolved,
        "tree": tree_id,
        "url": target["url"],
        "subdir": subset,
    }


def cli(*args, cwd, check=True):
    return command([sys.executable, "-m", "npu_port.cli", *args], cwd, check=check)


def scan(root, work, name):
    js = work / f"{name}.json"
    cli("scan", root, "--output", work / f"{name}.md", "--json", js, cwd=work)
    data = json.loads(js.read_text("utf-8"))
    return {
        **data["summary"],
        "by_rule": dict(collections.Counter(f["rule_id"] for f in data["findings"])),
        "findings": [{k: f[k] for k in ("path", "line", "rule_id")} for f in data["findings"]],
    }


def verify(root, script):
    p = cli("verify", script, cwd=root, check=False)
    output = p.stdout + p.stderr
    metrics = next(
        (
            json.loads(line.removeprefix("NPU_PORT_METRICS "))
            for line in output.splitlines()
            if line.startswith("NPU_PORT_METRICS ")
        ),
        None,
    )
    return {
        "status": "PASS" if not p.returncode else "FAIL",
        "returncode": p.returncode,
        "metrics": metrics,
        "output": output[-10000:],
    }


def shell_argv(argv):
    return subprocess.list2cmdline(argv) if os.name == "nt" else shlex.join(argv)


def evaluate(target, args, local, config_dir):
    row = {
        "name": target["name"],
        "commit": target["commit"],
        "subdir": target.get("subdir", "."),
        "notes": target.get("notes", []),
        "status": "PASS",
    }
    try:
        with tempfile.TemporaryDirectory(prefix="npu-port-bench-") as temp:
            work = Path(temp).resolve()
            root, row["revision"] = export_target(target, local, work)
            patched = work / "migrated"
            row["before"] = scan(root, work, "before")
            start = time.perf_counter()
            patch = cli("patch", root, "--apply", "--output-dir", patched, cwd=work)
            row["patch_seconds"] = round(time.perf_counter() - start, 4)
            row["patch_output"] = patch.stdout.splitlines()[0]
            row["after_l1"] = scan(patched, work, "after-l1")
            baseline, post = row["before"]["counts"]["L1"], row["after_l1"]["counts"]["L1"]
            row["l1_elimination_pct"] = round(100 * (baseline - post) / baseline, 2) if baseline else None
            script = (config_dir / target["verify_script"]).resolve() if target.get("verify_script") else None
            run_verify = args.verify and script is not None
            skipped = {"status": "NOT_CONFIGURED" if not script else "NOT_REQUESTED"}
            row["verify_after_l1"] = verify(patched, script) if run_verify else skipped
            if args.agent:
                audit = work / "agent.json"
                cmd = [
                    "agent-fix",
                    patched,
                    "--levels",
                    "L2,L3",
                    "--apply",
                    "--backend",
                    args.agent,
                    "--json",
                    audit,
                ]
                if run_verify:
                    cmd += ["--verify-cmd", shell_argv([sys.executable, str(script)])]
                result = cli(*cmd, cwd=work, check=False)
                if not audit.is_file():
                    raise ValueError((result.stderr or result.stdout)[-4000:])
                row["agent"] = json.loads(audit.read_text("utf-8"))
                row["after_agent"] = scan(patched, work, "after-agent")
                if result.returncode:
                    row["status"] = "FAILED_AGENT"
            row["verify_final"] = (
                verify(patched, script) if run_verify and args.agent else row["verify_after_l1"]
            )
            if any(row[k]["status"] == "FAIL" for k in ("verify_after_l1", "verify_final")):
                row["status"] = "FAILED_VERIFY"
            elif run_verify and args.agent and target.get("compare_metrics"):
                reference, actual = (row[k]["metrics"] for k in ("verify_after_l1", "verify_final"))
                if not isinstance(reference, dict) or not isinstance(actual, dict):
                    raise ValueError("compare_metrics requires NPU_PORT_METRICS in both verification logs")
                errors = {k: abs(actual[k] - reference[k]) for k in target["compare_metrics"]}
                tol = target.get("atol", 0.0)
                passed = all(math.isfinite(e) and e <= tol for e in errors.values())
                row["verification_comparison"] = {"absolute_deltas": errors, "atol": tol, "passed": passed}
                if not passed:
                    row["status"] = "FAILED_NUMERICS"
    except (OSError, ValueError, KeyError, subprocess.TimeoutExpired, zipfile.BadZipFile) as exc:
        row.update(status="FAILED", error=str(exc))
    return row


def markdown(report):
    rows = [
        "# 真实仓库迁移 Benchmark",
        "",
        "箭头依次表示迁移前、L1 补丁后、可选 Agent 后。各阶段按实际物理 LOC 归一化。",
        "消零率按原始 L1 命中计算，分母为零时记为 —。Patch 时间包含 CLI 启动、LibCST 解析与副本写入。",
        "",
        "| 目标 | 文件 / LOC | L1 | L2 | L3 | Score/KLOC | L1 消零率 | Patch 秒 | Mock（L1 / 最终） |",
        "| --- | ---: | --- | --- | --- | --- | ---: | ---: | --- |",
    ]
    for row in report["targets"]:
        if "after_l1" not in row:
            rows.append(f"| {row['name']} | — | — | — | — | — | — | — | {row['status']} |")
            continue
        stages = [row["before"], row["after_l1"]]
        if "after_agent" in row:
            stages.append(row["after_agent"])
        ns = [" → ".join(str(s["counts"][level]) for s in stages) for level in ("L1", "L2", "L3")]
        score = " → ".join(
            str(s["score_per_kloc"]) if s["score_per_kloc"] is not None else "—" for s in stages
        )
        rate = row["l1_elimination_pct"]
        status = " / ".join(
            row.get(k, {}).get("status", "FAILED") for k in ("verify_after_l1", "verify_final")
        )
        loc = " → ".join(str(s["lines_scanned"]) for s in stages)
        rows.append(
            " | ".join(
                [
                    "| " + row["name"],
                    f"{stages[0]['files_scanned']} / {loc}",
                    *ns,
                    score,
                    f"{rate:g}%" if rate is not None else "—",
                    f"{row['patch_seconds']:.3f}",
                    status + " |",
                ]
            )
        )
    rows += ["", "## 版本与执行范围", "", f"Python {report['python']}，PyTorch {report['torch']}。"]
    for row in report["targets"]:
        rows += [
            "",
            f"### {row['name']}",
            "",
            f"提交 \u0060{row['commit']}\u0060，范围 \u0060{row['subdir']}\u0060，状态 {row['status']}。",
            "",
        ]
        url = row.get("revision", {}).get("url", "")
        if url.startswith("https://github.com/"):
            suffix = "" if row["subdir"] == "." else "/" + row["subdir"]
            rows += [f"[固定提交源码]({url.removesuffix('.git')}/tree/{row['commit']}{suffix})", ""]
        if "error" in row:
            rows.append(row["error"])
        if "agent" in row:
            rows.extend(
                ["Agent 文件结果 " + json.dumps(row["agent"]["summary"], ensure_ascii=False) + "。", ""]
            )
        for stage in ("verify_after_l1", "verify_final"):
            v = row.get(stage, {})
            if v.get("metrics"):
                rows.append(f"- {stage}　\u0060{json.dumps(v['metrics'], ensure_ascii=False)}\u0060")
            if v.get("status") == "FAIL":
                rows.append(f"- {stage}　{v['output'].splitlines()[-1]}")
        if comp := row.get("verification_comparison"):
            rows.append(
                f"- L1 与 Agent 的数值比较　最大绝对差 {max(comp['absolute_deltas'].values()):g}，容差 {comp['atol']:g}。"
            )
        rows.extend("- " + note for note in row["notes"])
    return "\n".join(rows) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=HERE / "targets.yaml")
    parser.add_argument("--target", action="append", help="repeat to select named targets")
    parser.add_argument("--local", action="append", default=[], metavar="NAME=GIT_CLONE")
    parser.add_argument("--agent", nargs="?", choices=["mock", "openai"], const="mock")
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=HERE)
    args = parser.parse_args(argv)
    config_dir = args.config.resolve().parent
    targets = yaml.safe_load(args.config.read_text("utf-8"))["targets"]
    try:
        overrides = {k: Path(v) for k, v in (item.split("=", 1) for item in args.local)}
    except ValueError:
        parser.error("--local expects NAME=GIT_CLONE")
    unknown = (set(args.target or []) | set(overrides)) - {t["name"] for t in targets}
    if unknown:
        parser.error(f"unknown targets: {sorted(unknown)}")
    try:
        torch_version = importlib.metadata.version("torch")
    except importlib.metadata.PackageNotFoundError:
        torch_version = "unavailable"
    report = {"schema_version": 1, "python": sys.version.split()[0], "torch": torch_version, "targets": []}
    for target in targets:
        name = target["name"]
        if args.target and name not in args.target:
            continue
        local = overrides.get(name)
        if local is None:
            default_clone = config_dir / "checkouts" / name
            configured = config_dir / target["local_path"] if target.get("local_path") else default_clone
            local = next((p for p in (configured, default_clone) if p.exists()), None)
        row = evaluate(target, args, local, config_dir)
        report["targets"].append(row)
        print(f"{name} {row['status']}", flush=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "benchmark_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    md = markdown(report)
    # The cross-repository suite owns BENCHMARK_REPORT.md on case-insensitive filesystems.
    filename = "legacy_benchmark_report.md" if args.output_dir.resolve() == HERE else "benchmark_report.md"
    (args.output_dir / filename).write_text(md, encoding="utf-8")
    print(md)
    return int(any(row["status"] != "PASS" for row in report["targets"]))


if __name__ == "__main__":
    raise SystemExit(main())
