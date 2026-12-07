"""Pinned, offline-after-fetch migration benchmark. Run from the editable install."""

import argparse
import ast
import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory

import yaml
from corpus import snapshot
from metrics import passes_static_thresholds, summary

from npu_port.backends import registry
from npu_port.refactor.agent_patcher import agent_fix
from npu_port.scanner.project import scan_directory

HERE = Path(__file__).resolve().parent
BACKENDS = ("ascend", "rocm")


def load_targets(manifest):
    items = yaml.safe_load(manifest.read_text("utf-8"))["targets"]
    names = set()
    for item in items:
        name = item["name"]
        if not re.fullmatch(r"[a-zA-Z0-9_-]+", name) or name.casefold() in names:
            raise ValueError(f"invalid or duplicate target {name}")
        names.add(name.casefold())
        if not re.fullmatch(r"[0-9a-f]{40}", item["commit"]):
            raise ValueError(f"expected full commit for {name}")
        for path in item["paths"]:
            if (
                not re.fullmatch(r"[a-zA-Z0-9_./-]+", path)
                or any(part in ("", ".", "..", ".git") for part in path.split("/"))
                or PurePosixPath(path).is_absolute()
            ):
                raise ValueError(f"invalid source path {path}")
        if not item["paths"] or not item["category"]:
            raise ValueError(f"missing source scope or category for {name}")
    return items


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", "utf-8")
    temp.replace(path)


def signature(root):
    return {
        p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in root.rglob("*")
        if p.is_file()
    }


def migrate(root, rules, report, errors):
    changed = False
    transform = registry.get(rules.target).transform
    for relative in sorted({f.path for f in report.findings if f.level == "L1"}):
        path = root / relative
        try:
            before = path.read_bytes()
            after = transform(before, relative, rules)
            if before != after:
                path.write_bytes(after)
                changed = True
        except Exception:
            errors.append({"stage": "L1", "path": relative, "trace": traceback.format_exc()})
    current = scan_directory(root, rules) if changed else report
    if not current.errors:
        templates = ["perf.nonzero", "perf.loop_item"]
        if any(f.rule_id in templates for f in current.findings):
            audit = agent_fix(
                root, rules=rules, levels=("L2",), rule_ids=templates, report=current, apply=True
            )
            for item in audit["files"]:
                if item["status"] == "FAILED_ROLLED_BACK":
                    errors.append({"stage": "L2", "path": item["path"], "reason": item["reason"]})
            if audit["summary"].get("APPLIED"):
                current = scan_directory(root, rules)
    return current


def verify_runtime(root, name, backend, log):
    cmd = [sys.executable, str(HERE / "probes.py"), name, backend, str(root)]
    env = {
        **os.environ,
        "PYTHONUTF8": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "HF_HUB_OFFLINE": "1",
        "HF_HOME": str(root.parent / "hf-cache"),
        "TORCH_HOME": str(root.parent / "torch-cache"),
        "MPLCONFIGDIR": str(root.parent / "mpl"),
        "TORCHINDUCTOR_CACHE_DIR": str(root.parent / "inductor"),
        "TVM_FFI_CACHE_DIR": str(root.parent / "tvm-cache"),
        "TEMP": str(root.parent),
        "TMP": str(root.parent),
        "TMPDIR": str(root.parent),
    }
    started = time.perf_counter()
    try:
        proc = subprocess.run(cmd, cwd=root, capture_output=True, timeout=150, env=env)
        output = (proc.stdout + proc.stderr).decode("utf-8", "replace")
        log.append(output)
        markers = [
            json.loads(s.removeprefix("BENCH_PROBE "))
            for s in output.splitlines()
            if s.startswith("BENCH_PROBE ")
        ]
        if not markers or proc.returncode or markers[-1].get("status") != "pass":
            detail = markers[-1] if markers else {"error": output.strip()[-600:]}
            return {**detail, "status": "fail", "exit_code": proc.returncode}
        return {**markers[-1], "seconds": round(time.perf_counter() - started, 3)}
    except subprocess.TimeoutExpired as exc:
        log.append(
            str(exc)
            + "\n"
            + (exc.stdout or b"").decode("utf-8", "replace")
            + (exc.stderr or b"").decode("utf-8", "replace")
        )
        return {"status": "fail", "stage": "timeout", "error": str(exc)}


def rate(before, after):
    return (before - after) / before if before else None


def evaluate_backend(root, target, backend, static_only, log):
    rules = registry.get(backend).rulebook()
    start = time.perf_counter()
    before = scan_directory(root, rules)
    errors = []
    original = signature(root)
    after = migrate(root, rules, before, errors)
    migrated = signature(root)
    replay_errors = []
    migrate(root, rules, after, replay_errors)
    replay = signature(root)
    difference = sorted(p for p in migrated.keys() | replay.keys() if migrated.get(p) != replay.get(p))
    ast_errors = []
    python_files = sorted(root.rglob("*.py"))
    for path in python_files:
        rel = path.relative_to(root).as_posix()
        try:
            ast.parse(path.read_bytes(), filename=rel)
        except (SyntaxError, ValueError, RecursionError) as exc:
            ast_errors.append({"path": rel, "error": str(exc)})
    scan_errors = {
        k: [e.model_dump() for e in rep.errors] for k, rep in (("before", before), ("after", after))
    }
    first, last = before.summary.counts, after.summary.counts
    complete = not any(scan_errors.values())
    row = {
        "lines": before.summary.lines_scanned,
        "before": first,
        "after": last,
        "l1_clearance": rate(first["L1"], last["L1"]) if complete else None,
        "l2_fix_rate": rate(first["L2"], last["L2"]) if complete else None,
        "risks_before": len(before.perf_risks),
        "risks_after": len(after.perf_risks),
        "python_files": len(python_files),
        "ast_parsed": len(python_files) - len(ast_errors),
        "ast_errors": ast_errors,
        "scan_errors": scan_errors,
        "migration_errors": errors,
        "replay_errors": replay_errors,
        "changed_files": sum(migrated[k] != v for k, v in original.items()),
        "second_diff": difference,
        "remaining_l1": [
            f.model_dump(include={"rule_id", "path", "line", "column", "snippet", "suggestion"})
            for f in after.findings
            if f.level == "L1"
        ],
        "static_seconds": round(time.perf_counter() - start, 3),
    }
    if difference:
        # The runtime probe must execute exactly the first-pass artifact.
        row["runtime"] = {"status": "blocked", "stage": "idempotence"}
    elif static_only:
        row["runtime"] = {"status": "not_run"}
    else:
        row["runtime"] = verify_runtime(root, target["name"], backend, log)
    return row


def evaluate(target, cache, logs, static_only):
    start = time.perf_counter()
    row = {**target, "backends": {}}
    log = []
    try:
        with TemporaryDirectory(dir=cache, prefix="suite-") as temp:
            work = Path(temp)
            clean = work / "source"
            row["files"] = snapshot(cache / "objects", target, clean)
            row["checkout_seconds"] = round(time.perf_counter() - start, 3)
            for backend in BACKENDS:
                try:
                    root = work / backend
                    shutil.copytree(clean, root)
                    row["backends"][backend] = evaluate_backend(root, target, backend, static_only, log)
                except Exception:
                    row["backends"][backend] = {"error": traceback.format_exc()}
    except Exception:
        row["error"] = traceback.format_exc()
    row["seconds"] = round(time.perf_counter() - start, 3)
    logfile = logs / (target["name"] + ".log")
    logfile.write_text(json.dumps(row, ensure_ascii=False, indent=2) + "\n" + "\n".join(log), "utf-8")
    return row


def successful(row, static_only):
    if row.get("error") or set(row["backends"]) != set(BACKENDS):
        return False
    for b in row["backends"].values():
        if (
            b.get("error")
            or b["ast_errors"]
            or any(b["scan_errors"].values())
            or b["migration_errors"]
            or b["replay_errors"]
            or b["second_diff"]
            or (not static_only and b["runtime"]["status"] != "pass")
        ):
            return False
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--manifest", type=Path, default=HERE / "manifest.yaml")
    parser.add_argument("--output", type=Path, default=HERE / "results.json")
    parser.add_argument("--only", nargs="+", help="rerun named repositories to a separate results file")
    parser.add_argument(
        "--static-only", action="store_true", help="diagnostic first pass without runtime probes"
    )
    args = parser.parse_args()
    targets = load_targets(args.manifest)
    if args.only:
        if set(args.only) - {t["name"] for t in targets}:
            parser.error("unknown target")
        targets = [t for t in targets if t["name"] in args.only]
    if (args.only or args.static_only) and args.output.resolve() == HERE / "results.json":
        parser.error("use --output to save a diagnostic run separately")
    if args.workers < 1:
        parser.error("workers must be positive")
    cache = HERE / "checkouts"
    cache.mkdir(exist_ok=True)
    logs = args.output.resolve().parent / (args.output.stem + "-logs")
    logs.mkdir(parents=True, exist_ok=True)
    data = {
        "schema": 1,
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "workers": args.workers,
        "static_only": args.static_only,
        "expected": len(targets),
        "manifest_sha256": hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            **{p: version(p) for p in ("npu-port", "torch", "libcst", "PyYAML")},
        },
        "targets": [],
    }
    sources = [
        *HERE.glob("*.py"),
        *HERE.glob("requirements-*.txt"),
        *(HERE.parent / "kb").glob("*.yaml"),
        *(HERE.parent / "src/npu_port").rglob("*.py"),
    ]
    data["implementation_sha256"] = {
        p.relative_to(HERE.parent).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(sources)
    }
    rows = {}
    start = time.perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(evaluate, t, cache, logs, args.static_only): t for t in targets}
        for future in as_completed(futures):
            target = futures[future]
            try:
                row = future.result()
            except Exception:
                row = {**target, "backends": {}, "error": traceback.format_exc()}
                (logs / (target["name"] + ".log")).write_text(row["error"], "utf-8")
            rows[target["name"]] = row
            print(f"[{len(rows)}/{len(targets)}] {target['name']} {row.get('seconds', 0):.1f}s", flush=True)
            data["targets"] = [rows[t["name"]] for t in targets if t["name"] in rows]
            data["wall_seconds"] = round(time.perf_counter() - start, 3)
            write_json(args.output, data)
    aggregates = {k: summary([r["backends"].get(k, {}) for r in data["targets"]]) for k in BACKENDS}
    data["static_thresholds_met"] = {k: passes_static_thresholds(v) for k, v in aggregates.items()}
    data["passed"] = all(data["static_thresholds_met"].values()) and all(
        successful(row, args.static_only) for row in rows.values()
    )
    write_json(args.output, data)
    return int(not data["passed"])


if __name__ == "__main__":
    raise SystemExit(main())
