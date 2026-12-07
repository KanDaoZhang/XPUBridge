import json
import subprocess
import sys
from pathlib import Path

import click

from .analyzer.export import export, write_text_atomic
from .analyzer.perf_audit import summary_lines
from .analyzer.report_gen import write_reports
from .backends import registry
from .refactor.project import plan, publish
from .scanner.files import linked
from .scanner.project import scan_directory


def hardware(fn):
    return click.option(
        "--target",
        "hardware_name",
        type=click.Choice(registry.names()),
        default="ascend",
        show_default=True,
        help="目标硬件后端。",
    )(fn)


def custom_rules(fn):
    return click.option(
        "--custom-rules",
        type=click.Path(exists=True, dir_okay=False, path_type=Path),
        help="企业算子映射和附加诊断 YAML。",
    )(fn)


def perf_summary(report):
    for line in summary_lines(report.perf_risks):
        click.echo(line)


def safe_destination(path, root, custom=None):
    if custom and path.resolve() == custom.resolve():
        raise ValueError(f"输出路径与自定义规则冲突：{path}")
    if any(linked(p) for p in (path, *path.parents) if p.exists() or p.is_symlink()):
        raise ValueError(f"输出路径包含链接：{path}")
    resolved = path.resolve()
    if resolved.is_relative_to(root) and resolved.suffix.lower() in {".py", ".cu", ".cuh"}:
        raise ValueError(f"报告路径与扫描源码冲突：{path}")


@click.group()
@click.version_option(package_name="npu-port")
def cli() -> None:
    """扫描、迁移并验证 PyTorch 项目的 Ascend 与 ROCm 后端。"""


@cli.command()
@click.argument("target_dir", type=click.Path(exists=True, file_okay=False, path_type=Path))
@hardware
@custom_rules
@click.option(
    "--output",
    "output_path",
    type=click.Path(dir_okay=False, path_type=Path),
    help="报告文件路径，默认 report.<格式>。",
)
@click.option(
    "--json",
    "json_path",
    type=click.Path(dir_okay=False, path_type=Path),
    help="与 Markdown 同时导出的 JSON 路径。",
)
@click.option(
    "--format",
    "fmt",
    type=click.Choice(["json", "sarif", "html", "markdown"]),
    help="导出格式。省略时同时写入 Markdown 和 JSON。",
)
def scan(target_dir, output_path, json_path, fmt, hardware_name, custom_rules):
    """扫描 TARGET_DIR，生成按风险分级的迁移报告。"""
    try:
        root = target_dir.resolve()
        report = scan_directory(root, registry.get(hardware_name).rulebook(custom_rules))
        if fmt is None or (fmt == "markdown" and json_path):
            md = output_path or Path("report.md")
            js = json_path or Path("report.json")
            for path in (md, js):
                safe_destination(path, root, custom_rules)
            write_reports(report, md, js)
            click.echo(f"Markdown  {md}\nJSON      {js}")
        else:
            if json_path:
                raise click.UsageError("--json 用于 Markdown 双报告模式。")
            dest = output_path or Path("report.md" if fmt == "markdown" else f"report.{fmt}")
            safe_destination(dest, root, custom_rules)
            export(report, fmt, dest)
            click.echo(f"{fmt.upper()}  {dest}")
    except (ValueError, OSError) as exc:
        raise click.ClickException(str(exc)) from exc

    s = report.summary
    click.echo(
        f"扫描 {s.files_scanned} 个文件，命中 {s.total_findings} 处，迁移复杂度 {s.complexity_score} 分。"
    )
    perf_summary(report)
    if report.errors:
        raise click.ClickException(f"扫描不完整，报告内已记录 {s.error_count} 处错误。")


@cli.command()
@click.argument("target_dir", type=click.Path(exists=True, file_okay=False, path_type=Path))
@click.option("--dry-run", is_flag=True, help="打印统一差异（默认）。")
@click.option("--apply", "apply_changes", is_flag=True, help="写入已预览的确定性改动。")
@click.option("--output-dir", type=click.Path(file_okay=False, path_type=Path), help="写入项目副本。")
@hardware
@custom_rules
@click.option("--skip-invalid", is_flag=True, help="记录并跳过无法解析或过大的源码文件。")
def patch(target_dir, dry_run, apply_changes, output_dir, hardware_name, custom_rules, skip_invalid):
    """预览或应用 TARGET_DIR 内的 L1 迁移规则。"""
    if dry_run and apply_changes:
        raise click.UsageError("--dry-run 与 --apply 互斥。")
    root = target_dir.resolve()
    out = output_dir.resolve() if output_dir else None
    try:
        if output_dir:
            safe_destination(output_dir, root)
        book = registry.get(hardware_name).rulebook(custom_rules)
        skipped = []
        files, changes = plan(root, out, book, skipped=skipped if skip_invalid else None)
        for issue in skipped:
            click.echo(f"SKIPPED  {issue}", err=True)
        if apply_changes:
            publish(root, out, files, changes)
        else:
            for path, change in changes.items():
                for line in change.diff(path.relative_to(root).as_posix()):
                    color = "cyan" if line.startswith("@@") else None
                    if line.startswith(("+", "-")):
                        color = "green" if line.startswith("+") else "red"
                    click.secho(line, fg=color)
    except (OSError, ValueError, SyntaxError) as exc:
        raise click.ClickException(str(exc)) from exc
    count = sum(p.suffix.lower() == ".py" and p.is_file() for p in files)
    mode = "APPLY" if apply_changes else "DRY-RUN"
    click.echo(f"{mode} · {count} Python 文件 · {len(changes)} 个文件有改动")
    if apply_changes and out:
        click.echo(str(out))
    if apply_changes:
        perf_summary(scan_directory(out or root, book))


@cli.command()
@click.argument("target")
@click.option("--pytest", "force_pytest", is_flag=True, help="将任意文件名当作 pytest 目标运行。")
@hardware
def verify(target, force_pytest, hardware_name):
    """在独立的 CPU Mock 进程中执行脚本、测试目录或 pytest node ID。"""
    cmd = [sys.executable, "-m", "npu_port.mock_npu.runner", target, "--target", hardware_name]
    if force_pytest:
        cmd.append("--pytest")
    raise SystemExit(subprocess.run(cmd).returncode)


@cli.command("agent-fix")
@click.argument("target_dir", type=click.Path(exists=True, file_okay=False, path_type=Path))
@click.option("--levels", default="L2,L3", show_default=True)
@click.option("--rules", default="", help="只处理逗号分隔的规则 ID。")
@click.option("--backend", type=click.Choice(["openai", "mock"]), default="mock", show_default=True)
@click.option("--dry-run", is_flag=True, help="验证并展示候选（默认）。")
@click.option("--apply", "apply_changes", is_flag=True)
@click.option("--verify-cmd", help="在临时项目副本中用 CPU Mock 运行的验证命令。")
@click.option("--report", "input_report", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option("--json", "output", type=click.Path(dir_okay=False, path_type=Path), help="逐文件审计报告。")
@hardware
@custom_rules
def agent_fix_cli(
    target_dir,
    levels,
    rules,
    backend,
    dry_run,
    apply_changes,
    verify_cmd,
    input_report,
    output,
    hardware_name,
    custom_rules,
):
    """对指定的 L2/L3 告警生成、复扫并验证函数或类级补丁。"""
    from .models import Report
    from .refactor.agent_patcher import agent_fix

    if dry_run and apply_changes:
        raise click.UsageError("--dry-run 与 --apply 互斥。")
    try:
        if output and (
            (input_report and input_report.resolve() == output.resolve()) or output.suffix.lower() != ".json"
        ):
            raise ValueError("审计输出应为独立的 JSON 文件。")
        if output:
            safe_destination(output, target_dir.resolve(), custom_rules)
        report = Report.model_validate_json(input_report.read_bytes()) if input_report else None
        book = registry.get(hardware_name).rulebook(custom_rules)
        result = agent_fix(
            target_dir,
            levels=[v.strip() for v in levels.split(",")],
            rule_ids=[v.strip() for v in rules.split(",") if v.strip()],
            backend=backend,
            apply=apply_changes,
            verify_cmd=verify_cmd,
            report=report,
            rules=book,
        )
        if apply_changes:
            post = scan_directory(target_dir, book)
            result["perf_risks"] = [r.model_dump() for r in post.perf_risks]
        if output:
            write_text_atomic(output, json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    except (OSError, ValueError) as exc:
        raise click.ClickException(str(exc)) from exc
    for row in result["files"]:
        click.echo(f"{row['status']}  {row['path']}  {row.get('reason', '')}")
        if not apply_changes:
            for line in row.get("diff", []):
                click.secho(
                    line, fg="green" if line.startswith("+") else "red" if line.startswith("-") else None
                )
    click.echo(json.dumps(result["summary"], sort_keys=True))
    if apply_changes:
        perf_summary(post)
    if result["summary"].get("FAILED_ROLLED_BACK"):
        raise click.exceptions.Exit(1)


@cli.command("perf-audit")
@click.argument("target_dir", type=click.Path(exists=True, file_okay=False, path_type=Path))
@hardware
@custom_rules
@click.option("--format", "fmt", type=click.Choice(["json", "sarif", "html"]), default="json")
@click.option("--output", type=click.Path(dir_okay=False, path_type=Path), help="同时导出诊断报告。")
def perf_audit(target_dir, hardware_name, custom_rules, fmt, output):
    """定位未融合算子、同步和编译风险。"""
    try:
        report = scan_directory(target_dir, registry.get(hardware_name).rulebook(custom_rules))
        if output:
            safe_destination(output, target_dir.resolve(), custom_rules)
            export(report, fmt, output)
        perf_summary(report)
        if report.errors:
            raise click.ClickException(f"扫描不完整：{report.errors[0].path}")
    except (OSError, ValueError) as exc:
        raise click.ClickException(str(exc)) from exc


if __name__ == "__main__":
    cli()
