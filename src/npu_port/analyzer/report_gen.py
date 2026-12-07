from __future__ import annotations

import re
import shutil
from collections import Counter
from contextlib import ExitStack
from itertools import groupby
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory

from ..models import Finding, Report, ScanError, Summary
from ..rules import Level
from .perf_audit import summary_lines

WEIGHTS: dict[Level, int] = {"L1": 1, "L2": 3, "L3": 8}
DESCRIPTIONS = {"L1": "API 映射", "L2": "性能或精度复核", "L3": "第三方库或自定义算子适配"}


def build_report(
    target: str, scanned: int, findings: list[Finding], errors: list[ScanError], lines_scanned: int = 0
) -> Report:
    findings = sorted(findings, key=lambda f: (f.path, f.line, f.column, f.rule_id))
    counts = Counter(f.level for f in findings)
    seen = set()
    totals = dict.fromkeys(WEIGHTS, 0)
    scored = []
    for f in findings:
        points = WEIGHTS[f.level]
        if f.level == "L3":
            key = (f.path, f.rule_id)
            # cpp_extension also builds CPU-only code. Its concrete CUDAExtension
            # invocation supplies the blocking evidence for this file.
            if f.rule_id == "custom.cpp_extension" or key in seen:
                points = 0
            seen.add(key)
        scored.append(f.model_copy(update={"score": points}))
        totals[f.level] += points
    score = sum(totals.values())
    summary = Summary(
        files_scanned=scanned,
        files_with_findings=len({f.path for f in findings}),
        total_findings=len(findings),
        counts={level: counts[level] for level in WEIGHTS},
        complexity_score=score,
        lines_scanned=lines_scanned,
        score_per_kloc=round(score * 1000 / lines_scanned, 3) if lines_scanned else None,
        l3_blocking_files=len({f.path for f in scored if f.level == "L3" and f.score}),
        score_by_level=totals,
        error_count=len(errors),
    )
    return Report(
        target=target,
        weights=WEIGHTS,
        summary=summary,
        findings=scored,
        errors=sorted(errors, key=lambda e: (e.path, e.message)),
    )


def _ticks(text: str, minimum: int = 1) -> str:
    longest = max((len(s) for s in re.findall(r"`+", text)), default=0)
    return "`" * max(minimum, longest + 1)


def _inline(text: str) -> str:
    ticks = _ticks(text)
    pad = " " if "`" in text else ""
    return f"{ticks}{pad}{text}{pad}{ticks}"


def render_markdown(report: Report) -> str:
    s = report.summary
    normalized = f"{s.score_per_kloc:.3f}" if s.score_per_kloc is not None else "—"
    lines = [
        f"# {report.backend} 迁移诊断报告",
        "",
        f"扫描目标 {_inline(report.target)}。成功扫描 {s.files_scanned} 个文件，"
        f"{s.files_with_findings} 个文件命中规则，共 {s.total_findings} 处。",
        "",
        f"**迁移复杂度总分：{s.complexity_score}**。同一文件同类 L3 阻塞计分一次，cpp_extension 导入仅作提示。",
        "",
        f"成功扫描 {s.lines_scanned} 个物理行（含注释和空行）。**Score / KLOC：{normalized}**。"
        f"**L3 阻塞文件数：{s.l3_blocking_files}**。",
        "",
        "| 风险层级 | 含义 | 命中数 | 基准权重 | 计入分数 |",
        "| --- | --- | ---: | ---: | ---: |",
    ]
    for level, weight in report.weights.items():
        count = s.counts[level]
        lines.append(f"| {level} | {DESCRIPTIONS[level]} | {count} | {weight} | {s.score_by_level[level]} |")
    if report.errors:
        lines += ["", f"**扫描不完整。** {s.error_count} 处读取或解析错误，详见文末。"]
    if report.backend == "ascend" and any(f.level == "L1" for f in report.findings):
        lines += ["", "加载 `import torch_npu` 后使用 `torch.npu` 和统一 AMP 接口。"]
    lines += ["", "## 详细问题", ""]
    if not report.findings:
        lines += ["已成功扫描的文件中未命中规则。", ""]
    for path, group in groupby(report.findings, key=lambda f: f.path):
        lines += [f"### {_inline(path)}", ""]
        for f in group:
            lines += [
                f"**{f.level} · {_inline(f.rule_id)}**　行 {f.line}，列 {f.column}，计 {f.score} 分",
                "",
            ]
            if f.snippet:
                fence = _ticks(f.snippet, minimum=3)
                language = "python" if Path(path).suffix.lower() == ".py" else "cpp"
                lines += [f"{fence}{language}", f.snippet, fence, ""]
            else:
                lines += ["（空文件）", ""]
            if f.replacement:
                lines += [f"建议替换为 {_inline(f.replacement)}。", ""]
            lines += [f.suggestion, ""]
    if report.errors:
        lines += ["## 扫描错误", ""]
        for error in report.errors:
            lines.append(f"- {_inline(error.path)}　{_inline(' '.join(error.message.splitlines()))}")
    title, *items = summary_lines(report.perf_risks)
    lines.extend(["", f"## {title}", "", *("- " + item for item in items)])
    return "\n".join(lines).rstrip() + "\n"


def write_reports(report: Report, markdown_path: Path, json_path: Path) -> None:
    """Stage both UTF-8 documents before replacing either destination."""
    if markdown_path.resolve() == json_path.resolve():
        raise ValueError("Markdown 与 JSON 需要不同的输出路径。")
    staged: list[Path] = []
    with ExitStack() as cleanup:
        for path, data in (
            (markdown_path, render_markdown(report)),
            (json_path, report.model_dump_json(indent=2) + "\n"),
        ):
            if path.is_dir():
                raise IsADirectoryError(str(path))
            path.parent.mkdir(parents=True, exist_ok=True)
            with NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                newline="\n",
                dir=path.parent,
                prefix=".npu-port-",
                delete=False,
            ) as output:
                temp = Path(output.name)
                cleanup.callback(temp.unlink, missing_ok=True)
                output.write(data)
            staged.append(temp)

        # A consumer may have the JSON file locked on Windows. Keep the two
        # reports from different runs from being left together on such a failure.
        previous_markdown = None
        if markdown_path.exists():
            backup_dir = cleanup.enter_context(TemporaryDirectory(dir=markdown_path.parent))
            previous_markdown = Path(backup_dir) / "previous.md"
            shutil.copy2(markdown_path, previous_markdown)
        staged[0].replace(markdown_path)
        try:
            staged[1].replace(json_path)
        except OSError:
            if previous_markdown is None:
                markdown_path.unlink(missing_ok=True)
            else:
                previous_markdown.replace(markdown_path)
            raise
