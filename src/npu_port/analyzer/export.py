"""Single-file diagnostic exports. All project-controlled text is escaped."""

from __future__ import annotations

import json
from collections.abc import Callable
from html import escape
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.parse import quote

from ..models import Report
from .perf_audit import ESTIMATE, TITLE
from .report_gen import render_markdown


def sarif(report: Report) -> str:
    results: list[dict] = []
    rules: dict[str, dict] = {}

    def result(rule_id, path, line, column, level, message, properties):
        rules.setdefault(rule_id, {"id": rule_id, "shortDescription": {"text": rule_id}})
        results.append(
            {
                "ruleId": rule_id,
                "level": level,
                "message": {"text": message},
                "locations": [
                    {
                        "physicalLocation": {
                            "artifactLocation": {"uri": quote(path, safe="/")},
                            "region": {"startLine": line, "startColumn": column},
                        }
                    }
                ],
                "properties": properties,
            }
        )

    for f in report.findings:
        result(
            f.rule_id,
            f.path,
            f.line,
            f.column,
            {"L1": "note", "L2": "warning", "L3": "error"}[f.level],
            f.suggestion,
            {"migrationLevel": f.level, "autoFixable": f.auto_fixable},
        )
    for r in report.perf_risks:
        result(
            r.rule_id,
            r.path,
            r.line,
            r.column,
            "warning",
            r.optimization,
            {"overhead": r.overhead, "estimatedLocalSavingsPct": r.savings_pct},
        )
    notifications = [{"level": "error", "message": {"text": f"{e.path}: {e.message}"}} for e in report.errors]
    run = {
        "tool": {"driver": {"name": "npu-port", "rules": list(rules.values())}},
        "columnKind": "unicodeCodePoints",
        "results": results,
        "invocations": [
            {"executionSuccessful": not report.errors, "toolExecutionNotifications": notifications}
        ],
        "properties": {"backend": report.backend, "estimateAssumptions": ESTIMATE},
    }
    return json.dumps(
        {"$schema": "https://json.schemastore.org/sarif-2.1.0.json", "version": "2.1.0", "runs": [run]},
        ensure_ascii=False,
        indent=2,
    )


def html(report: Report) -> str:
    def table(headers, rows):
        cells = "".join(f"<th scope='col'>{escape(h)}</th>" for h in headers)
        body = "".join("<tr>" + "".join(f"<td>{escape(str(v))}</td>" for v in row) + "</tr>" for row in rows)
        return f"<table><thead><tr>{cells}</tr></thead><tbody>{body}</tbody></table>"

    s = report.summary
    findings = table(
        ["位置", "层级", "规则", "源码", "迁移建议"],
        (
            (f"{f.path}:{f.line}:{f.column}", f.level, f.rule_id, f.snippet, f.suggestion)
            for f in report.findings
        ),
    )
    risks = table(
        ["位置", "模式", "开销等级", "Pro 优化方向", "预估局部耗时降幅"],
        (
            (
                f"{r.path}:{r.line}:{r.column}",
                r.rule_id,
                r.overhead,
                r.optimization,
                f"{r.savings_pct[0]:g}%–{r.savings_pct[1]:g}%",
            )
            for r in report.perf_risks
        ),
    )
    errors = "".join(f"<li>{escape(e.path)} · {escape(e.message)}</li>" for e in report.errors)
    return f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>异构迁移诊断报告</title>
<style>body{{font:16px/1.6 system-ui;color:#142737;margin:3% auto;max-width:78rem;padding:1rem}}
table{{border-collapse:collapse;width:100%}}th,td{{padding:.5rem;text-align:left;border-bottom:1px solid #abbac3;overflow-wrap:anywhere}}
th{{background:#e9f2f3}}td{{white-space:pre-wrap}}h1,h2{{color:#10434c}}</style>
<main><h1>{escape(report.target)} · {escape(report.backend)} 迁移诊断</h1>
<p>已扫描 {s.files_scanned} 个文件，命中 {s.total_findings} 处，复杂度 {s.complexity_score} 分，扫描错误 {s.error_count} 处。</p>
{findings}{"<h2>扫描错误</h2><ul>" + errors + "</ul>" if errors else ""}
<h2>{TITLE}</h2><p>{ESTIMATE if report.perf_risks else "未检出已覆盖的性能模式。"}</p>{risks}</main></html>"""


def export(report: Report, fmt: str, path: Path) -> None:
    render: dict[str, Callable[[Report], str]] = {
        "json": lambda r: r.model_dump_json(indent=2),
        "sarif": sarif,
        "html": html,
        "markdown": render_markdown,
    }
    write_text_atomic(path, render[fmt](report).rstrip("\n") + "\n")


def write_text_atomic(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temp = Path(stream.name)
    try:
        temp.write_text(content, encoding="utf-8")
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)
