import difflib
import hashlib
import io
import json
import tokenize
from collections import defaultdict
from html import escape
from importlib.metadata import version
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.cidfonts import UnicodeCIDFont
from reportlab.platypus import Paragraph, SimpleDocTemplate

from npu_port.analyzer.export import html
from npu_port.models import Report
from npu_port.refactor.project import plan
from npu_port.scanner.project import scan_directory

pdfmetrics.registerFont(UnicodeCIDFont("STSong-Light"))


def save_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")


def diff_key(path: str):
    return "diffs/" + hashlib.sha256(path.encode()).hexdigest() + ".json"


def decode(data, path):
    if path.endswith(".py"):
        encoding, _ = tokenize.detect_encoding(io.BytesIO(data).readline)
        return data.decode(encoding)
    return data.decode("utf-8", errors="replace")


def line_rules(before, after, findings):
    old = defaultdict(list)
    new = {}
    for f in findings:
        if f.auto_fixable:
            old[f.line].append(f.rule_id)
    new_lines = after.splitlines()
    for op, i, j, a, b in difflib.SequenceMatcher(None, before.splitlines(), new_lines).get_opcodes():
        if op == "equal":
            continue
        ids = list(dict.fromkeys(r for line in range(i + 1, j + 1) for r in old.get(line, [])))
        rewrites = []
        for index in range(a + 1, b + 1):
            if new_lines[index - 1].strip() == "import torch_npu":
                new[index] = ["backend.registration"]
            else:
                rewrites.append(index)
        # Most CST rewrites preserve physical lines. Keep adjacent edits attributed separately.
        for offset, index in enumerate(rewrites):
            new[index] = old.get(i + 1 + offset, ids) if len(rewrites) == j - i else ids
        for index in range(i + 1, j + 1):
            if index not in old and ids:
                old[index] = ids
    return old, new


def binary_patch(relative, before, after):
    # Preserve each source's encoding and line endings, including a missing final newline.
    name = relative.encode()
    for line in difflib.diff_bytes(
        difflib.unified_diff,
        before.splitlines(True),
        after.splitlines(True),
        fromfile=b"a/" + name,
        tofile=b"b/" + name,
    ):
        yield line if line.endswith(b"\n") else line + b"\n\\ No newline at end of file\n"


def write_pdf(path: Path, report: Report):
    style = ParagraphStyle(
        "body", fontName="STSong-Light", fontSize=10, leading=15, wordWrap="CJK", spaceAfter=5
    )
    heading = ParagraphStyle("heading", parent=style, fontSize=16, leading=23, spaceBefore=8)
    s = report.summary
    parts = [
        Paragraph(escape(f"{report.target} · {report.backend} 迁移诊断"), heading),
        Paragraph(f"{s.files_scanned} 个文件 · {s.lines_scanned} 行 · {s.total_findings} 处命中", style),
    ]
    for title, rows in [
        (
            "诊断规则",
            (f"{f.level} · {f.path}:{f.line} · {f.rule_id} · {f.suggestion}" for f in report.findings),
        ),
        (
            "性能风险与局部节省情景",
            (
                f"{r.path}:{r.line} · {r.rule_id} · {r.optimization} · {r.savings_pct[0]}–{r.savings_pct[1]}%"
                for r in report.perf_risks
            ),
        ),
        ("扫描错误", (f"{e.path} · {e.message}" for e in report.errors)),
    ]:
        parts.append(Paragraph(title, heading))
        parts.extend(Paragraph(escape(row), style) for row in rows)
    SimpleDocTemplate(str(path), title=f"{report.target} migration assessment").build(parts)


def analyze(root, output, name, rules, log):
    log(25, "Scanning source files and auditing performance patterns")
    report = scan_directory(root, rules)
    report.target = name
    log(
        55,
        f"Scanned {report.summary.files_scanned} files; planning rewrites for {report.summary.total_findings} findings",
    )
    skipped = []
    paths, changes = plan(root, None, rules, skipped=skipped)
    findings = defaultdict(list)
    for item in report.findings:
        findings[item.path].append(item)
    errors = {e.path for e in report.errors}
    files = []
    (output / "diffs").mkdir()
    log(78, f"Prepared {len(changes)} changed files; building comparisons and downloads")
    with (
        ZipFile(output / "repository.zip", "w", ZIP_DEFLATED) as archive,
        (output / "migration.patch").open("wb") as patch,
    ):
        # Include empty source directories in the migrated repository.
        for directory in root.rglob("*"):
            if directory.is_dir() and not any(directory.iterdir()):
                archive.write(directory, directory.relative_to(root).as_posix() + "/")
        for path in paths:
            relative = path.relative_to(root).as_posix()
            change = changes.get(path)
            if change:
                info = ZipInfo.from_file(path, relative)
                archive.writestr(info, change.after, compress_type=ZIP_DEFLATED)
                patch.writelines(binary_patch(relative, change.before, change.after))
            else:
                archive.write(path, relative)
            if relative in errors or (
                path.suffix.lower() != ".py" and not rules.lookup("file", path.suffix.lower())
            ):
                continue
            items = findings[relative]
            before = decode(change.before if change else path.read_bytes(), relative.lower())
            after = decode(change.after, relative.lower()) if change else before
            old, new = line_rules(before, after, items) if change else ({}, {})
            save_json(
                output / diff_key(relative),
                {
                    "path": relative,
                    "patch": "\n".join(change.diff(relative)) + "\n" if change else "",
                    "source": "" if change else before,
                    "oldRules": old,
                    "newRules": new,
                    "findings": [f.model_dump() for f in items],
                },
            )
            files.append(
                {
                    "path": relative,
                    "changed": bool(change),
                    "score": sum(f.score for f in items),
                    "counts": {lvl: sum(f.level == lvl for f in items) for lvl in ("L1", "L2", "L3")},
                }
            )
    s = report.summary
    # Readiness weights manual review and blocking files. Scan errors count as unassessed files.
    eligible = s.files_scanned + len(errors)
    readiness = (
        round(100 * s.files_scanned / (eligible + s.l3_blocking_files + s.counts["L2"] / 4))
        if eligible
        else None
    )
    applied = sum(f.auto_fixable and (root / f.path) in changes for f in report.findings)
    result = {
        "engine_version": version("npu-port"),
        "summary": s.model_dump(),
        "readiness": readiness,
        "daysSaved": round(applied * 0.25 / 8, 2),
        "automatic": applied,
        "files": sorted(files, key=lambda f: (-f["score"], f["path"])),
        "risks": [r.model_dump() for r in report.perf_risks],
        "errors": [e.model_dump() for e in report.errors],
    }
    save_json(output / "result.json", result)
    (output / "report.html").write_text(html(report), encoding="utf-8")
    write_pdf(output / "report.pdf", report)
