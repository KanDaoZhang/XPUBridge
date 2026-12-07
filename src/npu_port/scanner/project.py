import tokenize
from io import BytesIO
from pathlib import Path

import libcst as cst

from ..analyzer.perf_audit import ESTIMATE, analyze
from ..analyzer.report_gen import build_report
from ..models import Finding, Report, ScanError
from ..rules import RuleBook
from .cpp_scanner import scan_cuda_file
from .files import check_size, project_files
from .py_scanner import scan_python_source


def scan_directory(target: Path, rules: RuleBook | None = None) -> Report:
    root = target.resolve()
    if not root.is_dir():
        raise NotADirectoryError(str(target))
    rules = rules or RuleBook.load()
    findings: list[Finding] = []
    errors: list[ScanError] = []
    scanned = 0
    lines = 0
    risks = []

    def record_walk_error(error: OSError) -> None:
        path = Path(error.filename or root).relative_to(root).as_posix()
        errors.append(ScanError(path=path, message=error.strerror or str(error)))

    for path in project_files(root, record_walk_error):
        suffix = path.suffix.lower()
        if suffix != ".py" and not rules.lookup("file", suffix):
            continue
        relative = path.relative_to(root).as_posix()
        try:
            check_size(path)
            if suffix == ".py":
                data = path.read_bytes()
                encoding, _ = tokenize.detect_encoding(BytesIO(data).readline)
                source = data.decode(encoding)
                matched = scan_python_source(source, relative, rules)
                risks.extend(analyze(source, relative, matched))
                lines += len(data.replace(b"\r\n", b"\n").replace(b"\r", b"\n").splitlines())
            else:
                matched = scan_cuda_file(path, relative, rules)
                with path.open(encoding="latin-1", newline=None) as stream:
                    lines += sum(1 for _ in stream)
            findings.extend(matched)
            scanned += 1
        except cst.ParserSyntaxError as exc:
            errors.append(ScanError(path=relative, message=f"第 {exc.raw_line} 行：{exc.message}"))
        except (OSError, ValueError, SyntaxError, RecursionError, LookupError, cst.CSTValidationError) as exc:
            errors.append(ScanError(path=relative, message=str(exc)))
    report = build_report(root.name or str(root), scanned, findings, errors, lines)
    report.backend = rules.target
    report.estimate_assumptions = ESTIMATE
    report.perf_risks = sorted(risks, key=lambda r: (r.path, r.line, r.column, r.rule_id))
    return report
