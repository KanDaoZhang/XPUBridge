"""Shared review model, diff-side line selection and independently applicable GitHub fixes."""

from __future__ import annotations

import ast
import difflib
import hashlib
import html
import io
import re
import tokenize
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import libcst

from ..analyzer.perf_audit import analyze
from ..backends import registry
from ..models import Finding, PerfRisk
from ..scanner.py_scanner import scan_python_source
from .diff import Hunk, blob, changes, hunks

Diagnostic = Finding | PerfRisk
SCAN_ERRORS = (
    ValueError,
    SyntaxError,
    LookupError,
    RecursionError,
    libcst.ParserSyntaxError,
    libcst.CSTValidationError,
)


def diagnostics(source, path, rules) -> list[Diagnostic]:
    findings = scan_python_source(source, path, rules)
    return [*findings, *analyze(source, path, findings)]


def signature(hit: Diagnostic) -> tuple[str, str]:
    snippet = hit.snippet.strip() if isinstance(hit, Finding) else ""
    if snippet:
        try:
            snippet = ast.dump(ast.parse(snippet))
        except SyntaxError:
            pass  # Some rule anchors are fragments rather than standalone expressions.
    return hit.rule_id, snippet


@dataclass
class Issue:
    hit: Diagnostic
    fingerprint: str

    @property
    def level(self):
        return self.hit.level if isinstance(self.hit, Finding) else "Perf"

    @property
    def message(self):
        return self.hit.suggestion if isinstance(self.hit, Finding) else self.hit.optimization

    def code_quality(self):
        return {
            "check_name": self.hit.rule_id,
            "description": self.message,
            "fingerprint": self.fingerprint,
            "severity": {"L1": "major", "L2": "minor", "L3": "critical", "Perf": "minor"}[self.level],
            "location": {"path": self.hit.path, "lines": {"begin": self.hit.line}},
        }


def new_issues(current: list[Diagnostic], previous: list[Diagnostic], spans: list[Hunk]):
    # Match within each replacement hunk, preserving multiplicity. Context and deletions never enter the gate.
    removed = {line: i for i, span in enumerate(spans) for line in span.old}
    old_counts = Counter((removed[hit.line], signature(hit)) for hit in previous if hit.line in removed)
    added = {line: i for i, span in enumerate(spans) for line in span.new}
    occurrences: Counter[tuple[str, str]] = Counter()
    for hit in sorted(current, key=lambda h: (h.line, h.column, h.rule_id)):
        key = signature(hit)
        occurrences[key] += 1
        if hit.line not in added:
            continue
        baseline = (added[hit.line], key)
        if old_counts[baseline]:
            old_counts[baseline] -= 1
            continue
        identity = "\0".join((hit.path, *key, str(occurrences[key])))
        yield Issue(hit, hashlib.sha256(identity.encode()).hexdigest())


@dataclass(frozen=True)
class Suggestion:
    path: str
    start: int
    end: int
    lines: list[str]

    def comment(self):
        replacement = "\n".join(self.lines)
        fence = "`" * max(3, 1 + max((len(s) for s in re.findall(r"`+", replacement)), default=0))
        comment = {
            "path": self.path,
            "side": "RIGHT",
            "line": self.end,
            "body": f"{fence}suggestion\n{replacement}\n{fence}",
        }
        if self.start < self.end:
            comment.update(start_line=self.start, start_side="RIGHT")
        return comment


def suggest(source, path, backend, rules, current, issues, spans):
    wanted = {i.hit.line for i in issues if isinstance(i.hit, Finding) and i.hit.auto_fixable}
    if not wanted:
        return []
    try:
        fixed = backend.transform(source, path, rules)
    except SCAN_ERRORS:
        return []  # Manual review is still reported and gated.
    encoding = tokenize.detect_encoding(io.BytesIO(source).readline)[0]
    original = source.decode(encoding)

    def git_lines(code):
        return code.replace("\r\n", "\n").removesuffix("\n").split("\n")

    before, after = git_lines(original), git_lines(fixed.decode(encoding))
    edits = [op for op in difflib.SequenceMatcher(None, before, after).get_opcodes() if op[0] != "equal"]
    if not edits:
        return []

    # Offer the complete transformation, including imports, when one added range covers it.
    _, a, _, c, _ = edits[0]
    _, _, b, _, d = edits[-1]
    if (
        a < b
        and any(a + 1 in s.new and b in s.new for s in spans)
        and wanted.issuperset(hit.line for hit in current if isinstance(hit, Finding) and hit.auto_fixable)
    ):
        return [Suggestion(path, a + 1, b, after[c:d])]

    # A call/argument edit can stand alone. Import migrations and synthesized aliases can couple distant edits.
    if any(isinstance(hit, Finding) and hit.fix_mode == "rewrite_import" for hit in current):
        return []
    registration = f"import {backend.registration}"
    if edits[0][0] == "insert" and after[edits[0][3] : edits[0][4]] == [registration]:
        edits.pop(0)
    if any(tag != "replace" for tag, *_ in edits):
        return []
    tree = ast.parse(original)
    statement_lines = {node.lineno for node in ast.walk(tree) if isinstance(node, ast.stmt)}
    registrations = [
        node.lineno
        for node in tree.body
        if isinstance(node, ast.Import) and any(alias.name == backend.registration for alias in node.names)
    ]
    result = []
    for _, a, b, c, d in edits:
        if not all(n in wanted for n in range(a + 1, b + 1)):
            continue
        if not any(a + 1 in s.new and b in s.new for s in spans):
            continue
        lines = after[c:d]
        if any("_npu_port_torch" in line for line in lines):
            continue  # A synthesized torch alias can depend on a separate import edit.
        if (
            backend.registration
            and not any(line <= a for line in registrations)
            and lines[:1] != [registration]
        ):
            # Place registration before a complete statement and avoid changing the scope of an existing name.
            if a + 1 not in statement_lines:
                continue
            alias = "_npu_port_registration"
            while alias in original:
                alias += "_"
            indent = re.match(r"[ \t]*", before[a]).group()
            lines = [f"{indent}{registration} as {alias}", *lines]
        try:
            compile("\n".join([*before[:a], *lines, *before[b:]]), path, "exec", dont_inherit=True)
        except SyntaxError:
            continue
        result.append(Suggestion(path, a + 1, b, lines))
    return result


def escaped(value):
    return (
        html.escape(str(value))
        .replace("\r", "")
        .replace("\n", " ")
        .replace("|", "&#124;")
        .replace("`", "&#96;")
        .replace("@", "&#64;")
    )


@dataclass
class Review:
    head: str
    target: str
    files: int = 0
    issues: list[Issue] = field(default_factory=list)
    suggestions: list[Suggestion] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)

    def status(self, fail_on_l1):
        if self.errors:
            return 2
        return int(fail_on_l1 and any(i.level == "L1" for i in self.issues))

    def markdown(self):
        counts = Counter(i.level for i in self.issues)
        lines = [
            f"### npu-port · {self.target} · `{self.head[:12]}`",
            f"{self.files} changed Python file(s) · New findings on added lines",
            "",
            "| L1 | L2 | L3 | Performance warnings |",
            "| ---: | ---: | ---: | ---: |",
            "| " + " | ".join(str(counts[k]) for k in ("L1", "L2", "L3", "Perf")) + " |",
        ]
        if self.errors:
            lines += ["", "**Incomplete scan**", *[f"- {escaped(e)[:500]}" for e in self.errors[:10]]]
        if self.issues:
            lines += ["", "| Level | File and line | Rule | Review guidance |", "| --- | --- | --- | --- |"]
            for issue in self.issues[:100]:
                hit = issue.hit
                lines.append(
                    f"| {issue.level} | <code>{escaped(hit.path)[:300]}:{hit.line}</code> | "
                    f"<code>{escaped(hit.rule_id)}</code> | {escaped(issue.message)} |"
                )
            if len(self.issues) > 100:
                lines.append(f"\nShowing 100 of {len(self.issues)} findings.")
        return "\n".join(lines)


def inspect(repo: Path, base: str, head: str, target: str, *, suggestions=False):
    review = Review(head, target)
    backend = registry.get(target)
    rules = backend.rulebook()
    for change in changes(repo, base, head):
        review.files += 1
        try:
            source = blob(repo, change.after)
            spans = hunks(repo, change, source)
            current = diagnostics(source, change.path, rules)
            if not any(span.new for span in spans):
                continue
            previous = []
            if change.before and any(span.old for span in spans):
                old = blob(repo, change.before)
                try:
                    previous = diagnostics(old, change.old_path, rules)
                except SCAN_ERRORS:
                    pass  # A PR may repair an unparseable base.
            issues = list(new_issues(current, previous, spans))
            review.issues.extend(issues)
            if suggestions:
                review.suggestions.extend(
                    suggest(source, change.path, backend, rules, current, issues, spans)
                )
        except SCAN_ERRORS as exc:
            review.errors.append(f"{change.path}: {exc}")
    return review
