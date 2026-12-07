from pydantic import BaseModel, Field

from .rules import FixMode, Level, Rule


class Finding(BaseModel):
    rule_id: str
    pattern: str
    level: Level
    path: str
    line: int = Field(ge=1)
    column: int = Field(ge=1)
    snippet: str
    auto_fixable: bool
    replacement: str | None
    suggestion: str
    fix_mode: FixMode | None = None
    score: int = 0

    @classmethod
    def at(cls, rule: Rule, path: str, line: int, column: int, snippet: str) -> "Finding":
        return cls(
            rule_id=rule.id,
            pattern=rule.pattern,
            level=rule.level,
            path=path,
            line=line,
            column=column,
            snippet=snippet,
            auto_fixable=rule.auto_fixable,
            replacement=(
                f'{rule.replacement}("{rule.prepend_device}", …)' if rule.prepend_device else rule.replacement
            ),
            suggestion=rule.note,
            fix_mode=rule.fix_mode,
        )


class ScanError(BaseModel):
    path: str
    message: str


class Summary(BaseModel):
    files_scanned: int
    files_with_findings: int
    total_findings: int
    counts: dict[Level, int]
    complexity_score: int
    error_count: int
    lines_scanned: int
    score_per_kloc: float | None
    l3_blocking_files: int
    score_by_level: dict[Level, int]


class PerfRisk(BaseModel):
    rule_id: str
    path: str
    line: int = Field(ge=1)
    column: int = Field(ge=1)
    overhead: str
    optimization: str
    savings_pct: tuple[float, float]


class Report(BaseModel):
    backend: str = "ascend"
    perf_risks: list[PerfRisk] = Field(default_factory=list)
    estimate_assumptions: str = ""
    schema_version: int = 2
    target: str
    weights: dict[Level, int]
    summary: Summary
    findings: list[Finding]
    errors: list[ScanError]
