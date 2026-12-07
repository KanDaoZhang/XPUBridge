"""Local expression evidence for unfused PyTorch operations."""

from __future__ import annotations

import ast
from dataclasses import dataclass, field

from ..models import Finding, PerfRisk

TITLE = "性能风险与加速潜力预估摘要"
ESTIMATE = "区间为局部耗时的情景估算。假设可合并的调度、同步或重编译占该热点耗时的 10%–40%，各次成本相同，合并后保留一次。整模型收益需真卡测量。"

# Number of operations/barriers in the modeled group, not an empirical speedup.
PATTERNS = {
    "rmsnorm": ("高", "融合 RMSNorm 归约与缩放", 4),
    "rope": ("中", "融合旋转位置编码的旋转、乘法与加法", 3),
    "swiglu": ("中", "融合 SiLU 与门控乘法", 2),
    "attention": ("高", "按掩码、布局与 dtype 选择 FlashAttention 或融合 SDPA", 3),
    "host_sync": ("高", "批量归约或合并主机读取（模型按四次合一估算）", 4),
    "dynamic_shape": ("高", "按形状分桶或固定掩码（模型按两次编译合一估算）", 2),
}


def risk(kind: str, path: str, line: int, column: int) -> PerfRisk:
    overhead, optimization, count = PATTERNS[kind]
    return PerfRisk(
        rule_id=f"audit.{kind}",
        path=path,
        line=line,
        column=column,
        overhead=overhead,
        optimization=optimization,
        savings_pct=(round(10 * (1 - 1 / count), 1), round(40 * (1 - 1 / count), 1)),
    )


@dataclass
class Evidence:
    calls: set[str] = field(default_factory=set)
    matmul: bool = False
    multiply: bool = False

    def merge(self, other: Evidence) -> None:
        self.calls.update(other.calls)
        self.matmul |= other.matmul
        self.multiply |= other.multiply


class Audit(ast.NodeVisitor):
    def __init__(self, path: str, source: str):
        self.lines = source.splitlines()
        self.path = path
        self.risks: list[PerfRisk] = []
        self.values: dict[str, Evidence] = {}
        self.compiled = False
        self.aliases: dict[str, str] = {}

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        if node.module and node.module.startswith("torch"):
            for name in node.names:
                self.aliases[name.asname or name.name] = name.name

    def visit_FunctionDef(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        previous = self.values, self.compiled
        self.values = {}
        self.compiled = any(
            self.name(d.func if isinstance(d, ast.Call) else d) == "compile" for d in node.decorator_list
        )
        for stmt in node.body:
            self.visit(stmt)
        self.values, self.compiled = previous

    visit_AsyncFunctionDef = visit_FunctionDef

    def name(self, node: ast.AST) -> str:
        if isinstance(node, ast.Attribute):
            return node.attr
        if isinstance(node, ast.Name):
            return self.aliases.get(node.id, node.id)
        return ""

    def expression(self, node: ast.AST) -> Evidence:
        facts = Evidence()
        for child in ast.iter_child_nodes(node):
            facts.merge(self.expression(child))
        if isinstance(node, ast.Name):
            if node.id in self.values:
                facts.merge(self.values[node.id])
            if node.id in {"cos", "sin"}:
                facts.calls.add(node.id)
        if isinstance(node, ast.Call):
            name = self.name(node.func)
            if name in {"silu", "mean", "rsqrt", "square", "pow", "softmax", "sin", "cos"}:
                facts.calls.add(name)
            if name in {"matmul", "bmm", "einsum"}:
                if "softmax" in facts.calls and facts.matmul:
                    self.emit("attention", node)
                facts.matmul = True
            if self.compiled and name in {"nonzero", "masked_select", "unique"}:
                self.emit("dynamic_shape", node)
        if isinstance(node, ast.BinOp):
            if (
                isinstance(node.op, ast.Pow)
                and isinstance(node.right, ast.Constant)
                and node.right.value == 2
            ):
                facts.calls.add("square")
            if isinstance(node.op, ast.MatMult):
                if facts.matmul and "softmax" in facts.calls:
                    self.emit("attention", node)
                facts.matmul = True
            elif isinstance(node.op, ast.Mult):
                facts.multiply = True
                if "silu" in facts.calls:
                    self.emit("swiglu", node)
                    facts.calls.discard("silu")
                elif {"mean", "rsqrt"} <= facts.calls and facts.calls.intersection({"pow", "square"}):
                    self.emit("rmsnorm", node)
                    facts.calls.discard("rsqrt")
            elif isinstance(node.op, ast.Add) and facts.multiply and {"cos", "sin"} <= facts.calls:
                self.emit("rope", node)
        return facts

    def emit(self, kind: str, node: ast.expr) -> None:
        prefix = self.lines[node.lineno - 1].encode("utf-8")[: node.col_offset]
        self.risks.append(risk(kind, self.path, node.lineno, len(prefix.decode("utf-8")) + 1))

    def visit_Assign(self, node: ast.Assign) -> None:
        value = self.expression(node.value)
        for target in node.targets:
            if isinstance(target, ast.Name):
                self.values[target.id] = value

    def generic_visit(self, node: ast.AST) -> None:
        if isinstance(node, ast.expr):
            self.expression(node)
        else:
            super().generic_visit(node)


def analyze(source: str, path: str, findings: list[Finding]) -> list[PerfRisk]:
    audit = Audit(path, source)
    audit.visit(ast.parse(source, filename=path))
    audit.risks.extend(
        risk("host_sync", path, f.line, f.column)
        for f in findings
        if f.rule_id in {"perf.loop_item", "perf.loop_cpu"}
    )
    distinct = {(r.line, r.column, r.rule_id): r for r in audit.risks}
    return [distinct[key] for key in sorted(distinct)]


def summary_lines(risks: list[PerfRisk]) -> list[str]:
    lines = [TITLE]
    if not risks:
        return lines + ["未检出已覆盖的性能模式。"]
    lines.append(ESTIMATE)
    for item in risks:
        lo, hi = item.savings_pct
        lines.append(
            f"{item.path}:{item.line}:{item.column}  {item.rule_id}  {item.overhead}  "
            f"{item.optimization}  {lo:g}%–{hi:g}%"
        )
    return lines
