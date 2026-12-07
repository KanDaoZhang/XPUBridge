from __future__ import annotations

import tokenize
from collections import Counter
from pathlib import Path

import libcst as cst
from libcst.helpers import get_full_name_for_node
from libcst.metadata import (
    ExpressionContext,
    ExpressionContextProvider,
    MetadataWrapper,
    ParentNodeProvider,
    PositionProvider,
    QualifiedNameProvider,
    QualifiedNameSource,
    ScopeProvider,
)

from ..models import Finding
from ..rules import ArgumentMatch, Rule, RuleBook
from .cpp_scanner import setup_call_rules
from .l1 import Edit, device_literal


def _dotted(node: cst.BaseExpression) -> bool:
    while isinstance(node, cst.Attribute):
        node = node.value
    return isinstance(node, cst.Name)


def _argument_value(call: cst.Call, spec: ArgumentMatch) -> cst.BaseExpression | None:
    for arg in call.args:
        if arg.keyword and arg.keyword.value == spec.name:
            return arg.value
    positional = 0
    for arg in call.args:
        if arg.star:
            break  # A positional argument after unpacking has no known index.
        if arg.keyword is None:
            if positional == spec.position:
                return arg.value
            positional += 1
    return None


def _literal_matches(value: cst.BaseExpression, expected: str | bool) -> bool:
    if isinstance(expected, bool):
        return isinstance(value, cst.Name) and value.value == str(expected)
    if isinstance(value, (cst.SimpleString, cst.ConcatenatedString)):
        return value.evaluated_value == expected
    return False


class PythonVisitor(cst.CSTVisitor):
    METADATA_DEPENDENCIES = (
        QualifiedNameProvider,
        PositionProvider,
        ParentNodeProvider,
        ExpressionContextProvider,
        ScopeProvider,
    )

    def __init__(
        self, module: cst.Module, path: str, rules: RuleBook, cuda_symbols: Counter[str] | None = None
    ):
        self.module = module
        self.path = path
        self.rules = rules
        self.findings: list[Finding] = []
        self.edits: dict[cst.CSTNode, Edit] = {}
        self.unsupported: list[str] = []
        self.migrated_bindings: dict[str, str] = {}
        self.cuda_symbols = cuda_symbols

    def _record_cuda(self, name):
        if (
            self.cuda_symbols is not None
            and name
            and (name == "torch.cuda" or name.startswith("torch.cuda."))
        ):
            self.cuda_symbols[name] += 1

    def _imported_name(self, node: cst.BaseExpression) -> str | None:
        if not _dotted(node):
            return None
        names = self.get_metadata(QualifiedNameProvider, node, set())
        if len(names) == 1:
            name = next(iter(names))
            if name.source == QualifiedNameSource.IMPORT:
                return name.name
        return None

    def _in_loop(self, node: cst.CSTNode) -> bool:
        child = node
        while (parent := self.get_metadata(ParentNodeProvider, child, None)) is not None:
            if isinstance(parent, (cst.FunctionDef, cst.ClassDef, cst.Lambda)) and child is parent.body:
                return False
            if isinstance(parent, cst.For) and child is parent.body:
                return True
            if isinstance(parent, cst.While) and (child is parent.body or child is parent.test):
                return True
            if isinstance(parent, (cst.ListComp, cst.SetComp, cst.DictComp, cst.GeneratorExp)):
                if child is not parent.for_in:
                    return True
            if isinstance(parent, cst.CompFor) and (child in parent.ifs or child is parent.inner_for_in):
                return True
            child = parent
        return False

    def _emit(self, rule: Rule, node: cst.CSTNode, anchor: cst.CSTNode | None = None) -> None:
        if rule.in_loop and not self._in_loop(node):
            return
        if rule.id == "perf.loop_cat" and self._independent_key_concat(node):
            return
        pos = self.get_metadata(PositionProvider, anchor if anchor is not None else node).start
        self.findings.append(
            Finding.at(rule, self.path, pos.line, pos.column + 1, self.module.code_for_node(node))
        )

    def _independent_key_concat(self, call):
        # CFG combines independent condition batches per key, without accumulating across iterations.
        assign = self.get_metadata(ParentNodeProvider, call, None)
        if not isinstance(assign, cst.Assign) or len(assign.targets) != 1 or not call.args:
            return False
        dst, values = assign.targets[0].target, call.args[0].value
        if (
            not isinstance(dst, cst.Subscript)
            or not isinstance(dst.value, cst.Name)
            or not isinstance(values, (cst.List, cst.Tuple))
        ):
            return False
        return bool(values.elements) and all(
            isinstance(e, cst.Element)
            and isinstance(e.value, cst.Subscript)
            and isinstance(e.value.value, cst.Name)
            and e.value.value.value != dst.value.value
            and len(e.value.slice) == len(dst.slice)
            and all(a.deep_equals(b) for a, b in zip(e.value.slice, dst.slice))
            for e in values.elements
        )

    def _edit(
        self,
        rule: Rule,
        node: cst.CSTNode,
        target: str | None = None,
        binding: str | None = None,
        preserve_binding: bool = False,
    ) -> None:
        if rule.level == "L1" and rule.auto_fixable:
            assert rule.replacement is not None
            self.edits[node] = Edit(
                rule, target if target is not None else rule.replacement, binding, preserve_binding
            )

    def _symbol_edit(self, rule: Rule, node: cst.BaseExpression, func: cst.BaseExpression) -> None:
        root = func
        while isinstance(root, cst.Attribute):
            root = root.value
        self._edit(rule, node, binding=self._imported_name(root))

    def _namespace(self, name, node, anchor, token, target=None, preserve_binding=False):
        for rule in self.rules.lookup("namespace", name):
            self._emit(rule, node, anchor)
            self._edit(rule, token, target, preserve_binding=preserve_binding)
            if rule.auto_fixable and rule.replacement:
                self.migrated_bindings[name] = rule.replacement

    def _needs_review(self, reason):
        hit = self.findings[-1]
        self.findings[-1] = hit.model_copy(update={"auto_fixable": False, "suggestion": reason})
        self.unsupported.append(f"{self.path}:{hit.line} {reason}")

    def _imports(self, node: cst.Import | cst.ImportFrom, names: list[tuple[str, cst.CSTNode]]) -> None:
        seen = set()
        for name, anchor in names:
            if self.cuda_symbols is not None:
                self._record_cuda(name)
            pieces = name.split(".")
            for end in range(1, len(pieces) + 1):
                for rule in self.rules.lookup("import", ".".join(pieces[:end])):
                    if rule.id not in seen:
                        self._emit(rule, node, anchor)
                        seen.add(rule.id)

    def visit_Import(self, node: cst.Import) -> bool:
        self._imports(node, [(get_full_name_for_node(a.name) or "", a.name) for a in node.names])
        for alias in node.names:
            name = get_full_name_for_node(alias.name) or ""
            self._namespace(name, node, alias.name, alias.name)
        return False

    def visit_ImportFrom(self, node: cst.ImportFrom) -> bool:
        if node.relative or node.module is None:
            return False
        module = get_full_name_for_node(node.module) or ""
        names: list[tuple[str, cst.CSTNode]] = [(module, node.module)]
        if isinstance(node.names, cst.ImportStar):
            for rule in self.rules.lookup("namespace", module):
                self._emit(rule, node, node.module)
                self._needs_review(f"{module} 使用星号导入，请显式列出需要迁移的成员。")
        if not isinstance(node.names, cst.ImportStar):
            for alias in node.names:
                names.append((f"{module}.{get_full_name_for_node(alias.name)}", alias.name))
            members = [a.name.value for a in node.names]
            if module == "torch":
                for alias in node.names:
                    if alias.name.value == "cuda":
                        self._namespace("torch.cuda", node, alias.name, alias, "npu", True)
            elif module == "torch.cuda" and members == ["amp"]:
                self._namespace("torch.cuda.amp", node, node.module, node.module, "torch")
            elif self.rules.lookup("namespace", module):
                if all(
                    any(r.auto_fixable for r in self.rules.lookup("symbol", f"{module}.{n}")) for n in members
                ):
                    self._namespace(module, node, node.module, node.module)
                elif any(
                    any(r.auto_fixable for r in self.rules.lookup("symbol", f"{module}.{n}")) or n == "amp"
                    for n in members
                ):
                    self._emit(self.rules.lookup("namespace", module)[0], node, node.module)
                    self._needs_review(f"{module} 的导入混合了不同目标或未覆盖的成员，请拆分导入。")
        self._imports(node, names)
        return False

    def _symbol_reference(self, node: cst.Name | cst.Attribute) -> None:
        if self.cuda_symbols is not None:
            self._record_cuda(self._imported_name(node))
        parent = self.get_metadata(ParentNodeProvider, node, None)
        if isinstance(parent, cst.Call) and parent.func is node:
            return
        if isinstance(parent, cst.Attribute) and parent.attr is node:
            return
        if name := self._imported_name(node):
            for rule in self.rules.lookup("symbol", name):
                context = self.get_metadata(ExpressionContextProvider, node, None)
                if context != ExpressionContext.LOAD and rule.id not in (
                    "precision.matmul_tf32",
                    "precision.conv_tf32",
                ):
                    continue
                self._emit(rule, node)
                if rule.auto_fixable and (rule.fix_mode == "rewrite_call" or rule.no_args):
                    self._needs_review(f"{name} 被当作函数值传递，无法确定其调用签名。")
                else:
                    self._symbol_edit(rule, node, node)

    def _check_namespace_use(self, expr):
        if not _dotted(expr):
            return
        root = expr
        while isinstance(root, cst.Attribute):
            root = root.value
        origins = self.get_metadata(QualifiedNameProvider, root, set())
        namespaces = {
            o.name
            for o in origins
            if o.source == QualifiedNameSource.IMPORT and self.rules.lookup("namespace", o.name)
        }
        if not namespaces:
            return
        name = self._imported_name(expr)
        if name is None or not any(r.auto_fixable for r in self.rules.lookup("symbol", name)):
            self.unsupported.append(
                f"已绑定的 CUDA 模块有歧义、逃逸或包含未覆盖的成员：{self.module.code_for_node(expr)}"
            )

    def visit_Name(self, node: cst.Name) -> None:
        parent = self.get_metadata(ParentNodeProvider, node, None)
        if (
            not isinstance(parent, cst.Attribute)
            and self.get_metadata(ExpressionContextProvider, node, None) == ExpressionContext.LOAD
        ):
            self._check_namespace_use(node)
        self._symbol_reference(node)

    def visit_Attribute(self, node: cst.Attribute) -> None:
        if not isinstance(self.get_metadata(ParentNodeProvider, node, None), cst.Attribute):
            self._check_namespace_use(node)
        self._symbol_reference(node)

    def _method_candidate(self, receiver: cst.BaseExpression) -> bool:
        names = self.get_metadata(QualifiedNameProvider, receiver, set())
        for name in names:
            if name.source == QualifiedNameSource.BUILTIN:
                return False
            if name.source == QualifiedNameSource.IMPORT:
                # An imported namespace is not a tensor instance. A call such as
                # torch.randn(...) can return a tensor; numpy.array(...) cannot.
                if _dotted(receiver) or not name.name.startswith(("torch.", "torch_npu.")):
                    return False
        return True

    def _known_other_type(self, expr) -> bool:
        if name := self._imported_name(expr):
            return not name.startswith(("torch.", "torch_npu."))
        if isinstance(expr, cst.Name):
            scope = self.get_metadata(ScopeProvider, expr, None)
            for binding in scope[expr.value] if scope is not None else ():
                cls = getattr(binding, "node", None)
                if isinstance(cls, cst.ClassDef) and isinstance(cls.body, cst.IndentedBlock):
                    if not cls.bases or any(
                        isinstance(m, cst.FunctionDef) and m.name.value in ("cuda", "to")
                        for m in cls.body.body
                    ):
                        return True
        return False

    def _device_receiver(self, receiver) -> bool:
        if not self._method_candidate(receiver):
            return False
        if isinstance(receiver, cst.Call):
            return not self._known_other_type(receiver.func)
        if isinstance(receiver, cst.Name):
            scope = self.get_metadata(ScopeProvider, receiver, None)
            for binding in scope[receiver.value] if scope is not None else ():
                node = getattr(binding, "node", None)
                if (
                    isinstance(node, cst.Param)
                    and node.annotation
                    and self._known_other_type(node.annotation.annotation)
                ):
                    return False
                if node is None:
                    continue
                parent = self.get_metadata(ParentNodeProvider, node, None)
                if isinstance(parent, cst.AssignTarget):
                    parent = self.get_metadata(ParentNodeProvider, parent, None)
                if isinstance(parent, (cst.Assign, cst.AnnAssign)) and isinstance(parent.value, cst.Call):
                    if self._known_other_type(parent.value.func):
                        return False
        return True

    def visit_Call(self, node: cst.Call) -> None:
        if name := self._imported_name(node.func):
            for rule in self.rules.lookup("symbol", name) + self.rules.lookup("call", name):
                if rule.id == "cuda.is_available" and self._guards_cuda_capability(node):
                    guard = self.rules.lookup("guard", "torch.cuda.get_device_capability")
                    if guard:
                        self._emit(guard[0], node)
                        self._edit(guard[0], node)
                        continue
                self._emit(rule, node)
                if rule.no_args and node.args:
                    self._needs_review(f"{name} 的带参版本需要手工核实目标签名。")
                    continue
                if rule.positional_keywords and any(arg.star == "*" for arg in node.args):
                    self._needs_review(f"{name} 的 *args 无法静态绑定，请显式写出参数。")
                    continue
                token = node if rule.fix_mode == "rewrite_call" else node.func
                self._symbol_edit(rule, token, node.func)
            for rule in setup_call_rules(self.path, name, self.rules):
                self._emit(rule, node)
            if name in {"torch.utils.data.DataLoader", "torch.utils.data.dataloader.DataLoader"}:
                for arg in node.args:
                    if arg.keyword and arg.keyword.value == "pin_memory_device":
                        self._device_value(node, arg.value, "DataLoader.pin_memory_device")
            for rule in self.rules.lookup("argument", name):
                assert rule.argument is not None
                value = _argument_value(node, rule.argument)
                if value is not None and _literal_matches(value, rule.argument.equals):
                    self._emit(rule, node, value)
                    self._edit(rule, value)
                    if name == "torch.autocast" and isinstance(node.func, cst.Attribute):
                        self._edit(
                            rule, node.func, "torch.amp.autocast", self._imported_name(node.func.value)
                        )
        if isinstance(node.func, cst.Attribute):
            methods = self.rules.lookup("method", "." + node.func.attr.value)
            if methods and self._method_candidate(node.func.value):
                for rule in methods:
                    if rule.level == "L1" and not self._device_receiver(node.func.value):
                        continue
                    if not rule.no_args or not node.args:
                        self._emit(rule, node)
                        self._edit(rule, node)
        self._device_arguments(node, name)

    def _guards_cuda_capability(self, node: cst.Call) -> bool:
        parent = self.get_metadata(ParentNodeProvider, node, None)
        if not (
            not node.args
            and isinstance(parent, cst.BooleanOperation)
            and isinstance(parent.operator, cst.And)
            and parent.left is node
            and isinstance(parent.right, cst.Comparison)
        ):
            return False
        probe = parent.right.left
        if isinstance(probe, cst.Subscript):
            probe = probe.value
        return (
            isinstance(probe, cst.Call)
            and self._imported_name(probe.func) == "torch.cuda.get_device_capability"
        )

    def _device_arguments(self, node: cst.Call, name: str | None) -> None:
        func = node.func
        if not any(
            isinstance(a.value, (cst.SimpleString, cst.ConcatenatedString, cst.FormattedString, cst.IfExp))
            for a in node.args
        ):
            return
        receiver_ok = isinstance(func, cst.Attribute) and self._device_receiver(func.value)
        is_to = isinstance(func, cst.Attribute) and receiver_ok and func.attr.value == "to"
        keys: tuple[str, ...]
        if name == "torch.device":
            pattern, keys = "torch.device", ("type", "device")
        elif is_to:
            pattern, keys = ".to", ("device",)
        else:
            pattern, keys = "device=", ("device",)
            if name and not name.startswith(("torch.", "torch_npu.")):
                return
            if isinstance(func, cst.Attribute) and not name and not receiver_ok:
                return
        for i, arg in enumerate(node.args):
            keyword = arg.keyword.value if arg.keyword else None
            positional = (
                i == 0
                and not keyword
                and not arg.star
                and (
                    pattern != "device="
                    or (isinstance(func, cst.Attribute) and receiver_ok and func.attr.value == "cuda")
                    or name
                    in (
                        "torch.cuda.set_device",
                        "torch.cuda.device",
                        "torch.cuda.synchronize",
                        "torch.cuda.get_device_name",
                        "torch.cuda.current_stream",
                        "torch.cuda.default_stream",
                        "torch.cuda.memory_allocated",
                        "torch.cuda.max_memory_allocated",
                        "torch.cuda.memory_reserved",
                        "torch.cuda.max_memory_reserved",
                        "torch.cuda.memory_stats",
                        "torch.cuda.reset_peak_memory_stats",
                    )
                )
            )
            if keyword in keys or positional:
                self._device_value(node, arg.value, pattern)

    def _device_value(self, node, value, pattern):
        if isinstance(value, cst.IfExp):
            self._device_value(node, value.body, pattern)
            self._device_value(node, value.orelse, pattern)
        elif device_literal(value) and value not in self.edits:
            for rule in self.rules.lookup("device", pattern):
                self._emit(rule, node, value)
                self._edit(rule, value)

    @staticmethod
    def _device_target(target):
        return get_full_name_for_node(target) in ("device", "self.device") and _dotted(target)

    def visit_Assign(self, node: cst.Assign) -> None:
        if all(self._device_target(t.target) for t in node.targets):
            self._device_value(node, node.value, "device = …")
        elif len(node.targets) == 1:
            self._config_literal(node, get_full_name_for_node(node.targets[0].target), node.value)

    def _config_literal(self, node, name, value):
        if name == "backend" and _literal_matches(value, "nccl"):
            for rule in self.rules.lookup("device", "backend = nccl"):
                self._emit(rule, node, value)
                self._edit(rule, value)
        elif name == "device_type":
            self._device_value(node, value, "device_type = …")

    def visit_Comparison(self, node: cst.Comparison) -> None:
        if len(node.comparisons) != 1:
            return
        test = node.comparisons[0]
        right = get_full_name_for_node(test.comparator)
        if isinstance(test.operator, (cst.In, cst.NotIn)) and right in ("device", "self.device"):
            self._device_value(node, node.left, "cuda in device")
        if isinstance(test.operator, (cst.Equal, cst.NotEqual)):
            left = get_full_name_for_node(node.left)
            if (left in ("device_type", "device.type") and _literal_matches(test.comparator, "cuda")) or (
                right in ("device_type", "device.type") and _literal_matches(node.left, "cuda")
            ):
                for rule in self.rules.lookup("device", "CUDA-only branch"):
                    self._emit(rule, node)

    def visit_AnnAssign(self, node: cst.AnnAssign) -> None:
        if node.value is not None and self._device_target(node.target):
            self._device_value(node, node.value, "device = …")
        elif node.value is not None:
            self._config_literal(node, get_full_name_for_node(node.target), node.value)

    def visit_Param(self, node: cst.Param) -> None:
        if node.name.value == "device" and node.default is not None:
            self._device_value(node, node.default, "device = …")


def scan_python_source(
    source: bytes | str, relative_path: str, rules: RuleBook, *, cuda_symbols=None
) -> list[Finding]:
    module = cst.parse_module(source)
    wrapper = MetadataWrapper(module, unsafe_skip_copy=True)
    visitor = PythonVisitor(module, relative_path, rules, cuda_symbols)
    wrapper.visit(visitor)
    return visitor.findings


def scan_python_file(path: Path, relative_path: str, rules: RuleBook) -> list[Finding]:
    with tokenize.open(path) as source:
        return scan_python_source(source.read(), relative_path, rules)
