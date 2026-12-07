"""Lossless, rule-directed Python rewrites. The scanner owns match decisions."""

from __future__ import annotations

from difflib import SequenceMatcher

import libcst as cst
from libcst.helpers import get_full_name_for_node
from libcst.metadata import MetadataWrapper, PositionProvider

from ..rules import RuleBook
from ..scanner.l1 import replace_prefix
from ..scanner.py_scanner import PythonVisitor


def _join_space(a, b):
    """Join two dot separators without discarding a continued line or its comment."""
    if isinstance(a, cst.SimpleWhitespace) and isinstance(b, cst.SimpleWhitespace):
        return cst.SimpleWhitespace(a.value + b.value)
    if isinstance(a, cst.SimpleWhitespace):
        return b.with_changes(
            first_line=b.first_line.with_changes(whitespace=_join_space(a, b.first_line.whitespace))
        )
    if isinstance(b, cst.SimpleWhitespace):
        return a.with_changes(last_line=_join_space(a.last_line, b))
    middle = cst.EmptyLine(
        indent=a.indent,
        whitespace=_join_space(a.last_line, b.first_line.whitespace),
        comment=b.first_line.comment,
        newline=b.first_line.newline,
    )
    return a.with_changes(
        empty_lines=(*a.empty_lines, middle, *b.empty_lines), indent=b.indent, last_line=b.last_line
    )


def _path(expr, target):
    """Keep the original dot trivia and parentheses on the surviving path components."""
    chain = []
    node = expr
    while isinstance(node, cst.Attribute):
        chain.append(node)
        node = node.value
    chain.append(node)
    chain.reverse()
    names = [n.value if isinstance(n, cst.Name) else n.attr.value for n in chain]
    desired = target.split(".")
    if names == desired:
        return expr
    result = None
    pending = cst.SimpleWhitespace("")
    for _, a, b, c, d in SequenceMatcher(None, names, desired, autojunk=False).get_opcodes():
        for i in range(max(b - a, d - c)):
            old = chain[a + i] if a + i < b else None
            if c + i >= d:
                if old is not None and result is not None:
                    if isinstance(old, cst.Attribute):
                        pending = _join_space(
                            pending, _join_space(old.dot.whitespace_before, old.dot.whitespace_after)
                        )
                    result = result.with_changes(
                        lpar=(*old.lpar, *result.lpar), rpar=(*result.rpar, *old.rpar)
                    )
                continue
            name = desired[c + i]
            if result is None:
                result = cst.Name(name) if old is None else old.with_changes(value=name)
            elif isinstance(old, cst.Attribute):
                dot = old.dot.with_changes(whitespace_before=_join_space(pending, old.dot.whitespace_before))
                result = old.with_changes(value=result, attr=old.attr.with_changes(value=name), dot=dot)
                pending = cst.SimpleWhitespace("")
            else:
                result = cst.Attribute(result, cst.Name(name))
    return result


def _amp_arguments(call: cst.Call, rule) -> cst.Call:
    args = list(call.args)
    if rule.positional_keywords:
        legacy = rule.positional_keywords
        for i, arg in enumerate(args):
            if arg.star == "*":
                raise ValueError("旧版 autocast 的 *args 无法静态绑定，请显式写出参数。")
            if arg.keyword is None and not arg.star:
                if i >= len(legacy):
                    raise ValueError("旧版 autocast 的位置参数超出签名。")
                args[i] = arg.with_changes(
                    keyword=cst.Name(legacy[i]),
                    equal=cst.AssignEqual(
                        whitespace_before=cst.SimpleWhitespace(""), whitespace_after=cst.SimpleWhitespace("")
                    ),
                )
    device = cst.Arg(cst.SimpleString(f'"{rule.prepend_device}"'))
    before = call.whitespace_before_args
    if args and isinstance(before, cst.ParenthesizedWhitespace):
        device = device.with_changes(comma=cst.Comma(whitespace_after=before))
        before = before.with_changes(
            first_line=cst.TrailingWhitespace(newline=before.first_line.newline), empty_lines=()
        )
    return call.with_changes(args=(device, *args), whitespace_before_args=before)


class _Transformer(cst.CSTTransformer):
    def __init__(self, visitor: PythonVisitor, torch_name: str):
        self.visitor = visitor
        self.torch_name = torch_name
        self.need_torch = False

    def _reference(self, expr, edit):
        if edit.target.startswith(("'", '"')):
            return cst.SimpleString(edit.target, lpar=expr.lpar, rpar=expr.rpar)
        name = get_full_name_for_node(expr)
        if not name:
            raise ValueError("无法解析待改写的符号")
        local = name.split(".")[0]
        bound = edit.binding
        if bound:
            # Project the original local binding through its migrated import.
            mapped = bound
            for prefix in sorted(self.visitor.migrated_bindings, key=len, reverse=True):
                if bound == prefix or bound.startswith(prefix + "."):
                    replacement = self.visitor.migrated_bindings[prefix]
                    mapped = replacement + bound[len(prefix) :]
                    break
            if edit.target == mapped or edit.target.startswith(mapped + "."):
                return _path(expr, local + edit.target[len(mapped) :])
        self.need_torch = True
        return _path(expr, self.torch_name + edit.target[len("torch") :])

    def on_leave(self, original_node, updated_node):
        updated = updated_node
        edit = self.visitor.edits.get(original_node)
        if edit is None:
            return updated
        mode = edit.rule.fix_mode
        if mode == "rewrite_import":
            if isinstance(updated, cst.ImportAlias):
                alias = updated.asname
                if edit.preserve_binding and alias is None:
                    alias = cst.AsName(updated.name)
                return updated.with_changes(name=_path(updated.name, edit.target), asname=alias)
            return _path(updated, edit.target)
        if mode == "rewrite_arg":
            if isinstance(updated, (cst.Attribute, cst.Name)):
                return self._reference(updated, edit)
            spec = edit.rule.argument
            old = spec.equals if spec else ("nccl" if edit.rule.id == "dist.backend_binding" else "cuda")
            if not isinstance(old, str):
                raise ValueError("前缀改写需要字符串参数")
            return replace_prefix(updated, old, edit.target.strip("'\""))
        if mode == "rewrite_call":
            if edit.rule.kind == "guard":
                return cst.Name(edit.target, lpar=updated.lpar, rpar=updated.rpar)
            if edit.rule.kind == "method":
                return updated.with_changes(
                    func=updated.func.with_changes(
                        attr=updated.func.attr.with_changes(value=edit.target.removeprefix("."))
                    )
                )
            call = updated.with_changes(func=self._reference(updated.func, edit))
            return _amp_arguments(call, edit.rule) if edit.rule.prepend_device else call
        if mode == "rewrite_attr":
            return self._reference(updated, edit)
        raise ValueError(f"未知改写模式 {mode}")


def _preamble_end(body):
    for i, line in enumerate(body):
        if not isinstance(line, cst.SimpleStatementLine):
            return i, 0
        for j, part in enumerate(line.body):
            doc = (
                i == j == 0
                and isinstance(part, cst.Expr)
                and isinstance(part.value, (cst.SimpleString, cst.ConcatenatedString))
            )
            future = (
                isinstance(part, cst.ImportFrom)
                and part.module is not None
                and get_full_name_for_node(part.module) == "__future__"
            )
            if not (doc or future):
                return i, j
    return len(body), 0


def _registration(module, torch_name, first_change, registration):
    body = list(module.body)
    index, small = _preamble_end(body)
    extra = []
    for i, line in enumerate(body):
        if not isinstance(line, cst.SimpleStatementLine):
            continue
        for part in line.body:
            if isinstance(part, cst.Import) and any(
                get_full_name_for_node(a.name) == registration for a in part.names
            ):
                if i > first_change:
                    if len(line.body) != 1 or len(part.names) != 1:
                        raise ValueError("请将较晚执行的复合 torch_npu 导入移到首个设备使用点之前。")
                    extra.append(body.pop(i))
                break
        else:
            continue
        break
    else:
        if registration:
            extra.append(cst.parse_statement(f"import {registration}\n"))
    if torch_name:
        extra.append(cst.parse_statement(f"import torch as {torch_name}\n"))
    if small and extra:
        line = body[index]
        body[index] = line.with_changes(
            body=(
                *line.body[:small],
                *(
                    part
                    for added in extra
                    if isinstance(added, cst.SimpleStatementLine)
                    for part in added.body
                ),
                *line.body[small:],
            )
        )
    else:
        body[index:index] = extra
    return module.with_changes(body=body)


class _Trivia(cst.CSTVisitor):
    def __init__(self):
        self.comments = []
        self.names = set()

    def visit_Comment(self, node):
        self.comments.append(node.value)

    def visit_Name(self, node):
        self.names.add(node.value)


def patch_source(data: bytes, path: str, rules: RuleBook) -> bytes:
    """Apply the transformer registered for this rulebook's target."""
    from ..backends import registry

    return registry.get(rules.target).transform(data, path, rules)


def transform_source(data: bytes, path: str, rules: RuleBook, registration: str | None) -> bytes:
    """Return original bytes for a no-op (including BOM, newline convention and final newline)."""
    module = cst.parse_module(data)
    wrapper = MetadataWrapper(module, unsafe_skip_copy=True)
    visitor = PythonVisitor(module, path, rules)
    wrapper.visit(visitor)
    if visitor.unsupported:
        raise ValueError(f"{path}: " + "；".join(dict.fromkeys(visitor.unsupported)))
    if not visitor.edits:
        return data
    before = _Trivia()
    module.visit(before)
    torch_name = "_npu_port_torch"
    while torch_name in before.names:
        torch_name += "_"
    transform = _Transformer(visitor, torch_name)
    updated = module.visit(transform)
    if updated.bytes == data:
        return data
    positions = wrapper.resolve(PositionProvider)
    changed_line = min(positions[n].start.line for n in visitor.edits)
    first_change = next(
        i for i, statement in enumerate(module.body) if positions[statement].end.line >= changed_line
    )
    updated = _registration(updated, torch_name if transform.need_torch else None, first_change, registration)
    after = _Trivia()
    updated.visit(after)
    if sorted(before.comments) != sorted(after.comments):
        raise ValueError(f"{path}: 此改写会遗漏注释，已中止。")
    result = updated.bytes
    compile(result, path, "exec", dont_inherit=True)
    return result
