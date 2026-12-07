"""Node-level rewrite evidence shared by the scanner and the transformer."""

from __future__ import annotations

import re
from dataclasses import dataclass

import libcst as cst

from ..rules import Rule


@dataclass(frozen=True)
class Edit:
    rule: Rule
    target: str
    binding: str | None = None
    preserve_binding: bool = False


def device_literal(node: cst.BaseExpression) -> bool:
    if isinstance(node, (cst.SimpleString, cst.ConcatenatedString)):
        value = node.evaluated_value
        return isinstance(value, str) and re.fullmatch(r"cuda(?::[0-9]+)?", value) is not None
    if isinstance(node, cst.FormattedString) and node.parts:
        first = node.parts[0]
        return isinstance(first, cst.FormattedStringText) and (
            first.value.startswith("cuda:") or (first.value == "cuda" and len(node.parts) == 1)
        )
    return False


def replace_prefix(node: cst.BaseExpression, old: str, new: str) -> cst.BaseExpression:
    """Change just a device/backend prefix; keep quotes, concatenation and f-string expressions."""
    if isinstance(node, cst.FormattedString):
        head, *tail = node.parts
        assert isinstance(head, cst.FormattedStringText)
        return node.with_changes(parts=(head.with_changes(value=new + head.value[len(old) :]), *tail))

    consumed = 0

    def replace(part):
        nonlocal consumed
        if isinstance(part, cst.ConcatenatedString):
            return part.with_changes(left=replace(part.left), right=replace(part.right))
        assert isinstance(part, cst.SimpleString)
        if consumed >= len(old):
            return part
        raw = part.raw_value
        if raw != part.evaluated_value:
            raise ValueError("设备或后端字符串包含转义拼写，请先展开该字面量。")
        n = min(len(raw), len(old) - consumed)
        prefix = new[consumed : consumed + n]
        consumed += n
        if consumed == len(old) and len(new) > len(old):
            prefix += new[len(old) :]
        return part.with_changes(value=part.prefix + part.quote + prefix + raw[n:] + part.quote)

    return replace(node)
