"""Offline templates. Decline data-dependent uses without a known equivalent."""

import ast
import textwrap

import libcst as cst
from libcst.helpers import get_full_name_for_node
from libcst.metadata import MetadataWrapper, ParentNodeProvider, PositionProvider


def _func(expr, name, *args):
    if not isinstance(expr, (cst.Name, cst.Attribute, cst.Call, cst.Subscript)) and not expr.lpar:
        expr = expr.with_changes(lpar=(cst.LeftParen(),), rpar=(cst.RightParen(),))
    return cst.Call(cst.Attribute(expr, cst.Name(name)), [cst.Arg(arg) for arg in args])


def _count_use(node, parents):
    parent = parents.get(node)
    if (
        isinstance(parent, cst.Call)
        and get_full_name_for_node(parent.func) == "len"
        and len(parent.args) == 1
    ):
        return parent
    if isinstance(parent, cst.Arg):
        call = parents.get(parent)
        if isinstance(call, cst.Call) and get_full_name_for_node(call.func) == "len" and len(call.args) == 1:
            return call
    if not isinstance(parent, cst.Attribute) or parent.value is not node:
        return None
    outer = parents.get(parent)
    if parent.attr.value == "size" and isinstance(outer, cst.Call) and len(outer.args) == 1:
        arg = outer.args[0]
        if isinstance(arg.value, cst.Integer) and arg.value.evaluated_value == 0:
            return outer
    if parent.attr.value == "shape" and isinstance(outer, cst.Subscript) and len(outer.slice) == 1:
        index = outer.slice[0].slice
        if (
            isinstance(index, cst.Index)
            and isinstance(index.value, cst.Integer)
            and index.value.evaluated_value == 0
        ):
            return outer
    return None


def _nonzero(call, parents, changes):
    positional = [a.value for a in call.args if a.keyword is None]
    if any(
        a.star
        or (
            a.keyword
            and not (
                a.keyword.value == "input"
                or (
                    a.keyword.value == "as_tuple"
                    and isinstance(a.value, cst.Name)
                    and a.value.value == "False"
                )
            )
        )
        for a in call.args
    ):
        return False
    operands = positional + [a.value for a in call.args if a.keyword and a.keyword.value == "input"]
    if not operands and isinstance(call.func, cst.Attribute):
        operands = [call.func.value]
    if len(operands) != 1:
        return False
    count = _func(operands[0], "count_nonzero")
    direct = _count_use(call, parents)
    if direct is not None:
        changes[direct] = _func(count, "item")
        return True
    assign = parents.get(call)
    if not isinstance(assign, cst.Assign) or len(assign.targets) != 1:
        return False
    name = assign.targets[0].target
    if not isinstance(name, cst.Name):
        return False
    references = [n for n in parents if isinstance(n, cst.Name) and n.value == name.value and n is not name]
    uses = [_count_use(n, parents) for n in references]
    if not uses or any(u is None for u in uses):
        return False
    changes[call] = count
    for use in uses:
        changes[use] = _func(cst.Name(name.value), "item")
    return True


def _comprehension(call, parents, prompt):
    comp = parents.get(call)
    if not isinstance(comp, cst.ListComp) or comp.elt is not call:
        return None
    loop = comp.for_in
    if loop.ifs or loop.inner_for_in or loop.asynchronous or not isinstance(loop.target, cst.Name):
        return None
    if not isinstance(call.func.value, cst.Name) or call.func.value.value != loop.target.value:
        return None
    sequence = loop.iter
    if isinstance(sequence, cst.Call):
        names = _torch_names(prompt)
        if get_full_name_for_node(sequence.func) in {
            f"{n}.{f}" for n in names for f in ("linspace", "arange", "logspace")
        }:
            return comp, _func(sequence, "tolist")
    if isinstance(sequence, cst.Name):
        tree = ast.parse(prompt["source"])
        annotations = {
            a.arg: ast.unparse(a.annotation)
            for a in ast.walk(tree)
            if isinstance(a, ast.arg) and a.annotation
        }
        if annotations.get(sequence.value) in {f"{n}.Tensor" for n in _torch_names(prompt)}:
            length = cst.Call(cst.Name("len"), [cst.Arg(sequence)])
            return comp, _func(_func(_func(sequence, "detach"), "reshape", length), "tolist")
    return None


def _torch_names(prompt):
    names = set()
    for line in prompt["imports"]:
        node = ast.parse(line).body[0]
        if isinstance(node, ast.Import):
            names.update(a.asname or a.name for a in node.names if a.name == "torch")
    return names


def _collect_loop(call, module, parents, changes, used, prompt):
    # Defer host reads only when the accumulator is private until the loop ends.
    stmt = parents.get(call)
    array = isinstance(stmt, cst.Assign) and len(stmt.targets) == 1
    if array:
        target = stmt.targets[0].target
        if not isinstance(target, cst.Subscript) or not isinstance(target.value, cst.Name):
            return False
        dst = target.value.value
    else:
        arg = stmt
        app = parents.get(arg)
        if not isinstance(arg, cst.Arg) or not isinstance(app, cst.Call) or len(app.args) != 1:
            return False
        if (
            not isinstance(app.func, cst.Attribute)
            or app.func.attr.value != "append"
            or not isinstance(app.func.value, cst.Name)
        ):
            return False
        dst = app.func.value.value
        stmt = parents.get(app)
        if not isinstance(stmt, cst.Expr):
            return False
    line = parents.get(stmt)
    block = parents.get(line)
    loop = parents.get(block)
    owner = parents.get(loop)
    if (
        not isinstance(line, cst.SimpleStatementLine)
        or len(line.body) != 1
        or not isinstance(block, cst.IndentedBlock)
        or block.body[-1] is not line
        or not isinstance(loop, cst.For)
        or loop.orelse
        or loop.asynchronous
        or not isinstance(owner, (cst.IndentedBlock, cst.Module))
    ):
        return False
    idx = owner.body.index(loop)
    if idx == 0:
        return False
    prior = owner.body[idx - 1]
    if not isinstance(prior, cst.SimpleStatementLine) or len(prior.body) != 1:
        return False
    init = prior.body[0]
    if (
        not isinstance(init, cst.Assign)
        or len(init.targets) != 1
        or get_full_name_for_node(init.targets[0].target) != dst
    ):
        return False
    body_ast = ast.parse(module.code_for_node(loop))
    if sum(isinstance(n, ast.Name) and n.id == dst for n in ast.walk(body_ast)) != 1 or any(
        isinstance(
            n,
            (
                ast.Break,
                ast.Continue,
                ast.Return,
                ast.Yield,
                ast.YieldFrom,
                ast.AsyncFor,
                ast.Try,
                ast.FunctionDef,
                ast.ClassDef,
            ),
        )
        for n in ast.walk(body_ast)
    ):
        return False
    if array:
        factory = init.value
        if (
            not isinstance(factory, cst.Call)
            or get_full_name_for_node(factory.func) not in {f"{n}.zeros" for n in _torch_names(prompt)}
            or len(factory.args) != 1
            or factory.args[0].keyword
        ):
            return False
        name = get_full_name_for_node(loop.target)
        if not name or len(target.slice) != 1 or not isinstance(target.slice[0].slice, cst.Index):
            return False
        if get_full_name_for_node(target.slice[0].slice.value) != name:
            return False
        it = loop.iter
        if (
            not isinstance(it, cst.Call)
            or get_full_name_for_node(it.func) != "range"
            or len(it.args) != 1
            or not it.args[0].value.deep_equals(factory.args[0].value)
        ):
            return False
    elif not isinstance(init.value, cst.List) or init.value.elements:
        return False
    prefix = "_npu_batch"
    while any(n.startswith(prefix) for n in used):
        prefix += "_"
    used.add(prefix)
    vals, group, stack, groups, batch, offset, key, capture_name, tensor, group_key = [
        prefix + x
        for x in (
            "_values",
            "_group",
            "_stack",
            "_groups",
            "_tensor",
            "_offset",
            "_key",
            "_capture",
            "_type",
            "_by_device",
        )
    ]
    prepare = (
        f"from torch import Tensor as {tensor}\n"
        f"def {capture_name}(value):\n"
        f"    if isinstance(value, {tensor}):\n        return value.detach().reshape(()).clone()\n"
        "    return value.item()\n"
        f"def {group_key}(value):\n"
        f"    return (value.device, value.dtype) if isinstance(value, {tensor}) else None\n"
        f"{vals} = []\n"
    )
    capture = cst.Expr(
        _func(cst.Name(vals), "append", cst.Call(cst.Name(capture_name), [cst.Arg(call.func.value)]))
    )
    changed_loop = loop.deep_replace(stmt, capture)
    after = (
        f"if {vals}:\n    from itertools import groupby as {groups}\n    from torch import stack as {stack}\n"
    )
    if array:
        after += (
            f"    {offset} = 0\n    for {key}, {group} in {groups}({vals}, key={group_key}):\n"
            f"        if {key} is None:\n            for {batch} in {group}:\n"
            f"                {dst}[{offset}] = {batch}\n                {offset} += 1\n            continue\n"
            f"        {batch} = {stack}(tuple({group}))\n"
            f"        {dst}[{offset}:{offset} + len({batch})].copy_({batch})\n        {offset} += len({batch})\n"
        )
    else:
        after += (
            f"    def {batch}({group}):\n        return {stack}(tuple({group})).tolist()\n"
            f"    for {key}, {group} in {groups}({vals}, key={group_key}):\n"
            f"        {dst}.extend({group} if {key} is None else {batch}({group}))\n"
        )
    # Preserve the original loop trivia and all surrounding statements.
    changes[loop] = cst.FlattenSentinel(
        [*cst.parse_module(prepare).body, changed_loop, cst.parse_statement(after)]
    )
    return True


_FLASH = """def FUNCTION(q, k, v, dropout_p=0.0, softmax_scale=None, causal=False):
    import torch
    from torch.nn.functional import scaled_dot_product_attention
    q, k, v = (t.transpose(1, 2) for t in (q, k, v))
    if q.size(1) != k.size(1):
        if q.size(1) % k.size(1):
            raise ValueError("query heads must be divisible by key/value heads")
        repeat = q.size(1) // k.size(1)
        k = k.repeat_interleave(repeat, dim=1)
        v = v.repeat_interleave(repeat, dim=1)
    mask = None
    valid = None
    if causal and q.size(-2) != k.size(-2):
        rows = torch.arange(q.size(-2), device=q.device)
        cols = torch.arange(k.size(-2), device=q.device)
        mask = cols[None, :] <= rows[:, None] + k.size(-2) - q.size(-2)
        valid = mask.any(dim=-1, keepdim=True)
        mask = mask | ~valid
    result = scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=dropout_p,
                                          is_causal=causal and mask is None, scale=softmax_scale)
    if valid is not None:
        result = result.masked_fill(~valid, 0.0)
    return result.transpose(1, 2).contiguous()
"""


def _flash(node, prompt, parents):
    if not isinstance(node.names, tuple) or len(node.names) != 1:
        return None
    alias = node.names[0]
    module_import = isinstance(node, cst.Import)
    name = get_full_name_for_node(alias.name)
    if not name or (module_import and name != "flash_attn"):
        return None
    if not module_import and (
        name != "flash_attn_func"
        or get_full_name_for_node(node.module) not in ("flash_attn", "flash_attn.flash_attn_interface")
    ):
        return None
    local = alias.asname.name.value if alias.asname else name
    uses = [u for u in prompt["related_uses"] if u["symbol"] == local]
    if module_import and not uses:
        return None
    for use in uses:
        if not use["direct"]:
            return None
        call = ast.parse(use["source"], mode="eval").body
        if (
            len(call.args) > 6
            or any(isinstance(a, ast.Starred) for a in call.args)
            or any(
                k.arg not in ("q", "k", "v", "dropout_p", "softmax_scale", "causal") for k in call.keywords
            )
        ):
            return None
    line = parents.get(node)
    if not isinstance(line, cst.SimpleStatementLine) or len(line.body) != 1:
        return None
    code = _FLASH.replace("FUNCTION", "flash_attn_func" if module_import else local)
    if module_import:
        code = f"class {local}:\n" + textwrap.indent("@staticmethod\n" + code, "    ")
    wrapper = cst.parse_statement(code)
    return line, wrapper.with_changes(leading_lines=line.leading_lines)


class _Edits(cst.CSTTransformer):
    def __init__(self, edits):
        self.edits = edits

    def on_leave(self, original_node, updated_node):
        return self.edits.get(original_node, updated_node)


def mock_proposal(prompt):
    module = cst.parse_module(prompt["source"])
    wrapper = MetadataWrapper(module, unsafe_skip_copy=True)
    parents = wrapper.resolve(ParentNodeProvider)
    positions = wrapper.resolve(PositionProvider)
    anchors = {(f["context_line"], f["context_column"], f["rule_id"]) for f in prompt["findings"]}
    used = {n.value for n in parents if isinstance(n, cst.Name)}
    edits, rules = {}, set()
    for node, pos in positions.items():
        coord = (pos.start.line, pos.start.column + 1)
        if isinstance(node, (cst.Import, cst.ImportFrom)):
            token = node.names[0].name if isinstance(node, cst.Import) else node.module
            if token is None:
                continue
            anchor = positions[token].start
            if (anchor.line, anchor.column + 1, "custom.flash_attn") in anchors:
                change = _flash(node, prompt, parents)
                if change:
                    edits[change[0]] = change[1]
                    rules.add("custom.flash_attn")
        if not isinstance(node, cst.Call):
            continue
        if (*coord, "perf.nonzero") in anchors and _nonzero(node, parents, edits):
            rules.add("perf.nonzero")
        if (*coord, "perf.loop_item") in anchors and isinstance(node.func, cst.Attribute):
            comp = _comprehension(node, parents, prompt)
            if comp:
                edits[comp[0]] = comp[1]
                rules.add("perf.loop_item")
            elif _collect_loop(node, module, parents, edits, used, prompt):
                rules.add("perf.loop_item")
    if not rules:
        return {
            "skip": "No semantics-preserving mock template for this use (indices, immediate scalar consumer or unsupported API)."
        }
    notes = []
    if "custom.flash_attn" in rules:
        notes.append(
            "Dense FlashAttention 2.1+ semantics, including bottom-right causal alignment; validate the project's installed version."
        )
    if "perf.nonzero" in rules:
        notes.append(
            "Only counts are consumed. Returning a Python integer still requires a host scalar read."
        )
    return {"code": module.visit(_Edits(edits)).code, "rules": sorted(rules), "notes": notes}
