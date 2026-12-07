import codecs

import pytest
from click.testing import CliRunner

from npu_port.cli import cli
from npu_port.refactor.cst_patcher import patch_source


def test_preamble_comments_formatting_and_second_pass(rules):
    source = (
        '#!/usr/bin/python\r\n# coding: utf-8\r\n"""module doc"""\r\n'
        "from __future__ import annotations  # future\r\n\r\n"
        "from torch.cuda.amp import (\r\n"
        "    GradScaler as Scale,  # scaler comment\r\n"
        "    autocast as cast,     # cast comment\r\n)\r\n"
        "s=Scale(32)  # do not reformat\r\n"
        "with cast(False, dtype=d):  # inline\r\n\tpass"
    )
    data = codecs.BOM_UTF8 + source.encode()
    result = patch_source(data, "train.py", rules)
    expected = (
        source.replace("# future\r\n", "# future\r\nimport torch_npu\r\n")
        .replace("from torch.cuda.amp", "from torch.amp")
        .replace("Scale(32)", 'Scale("npu", 32)')
        .replace("cast(False,", 'cast("npu", enabled=False,')
    )
    assert result == codecs.BOM_UTF8 + expected.encode()
    assert patch_source(result, "train.py", rules) == result


def test_aliases_device_context_and_l2_l3_preserved(rules):
    source = b"""import torch as pt
from torch import cuda as device
from flash_attn import flash_attn_func  # third party
def run(x, rank):
    device.synchronize()
    pt.backends.cuda.matmul.allow_tf32 = True
    y = x.cuda(device=0).to(f"cuda:{rank}")
    z = pt.ones(2, device='cuda:0')
    d = pt.device("cuda", rank)
    pt.nonzero(y)
    for v in y: v.item()  # profiling
    print("cuda", "nccl")
    return y, z, d
"""
    result = patch_source(source, "app.py", rules)
    for expected in (
        b"from torch import npu as device",
        b"device.synchronize()",
        b"pt.npu.matmul.allow_hf32 = True",
        b'x.npu(device=0).to(f"npu:{rank}")',
        b"device='npu:0'",
        b'pt.device("npu", rank)',
        b'print("cuda", "nccl")',
        b"from flash_attn import flash_attn_func  # third party",
        b"    pt.nonzero(y)\n    for v in y: v.item()  # profiling\n",
    ):
        assert expected in result
    assert patch_source(result, "app.py", rules) == result


@pytest.mark.parametrize("line", ["import torch_npu", "import torch_npu as extension"])
def test_existing_registration_reused(rules, line):
    data = ("import torch\n" + line + "\ntorch.cuda.empty_cache()\n").encode()
    out = patch_source(data, "app.py", rules)
    assert out.count(b"import torch_npu") == 1
    assert out == data.replace(b"cuda.empty_cache", b"npu.empty_cache")


def test_only_l2_and_l3_or_plain_strings_no_op(rules):
    data = b"import torch\nimport flash_attn\nfor x in xs: x.item()\nprint('cuda',torch.float64)\n"
    assert patch_source(data, "review.py", rules) == data


def test_apply_copy_and_fail_before_mutation(tmp_path):
    root = tmp_path / "input"
    root.mkdir()
    src = root / "x.py"
    src.write_bytes(b"import torch\ntorch.cuda.synchronize()\n")
    original = src.read_bytes()
    aux = root / "kernel.cu"
    aux.write_bytes(b"// cuda\n")
    out = root / "migrated"
    runner = CliRunner()
    dry = runner.invoke(cli, ["patch", str(root), "--output-dir", str(out)], color=True)
    assert dry.exit_code == 0 and "\x1b[" in dry.output and not out.exists()
    assert src.read_bytes() == original
    args = ["patch", str(root), "--apply", "--output-dir", str(out)]
    result = runner.invoke(cli, args)
    assert result.exit_code == 0, result.output
    assert src.read_bytes() == original
    assert (out / "kernel.cu").read_bytes() == aux.read_bytes()
    assert b"torch.npu.synchronize" in (out / "x.py").read_bytes()
    assert runner.invoke(cli, args).exit_code == 0 and not (out / "migrated").exists()
    assert runner.invoke(cli, ["patch", str(root), "--apply", "--dry-run"]).exit_code == 2
    (root / "z.py").write_bytes(b"def oops(:\n")
    assert runner.invoke(cli, ["patch", str(root), "--apply"]).exit_code != 0
    assert src.read_bytes() == original


def test_mixed_import_or_dynamic_amp_arguments_are_reported(rules):
    for line in (
        b"from torch.cuda.amp import autocast, custom_bwd\n",
        b"import torch\nwith torch.cuda.amp.autocast(*args): pass\n",
    ):
        with pytest.raises(ValueError):
            patch_source(line, "app.py", rules)


def test_non_pytorch_methods_and_unknown_aliases(rules):
    code = b"""from vendor import Client
class Widget:
    def cuda(self): pass
x = Client()
x.cuda()
Widget().cuda()
def f(w: Widget):
    w.to(device="cuda")
"""
    assert patch_source(code, "vendor.py", rules) == code
    with pytest.raises(ValueError, match="unmapped_function"):
        patch_source(b"import torch.cuda as tc\ntc.unmapped_function()\n", "app.py", rules)


def test_disabled_rule_data_and_latin1(rules):
    from npu_port.rules import RuleBook

    custom = RuleBook(
        [
            r.model_copy(update={"auto_fixable": False}) if r.id == "cuda.synchronize" else r
            for r in rules.rules
        ]
    )
    data = b"# coding: latin-1\n# caf\xe9\nimport torch\ntorch.cuda.synchronize()\n"
    assert patch_source(data, "app.py", custom) == data
    assert patch_source(data, "app.py", rules) == data.replace(
        b"import torch\n", b"import torch_npu\nimport torch\n"
    ).replace(b".cuda.", b".npu.")


def test_amp_multiline_and_preserved_comments_in_a_dotted_expression(rules):
    src = b"""import torch
with (torch  # module
      .cuda  # device
      .amp.autocast)(
        # keep next to the original argument
        False,
        torch.float16,
        False,
): pass
"""
    out = patch_source(src, "app.py", rules)
    assert out.count(b"#") == 3
    assert b"enabled=False" in out and b"dtype=torch.float16" in out and b"cache_enabled=False" in out
    assert patch_source(out, "app.py", rules) == out


def test_semicolon_future_and_late_registration(rules):
    source = b'"""docs"""; from __future__ import annotations; import torch\ntorch.cuda.synchronize()\n'
    result = patch_source(source, "app.py", rules)
    assert result.startswith(
        b'"""docs"""; from __future__ import annotations; import torch_npu; import torch'
    )
    late = b"import torch\nx = torch.cuda.is_available()\nimport torch_npu  # register\n"
    result = patch_source(late, "app.py", rules)
    assert result.count(b"import torch_npu") == 1 and result.index(b"import torch_npu") < result.index(b"x =")
    assert b"# register" in result


def test_argument_spelling_and_modern_autocast(rules):
    source = b"""import torch as t
import torch.distributed as d
d.init_process_group('nc' 'cl')
t.cuda.set_device("cuda:0")
with t.autocast(device_type='cuda'): pass
"""
    result = patch_source(source, "app.py", rules)
    assert b"d.init_process_group('hc' 'cl')" in result
    assert b't.npu.set_device("npu:0")' in result
    assert b"t.amp.autocast(device_type='npu')" in result


def test_device_bindings_only_touch_device_values(rules):
    source = b"""import torch as t
label = "cuda"
device: str = "cuda" if t.cuda.is_available() else "cpu"
def alloc(device="cuda"):
    return t.ones(2, device=device)
self.device = f"cuda:{rank}"
x = t.rand(3).to("cuda" if label == "cuda" else "cpu")
"""
    result = patch_source(source, "app.py", rules)
    assert b'label = "cuda"' in result
    assert b'device: str = "npu" if t.npu.is_available() else "cpu"' in result
    assert b'def alloc(device="npu")' in result and b'self.device = f"npu:{rank}"' in result
    assert b'.to("npu" if label == "cuda" else "cpu")' in result
    assert patch_source(result, "app.py", rules) == result


def test_llm_fixture_keeps_l2_l3_evidence(training_project, rules, tmp_path):
    from npu_port.scanner.project import scan_directory

    after = tmp_path / "copy"
    result = CliRunner().invoke(cli, ["patch", str(training_project), "--apply", "--output-dir", str(after)])
    assert result.exit_code == 0, result.output
    before, post = (scan_directory(p, rules) for p in (training_project, after))

    def manual(report):
        return [(f.path, f.rule_id, f.snippet, f.score) for f in report.findings if f.level in ("L2", "L3")]

    assert manual(before) == manual(post)
    assert post.summary.counts == {"L1": 0, "L2": 3, "L3": 5}
    for path in ["setup.py", "kernels/scale.cu", "kernels/scale.cuh"]:
        assert (training_project / path).read_bytes() == (after / path).read_bytes()
