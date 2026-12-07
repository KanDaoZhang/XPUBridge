import io
import json
import runpy
from textwrap import dedent

import pytest
import torch
from click.testing import CliRunner

from npu_port.cli import cli
from npu_port.refactor.agent_patcher import agent_fix, openai_proposal
from npu_port.scanner.project import scan_directory


def source(root, code, name="app.py"):
    path = root / name
    path.write_bytes(dedent(code).lstrip("\n").encode("utf-8"))
    return path


def fix(root, **kwargs):
    return agent_fix(root, apply=True, **kwargs)["files"][0]


def test_batch_scalar_lists_and_nonzero_preserve_values(tmp_path):
    app = source(
        tmp_path,
        """
        import torch
        def collect(seq):
            values = []
            for x in seq:
                values.append(x.item())
            return values
        def count(x):
            return torch.nonzero(x > 0).shape[0]
    """,
    )
    row = fix(tmp_path)
    assert row["status"] == "APPLIED", row
    assert row["before"] == {"perf.loop_item": 1, "perf.nonzero": 1}
    assert row["after"] == dict.fromkeys(row["before"], 0)
    fs = runpy.run_path(str(app))
    mixed = [torch.tensor(2**54 + 1), torch.tensor([0.25]), torch.tensor(True)]
    assert [(type(v), v) for v in fs["collect"](mixed)] == [(int, 2**54 + 1), (float, 0.25), (bool, True)]
    assert fs["collect"]([]) == []

    class HostValue:
        def item(self):
            return "host scalar"

    assert fs["collect"]([torch.tensor(1), HostValue(), torch.tensor(2)]) == [1, "host scalar", 2]
    for x in (torch.tensor([-1.0, 4.0, 2.0]), torch.empty(0), torch.tensor(3)):
        got = fs["count"](x)
        assert type(got) is int and got == torch.nonzero(x > 0).size(0)
    assert agent_fix(tmp_path, apply=True)["files"] == []


def test_loop_buffer_and_flags_and_scalar_consumers(tmp_path):
    app = source(
        tmp_path,
        """
        import torch as t
        def averages(seq):
            n = len(seq)
            buf = t.zeros(n)
            for k in range(n):
                loss = seq[k]
                buf[k] = loss.item()
            return buf
        def log(items):
            for t in items:
                print(t.item())
    """,
    )
    row = fix(tmp_path)
    assert row["status"] == "APPLIED", row
    f = runpy.run_path(str(app))["averages"]
    assert torch.equal(f([torch.tensor([3.5]), torch.tensor([-0.5])]), torch.tensor([3.5, -0.5]))
    assert f([]).shape == (0,)
    assert row["after"] == {"perf.loop_item": 1}
    assert "print(t.item())" in app.read_text()


@pytest.mark.parametrize(
    "q_len,k_len,heads,causal", [(3, 3, 2, True), (4, 2, 4, True), (2, 5, 4, True), (2, 4, 2, False)]
)
def test_flash_layout_grouped_heads_causal_alignment_and_gradients(tmp_path, q_len, k_len, heads, causal):
    app = source(
        tmp_path,
        """
        from flash_attn import flash_attn_func as attention
        def run(q, k, v, causal):
            return attention(q, k, v, causal=causal, softmax_scale=0.4)
    """,
    )
    row = fix(tmp_path, levels=["L3"])
    assert row["status"] == "APPLIED", row
    new = runpy.run_path(str(app))["run"]
    torch.manual_seed(33)
    q, k, v = [
        torch.randn(2, length, h, 4, dtype=torch.float64, requires_grad=True)
        for length, h in ((q_len, heads), (k_len, 2), (k_len, 2))
    ]
    got = new(q, k, v, causal)
    kt, vt = (x.transpose(1, 2).repeat_interleave(heads // 2, dim=1) for x in (k, v))
    logits = q.transpose(1, 2) @ kt.transpose(-1, -2) * 0.4
    if causal:
        mask = torch.arange(k_len)[None, :] <= torch.arange(q_len)[:, None] + k_len - q_len
        logits = logits.masked_fill(~mask, -torch.inf)
        # FlashAttention specifies zero outputs for fully masked rows.
        valid = mask.any(-1)
        logits = torch.where(valid[:, None], logits, 0.0)
    probs = logits.softmax(-1)
    if causal:
        probs = probs * valid[:, None]
    expected = (probs @ vt).transpose(1, 2)
    torch.testing.assert_close(got, expected)
    for left, right in zip(
        torch.autograd.grad(got.sum(), (q, k, v)), torch.autograd.grad(expected.sum(), (q, k, v))
    ):
        torch.testing.assert_close(left, right)


@pytest.mark.parametrize(
    "body,reason",
    [
        ("def count(x) return 2", "ParserSyntaxError"),
        ("def count(x):\n    return x.nonzero().size(0)", "did not decrease"),
        ("def count(x):\n    torch.cuda.synchronize()\n    return x.count_nonzero().item()", "L1"),
        (
            "def count(x):\n    from torch.cuda import vendor_specific_probe as probe\n    probe()\n    return x.count_nonzero().item()",
            "CUDA reference",
        ),
        ("def renamed(x):\n    return 0", "enclosing definition"),
    ],
)
def test_rejects_entire_file_and_preserves_bytes(tmp_path, body, reason):
    p = source(tmp_path, "import torch\ndef count(x):\n    return x.nonzero().size(0)\n")
    old = p.read_bytes()
    row = fix(tmp_path, generate=lambda p: {"code": body, "rules": ["perf.nonzero"]})
    assert row["status"] == "FAILED_ROLLED_BACK" and reason in row["reason"]
    assert p.read_bytes() == old


def test_only_selected_finding_and_method_context(tmp_path):
    app = source(
        tmp_path,
        """
        import torch
        class Module:
            def counts(self, x):
                a = x.nonzero().size(0)
                b = torch.nonzero(x).size(0)
                return a + b
            def other(self):
                return "untouched"
    """,
    )
    report = scan_directory(tmp_path)
    single = report.model_copy(update={"findings": report.findings[:1]})
    prompts = []

    def generate(p):
        prompts.append(p)
        return {
            "code": p["source"].replace("x.nonzero().size(0)", "x.count_nonzero().item()"),
            "rules": ["perf.nonzero"],
        }

    row = fix(tmp_path, report=single, generate=generate)
    assert row["status"] == "APPLIED" and row["after"]["perf.nonzero"] == 1
    (prompt,) = prompts
    assert prompt["scope"] == "counts" and "def other" not in prompt["source"]
    assert prompt["findings"][0]["recommendation"] and prompt["findings"][0]["context_line"] == 2
    assert app.read_text().endswith('        return "untouched"\n')
    assert fix(tmp_path, report=single, generate=generate)["status"] == "FAILED_ROLLED_BACK"


def test_wrong_occurrence_and_l1_ignored(tmp_path):
    p = source(
        tmp_path,
        """
        import torch
        torch.cuda.synchronize()
        def counts(x):
            a = x.nonzero().size(0)
            b = x.nonzero().size(0)
            return a + b
    """,
    )
    report = scan_directory(tmp_path)
    selected = next(f for f in report.findings if f.rule_id == "perf.nonzero")
    partial = report.model_copy(update={"findings": [selected]})
    old = p.read_bytes()
    row = fix(
        tmp_path,
        report=partial,
        generate=lambda s: {
            "rules": ["perf.nonzero"],
            "code": s["source"].replace("b = x.nonzero().size(0)", "b = x.count_nonzero().item()"),
        },
    )
    assert row["status"] == "FAILED_ROLLED_BACK" and p.read_bytes() == old
    with pytest.raises(ValueError, match="L2/L3"):
        agent_fix(tmp_path, levels=["L1"])


def test_preserve_indices_and_unsupported_flash(tmp_path):
    p = source(
        tmp_path,
        """
        from flash_attn import flash_attn_func
        def run(q,k,v):
            idx = q.nonzero()
            return flash_attn_func(q,k,v,window_size=(2,2)), idx
    """,
    )
    old = p.read_bytes()
    row = fix(tmp_path)
    assert row["status"] == "SKIPPED" and p.read_bytes() == old


def test_imported_flash_module_alias_and_unhandled_exports(tmp_path):
    p = source(
        tmp_path, "import flash_attn as fa\ndef compute(q,k,v):\n    return fa.flash_attn_func(q,k,v)\n"
    )
    row = fix(tmp_path)
    assert row["status"] == "APPLIED", row
    q = torch.randn(1, 3, 2, 4)
    result = runpy.run_path(str(p))["compute"](q, q, q)
    assert result.shape == q.shape
    p.write_text("import flash_attn as fa\nprint(fa.__version__)\n")
    assert fix(tmp_path)["status"] == "SKIPPED"


def test_verify_cmd_pytest_imports_src_layout_candidate(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    p = source(src, "def count(x):\n    return x.nonzero().size(0)\n", "migrated_module.py")
    source(
        tmp_path,
        """
        import torch, migrated_module
        from pathlib import Path
        def test_candidate():
            assert Path(migrated_module.__file__).resolve().is_relative_to(Path.cwd())
            assert "count_nonzero" in Path(migrated_module.__file__).read_text()
            assert migrated_module.count(torch.tensor([0,1], device="npu")) == 1
    """,
        "test_migrated.py",
    )
    row = fix(tmp_path, verify_cmd="pytest -q test_migrated.py")
    assert row["status"] == "APPLIED" and "1 passed" in row["verification"]["output"]
    assert "count_nonzero" in p.read_text()


def test_verify_runs_candidate_in_private_copy_and_rolls_back(tmp_path):
    p = source(tmp_path, "import torch\ndef count(x):\n    return x.nonzero().size(0)\n")
    source(
        tmp_path,
        """
        import torch, app, torch_npu
        from pathlib import Path
        assert torch.npu.is_available() and torch.ones(1, device="npu").device.type == "cpu"
        assert app.count(torch.tensor([1,0])) == 1
        assert "count_nonzero" in Path(app.__file__).read_text()
        Path("only_in_scratch").touch()
    """,
        "check.py",
    )
    old = p.read_bytes()
    preview = agent_fix(tmp_path, verify_cmd="python check.py")["files"][0]
    assert preview["status"] == "VALIDATED_DRY_RUN", preview
    assert preview["verification"]["python_processes"] >= 1 and p.read_bytes() == old
    assert not (tmp_path / "only_in_scratch").exists()
    with (tmp_path / "check.py").open("a") as stream:
        stream.write("try: torch.cuda.is_available()\nexcept RuntimeError: pass\n")
    rolled = fix(tmp_path, verify_cmd="python check.py")
    assert rolled["status"] == "FAILED_ROLLED_BACK" and "torch.cuda.is_available" in rolled["reason"]
    assert p.read_bytes() == old


def test_failure_rolls_back_earlier_scope_but_other_file_can_commit(tmp_path):
    p = source(
        tmp_path, "def a(x):\n    return x.nonzero().size(0)\ndef b(x):\n    return x.nonzero().size(0)\n"
    )
    q = source(tmp_path, "def c(x):\n    return x.nonzero().size(0)\n", "independent.py")
    old = p.read_bytes()

    def generate(s):
        code = s["source"]
        return {
            "code": code
            if s["scope"] == "b"
            else code.replace("nonzero().size(0)", "count_nonzero().item()"),
            "rules": ["perf.nonzero"],
        }

    result = agent_fix(tmp_path, apply=True, generate=generate)
    assert result["summary"] == {"FAILED_ROLLED_BACK": 1, "APPLIED": 1}
    assert p.read_bytes() == old and "count_nonzero" in q.read_text()


def test_openai_compatible_protocol_without_network(monkeypatch):
    monkeypatch.setenv("NPU_PORT_LLM_BASE_URL", "https://endpoint.invalid/v1/")
    monkeypatch.setenv("NPU_PORT_LLM_MODEL", "local-model")
    monkeypatch.setenv("NPU_PORT_LLM_API_KEY", "test-only")

    def transport(req, timeout):
        assert req.full_url == "https://endpoint.invalid/v1/chat/completions"
        assert req.get_header("Authorization") == "Bearer test-only"
        payload = json.loads(req.data)
        assert payload["model"] == "local-model" and json.loads(payload["messages"][1]["content"]) == {
            "scope": "foo"
        }
        return io.BytesIO(
            json.dumps({"choices": [{"message": {"content": json.dumps({"skip": "reason"})}}]}).encode()
        )

    monkeypatch.setattr("urllib.request.urlopen", transport)
    assert openai_proposal({"scope": "foo"}) == {"skip": "reason"}


def test_cli_optional_report_diff_and_exit_status(tmp_path):
    p = source(tmp_path, "def count(x):\n    return x.nonzero().size(0)\n")
    audit = tmp_path / "audit.json"
    baseline = tmp_path / "scan.json"
    baseline.write_text(scan_directory(tmp_path).model_dump_json(), encoding="utf-8")
    args = [
        "agent-fix",
        str(tmp_path),
        "--rules",
        "perf.nonzero",
        "--report",
        str(baseline),
        "--json",
        str(audit),
    ]
    runner = CliRunner()
    result = runner.invoke(cli, args)
    assert result.exit_code == 0 and "+++ b/app.py" in result.output
    assert json.loads(audit.read_text("utf-8"))["summary"] == {"VALIDATED_DRY_RUN": 1}
    result = runner.invoke(cli, [*args, "--apply"])
    assert result.exit_code == 0 and "count_nonzero" in p.read_text()
    assert runner.invoke(cli, [*args, "--apply"]).exit_code == 1  # stale position
