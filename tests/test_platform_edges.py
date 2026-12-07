import json
import runpy
from textwrap import dedent

import pytest
import torch
from click.testing import CliRunner

from npu_port.backends import registry
from npu_port.cli import cli
from npu_port.mock_npu.runner import main
from npu_port.refactor.agent_patcher import agent_fix
from npu_port.refactor.project import plan, publish
from npu_port.scanner.project import scan_directory


@pytest.mark.parametrize("target", ["ascend", "rocm"])
def test_optimizer_and_loader_on_mock(target):
    device, collective = ("cuda", "nccl") if target == "rocm" else ("npu", "hccl")
    with registry.get(target).mock():
        mod = torch.cuda if target == "rocm" else torch.npu
        mod.set_device(0)
        with mod.device(device):
            assert "CPU" in mod.get_device_name(0)
            assert mod.current_device() == 0
            mod.reset_peak_memory_stats()
            assert mod.memory_reserved() == 0 and mod.memory_stats() == {}
        net = torch.nn.Linear(1, 1).to(device)
        old = net.weight.detach().clone()
        optim = torch.optim.AdamW(net.parameters())
        loader = torch.utils.data.DataLoader([torch.tensor([1.0])], pin_memory=True)
        for batch in loader:
            net(batch.to(device)).sum().backward()
            optim.step()
        assert not torch.equal(old, net.weight)
        torch.distributed.init_process_group(collective, rank=0, world_size=1)
        with pytest.raises(RuntimeError, match="initialized"):
            torch.distributed.init_process_group(collective)
        with pytest.raises(ValueError):
            torch.distributed.new_group([1])
        group = torch.distributed.new_group()
        torch.distributed.destroy_process_group(group)
        torch.distributed.destroy_process_group()
        with pytest.raises(ValueError):
            mod.set_device("other")


def test_agent_nonzero_consumers_and_scalar_comprehension(tmp_path):
    mod = tmp_path / "hot.py"
    mod.write_text(
        dedent("""\
        import torch as pt
        def lengths(x):
            idx = pt.nonzero(input=x, as_tuple=False)
            return len(idx),idx.shape[0],idx.size(0)
        def scalar_list(x: pt.Tensor):
            return [n.item() for n in x]
        def progression():
            return [v.item() for v in pt.arange(3)]
        def coords(x):
            return pt.nonzero(x,as_tuple=True)
        def filtered(x):
            return [n.item() for n in x if n]
        """)
    )
    before = runpy.run_path(str(mod))
    result = agent_fix(tmp_path, apply=True)
    assert result["summary"] == {"APPLIED": 1}, result
    after = runpy.run_path(str(mod))
    for func in ("lengths", "scalar_list", "filtered"):
        x = torch.tensor([0, 4, 2])
        assert before[func](x) == after[func](x)
    assert before["progression"]() == after["progression"]()
    assert agent_fix(tmp_path, apply=True)["summary"] == {"SKIPPED": 1}


@pytest.mark.parametrize(
    "prompt,reason",
    [
        ({"rules": [], "code": "pass"}, "invalid proposal"),
        ({"rules": ["perf.nonzero"], "code": "def f(x): pass\ndef g(): pass"}, "one complete scope"),
        ({"rules": ["perf.nonzero"], "code": "def f(x=1): return 0"}, "signature"),
    ],
)
def test_invalid_agent_does_not_publish(tmp_path, prompt, reason):
    src = tmp_path / "ops.py"
    data = b"def f(x): return x.nonzero().size(0)\n"
    src.write_bytes(data)
    result = agent_fix(tmp_path, generate=lambda _: prompt, apply=True)
    assert reason in result["files"][0]["reason"] and src.read_bytes() == data


def test_untrusted_report_paths_and_source_change(tmp_path):
    path = tmp_path / "train.py"
    path.write_text("def f(x): return x.nonzero().size(0)\n")
    report = scan_directory(tmp_path)
    with pytest.raises(ValueError, match="迁移后端"):
        agent_fix(tmp_path, report=report, rules=registry.get("rocm").rulebook())
    for key, val, reason in [
        ("path", "../outside.py", "invalid source path"),
        ("rule_id", "missing", "disagrees"),
    ]:
        hit = report.findings[0].model_copy(update={key: val})
        with pytest.raises(ValueError, match=reason):
            agent_fix(tmp_path, report=report.model_copy(update={"findings": [hit]}))
    with pytest.raises(ValueError, match="unknown rule"):
        agent_fix(tmp_path, rule_ids=["bad.rule"])
    path.write_text("device = 'cuda'\n")
    rules = registry.get("ascend").rulebook()
    files, changes = plan(tmp_path, None, rules)
    path.write_text("user_edit = True\n")
    with pytest.raises(ValueError, match="发生变化"):
        publish(tmp_path, None, files, changes)
    assert path.read_text() == "user_edit = True\n"
    for invalid_output in (tmp_path, tmp_path.parent):
        with pytest.raises(ValueError, match="副本目录"):
            plan(tmp_path, invalid_output, rules)


def test_links_and_external_targets(tmp_path):
    source = tmp_path / "project"
    source.mkdir()
    other = tmp_path / "other"
    other.mkdir()
    f = other / "private.py"
    f.write_bytes(b"device='cuda'\n")
    try:
        (source / "link.py").symlink_to(f)
        (source / "dir").symlink_to(other, target_is_directory=True)
    except OSError:
        import os
        import subprocess

        if os.name != "nt":
            raise
        # Windows junction creation does not require the symlink privilege.
        subprocess.run(
            [
                "powershell",
                "-NoProfile",
                "-Command",
                "New-Item -ItemType Junction -Path $env:PORT_TEST_LINK -Target $env:PORT_TEST_TARGET",
            ],
            env={**os.environ, "PORT_TEST_LINK": str(source / "dir"), "PORT_TEST_TARGET": str(other)},
            check=True,
            capture_output=True,
        )
    assert scan_directory(source).summary.files_scanned == 0
    r = CliRunner().invoke(cli, ["patch", str(source), "--apply"])
    assert r.exit_code == 0 and f.read_bytes() == b"device='cuda'\n"
    assert (
        CliRunner()
        .invoke(
            cli, ["scan", str(source), "--format", "json", "--output", str(source / "dir" / "private.py")]
        )
        .exit_code
        == 1
    )


def test_scan_errors_are_exported_and_inputs_preserved(tmp_path):
    src = tmp_path / "malformed.py"
    src.write_bytes(b"def invalid(!")
    runner = CliRunner()
    sarif = tmp_path / "partial.sarif"
    args = ["perf-audit", str(tmp_path), "--format", "sarif", "--output", str(sarif)]
    assert runner.invoke(cli, args).exit_code == 1
    (run,) = json.loads(sarif.read_bytes())["runs"]
    assert not run["invocations"][0]["executionSuccessful"]
    assert (
        runner.invoke(cli, ["scan", str(tmp_path), "--format", "sarif", "--json", str(sarif)]).exit_code == 2
    )
    assert (
        runner.invoke(cli, ["scan", str(tmp_path), "--format", "html", "--output", str(src)]).exit_code == 1
    )
    assert src.read_bytes() == b"def invalid(!"
    assert runner.invoke(cli, ["agent-fix", str(tmp_path), "--json", str(src)]).exit_code == 1
    assert runner.invoke(cli, ["agent-fix", str(tmp_path), "--dry-run", "--apply"]).exit_code == 2


def test_verify_exit_codes_and_user_exceptions(tmp_path, capsys, monkeypatch):
    assert main(str(tmp_path / "missing.py")) == 2
    import sys

    monkeypatch.setattr(sys, "path", sys.path.copy())
    monkeypatch.setattr(sys, "argv", sys.argv.copy())
    script = tmp_path / "run.py"
    for statement, expected in [
        ("raise SystemExit(3)", 3),
        ("raise SystemExit('failed')", 1),
        ("raise SystemExit", 0),
        ("import definitely_missing_project_library", 1),
    ]:
        script.write_text(statement)
        assert main(str(script)) == expected
    assert "definitely_missing_project_library" in capsys.readouterr().err
