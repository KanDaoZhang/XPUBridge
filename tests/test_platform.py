import json
from pathlib import Path
from time import perf_counter

import pytest
import torch
from click.testing import CliRunner

from npu_port.analyzer.export import html, sarif
from npu_port.analyzer.perf_audit import TITLE
from npu_port.backends import AscendBackend, BackendRegistry, registry
from npu_port.cli import cli
from npu_port.mock_npu.shim import NPUMigrationError
from npu_port.refactor.agent_patcher import agent_fix
from npu_port.refactor.project import plan, publish
from npu_port.scanner.files import MAX_SOURCE_BYTES
from npu_port.scanner.project import scan_directory


def command(*args, code=0):
    result = CliRunner().invoke(cli, [str(arg) for arg in args])
    assert result.exit_code == code, (result.output, result.exception)
    return result.output


@pytest.mark.parametrize("name,device,dist", [("ascend", "npu", "hccl"), ("rocm", "cuda", "nccl")])
def test_backend_contract_and_second_pass(tmp_path, name, device, dist):
    source = tmp_path / "train.py"
    source.write_text(
        """import torch as pt
from torch.cuda.amp import autocast as cast
from torch.distributed import init_process_group
from torch.utils.data import DataLoader
def step(x):
    init_process_group('nccl', rank=0, world_size=1)
    with cast(dtype=pt.bfloat16):
        y = x.cuda() * 2
    pt.cuda.empty_cache()
    return y, pt.cuda.memory_allocated(), DataLoader([1], pin_memory=True, pin_memory_device="cuda")
""",
        encoding="utf-8",
    )
    custom = tmp_path / "mapping.yaml"
    custom.write_text(
        "operators: {torch.ops.old.fast: torch.ops.new.fast}\n"
        "diagnostics: [{id: vendor.native, kind: import, pattern: customer_kernel, level: L3, "
        "auto_fixable: false, note: build on target}]"
    )
    witness = tmp_path / "operator.py"
    witness.write_text("import torch as pt\nimport customer_kernel\ny = pt.ops.old.fast(x)\n")
    rules = registry.get(name).rulebook(custom)
    before = scan_directory(tmp_path, rules)
    assert {"vendor.native", "operator.torch.ops.old.fast", "perf.loader_pin_memory"} <= {
        f.rule_id for f in before.findings
    }
    assert TITLE in command("patch", tmp_path, "--apply", "--custom-rules", custom, "--target", name)
    text = source.read_text()
    assert f"init_process_group('{dist}'" in text and f'cast("{device}",' in text
    assert f'pin_memory_device="{device}"' in text
    assert f"pt.{device}.memory_allocated()" in text
    assert ("import torch_npu" in text) == (name == "ascend")
    assert "pt.ops.new.fast(x)" in witness.read_text()
    assert not plan(tmp_path, None, rules)[1]
    assert "--- " not in command("patch", tmp_path, "--custom-rules", custom, "--target", name)


@pytest.mark.parametrize(
    "yaml,why",
    [
        ("operators: [", "mapping"),
        ("unknown: true", "extra"),
        ("operators: {bad: torch.ops.b.ok}", "namespace"),
        ("operators: {torch.ops.a.f: torch.ops.b.f, torch.ops.b.f: torch.ops.a.f}", "链"),
        (
            "diagnostics: [{id: x, level: L1, pattern: x, fix_mode: rewrite_attr, auto_fixable: false, note: x}]",
            "L2/L3",
        ),
        (
            "diagnostics: [{id: perf.nonzero, level: L2, pattern: x, auto_fixable: false, note: x}]",
            "duplicate",
        ),
    ],
)
def test_reject_invalid_rules(tmp_path, yaml, why):
    path = tmp_path / "mapping.yaml"
    path.write_text(yaml)
    with pytest.raises(ValueError, match=why):
        registry.get("rocm").rulebook(path)


def test_registry_extension():
    book = BackendRegistry([AscendBackend()])
    assert book.names() == ("ascend",)
    with pytest.raises(ValueError, match="重复"):
        book.register(AscendBackend())
    with pytest.raises(ValueError, match="未知"):
        book.get("missing")


def test_installed_plugin_discovery(monkeypatch):
    from importlib.metadata import EntryPoint

    class Vendor(AscendBackend):
        name = "vendor"

    entry = EntryPoint(name="vendor", value="customer:Vendor", group="npu_port.backends")
    loaded = []

    def factory(_):
        loaded.append(1)
        return Vendor

    monkeypatch.setattr(EntryPoint, "load", factory)
    book = BackendRegistry([AscendBackend()], [entry])
    assert book.names() == ("ascend", "vendor") and not loaded
    assert isinstance(book.get("vendor"), Vendor)
    assert book.get("vendor") is book.get("vendor") and loaded == [1]
    with pytest.raises(ValueError, match="重复"):
        BackendRegistry([], [entry, entry])
    with pytest.raises(ValueError, match="必须返回"):
        BackendRegistry([], [EntryPoint("wrong", "customer:Vendor", "npu_port.backends")]).get("wrong")


def test_rocm_cpu_contract_and_restoration():
    real = torch.cuda.synchronize, torch.Tensor.cuda, torch.version.hip
    with registry.get("rocm").mock() as state:
        assert torch.version.hip and torch.version.cuda is None
        assert torch.cuda.is_available() and torch.cuda.device_count() == 1
        with registry.get("rocm").mock() as nested:
            assert nested is state
        with pytest.raises(ValueError), registry.get("ascend").mock():
            pass
        with pytest.raises(ValueError):
            torch.cuda.synchronize("cuda:1")
        x = torch.ones(2, device="cuda", requires_grad=True)
        assert x.cuda().to("cuda:0").device.type == "cpu"
        x.square().sum().backward()
        assert x.grad.tolist() == [2, 2]
        assert torch.device("cuda", 0).type == "cpu" and x.pin_memory() is x
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            assert (x[None] @ x[:, None]).dtype == torch.bfloat16
        assert torch.amp.GradScaler().is_enabled()
        assert torch.cuda.memory_allocated() == 0
        torch.cuda.empty_cache()
        torch.distributed.init_process_group("nccl", rank=0, world_size=1)
        assert torch.distributed.get_backend() == "nccl"
        assert torch.distributed.new_group([0], backend="nccl")
        torch.distributed.barrier()
        torch.distributed.destroy_process_group()
        for backend in ["hccl", "rccl"]:
            with pytest.raises(NPUMigrationError):
                torch.distributed.init_process_group(backend)
        with pytest.raises(NPUMigrationError):
            x.to("npu")
        assert len(state.violations) == 3
    assert real == (torch.cuda.synchronize, torch.Tensor.cuda, torch.version.hip)


def test_reports_and_performance_evidence(tmp_path):
    path = tmp_path / "model #1.py"
    path.write_text(
        """import torch
from torch.nn.functional import silu as gate
@torch.compile()
def block(x, g, q, k, v, cos, sin):
    a = x * torch.rsqrt(x.square().mean(-1) + 1e-5)
    b = x * cos + rotate_half(x) * sin
    门 = 0; c = gate(x) * g
    scores = q @ k.transpose(-1,-2)
    d = scores.softmax(-1) @ v
    indices = torch.nonzero(x)
    for t in x: t.item(); t.cpu()
    return a,b,c,d,indices
def fused(x):
    return torch.nn.functional.scaled_dot_product_attention(x,x,x)
""",
        encoding="utf-8",
    )
    report = scan_directory(tmp_path)
    assert [(r.rule_id, r.line) for r in report.perf_risks] == [
        ("audit.rmsnorm", 5),
        ("audit.rope", 6),
        ("audit.swiglu", 7),
        ("audit.attention", 9),
        ("audit.dynamic_shape", 10),
        ("audit.host_sync", 11),
        ("audit.host_sync", 11),
    ]
    gate = report.perf_risks[2]
    assert gate.column == path.read_text("utf-8").splitlines()[6].index("gate(x)") + 1
    assert all(0 < r.savings_pct[0] <= r.savings_pct[1] < 100 for r in report.perf_risks)
    for fmt in ("html", "sarif", "json"):
        dest = tmp_path / f"report.{fmt}"
        assert TITLE in command("scan", tmp_path, "--target", "rocm", "--format", fmt, "--output", dest)
        first = dest.read_bytes()
        command("perf-audit", tmp_path, "--target", "rocm", "--format", fmt, "--output", dest)
        assert dest.read_bytes() == first
        if fmt == "sarif":
            doc = json.loads(first)
            assert doc["version"] == "2.1.0"
            (run,) = doc["runs"]
            assert run["invocations"][0]["executionSuccessful"]
            assert run["properties"]["backend"] == "rocm"
            assert all(
                r["locations"][0]["physicalLocation"]["artifactLocation"]["uri"] == "model%20%231.py"
                for r in run["results"]
            )
        elif fmt == "html":
            assert TITLE in first.decode() and "<table>" in first.decode()
        else:
            assert len(json.loads(first)["perf_risks"]) == 7
    # Project-controlled filenames and snippets are encoded for their output contexts.
    report.target = "<script>x</script>"
    assert "<script>" not in html(report) and "&lt;script&gt;" in html(report)


def test_partial_failure_and_size_limit(tmp_path):
    (tmp_path / "a.py").write_bytes(b"device = 'cuda'\n")
    (tmp_path / "b.py").write_bytes(b"def invalid(:\n")
    (tmp_path / "c.py").write_bytes(b"# coding: invalid-codec\n")
    (tmp_path / "d.py").write_bytes(b"#" + b"x" * MAX_SOURCE_BYTES)
    before = {p: p.read_bytes() for p in tmp_path.iterdir()}
    command("patch", tmp_path, "--apply", code=1)
    assert before == {p: p.read_bytes() for p in tmp_path.iterdir()}
    report = scan_directory(tmp_path)
    assert {e.path for e in report.errors} == {"b.py", "c.py", "d.py"}
    (run,) = json.loads(sarif(report))["runs"]
    assert len(run["invocations"][0]["toolExecutionNotifications"]) == 3
    output = command("patch", tmp_path, "--apply", "--skip-invalid")
    assert output.count("SKIPPED") == 3
    assert b"npu" in (tmp_path / "a.py").read_bytes()
    assert all(p.read_bytes() == original for p, original in before.items() if p.name != "a.py")


def test_partial_publication_restores_snapshot(tmp_path, monkeypatch):
    root = tmp_path / "src"
    root.mkdir()
    nested = root / "nested"
    nested.mkdir()
    (nested / "extra.txt").write_text("extra")
    for name in ("a.py", "z.py"):
        (root / name).write_text("device = 'cuda'\n")
    out = tmp_path / "deploy"
    out.mkdir()
    (out / "a.py").write_bytes(b"previous")
    files, changes = plan(root, out, registry.get("ascend").rulebook())
    replace = Path.replace

    def locked(src, dest):
        if Path(dest).name == "z.py":
            raise PermissionError("locked")
        return replace(src, dest)

    monkeypatch.setattr(Path, "replace", locked)
    with pytest.raises(PermissionError):
        publish(root, out, files, changes)
    assert [p.name for p in out.iterdir()] == ["a.py"]
    assert (out / "a.py").read_bytes() == b"previous"


def test_agent_rocm_two_pass(tmp_path):
    p = tmp_path / "count.py"
    p.write_text("def count(x):\n    return x.nonzero().size(0)\n")
    rules = registry.get("rocm").rulebook()
    result = agent_fix(
        tmp_path, apply=True, rules=rules, verify_cmd='python -c "import torch; assert torch.version.hip"'
    )
    assert result["summary"] == {"APPLIED": 1}, result
    snapshot = p.read_bytes()
    assert agent_fix(tmp_path, apply=True, rules=rules)["files"] == []
    assert p.read_bytes() == snapshot


def test_large_repository_scan_budget(tmp_path, monkeypatch):
    from npu_port.scanner import project

    tree = tmp_path / "src"
    tree.mkdir()
    skipped = tmp_path / "node_modules"
    skipped.mkdir()
    for i in range(1024):
        (tree / f"m{i}.py").write_text(f"import torch\ndef f{i}(x): return x.cuda()\n")
        (skipped / f"skip{i}.py").write_text("raise SyntaxError")
    passes = 0
    scan = project.scan_python_source

    def count(*args):
        nonlocal passes
        passes += 1
        return scan(*args)

    monkeypatch.setattr(project, "scan_python_source", count)
    start = perf_counter()
    report = scan_directory(tmp_path)
    assert report.summary.files_scanned == report.summary.counts["L1"] == passes == 1024
    assert perf_counter() - start < 60
