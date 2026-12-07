import json
import os
import runpy
from pathlib import Path
from subprocess import run

import pytest
import yaml

from npu_port.refactor.cst_patcher import patch_source
from npu_port.scanner.py_scanner import scan_python_source

BENCH = Path(__file__).resolve().parents[1] / "benchmarks"
METRICS = runpy.run_path(str(BENCH / "eval_metrics.py"))


def test_real_repo_rules_and_fallbacks(rules):
    data = b"""import torch as t
backend = 'nccl'
device_type = 'cuda' if 'cuda' in device else 'cpu'
use_fused = fused_available and device_type == 'cuda'
t.backends.cudnn.allow_tf32 = True
dtype = t.bfloat16 if t.cuda.is_bf16_supported() else t.float16
activity = t.profiler.ProfilerActivity.CUDA
message = 'nccl'
"""
    hits = scan_python_source(data, "train.py", rules)
    assert {h.rule_id for h in hits} == {
        "dist.backend_binding",
        "device.type_binding",
        "device.membership",
        "perf.cuda_only_branch",
        "precision.conv_tf32",
        "cuda.is_bf16_supported",
        "custom.cuda_profiler",
    }
    post = patch_source(data, "train.py", rules)
    for witness in (
        b"backend = 'hccl'",
        b"'npu' if 'npu' in device",
        b"t.npu.is_bf16_supported()",
        b"t.npu.conv.allow_hf32 = True",
        b"device_type == 'cuda'",
        b"message = 'nccl'",
    ):
        assert witness in post
    assert {h.level for h in scan_python_source(post, "train.py", rules)} == {"L2", "L3"}
    assert patch_source(post, "train.py", rules) == post


def test_cfg_keyed_cat_is_not_a_growing_tensor(scan_source):
    data = """
        import torch
        for k in cond:
            c_out[k] = torch.cat((uncond[k], cond[k]), 0)
            growing[k] = torch.cat((growing[k], cond[k]), 0)
            seq = torch.cat((seq, step), 0)
    """
    assert [f.line for f in scan_source(data) if f.rule_id == "perf.loop_cat"] == [4, 5]


@pytest.fixture
def snapshot(tmp_path):
    repo = tmp_path / "upstream"
    repo.mkdir()
    env = {
        **os.environ,
        "GIT_AUTHOR_NAME": "Test",
        "GIT_COMMITTER_NAME": "Test",
        "GIT_AUTHOR_EMAIL": "test@example.com",
        "GIT_COMMITTER_EMAIL": "test@example.com",
    }

    def git(*args):
        return run(
            ["git", *args], cwd=repo, env=env, check=True, capture_output=True, text=True
        ).stdout.strip()

    git("init", "-q")
    git("commit", "--allow-empty", "-qm", "previous revision")
    (repo / "models").mkdir()
    file = repo / "models" / "demo.py"
    file.write_text("import torch\nx = torch.cuda.is_available()\n")
    git("add", "models/demo.py")
    git("commit", "-qm", "benchmark fixture")
    rev = git("rev-parse", "HEAD")
    file.write_text("broken dirty working tree\n")
    target = {"name": "sample", "commit": rev, "subdir": "models", "url": repo.as_uri()}
    return repo, target


def test_benchmark_pinned_snapshot_and_zero_denominator(tmp_path, snapshot):
    repo, target = snapshot
    config = tmp_path / "targets.yaml"
    config.write_text(yaml.safe_dump({"targets": [{**target, "local_path": repo.name}]}))
    out = tmp_path / "report"
    assert METRICS["main"](["--config", str(config), "--output-dir", str(out), "--agent", "--verify"]) == 0
    (result,) = json.loads((out / "benchmark_report.json").read_text("utf-8"))["targets"]
    assert result["before"]["counts"]["L1"] == 1 and result["after_l1"]["counts"]["L1"] == 0
    assert result["l1_elimination_pct"] == 100 and result["verify_final"]["status"] == "NOT_CONFIGURED"
    assert result["patch_seconds"] > 0 and result["revision"]["commit"] == target["commit"]
    assert (repo / "models" / "demo.py").read_text() == "broken dirty working tree\n"
    assert "100%" in (out / "BENCHMARK_REPORT.md").read_text("utf-8")


def test_reject_missing_or_unpinned_revision(tmp_path, snapshot):
    repo, target = snapshot
    for rev in ("HEAD", "0" * 40):
        with pytest.raises(ValueError):
            METRICS["export_target"]({**target, "commit": rev}, repo, tmp_path)


def test_automatic_fetch_requests_depth_one_and_exports_commit_offline(tmp_path, snapshot, monkeypatch):
    repo, target = snapshot
    work = tmp_path / "fetch-benchmark"
    work.mkdir()
    bundle = tmp_path / "upstream.bundle"
    run(["git", "bundle", "create", str(bundle), "HEAD"], cwd=repo, check=True)
    commands = []
    original = METRICS["command"]

    def record(argv, cwd, **kwargs):
        commands.append(argv)
        return original(argv, cwd, **kwargs)

    monkeypatch.setitem(METRICS["export_target"].__globals__, "command", record)
    root, revision = METRICS["export_target"]({**target, "url": str(bundle)}, None, work)
    (fetch,) = [argv for argv in commands if "fetch" in argv]
    assert fetch[-3:] == ["--depth=1", str(bundle), target["commit"]]
    # The Git bundle transport has no depth negotiation; report Git's observed state.
    assert revision["source"] == "git fetch" and revision["shallow"] is False
    assert revision["commit"] == target["commit"]
    assert "torch.cuda.is_available()" in (root / "demo.py").read_text()


def test_targets_have_immutable_revisions():
    cfg = yaml.safe_load((BENCH / "targets.yaml").read_text("utf-8"))
    assert len(cfg["targets"]) >= 2
    for t in cfg["targets"]:
        assert len(bytes.fromhex(t["commit"])) == 20
        if t.get("verify_script"):
            assert (BENCH / t["verify_script"]).is_file()
