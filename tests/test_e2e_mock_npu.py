import hashlib
import json
import math
import os
import runpy
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from npu_port.mock_npu import activate_mock_npu

FIXTURE = Path(__file__).parent / "fixtures" / "one_step"


def command(*args):
    return subprocess.run(
        [sys.executable, "-m", "npu_port.cli", *map(str, args)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        env={**os.environ, "PYTHONUTF8": "1"},
        timeout=120,
    )


def test_patch_scan_and_real_optimizer_step(tmp_path):
    target = tmp_path / "training"
    shutil.copytree(FIXTURE, target)
    script = target / "train.py"
    original = hashlib.sha256(script.read_bytes()).hexdigest()
    dry = command("patch", target, "--dry-run")
    assert dry.returncode == 0 and "--- a/train.py" in dry.stdout and "+++ b/train.py" in dry.stdout
    assert hashlib.sha256(script.read_bytes()).hexdigest() == original
    applied = command("patch", target, "--apply")
    assert applied.returncode == 0, applied.stderr
    assert hashlib.sha256(script.read_bytes()).hexdigest() != original
    replay = command("patch", target)
    assert replay.returncode == 0 and "---" not in replay.stdout
    md, js = tmp_path / "post.md", tmp_path / "post.json"
    scan = command("scan", target, "--output", md, "--json", js)
    assert scan.returncode == 0, scan.stderr
    report = json.loads(js.read_text(encoding="utf-8"))
    assert report["summary"]["counts"]["L1"] == report["summary"]["error_count"] == 0
    with activate_mock_npu():
        result = runpy.run_path(str(script), run_name="__main__")
    assert math.isfinite(result["loss_value"]) and result["loss_value"] == pytest.approx(0.0625)
    assert not torch.equal(result["before"], result["model"].weight.detach())
    assert result["parameter_delta"] == pytest.approx(0.09375)
    verified = command("verify", script)
    assert verified.returncode == 0 and "VERIFY PASS" in verified.stdout, verified.stderr
    assert "loss=0.06250000 max_parameter_delta=0.09375000" in verified.stdout


def test_verify_rejects_original_script():
    failed = command("verify", FIXTURE / "train.py")
    assert failed.returncode != 0 and "NPUMigrationError" in failed.stderr
    assert "torch.cuda.is_available" in failed.stderr


def test_verify_pytest_node_and_swallowed_violation(tmp_path):
    p = tmp_path / "test_migration.py"
    p.write_text(
        "import torch\n"
        "def test_ok(): assert torch.ones(2, device='npu').device.type == 'cpu'\n"
        "def test_bad():\n"
        "    try: torch.cuda.synchronize()\n"
        "    except RuntimeError: pass\n",
        encoding="utf-8",
    )
    result = command("verify", str(p) + "::test_ok")
    assert result.returncode == 0 and "1 passed" in result.stdout and "VERIFY PASS" in result.stdout
    result = command("verify", tmp_path)
    assert result.returncode == 1 and "NPUMigrationError" in result.stderr
