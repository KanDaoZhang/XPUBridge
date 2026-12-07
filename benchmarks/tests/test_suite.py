import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pytest
import run_suite as suite
import yaml
from corpus import snapshot
from generate_report import render, summary
from metrics import passes_static_thresholds
from probes import CASES


def commit(root, text):
    path = root / "models" / "net.py"
    path.parent.mkdir(exist_ok=True)
    path.write_bytes(text)
    subprocess.run(["git", "-C", str(root), "add", "."], check=True)
    subprocess.run(
        [
            "git",
            "-C",
            str(root),
            "-c",
            "user.email=test@example.org",
            "-c",
            "user.name=Benchmark Test",
            "commit",
            "-qm",
            "fixture",
        ],
        check=True,
    )
    return subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()


@pytest.fixture
def target(tmp_path):
    repo = tmp_path / "upstream"
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    (repo / "ignored.py").write_text("broken =", "utf-8")
    sha = commit(repo, b"import torch\n\ndef run():\n    return torch.ones(3, device='cuda')\n")
    commit(repo, b"raise RuntimeError('wrong commit')\n")
    return {"name": "fixture", "category": "track", "url": repo.as_uri(), "commit": sha, "paths": ["models"]}


def test_manifest_has_pinned_probe_for_each_target():
    rows = suite.load_targets(suite.HERE / "manifest.yaml")
    assert sorted(Counter(row["category"] for row in rows).values()) == [6] * 5
    assert {r["name"] for r in rows} == set(CASES)
    for row in rows:
        probe = Path(CASES[row["name"]][0])
        assert any(probe == Path(p) or Path(p) in probe.parents for p in row["paths"])


@pytest.mark.parametrize(
    "field,value",
    [("name", "../outside"), ("commit", "main"), ("paths", ["../models"]), ("paths", []), ("paths", ["/"])],
)
def test_invalid_scope(tmp_path, target, field, value):
    path = tmp_path / "invalid.yaml"
    path.write_text(yaml.safe_dump({"targets": [{**target, field: value}]}), "utf-8")
    with pytest.raises(ValueError):
        suite.load_targets(path)


def test_snapshot_honors_sha_and_reuses_offline_cache(tmp_path, target):
    cache = tmp_path / "cache"
    dest = tmp_path / "src"
    assert snapshot(cache, target, dest) == 1
    assert sorted(suite.signature(dest)) == ["models/net.py"]
    expected = (dest / "models/net.py").read_bytes()
    assert b"torch.ones" in expected
    assert snapshot(cache, {**target, "url": (tmp_path / "gone").as_uri()}, tmp_path / "again") == 1
    assert (tmp_path / "again/models/net.py").read_bytes() == expected
    git_dir = cache / target["name"] / target["commit"]
    assert (
        subprocess.check_output(
            ["git", "-C", str(git_dir), "rev-parse", "--is-shallow-repository"], text=True
        ).strip()
        == "true"
    )
    with pytest.raises(ValueError, match="No source"):
        snapshot(cache, {**target, "paths": ["missing"]}, tmp_path / "fail")


def test_static_run_and_reports(tmp_path, target):
    result = suite.evaluate(target, tmp_path, tmp_path, True)
    assert suite.successful(result, True)
    b = result["backends"]["ascend"]
    assert (b["before"]["L1"], b["after"]["L1"], b["l1_clearance"]) == (1, 0, 1)
    assert b["l2_fix_rate"] is None
    assert b["second_diff"] == [] and b["python_files"] == b["ast_parsed"] == 1
    assert b["changed_files"] == 1 and result["backends"]["rocm"]["changed_files"] == 0
    assert not suite.successful(result, False)
    result["name"] = "<fixture>"
    data = {
        "targets": [result],
        "expected": 1,
        "workers": 1,
        "wall_seconds": 2.0,
        "started_utc": "2025-01-01",
        "environment": dict.fromkeys(["platform", "python", "torch", "libcst"], "test"),
    }
    md, page = render(data)
    assert "100.00%" in md and "未运行" in md and "1 → 0" in md
    assert "&lt;fixture&gt;" in page and "<fixture>" not in page and 'class="barrow"' in page
    assert render(json.loads(json.dumps(data))) == (md, page)
    with pytest.raises(ValueError, match="incomplete"):
        render({**data, "expected": 2})
    b2 = {
        **b,
        "l1_clearance": 0.0,
        "before": {"L1": 10, "L2": 9, "L3": 0},
        "after": {"L1": 10, "L2": 4, "L3": 0},
    }
    aggregate = summary([b, b2, result["backends"]["rocm"], {}])
    assert aggregate["clearance"] == 0.5 and aggregate["l2"] == 5 / 9
    assert (aggregate["total"], aggregate["scanned"], aggregate["rated"]) == (4, 3, 2)
    assert not passes_static_thresholds(aggregate)
    assert not passes_static_thresholds({**summary([b]), "clearance": 0.95})
    assert passes_static_thresholds(summary([b]))


def test_failed_target_logs_and_invalid_file_denominator(tmp_path, target):
    bad = suite.evaluate({**target, "paths": ["missing"]}, tmp_path, tmp_path, True)
    assert not suite.successful(bad, True) and "No source" in (tmp_path / "fixture.log").read_text("utf-8")
    source = tmp_path / "source"
    source.mkdir()
    (source / "bad.py").write_text("if :", "utf-8")
    (source / "good.py").write_text("import torch\nx = torch.cuda.is_available()", "utf-8")
    b = suite.evaluate_backend(source, target, "ascend", True, [])
    assert b["ast_parsed"] == 1 and b["python_files"] == 2
    assert b["scan_errors"]["before"][0]["path"] == b["ast_errors"][0]["path"] == "bad.py"
    assert b["l1_clearance"] is None


def test_queue_finishes_after_one_checkout_fails(tmp_path, target, monkeypatch):
    manifest = tmp_path / "manifest.yaml"
    invalid = {**target, "name": "bad", "paths": ["absent"]}
    manifest.write_text(yaml.safe_dump({"targets": [invalid, target]}), "utf-8")
    output = tmp_path / "diagnostic.json"
    monkeypatch.setattr(suite, "HERE", tmp_path)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_suite.py",
            "--manifest",
            str(manifest),
            "--workers",
            "2",
            "--static-only",
            "--output",
            str(output),
        ],
    )
    assert suite.main() == 1
    result = json.loads(output.read_text("utf-8"))
    failed, ok = result["targets"]
    assert result["expected"] == 2 and failed["name"] == "bad" and "No source" in failed["error"]
    assert suite.successful(ok, True) and (tmp_path / "diagnostic-logs" / "bad.log").exists()


def test_second_pass_observes_real_byte_changes(monkeypatch, tmp_path, target):
    path = tmp_path / "model.py"
    path.write_bytes(b"x = 0\n")

    def unstable(root, rules, report, errors):
        path.write_bytes(path.read_bytes() + b"# changed\n")
        return report

    monkeypatch.setattr(suite, "migrate", unstable)
    b = suite.evaluate_backend(tmp_path, target, "ascend", False, [])
    assert b["second_diff"] == ["model.py"] and b["runtime"]["status"] == "blocked"
