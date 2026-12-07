import json
from pathlib import Path

import pytest
from click.testing import CliRunner

from npu_port.analyzer.report_gen import render_markdown, write_reports
from npu_port.cli import cli
from npu_port.scanner.project import scan_directory


def test_training_fixture_inventory_and_report(training_project, rules):
    report = scan_directory(training_project, rules)
    s = report.summary
    assert (s.files_scanned, s.files_with_findings, s.total_findings, s.error_count) == (4, 4, 15, 0)
    assert s.counts == {"L1": 7, "L2": 3, "L3": 5}
    assert s.complexity_score == 48
    assert s.l3_blocking_files == 4 and s.score_by_level["L3"] == 32
    assert s.lines_scanned == 54 and s.score_per_kloc == round(48000 / 54, 3)
    assert not report.errors
    assert {f.rule_id for f in report.findings} == {
        "import.cuda",
        "import.cuda_amp",
        "cuda.set_device",
        "dist.init_nccl",
        "cuda.current_device",
        "amp.cuda_scaler",
        "amp.cuda_autocast",
        "perf.loader_pin_memory",
        "perf.nonzero",
        "perf.loop_item",
        "custom.flash_attn",
        "custom.cpp_extension",
        "custom.cuda_extension",
        "custom.cuda_source",
        "custom.cuda_header",
    }
    for f in report.findings:
        assert not Path(f.path).is_absolute() and "\\" not in f.path
        source = (training_project / f.path).read_text(encoding="utf-8")
        assert f.snippet in source
        assert source.splitlines()[f.line - 1][f.column - 1 :].strip()
        assert f.suggestion
    locations = [(f.path, f.line, f.column, f.rule_id) for f in report.findings]
    assert locations == sorted(locations)
    md = render_markdown(report)
    assert "迁移复杂度总分：48" in md
    assert "| L3 | 第三方库或自定义算子适配 | 5 | 8 | 32 |" in md
    assert all(f.rule_id in md and f.suggestion in md for f in report.findings)


@pytest.mark.parametrize(
    "source, expected",
    [
        ("from torch.utils.cpp_extension import CUDAExtension as CE\nCE('a', [])", True),
        ("from torch.utils import cpp_extension as ext\next.CUDAExtension('a', [])", True),
        ("import torch.utils.cpp_extension\ntorch.utils.cpp_extension.CUDAExtension('a', [])", True),
        ("from setuptools import Extension as CUDAExtension\nCUDAExtension('a', [])", False),
        ("# CUDAExtension('a', [])\nlabel = 'CUDAExtension'", False),
        ("def CUDAExtension(*args): pass\nCUDAExtension('a', [])", False),
    ],
)
def test_setup_extensions(scan_source, source, expected):
    hits = scan_source(source + "\nraise AssertionError('setup.py must never run')", "setup.py")
    matches = [f for f in hits if f.rule_id == "custom.cuda_extension"]
    assert len(matches) == int(expected)
    if matches:
        assert matches[0].path == "setup.py" and matches[0].line == 2


def test_native_file_positions_and_empty_files(tmp_path, rules):
    (tmp_path / "device.CUH").write_bytes(b"\r\n  #pragma once\r\n")
    (tmp_path / "empty.cu").touch()
    (tmp_path / "not.cu.txt").write_text("// CUDAExtension()")
    report = scan_directory(tmp_path, rules)
    assert [(f.rule_id, f.path, f.line, f.column, f.snippet) for f in report.findings] == [
        ("custom.cuda_header", "device.CUH", 2, 3, "  #pragma once"),
        ("custom.cuda_source", "empty.cu", 1, 1, ""),
    ]


def test_scan_encoding_errors_and_ignored_virtualenvs(tmp_path, rules):
    source = b"# coding: latin-1\n# caf\xe9\nimport torch.cuda as c\nc.synchronize()\n"
    (tmp_path / "legacy.py").write_bytes(source)
    (tmp_path / "bad.py").write_text("def broken(:\n", encoding="utf-8")
    (tmp_path / "bad_encoding.py").write_bytes(b"# coding: utf-8\n# \xff\n")
    for name in (".git", ".venv", "myenv"):
        folder = tmp_path / name
        folder.mkdir()
        (folder / "ignored.cu").touch()
    (tmp_path / "myenv" / "pyvenv.cfg").touch()
    report = scan_directory(tmp_path, rules)
    assert report.summary.files_scanned == 1
    assert report.summary.error_count == 2
    assert [(f.path, f.line, f.rule_id) for f in report.findings] == [
        ("legacy.py", 3, "import.cuda"),
        ("legacy.py", 4, "cuda.synchronize"),
    ]
    assert [e.path for e in report.errors] == ["bad.py", "bad_encoding.py"]
    assert "扫描不完整" in render_markdown(report)


def test_clean_directory(tmp_path, rules):
    (tmp_path / "clean.py").write_text("def add(x, y): return x + y\n", encoding="utf-8")
    report = scan_directory(tmp_path, rules)
    assert report.summary.counts == {"L1": 0, "L2": 0, "L3": 0}
    assert report.summary.complexity_score == 0
    assert report.findings == report.errors == []
    assert "未命中规则" in render_markdown(report)


def test_l3_grouping_and_physical_lines(tmp_path, rules):
    p = tmp_path / "setup.py"
    p.write_bytes(
        b"# comment\n\nfrom torch.utils.cpp_extension import CUDAExtension as CE\n"
        b"CE('a', ['a.cu'])\nCE('b', ['b.cu'])"
    )
    (tmp_path / "cpu.py").write_bytes(b"import torch.utils.cpp_extension\n")
    report = scan_directory(tmp_path, rules)
    s = report.summary
    assert s.counts["L3"] == 4
    assert (s.l3_blocking_files, s.complexity_score, s.lines_scanned) == (1, 8, 6)
    assert s.score_per_kloc == round(8000 / 6, 3)
    assert [f.score for f in report.findings] == [0, 0, 8, 0]


def test_zero_loc(tmp_path, rules):
    (tmp_path / "empty.cu").touch()
    report = scan_directory(tmp_path, rules)
    assert report.summary.score_per_kloc is None
    assert report.summary.l3_blocking_files == 1


def test_cli_outputs_are_repeatable_and_input_is_read_only(training_project, tmp_path):
    original = {p: p.read_bytes() for p in training_project.rglob("*") if p.is_file()}
    md = tmp_path / "results" / "report.md"
    js = tmp_path / "nested" / "report.json"
    args = ["scan", str(training_project), "--output", str(md), "--json", str(js)]
    runner = CliRunner()
    result = runner.invoke(cli, args)
    assert result.exit_code == 0, result.output
    assert md.is_file() and js.is_file()
    assert json.loads(js.read_text(encoding="utf-8"))["summary"]["complexity_score"] == 48
    first = (md.read_bytes(), js.read_bytes())
    assert runner.invoke(cli, args).exit_code == 0
    assert (md.read_bytes(), js.read_bytes()) == first
    assert original == {p: p.read_bytes() for p in training_project.rglob("*") if p.is_file()}


def test_cli_partial_scan_reports_valid_files(tmp_path):
    (tmp_path / "broken.py").write_text("pass )", encoding="utf-8")
    (tmp_path / "ok.cu").touch()
    md, js = tmp_path / "report.md", tmp_path / "report.json"
    result = CliRunner().invoke(cli, ["scan", str(tmp_path), "--output", str(md), "--json", str(js)])
    assert result.exit_code == 1
    report = json.loads(js.read_text(encoding="utf-8"))
    assert report["summary"]["error_count"] == 1 and report["summary"]["files_scanned"] == 1
    assert report["findings"][0]["rule_id"] == "custom.cuda_source"
    assert report["errors"][0]["path"] == "broken.py"
    assert "broken.py" in md.read_text(encoding="utf-8")


def test_cli_rejects_source_and_colliding_destinations(tmp_path):
    source = tmp_path / "data.py"
    source.write_bytes(b"pass\n")
    output = tmp_path / "result.md"
    runner = CliRunner()
    for dest in (source, output):
        result = runner.invoke(cli, ["scan", str(tmp_path), "--output", str(output), "--json", str(dest)])
        assert result.exit_code != 0
        assert source.read_bytes() == b"pass\n" and not output.exists()


def test_write_error_preserves_existing_report(tmp_path, rules):
    report = scan_directory(tmp_path, rules)
    md = tmp_path / "report.md"
    md.write_bytes(b"previous report")
    blocker = tmp_path / "file"
    blocker.touch()
    with pytest.raises(OSError):
        write_reports(report, md, blocker / "report.json")
    assert md.read_bytes() == b"previous report"
    assert not list(tmp_path.glob(".npu-port-*"))


def test_markdown_preserves_source_containing_fences(tmp_path, rules):
    (tmp_path / "kernel.cu").write_text("// ```", encoding="utf-8")
    md = render_markdown(scan_directory(tmp_path, rules))
    assert "````cpp\n// ```\n````" in md


@pytest.mark.parametrize("existing_markdown", [True, False])
def test_locked_json_rolls_back_markdown(tmp_path, rules, monkeypatch, existing_markdown):
    report = scan_directory(tmp_path, rules)
    md, js = tmp_path / "report.md", tmp_path / "report.json"
    if existing_markdown:
        md.write_bytes(b"old markdown")
    js.write_bytes(b"old json")
    replace = Path.replace

    def replace_with_locked_json(self, target):
        if target == js:
            raise PermissionError("destination is locked")
        return replace(self, target)

    monkeypatch.setattr(Path, "replace", replace_with_locked_json)
    with pytest.raises(PermissionError):
        write_reports(report, md, js)
    assert js.read_bytes() == b"old json"
    assert md.exists() == existing_markdown
    if existing_markdown:
        assert md.read_bytes() == b"old markdown"
