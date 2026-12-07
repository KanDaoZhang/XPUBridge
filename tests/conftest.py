from pathlib import Path
from textwrap import dedent

import pytest

from npu_port.rules import RuleBook
from npu_port.scanner.py_scanner import scan_python_file


@pytest.fixture(scope="session")
def rules():
    return RuleBook.load()


@pytest.fixture(scope="session")
def training_project():
    return Path(__file__).parent / "fixtures" / "llm_training"


@pytest.fixture
def scan_source(tmp_path, rules):
    def scan(source, filename="module.py"):
        path = tmp_path / filename
        path.write_text(dedent(source).lstrip("\n"), encoding="utf-8")
        return scan_python_file(path, filename, rules)

    return scan
