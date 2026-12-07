from pathlib import Path

from ..models import Finding
from ..rules import Rule, RuleBook


def setup_call_rules(path: str, qualified_name: str, rules: RuleBook) -> list[Rule]:
    """Use the Python visitor's resolved call target, sharing its single CST pass."""
    if Path(path).name == "setup.py":
        return rules.lookup("setup_call", qualified_name)
    return []


def scan_cuda_file(path: Path, relative_path: str, rules: RuleBook) -> list[Finding]:
    matches = rules.lookup("file", path.suffix.lower())
    if not matches:
        return []
    # The file itself is evidence, including an empty source/header.
    line, column, snippet = 1, 1, ""
    with path.open(encoding="utf-8-sig", errors="replace") as source:
        for number, text in enumerate(source, 1):
            if text.strip():
                line = number
                column = len(text) - len(text.lstrip()) + 1
                snippet = text.rstrip("\r\n")
                break
    return [Finding.at(rule, relative_path, line, column, snippet) for rule in matches]
