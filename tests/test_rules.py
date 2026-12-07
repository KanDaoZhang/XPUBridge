from collections import Counter
from pathlib import Path
from shutil import copyfile

import pytest
import yaml

from npu_port.rules import RULE_FILES, RuleBook


def test_rule_inventory(rules):
    counts = Counter(r.level for r in rules.rules)
    assert counts["L1"] >= 20
    assert counts["L2"] >= 10
    assert counts["L3"] >= 5
    assert len({r.id for r in rules.rules}) == len(rules.rules)
    for rule in rules.rules:
        assert rule.pattern and rule.note
        assert rule.auto_fixable == (rule.level == "L1")
        if rule.auto_fixable:
            assert rule.replacement
            assert rule.fix_mode in {"rewrite_import", "rewrite_call", "rewrite_arg", "rewrite_attr"}
            assert "torch_npu.npu" not in rule.replacement


@pytest.mark.parametrize(
    "corruption, message",
    [
        ("duplicate", "duplicate rule ID"),
        ("no_replacement", "replacement"),
        ("bad_level", "expected level"),
        ("bad_kind", "perf_traps.yaml"),
    ],
)
def test_invalid_knowledge_base(tmp_path, corruption, message):
    root = Path(__file__).resolve().parents[1] / "kb"
    for filename in RULE_FILES:
        copyfile(root / filename, tmp_path / filename)
    name = "perf_traps.yaml" if corruption == "bad_kind" else "api_mapping.yaml"
    path = tmp_path / name
    rows = yaml.safe_load(path.read_text(encoding="utf-8"))
    if corruption == "duplicate":
        rows.append(rows[0].copy())
    elif corruption == "no_replacement":
        del rows[0]["replacement"]
    elif corruption == "bad_level":
        rows[0]["level"] = "L2"
    else:
        rows[0]["kind"] = "typo"
    path.write_text(yaml.safe_dump(rows), encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        RuleBook.load(tmp_path)
