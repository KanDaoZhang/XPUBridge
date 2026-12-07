from __future__ import annotations

from collections import defaultdict
from importlib import resources
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, model_validator

Level = Literal["L1", "L2", "L3"]
Kind = Literal[
    "symbol", "call", "method", "argument", "import", "setup_call", "file", "namespace", "device", "guard"
]
FixMode = Literal["rewrite_import", "rewrite_call", "rewrite_arg", "rewrite_attr"]
RULE_FILES: dict[str, Level] = {
    "api_mapping.yaml": "L1",
    "perf_traps.yaml": "L2",
    "custom_ops.yaml": "L3",
}


class ArgumentMatch(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    name: str
    position: int = Field(ge=0)
    equals: str | bool


class Rule(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    id: str = Field(min_length=1)
    pattern: str = Field(min_length=1)
    kind: Kind = "symbol"
    level: Level
    auto_fixable: bool
    note: str = Field(min_length=1)
    replacement: str | None = None
    fix_mode: FixMode | None = None
    prepend_device: Literal["npu", "cuda"] | None = None
    positional_keywords: tuple[str, ...] = ()
    aliases: tuple[str, ...] = ()
    method: str | None = None
    in_loop: bool = False
    no_args: bool = False
    argument: ArgumentMatch | None = None

    @model_validator(mode="after")
    def validate_match(self) -> Rule:
        if self.level == "L1" and self.fix_mode is None:
            raise ValueError("L1 requires fix_mode")
        if self.level != "L1" and (self.fix_mode or self.auto_fixable):
            raise ValueError("expected level L1 for rewrite rules")
        if self.fix_mode:
            allowed = {
                "namespace": ("rewrite_import",),
                "argument": ("rewrite_arg",),
                "device": ("rewrite_arg",),
                "method": ("rewrite_call",),
                "symbol": ("rewrite_attr", "rewrite_call"),
                "guard": ("rewrite_call",),
            }
            if self.fix_mode not in allowed.get(self.kind, ()):
                raise ValueError(f"invalid fix_mode {self.fix_mode} for {self.kind}")
        if self.prepend_device and self.fix_mode != "rewrite_call":
            raise ValueError("prepend_device requires a call rewrite")
        if self.auto_fixable and not self.replacement:
            raise ValueError("auto_fixable requires a replacement")
        if (self.kind == "argument") != (self.argument is not None):
            raise ValueError("only an argument rule takes an argument specification")
        if self.method and self.kind != "call":
            raise ValueError("a method alias belongs to a call rule")
        if self.no_args and self.kind not in ("method", "symbol"):
            raise ValueError("no_args requires a method or callable symbol")
        return self


class RuleBook:
    def __init__(self, rules: list[Rule], *, target: str = "ascend"):
        self.target = target
        self.rules = tuple(rules)
        self._index: dict[tuple[str, str], list[Rule]] = defaultdict(list)
        ids = set()
        for rule in rules:
            if rule.id in ids:
                raise ValueError(f"duplicate rule ID: {rule.id}")
            ids.add(rule.id)
            for name in (rule.pattern, *rule.aliases):
                self._index[rule.kind, name].append(rule)
            if rule.method:
                self._index["method", "." + rule.method].append(rule)

    def lookup(self, kind: Kind, name: str) -> list[Rule]:
        return self._index.get((kind, name), [])

    @classmethod
    def load(cls, directory: Path | None = None) -> RuleBook:
        if directory is None:
            try:
                base = resources.files("npu_port.kb")
            except ModuleNotFoundError:
                # A source checkout can be used directly with PYTHONPATH=src.
                base = Path(__file__).resolve().parents[2] / "kb"
        else:
            base = directory
        rules = []
        adapter: TypeAdapter[list[Rule]] = TypeAdapter(list[Rule])
        for filename, level in RULE_FILES.items():
            try:
                entries = yaml.safe_load(base.joinpath(filename).read_text(encoding="utf-8"))
                group = adapter.validate_python(entries)
                if any(rule.level != level for rule in group):
                    raise ValueError(f"expected level {level}")
            except (ValueError, yaml.YAMLError) as exc:
                raise ValueError(f"{filename}: {exc}") from exc
            rules.extend(group)
        return cls(rules)
