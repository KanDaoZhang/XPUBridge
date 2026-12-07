"""Hardware policies shared by scan, patch, agent-fix and verification."""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from collections.abc import Iterable
from importlib.metadata import EntryPoint, entry_points
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field

from .rules import Rule, RuleBook


class CustomRules(BaseModel):
    model_config = ConfigDict(extra="forbid")
    operators: dict[str, str] = Field(default_factory=dict)
    diagnostics: list[Rule] = Field(default_factory=list)


class TargetBackend(ABC):
    name: str
    registration: str | None = None

    @abstractmethod
    def select_rules(self, rules: Iterable[Rule]) -> Iterable[Rule]:
        """Select mappings and review guidance for this target."""

    @abstractmethod
    def mock(self):
        """Return a scoped runtime. Import torch only on entering the scope."""

    def rulebook(self, custom: Path | None = None) -> RuleBook:
        rules = list(self.select_rules(RuleBook.load().rules))
        if custom is not None:
            try:
                config = CustomRules.model_validate(yaml.safe_load(custom.read_text("utf-8")))
            except yaml.YAMLError as exc:
                raise ValueError(f"{custom}: {exc}") from exc
            symbol = r"torch\.ops\.[A-Za-z_]\w*\.[A-Za-z_]\w*"
            for src, dst in config.operators.items():
                if not all(re.fullmatch(symbol, value) for value in (src, dst)):
                    raise ValueError("算子映射需要 torch.ops.namespace.operator 的完整名称")
                if dst in config.operators:
                    raise ValueError(f"算子映射包含链或环：{src} → {dst}")
                rules.append(
                    Rule(
                        id=f"operator.{src}",
                        pattern=src,
                        replacement=dst,
                        kind="symbol",
                        level="L1",
                        fix_mode="rewrite_attr",
                        auto_fixable=True,
                        note=f"使用已注册的目标算子 {dst}。",
                    )
                )
            if any(r.level == "L1" for r in config.diagnostics):
                raise ValueError("diagnostics 仅接受 L2/L3 规则，算子替换请使用 operators")
            rules.extend(config.diagnostics)
        return RuleBook(rules, target=self.name)

    def transform(self, data: bytes, path: str, rules: RuleBook) -> bytes:
        from .refactor.cst_patcher import transform_source

        return transform_source(data, path, rules, self.registration)


class AscendBackend(TargetBackend):
    name = "ascend"
    registration = "torch_npu"

    def select_rules(self, rules):
        return rules

    def mock(self):
        from .mock_npu.shim import activate_mock_npu

        return activate_mock_npu()


class RocmBackend(TargetBackend):
    name = "rocm"

    def select_rules(self, rules):
        # PyTorch's HIP builds expose torch.cuda and dispatch "nccl" through RCCL.
        notes = {
            "perf.nonzero": "检查数据相关输出长度，在目标 ROCm 设备上测量同步与归约。",
            "perf.float64": "按目标 GPU 的 FP64 吞吐与精度要求验证。",
            "custom.cuda_profiler": "ROCm PyTorch 使用 CUDA 活动枚举采集 HIP 活动。在目标卡确认 trace。",
            "custom.xformers": "核对 ROCm wheel、GPU 架构与注意力内核支持。",
            "custom.triton_jit": "用 Triton AMD 后端验证布局、精度与 wavefront 配置。",
            "custom.cuda_extension": "核对 HIPify 支持、hipcc 参数和目标 gfx 架构，验证扩展加载。",
            "custom.cuda_source": "检查 HIPify 覆盖和 CUDA 专有调用，在目标 gfx 架构编译验证。",
        }
        for rule in rules:
            if rule.prepend_device:
                yield rule.model_copy(
                    update={
                        "prepend_device": "cuda",
                        "note": "使用统一 torch.amp 接口，HIP 设备类型为 cuda。",
                    }
                )
            elif rule.id == "import.cuda_amp":
                yield rule.model_copy(update={"note": "使用统一 torch.amp 接口。"})
            elif rule.level != "L1" and rule.id != "perf.cuda_only_branch":
                yield rule.model_copy(update={"note": notes.get(rule.id, rule.note)})

    def mock(self):
        from .mock_npu.shim import activate_mock_rocm

        return activate_mock_rocm()


class BackendRegistry:
    def __init__(self, backends: Iterable[TargetBackend], plugins: Iterable[EntryPoint] = ()):
        self._backends: dict[str, TargetBackend] = {}
        self._plugins: dict[str, EntryPoint] = {}
        for backend in backends:
            self.register(backend)
        for entry in plugins:
            if entry.name in self.names():
                raise ValueError(f"重复注册后端 {entry.name}")
            self._plugins[entry.name] = entry

    def register(self, backend: TargetBackend) -> None:
        if backend.name in self.names():
            raise ValueError(f"重复注册后端 {backend.name}")
        self._backends[backend.name] = backend

    def get(self, name: str) -> TargetBackend:
        if name in self._plugins and name not in self._backends:
            entry = self._plugins[name]
            try:
                backend = entry.load()()
            except (ImportError, AttributeError, TypeError) as exc:
                raise ValueError(f"无法加载后端 {name}: {exc}") from exc
            if not isinstance(backend, TargetBackend) or backend.name != name:
                raise ValueError(f"后端入口 {entry.value} 必须返回名称为 {name} 的 TargetBackend")
            self._backends[name] = backend
        try:
            return self._backends[name]
        except KeyError as exc:
            raise ValueError(f"未知迁移目标 {name}") from exc

    def names(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys((*self._backends, *self._plugins)))


registry = BackendRegistry([AscendBackend(), RocmBackend()], entry_points(group="npu_port.backends"))
