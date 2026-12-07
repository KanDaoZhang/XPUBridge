"""Scoped CPU routing for Python-level PyTorch migration verification."""

from __future__ import annotations

import functools
import sys
import threading
from contextlib import ExitStack, contextmanager, nullcontext
from dataclasses import dataclass, field
from importlib.machinery import ModuleSpec
from types import ModuleType, SimpleNamespace
from typing import Any
from unittest.mock import patch

from .contract import watch_retained_calls
from .distributed import install as install_distributed


class NPUMigrationError(RuntimeError):
    """A CUDA or NCCL operation escaped migration."""


@dataclass
class MockState:
    target: str = "ascend"
    violations: list[str] = field(default_factory=list)

    @property
    def device(self) -> str:
        return "cuda" if self.target == "rocm" else "npu"

    def reject(self, api):
        self.violations.append(api)
        raise NPUMigrationError(f"迁移契约失败：{api}")


def _device(value, torch, state, indices=False):
    if isinstance(value, str):
        name = value
    elif isinstance(value, torch.device):
        name = str(value)
    elif indices and type(value) is int:
        name = f"{state.device}:{value}"
    else:
        return value
    kind, _, index = name.partition(":")
    if kind in {"cuda", "npu", "hip"} and kind != state.device:
        state.reject(f"device={name!r}")
    if kind != state.device:
        return value
    if index not in ("", "0"):
        raise ValueError(f"单卡 Mock 支持 {state.device}:0，收到 {name}")
    return "cpu"


def _route(args, kwargs, index, key, mapper):
    kwargs = dict(kwargs)
    if key in kwargs:
        kwargs[key] = mapper(kwargs[key])
    if len(args) > index:
        args = (*args[:index], mapper(args[index]), *args[index + 1 :])
    return args, kwargs


def _module_entry(stack, key, module):
    previous = {key: sys.modules[key]} if key in sys.modules else {}
    sys.modules[key] = module

    def restore():
        sys.modules.pop(key, None)
        sys.modules.update(previous)

    stack.callback(restore)


def _backend(torch, state):
    npu: Any = ModuleType("torch.npu")
    npu.__spec__ = ModuleSpec("torch.npu", loader=None)
    npu.is_available = npu.is_initialized = lambda: True
    npu.is_bf16_supported = lambda: True
    npu.device_count = lambda: 1
    npu.current_device = lambda: 0

    def check(device=None):
        mapped = _device(device, torch, state, indices=True)
        if mapped is not None and str(mapped) != "cpu":
            raise ValueError(f"未知 Mock 设备 {device}")

    npu.set_device = npu.synchronize = check

    def device_context(device=None):
        check(device)
        return nullcontext()

    def device_name(device=None):
        check(device)
        return f"Mock {state.target} (CPU)"

    npu.device = device_context
    npu.get_device_name = device_name

    def seed(value):
        torch.default_generator.manual_seed(value)

    npu.manual_seed = npu.manual_seed_all = seed
    npu.get_rng_state = lambda device=None: torch.get_rng_state()
    npu.set_rng_state = lambda new_state, device=None: torch.set_rng_state(new_state)
    npu.empty_cache = lambda: None
    npu.reset_peak_memory_stats = check
    for name in ("memory_allocated", "max_memory_allocated", "memory_reserved", "max_memory_reserved"):
        setattr(npu, name, lambda device=None: 0)
    npu.memory_stats = lambda device=None: {}
    npu.matmul = SimpleNamespace(allow_hf32=False)
    npu.conv = SimpleNamespace(allow_hf32=True)
    if hasattr(torch.cpu, "Stream"):
        npu.Stream = torch.cpu.Stream
        default_stream = torch.cpu.current_stream()
        streams = threading.local()

        def set_stream(stream):
            if stream is not None:
                streams.current = stream

        def current_stream(device=None):
            check(device)
            return getattr(streams, "current", default_stream)

        @contextmanager
        def select_stream(stream):
            previous = current_stream()
            set_stream(stream)
            try:
                with torch.cpu.stream(stream):
                    yield
            finally:
                set_stream(previous)

        npu.stream = select_stream
        npu.default_stream = lambda device=None: default_stream
        npu.current_stream = current_stream
        npu.set_stream = set_stream
    npu.Event = lambda enable_timing=False, **kw: torch.Event(device="cpu", enable_timing=enable_timing, **kw)
    return npu


def _guard_cuda(torch, stack, state):
    # Patch the actual module objects, so module aliases also observe this scope.
    # PyTorch's CPU optimizer/RNG code legitimately probes CUDA internally.
    def install(module):
        original_type = type(module)

        class Guarded(original_type):
            def __getattribute__(self, name):
                value = super().__getattribute__(name)
                if name.startswith("__") or not callable(value):
                    return value
                caller = sys._getframe(1).f_globals.get("__name__", "")
                if caller == "torch" or caller.startswith("torch."):
                    if name in ("is_available", "device_count"):
                        return lambda: False if name == "is_available" else 0
                    if caller == "torch.random" and name in ("manual_seed_all", "seed_all"):
                        return lambda *args: None
                    return value
                if caller.startswith(("importlib.", "_frozen_importlib")):
                    return value

                def forbidden(*args, **kwargs):
                    state.reject(f"{module.__name__}.{name}")

                return forbidden

        module.__class__ = Guarded
        stack.callback(setattr, module, "__class__", original_type)

    for name, module in tuple(sys.modules.items()):
        if (name == "torch.cuda" or name.startswith("torch.cuda.")) and isinstance(module, ModuleType):
            install(module)


def _routing(torch, stack, state):
    from torch.overrides import TorchFunctionMode

    def map_device(value):
        return _device(value, torch, state, indices=True)

    def native_router(base):
        class Meta(type(base)):
            def __instancecheck__(cls, instance):
                return isinstance(instance, base)

            def __subclasscheck__(cls, sub):
                return issubclass(sub, base)

        class Routed(base, metaclass=Meta):
            def __new__(cls, *args, **kwargs):
                args, kwargs = _route(args, kwargs, 0, "device", map_device)
                return base.__new__(cls, *args, **kwargs)

        Routed.__name__, Routed.__qualname__, Routed.__module__ = (
            base.__name__,
            base.__qualname__,
            base.__module__,
        )
        return Routed

    for name in ("Generator", "Stream", "Event"):
        base = getattr(torch, name, None)
        if base is not None:
            stack.enter_context(patch.object(torch, name, native_router(base)))

    class DeviceMode(TorchFunctionMode):
        def __torch_function__(self, func, types, args: tuple = (), kwargs=None):
            kwargs = dict(kwargs or {})
            if func is torch.device:
                value = args[0] if args else kwargs.get("type")
                args, kwargs = _route(args, kwargs, 0, "type", map_device)
                if isinstance(value, str) and value == state.device:
                    index = args[1] if len(args) == 2 else kwargs.pop("index", None)
                    if index not in (None, 0):
                        raise ValueError(f"单卡 Mock 支持 {state.device}:0")
                    args = args[:1]
            elif func is torch.Tensor.pin_memory:
                map_device(args[1] if len(args) > 1 else kwargs.get("device"))
                return args[0]
            elif func is torch.Tensor.cuda:
                state.reject("Tensor.cuda()")
            elif func is torch.Tensor.to:
                args, kwargs = _route(args, kwargs, 1, "device", map_device)
            elif "device" in kwargs:
                kwargs["device"] = map_device(kwargs["device"])
            return func(*args, **kwargs)

    stack.enter_context(DeviceMode())
    module_to = torch.nn.Module.to

    def to(module, *args, **kwargs):
        args, kwargs = _route(args, kwargs, 0, "device", map_device)
        return module_to(module, *args, **kwargs)

    def tensor_npu(tensor, device=None, non_blocking=False, *, memory_format=torch.preserve_format):
        map_device(device)
        return tensor.to("cpu", non_blocking=non_blocking, memory_format=memory_format)

    def module_npu(module, device=None):
        map_device(device)
        return module_to(module, "cpu")

    stack.enter_context(patch.object(torch.Tensor, state.device, tensor_npu, create=True))
    stack.enter_context(patch.object(torch.nn.Module, state.device, module_npu, create=True))
    if state.target == "ascend":
        stack.enter_context(
            patch.object(torch.nn.Module, "cuda", lambda *a, **kw: state.reject("Module.cuda()"))
        )
    stack.enter_context(patch.object(torch.nn.Module, "to", to))

    def amp_init(original, key, default):
        @functools.wraps(original)
        def init(obj, *args, **kwargs):
            if not args and key not in kwargs and default:
                kwargs[key] = map_device(default)
            args, kwargs = _route(args, kwargs, 0, key, map_device)
            return original(obj, *args, **kwargs)

        return init

    for cls, key, default in (
        (torch.amp.autocast, "device_type", None),
        (torch.amp.GradScaler, "device", "cuda"),
    ):
        stack.enter_context(patch.object(cls, "__init__", amp_init(cls.__init__, key, default)))


_lock = threading.RLock()
_local = threading.local()


@contextmanager
def activate_mock_npu():
    """Install the mock for this execution and restore the prior runtime on every exit."""
    import torch

    with _lock:
        current = getattr(_local, "state", None)
        if current is not None:
            if current.target != "ascend":
                raise ValueError("不能嵌套不同目标的 Mock")
            yield current
            return
        state = MockState()
        with ExitStack() as stack:
            _local.state = state
            stack.callback(delattr, _local, "state")
            npu = _backend(torch, state)
            extension: Any = ModuleType("torch_npu")
            extension.__spec__ = ModuleSpec("torch_npu", loader=None, is_package=True)
            extension.__path__ = []
            extension.npu = npu
            _module_entry(stack, "torch_npu", extension)
            _module_entry(stack, "torch_npu.npu", npu)
            _module_entry(stack, "torch.npu", npu)
            stack.enter_context(patch.object(torch, "npu", npu, create=True))
            watch_retained_calls(torch, state, stack)
            if torch.distributed.is_available():
                install_distributed(torch.distributed, stack, state)
            _routing(torch, stack, state)
            _guard_cuda(torch, stack, state)
            yield state


@contextmanager
def activate_mock_rocm():
    """Route HIP PyTorch's CUDA-compatible public API to CPU tensors."""
    import torch

    # Load the optimizer's lazy imports before substituting device classes.
    import torch._dynamo

    with _lock, ExitStack() as stack:
        current = getattr(_local, "state", None)
        if current is not None:
            if current.target != "rocm":
                raise ValueError("不能嵌套不同目标的 Mock")
            yield current
            return
        state = MockState(target="rocm")
        _local.state = state
        stack.callback(delattr, _local, "state")
        api = _backend(torch, state)

        # A CPU smoke run supports no architecture-specific acceleration.
        def capability(device=None):
            api.device(device)
            return (0, 0)

        api.get_device_capability = capability
        # CPU operations run eagerly, including the optimizer graph-capture probe.
        api.is_current_stream_capturing = lambda: False
        for name, value in vars(api).items():
            if not name.startswith("_") and hasattr(torch.cuda, name):
                stack.enter_context(patch.object(torch.cuda, name, value))
        stack.enter_context(patch.object(torch.version, "hip", "0.0.0"))
        stack.enter_context(patch.object(torch.version, "cuda", None))
        if torch.distributed.is_available():
            install_distributed(torch.distributed, stack, state)
        _routing(torch, stack, state)
        yield state
