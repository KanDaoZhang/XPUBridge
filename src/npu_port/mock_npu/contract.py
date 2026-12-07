"""Watch Python callables retained by user code before entering the mock."""

import inspect
import sys
from types import FunctionType, ModuleType

_monitoring = getattr(sys, "monitoring", None)


def watch_retained_calls(torch, state, stack):
    cuda = {}
    for module_name, module in tuple(sys.modules.items()):
        if not isinstance(module, ModuleType) or not (
            module_name == "torch.cuda" or module_name.startswith("torch.cuda.")
        ):
            continue
        for name, value in vars(module).items():
            if name.startswith("_") or not isinstance(value, FunctionType):
                continue
            func = inspect.unwrap(value)
            if isinstance(func, FunctionType) and func.__globals__.get("__name__", "").startswith(
                "torch.cuda"
            ):
                cuda[func.__code__] = f"{func.__module__}.{func.__name__}"
    dist = set()
    if torch.distributed.is_available():
        for func in (torch.distributed.init_process_group, torch.distributed.new_group):
            dist.add(inspect.unwrap(func).__code__)

    def check(frame):
        code = frame.f_code
        if code in dist:
            backend = str(frame.f_locals.get("backend", "")).lower()
            if any(p.split(":")[-1] == "nccl" for p in backend.split(",")):
                state.reject("torch.distributed backend=nccl")
        elif code in cuda and frame.f_back:
            caller = frame.f_back.f_globals.get("__name__", "")
            if caller != "torch" and not caller.startswith("torch."):
                state.reject(cuda[code])

    monitoring = _monitoring
    if monitoring is not None:
        for tool_id in (3, 4, 0, 1, 2, 5):
            if monitoring.get_tool(tool_id) is None:
                monitoring.use_tool_id(tool_id, "npu-port")
                stack.callback(monitoring.free_tool_id, tool_id)
                event = monitoring.events.PY_START

                def on_start(code, offset):
                    check(sys._getframe(1))

                monitoring.register_callback(tool_id, event, on_start)
                stack.callback(monitoring.register_callback, tool_id, event, None)
                for code in cuda.keys() | dist:
                    monitoring.set_local_events(tool_id, code, event)
                    stack.callback(monitoring.set_local_events, tool_id, code, 0)
                return
    # CPython 3.10/3.11. Preserve any profiler already installed by the caller.
    previous = sys.getprofile()
    previous_trace = sys.gettrace()

    def profile(frame, event, arg):
        if event == "call":
            check(frame)
        if previous:
            previous(frame, event, arg)

    def rearm(frame, event, arg):
        # CPython clears a profiling hook that raises. A later caught violation
        # must still be observable. The call trace runs before the call profile.
        if event == "call" and sys.getprofile() is None:
            sys.setprofile(profile)
        if previous_trace is None:
            return None
        local_trace = previous_trace(frame, event, arg)
        # Some native tracers re-install themselves when called from Python.
        # Keep their per-frame callback and retain the global call hook.
        if sys.gettrace() is not rearm:
            sys.settrace(rearm)
        return local_trace

    def restore():
        sys.settrace(previous_trace)
        sys.setprofile(previous)

    stack.callback(restore)
    sys.settrace(rearm)
    sys.setprofile(profile)
