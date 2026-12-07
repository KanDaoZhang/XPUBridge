"""Single-rank process group emulation without sockets or rendezvous."""

import inspect
from unittest.mock import patch


def _entry(public):
    # c10d's public logger delegates through __wrapped__. Retained aliases of
    # that logger must route through the same mock as a fresh attribute lookup.
    wrapped = getattr(public, "__wrapped__", None)
    for cell in getattr(public, "__closure__", ()) or ():
        if wrapped is not None and cell.cell_contents is wrapped:
            return wrapped, cell
    return public, None


def install(dist, stack, state):
    init, init_cell = _entry(dist.init_process_group)
    make_group, group_cell = _entry(dist.new_group)
    group = object()
    active = False

    public_backend = "nccl" if state.target == "rocm" else "hccl"

    def backend(value):
        if value is None:
            return None
        names = str(value).lower()
        parts = [p.split(":")[-1] for p in names.split(",")]
        for item in parts:
            if item in {"nccl", "hccl", "rccl"} and item != public_backend:
                state.reject(f"torch.distributed backend={item}")
        return public_backend if public_backend in parts else names

    def init_process_group(*args, **kwargs):
        nonlocal active
        params = inspect.signature(init).bind_partial(*args, **kwargs).arguments
        if backend(params.get("backend")) != public_backend:
            return init(*args, **kwargs)
        if active or dist.is_initialized():
            raise RuntimeError("process group is already initialized")
        if params.get("rank", -1) not in (-1, 0) or params.get("world_size", -1) not in (-1, 1):
            raise ValueError(f"Mock {public_backend} supports rank=0 and world_size=1")
        active = True

    def new_group(*args, **kwargs):
        params = inspect.signature(make_group).bind_partial(*args, **kwargs).arguments
        selected = backend(params.get("backend"))
        if active and selected in (None, public_backend, "gloo"):
            if params.get("ranks") is not None and list(params["ranks"]) != [0]:
                raise ValueError(f"Mock {public_backend} supports only rank 0")
            return group
        return make_group(*args, **kwargs)

    destroy = dist.destroy_process_group

    def destroy_process_group(group=None):
        nonlocal active
        if active:
            if group is None:
                active = False
            return
        return destroy(group)

    def when_active(original, result):
        def call(*args, **kwargs):
            return result if active else original(*args, **kwargs)

        return call

    replacements = {
        "init_process_group": init_process_group,
        "new_group": new_group,
        "destroy_process_group": destroy_process_group,
    }
    for cell, replacement in ((init_cell, init_process_group), (group_cell, new_group)):
        if cell is not None:
            stack.callback(setattr, cell, "cell_contents", cell.cell_contents)
            cell.cell_contents = replacement
    for name, result in (
        ("is_initialized", True),
        ("get_rank", 0),
        ("get_world_size", 1),
        ("get_backend", "nccl" if state.target == "rocm" else "gloo"),
        ("barrier", None),
    ):
        replacements[name] = when_active(getattr(dist, name), result)
    for name, value in replacements.items():
        original = getattr(dist, name)
        stack.enter_context(patch.object(dist, name, value))
        if getattr(dist.distributed_c10d, name, None) is original:
            stack.enter_context(patch.object(dist.distributed_c10d, name, value))
