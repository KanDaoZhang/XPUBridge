from concurrent.futures import ThreadPoolExecutor

import pytest
import torch

from npu_port.backends import registry
from npu_port.scanner.py_scanner import scan_python_source


@pytest.mark.parametrize("target", ["ascend", "rocm"])
def test_exllamav2_stream_selection_restores_after_error(target):
    engine = registry.get(target)
    rules = engine.rulebook()
    source = b"""import torch as pt
def select(stream):
    pt.cuda.set_stream(stream)
    return pt.cuda.current_stream()
"""
    patched = engine.transform(source, "attn.py", rules)
    assert engine.transform(patched, "attn.py", rules) == patched
    with engine.mock():
        scope = {}
        exec(patched, scope)
        api = torch.npu if target == "ascend" else torch.cuda
        first, nested = api.Stream(), api.Stream()
        assert scope["select"](first) is first
        with pytest.raises(RuntimeError, match="interrupt"):
            with api.stream(nested):
                assert api.current_stream() is nested
                raise RuntimeError("interrupt")
        assert api.current_stream() is first
        with ThreadPoolExecutor(1) as pool:
            assert pool.submit(api.current_stream).result() is api.default_stream()


@pytest.mark.parametrize("target", ["ascend", "rocm"])
def test_autoawq_device_context_keeps_index(target):
    engine = registry.get(target)
    rules = engine.rulebook()
    source = b"""import torch as t
def select(index):
    with t.cuda.device(f'cuda:{index}'):
        return t.cuda.current_device()
"""
    patched = engine.transform(source, "gemm.py", rules)
    assert engine.transform(patched, "gemm.py", rules) == patched
    expected = b"t.npu.device(f'npu:{index}')" if target == "ascend" else b"t.cuda.device(f'cuda:{index}')"
    assert expected in patched
    with engine.mock():
        scope = {}
        exec(patched, scope)
        assert scope["select"](0) == 0
        with pytest.raises(ValueError):
            scope["select"](1)


def test_torchtitan_sm_guard_preserves_short_circuit_and_unrelated_checks():
    engine = registry.get("ascend")
    rules = engine.rulebook()
    source = b"""import torch as t
def eligible(index):
    return t.cuda.is_available() and t.cuda.get_device_capability(index()) >= (8, 0)
def ordinary(probe):
    return t.cuda.is_available() and probe() >= (8, 0)
"""
    patched = engine.transform(source, "utils.py", rules)
    assert engine.transform(patched, "utils.py", rules) == patched
    assert [h.rule_id for h in scan_python_source(patched, "utils.py", rules)] == ["custom.cuda_capability"]
    with engine.mock():
        scope = {}
        exec(patched, scope)
        assert scope["eligible"](lambda: pytest.fail("SM probe ran on Ascend")) is False
        assert scope["ordinary"](lambda: (8, 0)) is True
