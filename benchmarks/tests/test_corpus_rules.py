import torch

from npu_port.backends import registry
from npu_port.scanner.py_scanner import scan_python_source


def test_capability_guard_and_unconditional_availability():
    code = b"""import torch as t
def eligible(major):
    return t.cuda.is_available() and t.cuda.get_device_capability()[0] >= major
def available():
    return t.cuda.is_available()
"""
    ascend = registry.get("ascend")
    rules = ascend.rulebook()
    hits = scan_python_source(code, "net.py", rules)
    assert {f.rule_id for f in hits} == {"cuda.sm_guard", "cuda.is_available", "custom.cuda_capability"}
    out = ascend.transform(code, "net.py", rules)
    assert b"return False and" in out and b"return t.npu.is_available()" in out
    assert ascend.transform(out, "net.py", rules) == out
    with ascend.mock():
        scope = {}
        exec(out, scope)
        assert not scope["eligible"](1) and scope["available"]()
    rocm = registry.get("rocm")
    assert rocm.transform(code, "net.py", rocm.rulebook()) == code
    with rocm.mock():
        assert torch.cuda.get_device_capability(0) == (0, 0)


def test_device_context_and_current_stream():
    ascend = registry.get("ascend")
    rules = ascend.rulebook()
    code = b"""import torch
with torch.cuda.device('cuda:0'):
    s = torch.cuda.Stream()
    torch.cuda.set_stream(s)
    selected = torch.cuda.current_stream()
"""
    out = ascend.transform(code, "net.py", rules)
    assert b"torch.npu.device('npu:0')" in out and b"torch.npu.set_stream(s)" in out
    assert ascend.transform(out, "net.py", rules) == out
    original = torch.cpu.current_stream()
    with ascend.mock():
        scope = {}
        exec(out, scope)
        assert scope["selected"] is scope["s"]
        assert torch.npu.default_stream() is original
        with torch.npu.stream(torch.npu.Stream()):
            nested = torch.npu.Stream()
            torch.npu.set_stream(nested)
            assert torch.npu.current_stream() is nested
        assert torch.npu.current_stream() is scope["s"]
    assert torch.cpu.current_stream() is original
