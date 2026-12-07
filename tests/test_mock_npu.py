import sys

import pytest
import torch

from npu_port.mock_npu import NPUMigrationError, activate_mock_npu


def test_routes_devices_amp_and_rng_and_restores_on_error():
    orig = (torch.cuda, torch.device, torch.nn.Module.to, torch.amp.GradScaler.__init__)
    present = {k: sys.modules[k] for k in ("torch_npu", "torch.npu") if k in sys.modules}
    with pytest.raises(KeyError):
        with activate_mock_npu() as state:
            import torch_npu
            from torch.npu import current_device

            assert torch_npu.npu is torch.npu and current_device() == 0
            assert torch.npu.is_available() and torch.npu.device_count() == 1
            torch.npu.set_device(0)
            torch.npu.synchronize()
            snapshot = torch.get_rng_state()
            try:
                torch.npu.manual_seed(37)
                first = torch.randn(3)
                torch.npu.manual_seed_all(37)
                assert torch.equal(torch.randn(3), first)
            finally:
                torch.set_rng_state(snapshot)
            t = torch.ones(2, device="npu:0")
            assert isinstance(torch.device("npu"), torch.device)
            assert torch.device("npu") == torch.device("cpu")
            assert torch.device("npu", 0).type == "cpu"
            assert t.to(device="npu").npu().device.type == "cpu"
            assert torch.nn.Linear(2, 1).to("npu").npu().weight.device.type == "cpu"
            with torch.amp.autocast("npu", dtype=torch.bfloat16):
                assert torch.is_autocast_enabled("cpu")
            assert torch.amp.GradScaler("npu").is_enabled()
            with activate_mock_npu() as nested:
                assert nested is state
            raise KeyError("leave")
    assert (torch.cuda, torch.device, torch.nn.Module.to, torch.amp.GradScaler.__init__) == orig
    assert present == {k: sys.modules[k] for k in ("torch_npu", "torch.npu") if k in sys.modules}


@pytest.mark.parametrize(
    "call",
    [
        lambda: torch.cuda.is_available(),
        lambda: torch.cuda.empty_cache(),
        lambda: torch.cuda.amp.autocast(),
        lambda: torch.cuda.random.manual_seed(3),
        lambda: torch.device("cuda:0"),
        lambda: torch.zeros((2,), device="cuda"),
        lambda: torch.tensor([1], device="cuda:0"),
        lambda: torch.ones(1).new_empty(2, device="cuda"),
        lambda: torch.ones(1).cuda(),
        lambda: torch.nn.Module().cuda(),
        lambda: torch.ones(1).to("cuda"),
        lambda: torch.nn.Linear(2, 1, device="cuda"),
        lambda: torch.nn.Linear(2, 1).to(device="cuda:0"),
        lambda: torch.amp.autocast("cuda"),
        lambda: torch.amp.GradScaler("cuda"),
        lambda: torch.Generator(device="cuda:0"),
        lambda: torch.Event(device="cuda"),
        lambda: torch.Stream(device="cuda:0"),
        lambda: torch.distributed.init_process_group("nccl"),
        lambda: torch.distributed.new_group(backend="nccl"),
    ],
)
def test_contract_violations(call):
    with activate_mock_npu() as state:
        with pytest.raises(NPUMigrationError):
            call()
        assert len(state.violations) == 1


def test_mock_single_rank_hccl_lifecycle():
    dist = torch.distributed
    with activate_mock_npu():
        dist.init_process_group(backend="hccl")
        assert dist.is_initialized() and dist.get_rank() == 0 and dist.get_world_size() == 1
        assert dist.get_backend() == "gloo"
        assert dist.new_group([0], backend="hccl") is not None
        dist.barrier()
        dist.destroy_process_group()
        assert not dist.is_initialized()
        with pytest.raises(ValueError):
            dist.init_process_group("hccl", world_size=4)


def test_preexisting_callable_aliases_and_native_factories():
    before = torch.cuda.is_available
    init = torch.distributed.init_process_group
    with activate_mock_npu():
        with pytest.raises(NPUMigrationError):
            before()
        with pytest.raises(NPUMigrationError):
            init(backend="nccl", rank=0, world_size=1)
        init(backend="hccl", rank=0, world_size=1)
        assert torch.distributed.get_world_size() == 1
        torch.distributed.destroy_process_group()
        assert torch.Generator(device="npu").device.type == "cpu"
        assert isinstance(torch.default_generator, torch.Generator)
        assert torch.device(type="npu", index=0) == torch.device("cpu")
        with pytest.raises(ValueError):
            torch.device("npu", 2)
    assert torch.cuda.is_available is before


def test_legacy_profile_rearms_after_caught_violations(monkeypatch):
    import npu_port.mock_npu.contract as contract

    monkeypatch.setattr(contract, "_monitoring", None)
    before = torch.cuda.is_available
    previous = sys.getprofile(), sys.gettrace()
    with activate_mock_npu():
        for _ in range(3):
            with pytest.raises(NPUMigrationError):
                before()
    assert (sys.getprofile(), sys.gettrace()) == previous
