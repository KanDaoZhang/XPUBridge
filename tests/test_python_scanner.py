import pytest


def test_aliases_locations_and_shadowing(scan_source):
    hits = scan_source(
        """
        import torch.cuda as tc
        from torch.cuda import empty_cache as clear
        tc.synchronize()
        clear()
        def train(tc, clear):
            tc.synchronize()
            clear()
        # tc.empty_cache() and clear() are also in a string
        msg = 'tc.empty_cache()'
    """,
        "train.py",
    )
    assert [(f.rule_id, f.line, f.column, f.snippet) for f in hits] == [
        ("import.cuda", 1, 8, "import torch.cuda as tc"),
        ("import.cuda", 2, 6, "from torch.cuda import empty_cache as clear"),
        ("cuda.synchronize", 3, 1, "tc.synchronize()"),
        ("cuda.empty_cache", 4, 1, "clear()"),
    ]
    assert all(f.path == "train.py" and f.level == "L1" and f.suggestion for f in hits)
    assert hits[-1].replacement == "torch.npu.empty_cache"


def test_torch_alias_reference_and_nested_import(scan_source):
    hits = scan_source("""
        import torch as pt
        stream_factory = pt.cuda.Stream
        def train():
            from torch import cuda as local
            local.manual_seed_all(42)
        def other(local):
            local.manual_seed_all(42)
        class Homemade:
            def run(self, pt):
                pt.cuda.empty_cache()
    """)
    assert [(f.rule_id, f.line) for f in hits] == [
        ("cuda.stream", 2),
        ("import.cuda", 4),
        ("cuda.manual_seed_all", 5),
    ]


def test_ambiguous_import_and_rebinding(scan_source):
    hits = scan_source("""
        if use_cuda:
            import torch.cuda as device
        else:
            import other_backend as device
        device.empty_cache()
        import torch as pt
        pt = object()
        pt.cuda.synchronize()
    """)
    assert [f.rule_id for f in hits] == ["import.cuda"]


def test_backend_arguments_only_and_multiline_evidence(scan_source):
    hits = scan_source("""
        import torch.distributed as dist
        from torch.distributed import new_group as group
        dist.init_process_group(
            backend="nccl",
        )
        dist.init_process_group('nc' 'cl')
        group([0, 1], None, "nccl")
        group("nccl")
        group(backend="gloo")
        dist.init_process_group("gloo", init_method="nccl")
        group(*args, "nccl")
        group(backend=backend)
        print("nccl")
    """)
    assert [(f.rule_id, f.line) for f in hits] == [
        ("dist.init_nccl", 4),
        ("dist.init_nccl", 6),
        ("dist.group_nccl", 7),
    ]
    assert hits[0].column == 13
    assert hits[0].snippet == 'dist.init_process_group(\n    backend="nccl",\n)'
    assert all(f.replacement == "'hccl'" for f in hits)


def test_loop_boundaries(scan_source):
    hits = scan_source("""
        def worker(x, xs):
            x.item()
            for a in range(x.item()):
                a.item()
                def later():
                    x.item()
                fn = lambda: x.item()
            else:
                x.item()
            while x.item():
                x.item()
            values = [v.item() for v in xs if v.item()]
            once = [v for v in range(x.item())]
            nested = [w for v in xs for w in range(v.item())]
    """)
    assert [(f.rule_id, f.line) for f in hits] == [
        ("perf.loop_item", line) for line in (4, 10, 11, 12, 12, 14)
    ]


def test_nccl_backend_constant(scan_source):
    hits = scan_source("""
        from torch.distributed import Backend as B, init_process_group as init
        init(backend=B.NCCL)
        init(backend=B.GLOO)
    """)
    (hit,) = hits
    assert (hit.rule_id, hit.line, hit.snippet, hit.replacement) == (
        "dist.backend_nccl",
        2,
        "B.NCCL",
        "'hccl'",
    )


@pytest.mark.parametrize(
    "statement, expected",
    [
        ("t.nonzero(x)", "perf.nonzero"),
        ("x.nonzero()", "perf.nonzero"),
        ("t.randn(2).nonzero()", "perf.nonzero"),
        ("t.unique(x)", "perf.unique"),
        ("x.unique()", "perf.unique"),
        ("t.float64", "perf.float64"),
        ("t.double", "perf.float64"),
        ("x.double()", "perf.double_cast"),
        ("DataLoader(x, pin_memory=True)", "perf.loader_pin_memory"),
        ("DataLoader(x, 1, False, None, None, 0, None, True)", "perf.loader_pin_memory"),
        ("x.pin_memory()", "perf.manual_pin"),
        ("for v in x: v.tolist()", "perf.loop_tolist"),
        ("for v in x: v.cpu()", "perf.loop_cpu"),
        ("x.masked_select(x)", "perf.masked_select"),
        ("for v in x: t.cat((x, v))", "perf.loop_cat"),
        ("t.linalg.svd(x)", "perf.svd"),
        ("DataLoader(x, pin_memory=False)", None),
        ("DataLoader(x, pin_memory=flag)", None),
        ("np.nonzero(x)", None),
        ("np.array(x).nonzero()", None),
        ("other_obj.items()", None),
        ("other_fn(pin_memory=True)", None),
        ("for row in x: table.item(row, 0)", None),
        ("x.cpu()", None),
        ("t.cat((x, x))", None),
    ],
)
def test_performance_patterns(scan_source, statement, expected):
    hits = scan_source(
        "import torch as t\nimport numpy as np\nfrom torch.utils.data import DataLoader\n" + statement
    )
    assert [f.rule_id for f in hits] == ([expected] if expected else [])
    assert all(f.level == "L2" and not f.auto_fixable for f in hits)


@pytest.mark.parametrize(
    "api",
    [
        "is_available",
        "is_initialized",
        "device_count",
        "current_device",
        "set_device",
        "get_device_name",
        "synchronize",
        "empty_cache",
        "memory_allocated",
        "max_memory_allocated",
        "memory_reserved",
        "max_memory_reserved",
        "reset_peak_memory_stats",
        "memory_stats",
        "current_stream",
        "default_stream",
        "stream",
        "Stream",
        "Event",
        "manual_seed",
        "manual_seed_all",
        "get_rng_state",
        "set_rng_state",
    ],
)
def test_cuda_symbol_mappings(scan_source, api):
    import_hit, hit = scan_source(f"import torch.cuda as gpu\nreference = gpu.{api}")
    assert import_hit.fix_mode == "rewrite_import"
    assert (hit.pattern, hit.replacement) == (f"torch.cuda.{api}", f"torch.npu.{api}")


def test_both_amp_interfaces(scan_source):
    hits = scan_source("""
        import torch as t
        from torch.cuda.amp import autocast as cast, GradScaler as Scale
        with cast():
            scaler = Scale()
        with t.autocast(device_type="cuda"):
            t.amp.GradScaler("cuda")
        with t.amp.autocast("cpu"):
            pass
    """)
    assert [f.rule_id for f in hits] == [
        "import.cuda_amp",
        "amp.cuda_autocast",
        "amp.cuda_scaler",
        "amp.autocast_device",
        "amp.scaler_device",
    ]


def test_custom_deps_submodules_relative_imports_and_decorators(scan_source):
    hits = scan_source("""
        import xformers.ops as xo, flash_attn as fa
        from flash_attn.layers import attention, helpers
        from triton import jit as compile_kernel
        from torch.utils import cpp_extension as ext
        from . import flash_attn
        from flash_attn_extra import foo
        @compile_kernel
        def fuse(x): pass
        @compile_kernel()
        def fuse2(x): pass
        ext.CUDAExtension("x", ["x.cu"])
    """)
    assert [(f.rule_id, f.line) for f in hits] == [
        ("custom.xformers", 1),
        ("custom.flash_attn", 1),
        ("custom.flash_attn", 2),
        ("custom.cpp_extension", 4),
        ("custom.triton_jit", 7),
        ("custom.triton_jit", 9),
    ]
