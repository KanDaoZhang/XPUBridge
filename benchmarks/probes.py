"""One offline component step on the actual migrated file in a fresh interpreter."""

import hashlib
import importlib.util
import json
import sys
import traceback
from pathlib import Path
from types import SimpleNamespace as Config

import torch

from npu_port.backends import registry

CASES = {}


def case(name, file, symbol, shape, *, module="bench_component", source_root="."):
    def register(fn):
        CASES[name] = (file, symbol, shape, module, source_root, fn)
        return fn

    return register


@case("nanoGPT", "model.py", "GPT", (1, 1, 16))
def nanogpt(m, x, device):
    cfg = m.GPTConfig(block_size=4, vocab_size=16, n_layer=1, n_head=2, n_embd=8)
    return m.GPT(cfg).eval()(torch.tensor([[1, 2, 3]], device=device))[0]


@case("LitGPT", "litgpt/model.py", "RMSNorm", (2, 3, 8))
def litgpt(m, x, device):
    return m.RMSNorm(8)(x)


@case("Torchtitan", "torchtitan/models/attention.py", "ScaledDotProductAttention", (2, 1, 3, 8))
def titan(m, x, device):
    q = x.unsqueeze(1)
    return m.ScaledDotProductAttention("causal")(q, q, q)


@case(
    "LLaMA-Factory",
    "src/llamafactory/model/model_utils/visual.py",
    "LlavaMultiModalProjectorForYiVLForVLLM",
    (2, 3, 4),
    module="llamafactory.model.model_utils.visual",
    source_root="src",
)
def factory(m, x, device):
    return m.LlavaMultiModalProjectorForYiVLForVLLM(8, 4, "gelu")(x)


@case("PEFT", "src/peft/tuners/prefix_tuning/model.py", "PrefixEncoder", (1, 3, 16))
def peft(m, x, device):
    cfg = Config(
        prefix_projection=True,
        token_dim=8,
        num_layers=1,
        encoder_hidden_size=4,
        num_virtual_tokens=3,
        inference_mode=False,
    )
    return m.PrefixEncoder(cfg)(torch.arange(3, device=device)[None, :])


@case("Unsloth", "unsloth/models/diffusion_loss.py", "chunked_cross_entropy", ())
def unsloth(m, x, device):
    targets = torch.tensor([[1, 2, 3], [0, 4, 7]], device=device)
    return m.chunked_cross_entropy(x, targets)[0]


@case(
    "diffusers",
    "src/diffusers/pipelines/ddpm/pipeline_ddpm.py",
    "DDPMPipeline",
    (1, 8, 8, 3),
    module="diffusers.pipelines.ddpm.pipeline_ddpm",
)
def diffusers(m, x, device):
    from diffusers import DDPMScheduler, UNet2DModel

    unet = UNet2DModel(
        sample_size=8,
        in_channels=3,
        out_channels=3,
        layers_per_block=1,
        block_out_channels=(8,),
        down_block_types=("DownBlock2D",),
        up_block_types=("UpBlock2D",),
        norm_num_groups=4,
    )
    pipe = m.DDPMPipeline(unet.eval(), DDPMScheduler(num_train_timesteps=4))
    return torch.from_numpy(pipe(num_inference_steps=1, output_type="np").images)


@case("generative-models", "sgm/modules/diffusionmodules/util.py", "timestep_embedding", (2, 8))
def generative(m, x, device):
    return m.timestep_embedding(torch.arange(2, device=device), 8)


@case("DiT", "models.py", "DiTBlock", (2, 3, 8))
def dit(m, x, device):
    return m.DiTBlock(8, 2)(x, x[:, 0])


@case("ControlNet", "ldm/models/diffusion/sampling_util.py", "norm_thresholding", (2, 3, 8))
def control(m, x, device):
    return m.norm_thresholding(x, 0.5)


@case("ComfyUI", "comfy_extras/nodes_align_your_steps.py", "AlignYourStepsScheduler.get_sigmas", (2,))
def comfy(m, x, device):
    return m.AlignYourStepsScheduler().get_sigmas("SDXL", 1, 1.0)[0]


@case("PixArt-alpha", "diffusion/model/dpm_solver.py", "NoiseScheduleVP.marginal_std", (2,))
def pixart(m, x, device):
    return m.NoiseScheduleVP(schedule="linear").marginal_std(torch.tensor([0.25, 0.5], device=device))


@case("BLIP", "models/vit.py", "Attention", (2, 3, 8))
def blip(m, x, device):
    return m.Attention(8, num_heads=2)(x)


@case("LLaVA", "llava/model/multimodal_projector/builder.py", "SimpleResBlock", (2, 3, 8))
def llava(m, x, device):
    return m.SimpleResBlock(8)(x)


@case("Qwen2-VL", "qwen-vl-utils/src/qwen_vl_utils/vision_process.py", "fetch_video", (2, 3, 56, 56))
def qwen(m, x, device):
    from PIL import Image

    frames = [Image.new("RGB", (56, 56), color) for color in ("red", "blue")]
    return m.fetch_video({"video": frames, "resized_height": 56, "resized_width": 56})


@case("Segment-Anything", "segment_anything/modeling/common.py", "MLPBlock", (2, 3, 8))
def sam(m, x, device):
    return m.MLPBlock(8, 16)(x)


@case(
    "GroundingDINO", "groundingdino/models/GroundingDINO/fuse_modules.py", "BiMultiHeadAttention", (2, 3, 8)
)
def grounding(m, x, device):
    return m.BiMultiHeadAttention(8, 8, 8, 2, dropout=0.0)(x, x)[0]


@case("DINOv2", "dinov2/layers/attention.py", "Attention", (2, 3, 8))
def dino(m, x, device):
    return m.Attention(8, num_heads=2)(x)


@case("vLLM", "vllm/model_executor/layers/fused_moe/moe_torch_iterative.py", "fused_moe", (2, 3, 8))
def vllm(m, x, device):
    return m.fused_moe(
        x,
        torch.randn(2, 8, 8, device=device),
        torch.randn(2, 8, 4, device=device),
        torch.randn(2, 3, 2, device=device),
        topk=1,
        renormalize=True,
    )


@case(
    "SGLang",
    "python/sglang/srt/sampling/penaltylib/frequency_penalty.py",
    "BatchedFrequencyPenalizer.apply",
    (2, 8),
    source_root="python",
)
def sglang(m, x, device):
    requests = [Config(sampling_params=Config(frequency_penalty=0.5)) for _ in range(2)]
    penalty = m.BatchedFrequencyPenalizer(Config(reqs=lambda: requests, device=device, vocab_size=8))
    penalty.prepare()
    penalty.cumulate_output_tokens(torch.tensor([1, 2], device=device))
    scores = x[:, 0].clone()
    penalty.apply(scores)
    expected = x[:, 0].clone()
    expected[0, 1] -= 0.5
    expected[1, 2] -= 0.5
    torch.testing.assert_close(scores, expected)
    return scores


@case("AutoAWQ", "awq/modules/act.py", "ScaledActivation", (2, 3, 8))
def awq(m, x, device):
    return m.ScaledActivation(torch.nn.GELU(), torch.ones(8, device=device))(x)


@case("AutoGPTQ", "auto_gptq/quantization/quantizer.py", "quantize", (2, 3, 8))
def gptq(m, x, device):
    return m.quantize(x, 0.25, 8, 15)


@case("ExLlamaV2", "exllamav2/rope.py", "get_rope_params_default", (4,))
def exllama(m, x, device):
    cfg = Config(head_dim=8, partial_rotary_factor=1.0, scale_alpha_value=1.0)
    return m.get_rope_params_default(device, cfg, 10000.0)[0]


@case("MLC-LLM", "python/mlc_llm/model/model_utils.py", "index_last_token", (2, 1, 8))
def mlc(m, x, device):
    from tvm.relax.frontend import nn

    class LastToken(nn.Module):
        def forward(self, x):
            return m.index_last_token(x)

    model = LastToken().jit({"forward": {"x": nn.spec.Tensor([2, 3, 8], "float32")}})
    out = model["forward"](x)
    torch.testing.assert_close(out, x[:, -1:])
    return out


@case("CleanRL", "cleanrl/ppo.py", "Agent.get_value", (2, 1))
def cleanrl(m, x, device):
    env = Config(single_observation_space=Config(shape=(8,)), single_action_space=Config(n=2))
    return m.Agent(env).get_value(x[:, 0])


@case("Stable-Baselines3", "stable_baselines3/common/torch_layers.py", "MlpExtractor", (2, 4))
def sb3(m, x, device):
    return m.MlpExtractor(8, [4], torch.nn.ReLU, device=device)(x[:, 0])[0]


@case("OpenFold", "openfold/model/dropout.py", "DropoutRowwise", (2, 3, 8))
def openfold(m, x, device):
    return m.DropoutRowwise(0.25).train()(x)


@case("PyTorch-Geometric", "examples/multi_gpu/distributed_sampling.py", "SAGE", (6, 2))
def pyg(m, x, device):
    edges = torch.tensor([[0, 1, 2, 3, 4, 5], [1, 2, 3, 4, 5, 0]], device=device)
    return m.SAGE(8, 4, 2).eval()(x.reshape(6, 8), edges)


@case("Fairseq2", "src/fairseq2/nn/functional.py", "nll_loss", ())
def fairseq(m, x, device):
    return m.nll_loss(x.log_softmax(-1), torch.zeros(2, 3, dtype=torch.long, device=device), pad_idx=None)


@case(
    "Timm",
    "timm/models/vision_transformer.py",
    "Attention",
    (2, 3, 8),
    module="timm.models.vision_transformer",
)
def timm(m, x, device):
    return m.Attention(8, num_heads=2)(x)


def import_source(path, module):
    spec = importlib.util.spec_from_file_location(module, path)
    component = importlib.util.module_from_spec(spec)
    sys.modules[module] = component
    spec.loader.exec_module(component)
    return component


def run(name, backend, root):
    file, symbol, shape, module, source_root, forward = CASES[name]
    path = root / file
    result = {"file": file, "entry": symbol, "stage": "setup", "imported": False}
    try:
        result["source_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        torch.set_num_threads(1)
        torch.manual_seed(42)
        importlib.import_module("torch._dynamo")  # Initialize PyTorch's internal device registry.
        # Third-party packages may construct CUDA device defaults at import time.
        # The measured import below always executes the complete migrated source file.
        preload = {
            "DiT": ("timm",),
            "BLIP": ("timm", "fairscale"),
            "GroundingDINO": ("timm",),
            "Timm": ("timm",),
            "MLC-LLM": ("tvm.relax.frontend.nn",),
        }.get(name, ())
        for package in preload:
            importlib.import_module(package)
        result["preloaded"] = list(preload)

        sys.path.insert(0, str(root / source_root))
        with registry.get(backend).mock() as state, torch.no_grad():
            result["stage"] = "import"
            if name == "Stable-Baselines3":
                # Its wheel provides the package framework. Use the migrated helper for device selection.
                importlib.import_module("stable_baselines3")
                helper = "stable_baselines3/common/utils.py"
                import_source(root / helper, "stable_baselines3.common.utils")
                result["dependencies"] = {helper: hashlib.sha256((root / helper).read_bytes()).hexdigest()}
            component = import_source(path, module)
            result.update(imported=True, stage="forward")
            x = torch.randn(2, 3, 8, device=state.device)
            output = forward(component, x, state.device)
            if not isinstance(output, torch.Tensor) or tuple(output.shape) != shape:
                raise ValueError(
                    f"expected tensor shape {shape}, got {getattr(output, 'shape', type(output))}"
                )
            if not torch.isfinite(output).all().item() or state.violations:
                raise ValueError(f"nonfinite result or rejected calls: {state.violations}")
            result.update(status="pass", shape=list(output.shape), sum=output.double().sum().item())
    except Exception as exc:
        traceback.print_exc()
        result.update(status="fail", error=f"{type(exc).__name__}: {exc}")
    print("BENCH_PROBE " + json.dumps(result, allow_nan=False))
    return int(result["status"] != "pass")


if __name__ == "__main__":
    raise SystemExit(run(sys.argv[1], sys.argv[2], Path(sys.argv[3]).resolve()))
