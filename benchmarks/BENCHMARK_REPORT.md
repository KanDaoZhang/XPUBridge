# PyTorch 跨仓库迁移评测

30 个固定提交，5 个赛道。使用 4 个工作进程，总耗时 353.1 秒。运行始于 2026-12-07T17:07:06.007898+00:00。

Windows-11-10.0.26300-SP0 · Python 3.13.5 · PyTorch 2.15.0 · LibCST 1.9.0

箭头表示迁移前后。L1 和 L2 比率均为诊断数的净减少量除以原始数量。L1 宏平均只纳入有原始 L1 的完整扫描，L2 汇总按原始命中数加权，空分母记为 —。性能风险为静态审计命中数。AST 分母包括选区内的全部 Python 文件。每个后端均从同一 Git 原件独立迁移，按文件字节比较二次执行结果。Mock 在 CPU 上导入表中指定的迁移文件，以小规模输入运行对应组件，检查输出形状和有限值。覆盖范围限于列出的组件，端到端运行和真卡性能需单独验证。

## 总体结果

| 后端 | 完整扫描 | L1 宏平均 | 有 L1 的仓库 | L2 修复率 | AST 文件 | 幂等仓库 | Mock 通过 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Ascend | 30/30 | 100.00% | 18 | 4.92% | 205/205 | 30/30 | 30/30 |
| ROCm | 30/30 | 100.00% | 5 | 5.17% | 205/205 | 30/30 | 30/30 |

## 分赛道统计

| 赛道 | 后端 | 完整扫描 | 源码行 | L1 宏平均 | 有 L1 的仓库 | L2 修复率 | AST 文件 | 幂等仓库 | Mock 通过 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| LLM 训练与微调 | Ascend | 6/6 | 25726 | 100.00% | 6 | 3.12% | 48/48 | 6/6 | 6/6 |
| LLM 训练与微调 | ROCm | 6/6 | 25726 | 100.00% | 1 | 3.85% | 48/48 | 6/6 | 6/6 |
| Diffusion 与视觉生成 | Ascend | 6/6 | 12862 | 100.00% | 3 | 6.90% | 42/42 | 6/6 | 6/6 |
| Diffusion 与视觉生成 | ROCm | 6/6 | 12862 | 100.00% | 3 | 6.90% | 42/42 | 6/6 | 6/6 |
| 多模态与视觉理解 | Ascend | 6/6 | 8255 | 100.00% | 1 | 10.00% | 36/36 | 6/6 | 6/6 |
| 多模态与视觉理解 | ROCm | 6/6 | 8255 | — | 0 | 10.00% | 36/36 | 6/6 | 6/6 |
| 推理引擎与量化 | Ascend | 6/6 | 9480 | 100.00% | 4 | 0.00% | 43/43 | 6/6 | 6/6 |
| 推理引擎与量化 | ROCm | 6/6 | 9480 | — | 0 | 0.00% | 43/43 | 6/6 | 6/6 |
| 科学计算与强化学习 | Ascend | 6/6 | 13572 | 100.00% | 4 | 2.50% | 36/36 | 6/6 | 6/6 |
| 科学计算与强化学习 | ROCm | 6/6 | 13572 | 100.00% | 1 | 2.50% | 36/36 | 6/6 | 6/6 |

## 逐仓库结果

| 仓库 | 提交 | 后端 | 源码行 | L1 | L2 | L3 | L1 清零率 | L2 修复率 | 性能风险 | AST | 二次差异文件 | 静态秒 | Mock |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| nanoGPT | 3adf61e154 | Ascend | 666 | 11 → 0 | 7 → 6 | 0 → 0 | 100.00% | 14.29% | 3 → 2 | 2/2 | 0 | 7.3 | 通过 |
| nanoGPT | 3adf61e154 | ROCm | 666 | 1 → 0 | 5 → 4 | 0 → 0 | 100.00% | 20.00% | 3 → 2 | 2/2 | 0 | 7.5 | 通过 |
| LitGPT | c50b574624 | Ascend | 5042 | 5 → 0 | 6 → 6 | 0 → 0 | 100.00% | 0.00% | 3 → 3 | 4/4 | 0 | 16.6 | 通过 |
| LitGPT | c50b574624 | ROCm | 5042 | 0 → 0 | 5 → 5 | 0 → 0 | — | 0.00% | 3 → 3 | 4/4 | 0 | 7.5 | 通过 |
| Torchtitan | f7084fc785 | Ascend | 940 | 2 → 0 | 0 → 0 | 1 → 1 | 100.00% | — | 1 → 1 | 5/5 | 0 | 2.7 | 通过 |
| Torchtitan | f7084fc785 | ROCm | 940 | 0 → 0 | 0 → 0 | 1 → 1 | — | — | 1 → 1 | 5/5 | 0 | 1.3 | 通过 |
| LLaMA-Factory | ca75f1edf3 | Ascend | 5441 | 1 → 0 | 4 → 4 | 0 → 0 | 100.00% | 0.00% | 1 → 1 | 19/19 | 0 | 14.5 | 通过 |
| LLaMA-Factory | ca75f1edf3 | ROCm | 5441 | 0 → 0 | 4 → 4 | 0 → 0 | — | 0.00% | 1 → 1 | 19/19 | 0 | 7.5 | 通过 |
| PEFT | de88c70306 | Ascend | 5631 | 1 → 0 | 7 → 7 | 0 → 0 | 100.00% | 0.00% | 0 → 0 | 15/15 | 0 | 22.4 | 通过 |
| PEFT | de88c70306 | ROCm | 5631 | 0 → 0 | 7 → 7 | 0 → 0 | — | 0.00% | 0 → 0 | 15/15 | 0 | 11.6 | 通过 |
| Unsloth | 923e2ed5f3 | Ascend | 8006 | 12 → 0 | 8 → 8 | 15 → 15 | 100.00% | 0.00% | 1 → 1 | 3/3 | 0 | 44.9 | 通过 |
| Unsloth | 923e2ed5f3 | ROCm | 8006 | 0 → 0 | 5 → 5 | 15 → 15 | — | 0.00% | 1 → 1 | 3/3 | 0 | 14.5 | 通过 |
| diffusers | 560fb5f4d6 | Ascend | 576 | 0 → 0 | 4 → 4 | 0 → 0 | — | 0.00% | 0 → 0 | 6/6 | 0 | 0.8 | 通过 |
| diffusers | 560fb5f4d6 | ROCm | 576 | 0 → 0 | 4 → 4 | 0 → 0 | — | 0.00% | 0 → 0 | 6/6 | 0 | 0.7 | 通过 |
| generative-models | e8cd657656 | Ascend | 4331 | 3 → 0 | 3 → 3 | 2 → 2 | 100.00% | 0.00% | 2 → 2 | 16/16 | 0 | 16.9 | 通过 |
| generative-models | e8cd657656 | ROCm | 4331 | 2 → 0 | 3 → 3 | 2 → 2 | 100.00% | 0.00% | 2 → 2 | 16/16 | 0 | 15.8 | 通过 |
| DiT | ed81ce2229 | Ascend | 1243 | 0 → 0 | 0 → 0 | 0 → 0 | — | — | 0 → 0 | 2/2 | 0 | 2.0 | 通过 |
| DiT | ed81ce2229 | ROCm | 1243 | 0 → 0 | 0 → 0 | 0 → 0 | — | — | 0 → 0 | 2/2 | 0 | 2.1 | 通过 |
| ControlNet | ed85cd1e25 | Ascend | 1259 | 7 → 0 | 10 → 10 | 0 → 0 | 100.00% | 0.00% | 2 → 2 | 7/7 | 0 | 8.2 | 通过 |
| ControlNet | ed85cd1e25 | ROCm | 1259 | 1 → 0 | 10 → 10 | 0 → 0 | 100.00% | 0.00% | 2 → 2 | 7/7 | 0 | 5.5 | 通过 |
| ComfyUI | 9aac21f894 | Ascend | 2922 | 0 → 0 | 4 → 4 | 0 → 0 | — | 0.00% | 1 → 1 | 4/4 | 0 | 5.9 | 通过 |
| ComfyUI | 9aac21f894 | ROCm | 2922 | 0 → 0 | 4 → 4 | 0 → 0 | — | 0.00% | 1 → 1 | 4/4 | 0 | 6.1 | 通过 |
| PixArt-alpha | cac2fd3b45 | Ascend | 2531 | 4 → 0 | 8 → 6 | 1 → 1 | 100.00% | 25.00% | 5 → 3 | 7/7 | 0 | 25.0 | 通过 |
| PixArt-alpha | cac2fd3b45 | ROCm | 2531 | 1 → 0 | 8 → 6 | 1 → 1 | 100.00% | 25.00% | 5 → 3 | 7/7 | 0 | 24.4 | 通过 |
| BLIP | 056a169437 | Ascend | 3364 | 0 → 0 | 9 → 8 | 0 → 0 | — | 11.11% | 8 → 7 | 10/10 | 0 | 18.6 | 通过 |
| BLIP | 056a169437 | ROCm | 3364 | 0 → 0 | 9 → 8 | 0 → 0 | — | 11.11% | 8 → 7 | 10/10 | 0 | 18.2 | 通过 |
| LLaVA | c121f0432d | Ascend | 419 | 0 → 0 | 10 → 10 | 0 → 0 | — | 0.00% | 0 → 0 | 2/2 | 0 | 0.9 | 通过 |
| LLaVA | c121f0432d | ROCm | 419 | 0 → 0 | 10 → 10 | 0 → 0 | — | 0.00% | 0 → 0 | 2/2 | 0 | 1.1 | 通过 |
| Qwen2-VL | 96588727e4 | Ascend | 931 | 2 → 0 | 0 → 0 | 0 → 0 | 100.00% | — | 0 → 0 | 3/3 | 0 | 4.1 | 通过 |
| Qwen2-VL | 96588727e4 | ROCm | 931 | 0 → 0 | 0 → 0 | 0 → 0 | — | — | 0 → 0 | 3/3 | 0 | 1.6 | 通过 |
| Segment-Anything | dca509fe79 | Ascend | 1253 | 0 → 0 | 0 → 0 | 0 → 0 | — | — | 2 → 2 | 7/7 | 0 | 2.0 | 通过 |
| Segment-Anything | dca509fe79 | ROCm | 1253 | 0 → 0 | 0 → 0 | 0 → 0 | — | — | 2 → 2 | 7/7 | 0 | 1.9 | 通过 |
| GroundingDINO | 856dde20ae | Ascend | 1507 | 0 → 0 | 1 → 0 | 0 → 0 | — | 100.00% | 4 → 3 | 5/5 | 0 | 9.7 | 通过 |
| GroundingDINO | 856dde20ae | ROCm | 1507 | 0 → 0 | 1 → 0 | 0 → 0 | — | 100.00% | 4 → 3 | 5/5 | 0 | 9.8 | 通过 |
| DINOv2 | 7764ea0f91 | Ascend | 781 | 0 → 0 | 0 → 0 | 3 → 3 | — | — | 2 → 2 | 9/9 | 0 | 1.5 | 通过 |
| DINOv2 | 7764ea0f91 | ROCm | 781 | 0 → 0 | 0 → 0 | 3 → 3 | — | — | 2 → 2 | 9/9 | 0 | 1.5 | 通过 |
| vLLM | ed6e9075d3 | Ascend | 1228 | 0 → 0 | 0 → 0 | 0 → 0 | — | — | 3 → 3 | 4/4 | 0 | 2.0 | 通过 |
| vLLM | ed6e9075d3 | ROCm | 1228 | 0 → 0 | 0 → 0 | 0 → 0 | — | — | 3 → 3 | 4/4 | 0 | 2.0 | 通过 |
| SGLang | 6aaeb84872 | Ascend | 951 | 2 → 0 | 0 → 0 | 0 → 0 | 100.00% | — | 0 → 0 | 5/5 | 0 | 3.9 | 通过 |
| SGLang | 6aaeb84872 | ROCm | 951 | 0 → 0 | 0 → 0 | 0 → 0 | — | — | 0 → 0 | 5/5 | 0 | 1.4 | 通过 |
| AutoAWQ | 88e4c76b20 | Ascend | 3345 | 1 → 0 | 0 → 0 | 3 → 3 | 100.00% | — | 0 → 0 | 20/20 | 0 | 11.8 | 通过 |
| AutoAWQ | 88e4c76b20 | ROCm | 3345 | 0 → 0 | 0 → 0 | 3 → 3 | — | — | 0 → 0 | 20/20 | 0 | 5.5 | 通过 |
| AutoGPTQ | 9f7d370729 | Ascend | 933 | 4 → 0 | 0 → 0 | 0 → 0 | 100.00% | — | 0 → 0 | 5/5 | 0 | 5.5 | 通过 |
| AutoGPTQ | 9f7d370729 | ROCm | 933 | 0 → 0 | 0 → 0 | 0 → 0 | — | — | 0 → 0 | 5/5 | 0 | 2.0 | 通过 |
| ExLlamaV2 | 7dc12af3a8 | Ascend | 2179 | 6 → 0 | 1 → 1 | 5 → 5 | 100.00% | 0.00% | 3 → 3 | 4/4 | 0 | 12.4 | 通过 |
| ExLlamaV2 | 7dc12af3a8 | ROCm | 2179 | 0 → 0 | 1 → 1 | 5 → 5 | — | 0.00% | 3 → 3 | 4/4 | 0 | 4.4 | 通过 |
| MLC-LLM | ca6274826a | Ascend | 844 | 0 → 0 | 0 → 0 | 0 → 0 | — | — | 1 → 1 | 5/5 | 0 | 1.4 | 通过 |
| MLC-LLM | ca6274826a | ROCm | 844 | 0 → 0 | 0 → 0 | 0 → 0 | — | — | 1 → 1 | 5/5 | 0 | 1.5 | 通过 |
| CleanRL | fe8d8a03c4 | Ascend | 994 | 6 → 0 | 24 → 24 | 0 → 0 | 100.00% | 0.00% | 24 → 24 | 3/3 | 0 | 14.2 | 通过 |
| CleanRL | fe8d8a03c4 | ROCm | 994 | 0 → 0 | 24 → 24 | 0 → 0 | — | 0.00% | 24 → 24 | 3/3 | 0 | 8.9 | 通过 |
| Stable-Baselines3 | ee8a77defb | Ascend | 2222 | 4 → 0 | 5 → 5 | 0 → 0 | 100.00% | 0.00% | 5 → 5 | 6/6 | 0 | 8.0 | 通过 |
| Stable-Baselines3 | ee8a77defb | ROCm | 2222 | 0 → 0 | 5 → 5 | 0 → 0 | — | 0.00% | 5 → 5 | 6/6 | 0 | 4.2 | 通过 |
| OpenFold | be2ec1841f | Ascend | 1029 | 4 → 0 | 0 → 0 | 2 → 2 | 100.00% | — | 0 → 0 | 2/2 | 0 | 4.8 | 通过 |
| OpenFold | be2ec1841f | ROCm | 1029 | 1 → 0 | 0 → 0 | 2 → 2 | 100.00% | — | 0 → 0 | 2/2 | 0 | 4.9 | 通过 |
| PyTorch-Geometric | 7ca40d635c | Ascend | 653 | 12 → 0 | 8 → 8 | 0 → 0 | 100.00% | 0.00% | 5 → 5 | 7/7 | 0 | 6.9 | 通过 |
| PyTorch-Geometric | 7ca40d635c | ROCm | 653 | 0 → 0 | 8 → 8 | 0 → 0 | — | 0.00% | 5 → 5 | 7/7 | 0 | 3.8 | 通过 |
| Fairseq2 | bcd839136f | Ascend | 4166 | 0 → 0 | 0 → 0 | 0 → 0 | — | — | 1 → 1 | 15/15 | 0 | 4.8 | 通过 |
| Fairseq2 | bcd839136f | ROCm | 4166 | 0 → 0 | 0 → 0 | 0 → 0 | — | — | 1 → 1 | 15/15 | 0 | 4.8 | 通过 |
| Timm | e44f14d7d2 | Ascend | 4508 | 0 → 0 | 3 → 2 | 0 → 0 | — | 33.33% | 3 → 2 | 3/3 | 0 | 44.7 | 通过 |
| Timm | e44f14d7d2 | ROCm | 4508 | 0 → 0 | 3 → 2 | 0 → 0 | — | 33.33% | 3 → 2 | 3/3 | 0 | 44.8 | 通过 |

## 源码范围与验证入口

| 仓库 | 扫描路径 | 单步入口 | 仓库总秒 |
| --- | --- | --- | --- |
| nanoGPT | model.py, train.py | model.py · GPT | 31.3 |
| LitGPT | litgpt/model.py, litgpt/config.py, litgpt/utils.py, litgpt/scripts/convert_hf_checkpoint.py | litgpt/model.py · RMSNorm | 57.5 |
| Torchtitan | torchtitan/models/llama3/model, torchtitan/models/attention.py, torchtitan/tools/utils.py, torchtitan/tools/logging.py | torchtitan/models/attention.py · ScaledDotProductAttention | 26.3 |
| LLaMA-Factory | src/llamafactory/model/model_utils, src/llamafactory/extras/logging.py, src/llamafactory/extras/constants.py, src/llamafactory/extras/packages.py | src/llamafactory/model/model_utils/visual.py · LlavaMultiModalProjectorForYiVLForVLLM | 48.2 |
| PEFT | src/peft/tuners/lora, src/peft/tuners/prefix_tuning/model.py | src/peft/tuners/prefix_tuning/model.py · PrefixEncoder | 50.8 |
| Unsloth | unsloth/models/llama.py, unsloth/kernels/rms_layernorm.py, unsloth/models/diffusion_loss.py | unsloth/models/diffusion_loss.py · chunked_cross_entropy | 75.4 |
| diffusers | src/diffusers/pipelines/ddpm, src/diffusers/pipelines/ddim, src/diffusers/pipelines/dit | src/diffusers/pipelines/ddpm/pipeline_ddpm.py · DDPMPipeline | 31.0 |
| generative-models | sgm/modules/diffusionmodules | sgm/modules/diffusionmodules/util.py · timestep_embedding | 49.3 |
| DiT | models.py, diffusion/gaussian_diffusion.py | models.py · DiTBlock | 24.7 |
| ControlNet | cldm, ldm/modules/diffusionmodules/util.py, ldm/models/diffusion/sampling_util.py | ldm/models/diffusion/sampling_util.py · norm_thresholding | 30.5 |
| ComfyUI | nodes.py, comfy_extras/nodes_latent.py, comfy_extras/nodes_post_processing.py, comfy_extras/nodes_align_your_steps.py | comfy_extras/nodes_align_your_steps.py · AlignYourStepsScheduler.get_sigmas | 28.6 |
| PixArt-alpha | diffusion/model/nets, diffusion/dpm_solver.py, diffusion/model/dpm_solver.py | diffusion/model/dpm_solver.py · NoiseScheduleVP.marginal_std | 65.5 |
| BLIP | models | models/vit.py · Attention | 56.4 |
| LLaVA | llava/model/multimodal_projector, llava/model/llava_arch.py | llava/model/multimodal_projector/builder.py · SimpleResBlock | 18.3 |
| Qwen2-VL | evaluation/RealWorldQA/run_realworldqa.py, qwen-vl-utils/src/qwen_vl_utils | qwen-vl-utils/src/qwen_vl_utils/vision_process.py · fetch_video | 23.2 |
| Segment-Anything | segment_anything/modeling | segment_anything/modeling/common.py · MLPBlock | 19.4 |
| GroundingDINO | groundingdino/models/GroundingDINO/backbone, groundingdino/models/GroundingDINO/fuse_modules.py | groundingdino/models/GroundingDINO/fuse_modules.py · BiMultiHeadAttention | 39.5 |
| DINOv2 | dinov2/layers | dinov2/layers/attention.py · Attention | 18.8 |
| vLLM | vllm/model_executor/models/llama.py, vllm/model_executor/layers/activation.py, vllm/model_executor/layers/logits_processor.py, vllm/model_executor/layers/fused_moe/moe_torch_iterative.py | vllm/model_executor/layers/fused_moe/moe_torch_iterative.py · fused_moe | 20.2 |
| SGLang | python/sglang/srt/models/llama.py, python/sglang/srt/layers/pooler.py, python/sglang/srt/sampling/custom_logit_processor.py, python/sglang/srt/sampling/penaltylib/orchestrator.py, python/sglang/srt/sampling/penaltylib/frequency_penalty.py | python/sglang/srt/sampling/penaltylib/frequency_penalty.py · BatchedFrequencyPenalizer.apply | 22.5 |
| AutoAWQ | awq/modules | awq/modules/act.py · ScaledActivation | 34.1 |
| AutoGPTQ | auto_gptq/quantization, auto_gptq/nn_modules/qlinear/qlinear_cuda.py | auto_gptq/quantization/quantizer.py · quantize | 23.7 |
| ExLlamaV2 | exllamav2/rmsnorm.py, exllamav2/attn.py, exllamav2/rope.py, exllamav2/pos_embedding.py | exllamav2/rope.py · get_rope_params_default | 33.0 |
| MLC-LLM | python/mlc_llm/model/llama, python/mlc_llm/op/attention.py, python/mlc_llm/model/model_utils.py | python/mlc_llm/model/model_utils.py · index_last_token | 25.3 |
| CleanRL | cleanrl/ppo.py, cleanrl/ppo_continuous_action.py, cleanrl/ppo_atari.py | cleanrl/ppo.py · Agent.get_value | 40.3 |
| Stable-Baselines3 | stable_baselines3/common/torch_layers.py, stable_baselines3/common/utils.py, stable_baselines3/common/policies.py, stable_baselines3/ppo | stable_baselines3/common/torch_layers.py · MlpExtractor | 33.4 |
| OpenFold | openfold/model/primitives.py, openfold/model/dropout.py | openfold/model/dropout.py · DropoutRowwise | 25.6 |
| PyTorch-Geometric | examples/jit, examples/gcn.py, examples/gat.py, examples/multi_gpu/distributed_sampling.py | examples/multi_gpu/distributed_sampling.py · SAGE | 31.3 |
| Fairseq2 | src/fairseq2/nn/transformer, src/fairseq2/nn/functional.py | src/fairseq2/nn/functional.py · nll_loss | 25.0 |
| Timm | timm/models/vision_transformer.py, timm/layers/mlp.py, timm/layers/drop.py | timm/models/vision_transformer.py · Attention | 108.5 |
