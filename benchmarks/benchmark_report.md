# 真实仓库迁移 Benchmark

箭头依次表示迁移前、L1 补丁后、可选 Agent 后。各阶段按实际物理 LOC 归一化。
消零率按原始 L1 命中计算，分母为零时记为 —。Patch 时间包含 CLI 启动、LibCST 解析与副本写入。

| 目标 | 文件 / LOC | L1 | L2 | L3 | Score/KLOC | L1 消零率 | Patch 秒 | Mock（L1 / 最终） |
| --- | ---: | --- | --- | --- | --- | ---: | ---: | --- |
| nanoGPT | 15 / 1220 → 1223 → 1244 | 29 → 0 → 0 | 12 → 12 → 11 | 1 → 1 → 1 | 59.836 → 35.977 → 32.958 | 100% | 4.800 | PASS / PASS |
| BLIP | 10 / 3364 → 3364 → 3364 | 0 → 0 → 0 | 9 → 9 → 8 | 0 → 0 → 0 | 8.026 → 8.026 → 7.134 | — | 9.851 | NOT_CONFIGURED / NOT_CONFIGURED |
| generative-models | 14 / 3107 → 3110 → 3110 | 6 → 0 → 0 | 3 → 3 → 3 | 2 → 2 → 2 | 7.403 → 5.466 → 5.466 | 100% | 9.527 | NOT_CONFIGURED / NOT_CONFIGURED |

## 版本与执行范围

Python 3.13.5，PyTorch 2.12.0。

### nanoGPT

提交 `3adf61e154c3fe3fca428ad6bc3818b27a3b8291`，范围 `.`，状态 PASS。

[固定提交源码](https://github.com/karpathy/nanoGPT/tree/3adf61e154c3fe3fca428ad6bc3818b27a3b8291)

Agent 文件结果 {"SKIPPED": 3, "APPLIED": 1}。

- verify_after_l1　`{"amp_dtype": "torch.bfloat16", "device_type": "npu", "loss": 3.4947543144226074, "max_parameter_delta": 0.0020121894776821136, "steps": 1, "train_eval_loss": 3.478905439376831, "val_eval_loss": 3.47125244140625}`
- verify_final　`{"amp_dtype": "torch.bfloat16", "device_type": "npu", "loss": 3.4947543144226074, "max_parameter_delta": 0.0020121894776821136, "steps": 1, "train_eval_loss": 3.478905439376831, "val_eval_loss": 3.47125244140625}`
- L1 与 Agent 的数值比较　最大绝对差 0，容差 1e-06。
- train.py 通过配置变量传递 NCCL，启动时探测 BF16，并从设备字符串推导 AMP 的设备类型。
- 仅对 CUDA 启用的页锁定传输和融合 AdamW 在 NPU 分支沿用上游通用回退。bench.py 的 CUDA profiler 单独计为 L3。
- 无卡用例直接执行上游 train.py，以合成 token、一个 Transformer 块、BF16 autocast 和 AdamW 完成一步更新。DDP、编译、采样和 profiler 路径未执行。

### BLIP

提交 `48211a1594f1321b00f14c9f7a5b4813144b2fb9`，范围 `models`，状态 PASS。

[固定提交源码](https://github.com/salesforce/BLIP/tree/48211a1594f1321b00f14c9f7a5b4813144b2fb9/models)

Agent 文件结果 {"SKIPPED": 2, "APPLIED": 1}。

- BLIP 用 multinomial(...).item() 立即索引负样本，保留此处读取。vit.py 构造随机深度参数时可将整条向量一次转成列表。

### generative-models

提交 `45c443b316737a4ab6e40413d7794a7f5657c19f`，范围 `sgm/modules/diffusionmodules`，状态 PASS。

[固定提交源码](https://github.com/Stability-AI/generative-models/tree/45c443b316737a4ab6e40413d7794a7f5657c19f/sgm/modules/diffusionmodules)

Agent 文件结果 {"SKIPPED": 3}。

- guiders.py 按字典键独立拼接两个条件批次，已排除这类增长型拼接误报。xFormers 注意力仍待适配。
