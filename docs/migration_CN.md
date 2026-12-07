# 迁移、计分与无卡验证

`npu-port` 用 LibCST 诊断和改写 PyTorch 项目中的 CUDA 依赖，并在 CPU 上执行迁移后的 Python 代码。`scan` 和 `patch` 只读取目标源码进行分析。`verify` 会实际执行指定的脚本或 pytest 测试。项目要求 Python 3.10+，无卡验证需要提供统一 AMP 接口的 PyTorch 2.4+。

## 安装和闭环验证

以下命令均从项目根目录执行。仅使用扫描与补丁功能时可安装 `python -m pip install -e .`。

```console
python -m pip install -e ".[dev,verify,web]"
python -m pytest -q
npu-port patch tests/fixtures/one_step --dry-run
npu-port patch tests/fixtures/one_step --apply --output-dir dist/one-step-npu
npu-port scan dist/one-step-npu --output dist/post.md --json dist/post.json
npu-port verify dist/one-step-npu/train.py
```

`tests/fixtures/one_step/train.py` 含一个固定初值的 Linear 层。它在混合精度上下文中计算均方误差，随后执行梯度缩放、反向传播和 SGD 更新。脚本打印 loss 与最大参数改变量。`tests/fixtures/llm_training` 单独用于测试 FlashAttention、CUDA 编译扩展与性能提示等静态诊断。

## 确定性补丁

| 命令 | 行为 |
| --- | --- |
| `patch tests/fixtures/one_step` 或 `patch tests/fixtures/one_step --dry-run` | 将 unified diff 和文件汇总输出至终端，终端支持颜色时高亮增删行 |
| `patch tests/fixtures/one_step --apply` | 先解析并编译校验所有候选改动，再提交原地修改 |
| `patch tests/fixtures/one_step --apply --output-dir dist/one-step-npu` | 生成项目副本，包含未修改源码、CUDA 文件、其他资源及空目录 |
| `verify dist/one-step-npu/train.py` | 在独立解释器中加载 CPU Mock，按脚本入口执行 |
| `verify tests` 或 `verify tests/test_rules.py::test_rule_inventory` | 执行 pytest 目录、测试文件或指定用例，保留失败退出码 |
| `verify --pytest tests/test_rules.py` | 将自定义文件名作为 pytest 目标 |

`kb/api_mapping.yaml` 的每条 L1 规则声明 `fix_mode`。`rewrite_import` 迁移导入并保留有效别名。`rewrite_attr` 修改属性的读写或引用。`rewrite_call` 更改方法或调用签名。`rewrite_arg` 仅改写相应参数中的设备或后端标记。补丁只应用 `auto_fixable: true` 的 L1 命中。LibCST 保留注释、源编码、换行及既有排版。发生改动的文件会在模块文档字符串和 future 导入之后注册 `torch_npu`。

`torch.cuda.amp.autocast` 和 `GradScaler` 迁移到 `torch.amp` 并显式传入 `"npu"`。旧版 autocast 的位置参数按原签名转为关键字。`.to(f"cuda:{rank}")` 只改写设备前缀，`rank` 表达式保留。TF32 矩阵乘开关映射到 `torch.npu.matmul.allow_hf32`，数值误差需在部署卡上复核。[PyTorch AMP](https://docs.pytorch.org/docs/2.12/amp.html) · [昇腾矩阵乘 HF32 开关](https://www.hiascend.com/document/detail/en/Pytorch/2610/apiref/customapi/docs/en/custom_APIs/torch_npu-npu/torch_npu-npu-matmul-allow_hf32.md)

扫描和补丁共用作用域解析及匹配结果。未标注类型的对象按 `.cuda`、`.to` 方法约定匹配，静态可识别的第三方类型和自定义同名方法会被排除。旧 AMP 函数作为值传递、旧 autocast 的 `*args`、含未覆盖成员的混合导入等情形会给出诊断并中止本次补丁。动态设备变量由验证时的运行路径检查。版本控制、缓存、虚拟环境、`node_modules` 和链接目录均跳过。

## 报告和计分

JSON 格式版本为 2。每个命中保留相对路径、从 1 开始的行列、代码片段、建议、可修复性、改写模式及实际计分 `score`。文件读取或解析失败时，`scan` 仍输出两种报告，并以 1 退出。

| 层级 | 基准权重 | 本次诊断的计分约定 |
| --- | ---: | --- |
| L1 | 1 | 每个可定位的导入、引用、调用或参数命中 |
| L2 | 3 | 每个性能或精度复核点 |
| L3 | 8 | 同文件同类阻塞计一次。`cpp_extension` 导入仅作提示，`CUDAExtension` 构建调用提供阻塞证据 |

`summary.counts` 保留原始命中数量，`score_by_level` 给出计入总分的各层贡献。`l3_blocking_files` 是至少有一个正分 L3 命中的不同文件数。`score_per_kloc = complexity_score × 1000 / lines_scanned`，保留三位小数。分母统计成功扫描的 `.py`、`.cu`、`.cuh` 物理行，含空行和注释。分母为零时 JSON 输出 `null`。

## 无卡运行契约

`activate_mock_npu()` 临时注册 `torch_npu` 和 `torch.npu`，提供一个逻辑设备 `npu:0`。张量、模型、设备构造和统一 AMP 走真实的 CPU PyTorch。显式使用 `torch.cuda`、CUDA 设备或 NCCL 会触发 `NPUMigrationError`。`verify` 记录本次执行的违规，即使目标捕获了异常也会返回失败。退出上下文时恢复原模块与被替换的 API。PyTorch 自身在 CPU 优化器及随机数代码中进行的 CUDA 可用性探测按 CPU 环境处理。

`init_process_group("hccl")` 使用进程内单 rank 模拟，提供组状态、rank、world size、barrier 和销毁操作，后端查询返回 `gloo`。矩阵运算、梯度和优化器更新在 CPU 上实际执行。验证结论覆盖本次执行到的 Python 路径。目标卡算子可用性、HF32 精度、吞吐、真实多卡集合通信及原生扩展需要单独验证。[昇腾后端注册实现](https://gitee.com/ascend/pytorch/blob/2c01462d289744bd0080f802c3527a973e90fe42/torch_npu/__init__.py)

## L2/L3 定向重构

`agent-fix` 默认用离线 Mock 后端预览。用 `--levels` 选层级，`--rules` 选规则 ID。`--report` 可读取已有的扫描 JSON，告警的位置和片段须与当前源码一致。`--json` 输出逐文件状态、目标命中数、跳过原因、补丁和验证记录。

```console
npu-port agent-fix tests/fixtures/llm_training --levels L2,L3 --rules perf.nonzero,perf.loop_item,custom.flash_attn --dry-run
npu-port patch tests/fixtures/llm_training --apply --output-dir dist/llm-migrated
npu-port agent-fix dist/llm-migrated --backend mock --apply --verify-cmd "python -m compileall -q ." --json dist/agent-report.json
```

每份提案仅包含告警所在的函数、类或模块顶层语句。上下文附有只读导入信息、位置、知识库建议；FlashAttention 导入还附上相关调用。LibCST 解析候选代码，Python 编译整文件，扫描器核对目标计数下降、其他既有告警以及 CUDA 引用。提供 `--verify-cmd` 时，命令在私有项目副本中执行，Python 子进程启动 CPU Mock 并记录契约违规。全部通过后按文件提交。失败返回非零退出码，记录 `FAILED_ROLLED_BACK` 和原因；同文件内的其他候选也一起撤回。预览模式将候选记为 `VALIDATED_DRY_RUN`。未覆盖的语义记为 `SKIPPED`。

| 离线模板 | 适用范围与保留项 |
| --- | --- |
| `perf.loop_item` | 缓存标量快照，按设备、dtype 分组批量读取，或将一维 Tensor 的列表推导改为一次向量转换。逐步日志、分支和采样索引等即时消费者保留。 |
| `perf.nonzero` | 只消费数量时，改用 `count_nonzero`，保留 Python 整数返回类型。下游需要完整坐标时保留原实现。新增的其他性能提示列在 `added_findings`。 |
| `custom.flash_attn` | 稠密 `flash_attn_func` 用 PyTorch SDPA 实现，处理 BSHD 布局、GQA、scale、dropout 和右下对齐的因果掩码。变长、窗口、返回注意力概率及动态调用保留。 |

OpenAI 兼容后端通过 `NPU_PORT_LLM_BASE_URL`、`NPU_PORT_LLM_MODEL` 和 `NPU_PORT_LLM_API_KEY` 配置。显式选择 `--backend openai` 时向配置的服务发送当前告警上下文，使用 Chat Completions 接口。后端只返回提案，验证命令由调用者提供。静态复扫能证明命中变化，有执行用例的路径可进一步检查数值和梯度。

## 真实仓库 Benchmark

`benchmarks/targets.yaml` 锁定整个 nanoGPT、BLIP 的 `models/` 和 Stability AI 的 `sgm/modules/diffusionmodules/`。每次按完整 Git commit 导出受版本控制的文件。脚本优先读取 `benchmarks/checkouts/<名称>`，也支持用 `--local 名称=路径` 指定克隆；缺少本地克隆时，使用 `git fetch --depth=1` 获取固定提交。工作树的本地修改不参与评测。

```console
python benchmarks/eval_metrics.py --target nanoGPT --agent mock --verify
python benchmarks/eval_metrics.py --target BLIP --agent mock --output-dir dist/blip-benchmark
```

Markdown 与 JSON 默认写入 `benchmarks/`。JSON 包含各阶段文件数、物理 LOC、逐条告警位置、Score/KLOC、实际提交与 tree SHA、补丁耗时、Agent 审计和运行日志。消零率的分母是原始 L1 数量；为零时记作 `null`。nanoGPT 用上游 `train.py`、合成 token、单个 Transformer 块和真实 AdamW 测一步更新，两阶段比较训练、评估和全模型最大参数变化。其余两个模型子目录配置为静态评测，运行时状态显示为 `NOT_CONFIGURED`。
