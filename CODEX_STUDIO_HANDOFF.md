# npu-port 工作室交接

项目入口是 `D:\huawei`。本次交接的是这个 CLI 的开发工作。请用当前 Studio 会话读取项目，先用中文回复实际核对到的状态。下一项研发任务由 Jensen 在工作室会话里指定。

## 第一轮核对

1. 从 `pyproject.toml` 读取版本，从 `README.md` 核对已有命令和使用方式。
2. 从 `dist/milestone-2/pytest.txt` 的末行读取上一次全量测试结果。如果本轮未重跑，请明确写为历史记录。
3. 读取 `benchmarks/benchmark_report.json` 和 `benchmarks/benchmark_report.md`。回报 nanoGPT 的固定 commit、L1 迁移前后计数、最终 Mock 状态，以及该次训练的 loss 和最大参数变化量。也请指出哪些目标未配置运行时验证。
4. 回复里给出读到的项目路径和一项验证范围限制。若文件与下述基线有出入，以实际文件为准并指出差异。本轮交接无需变更代码。

## 已有实现与验收范围

- Milestone 0 实现了静态扫描、规则知识库和 JSON / Markdown 报告。Milestone 1 加入了确定性 L1 补丁和 CPU Mock 验证。Milestone 2 加入了 L2/L3 Agent、验证失败时按文件回滚、真实仓库 benchmark。
- 应用源码在 `src/npu_port/`，规则在 `kb/`，测试在 `tests/`。项目虚拟环境是 `.venv`。
- Milestone 2 留存基线为版本 `0.3.0`，全量测试 147 项通过。nanoGPT 的 29 处 L1 清零，CPU Mock 完成一轮前向、反向与 AdamW 参数更新。BLIP 和 generative-models 评测了选定子目录，均未配置运行时验证。
- 真实仓库的固定提交和本地路径配置在 `benchmarks/targets.yaml`。脚本 `benchmarks/eval_metrics.py` 在临时副本执行补丁。CPU Mock 未验证实体昇腾卡、真实多卡通信和算子性能。
- 工作室模型用于本项目开发。应用自身 `agent-fix --backend openai` 的连接配置与工作室会话分开。

## 项目常用命令

在项目根目录的 PowerShell 中执行。

```powershell
.\.venv\Scripts\npu-port.exe --help
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe benchmarks\eval_metrics.py --help
```
