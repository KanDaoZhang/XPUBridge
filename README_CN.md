# npu-port v0.6.0

在提交审查阶段定位 PyTorch 项目中的 CUDA 依赖，把确定性改写变成可接受的补丁，并在申请昇腾或 ROCm 设备前用 CPU 验证迁移路径。

[English](README.md)

![终端演示：定位两处 CUDA 依赖、预览改写、复扫迁移副本](docs/assets/npu-port.gif)

## 30 秒上手

在项目根目录使用 Python 3.10 或更高版本。用 uvx 扫描仓库自带的训练样例，JSON 报告给出文件、行号和命中规则。

```sh
uvx --from . npu-port scan tests/fixtures/one_step --format json --output dist/scan.json
```

也可以在虚拟环境中用 pip 安装，然后查看这个样例的迁移差异。

```sh
python -m pip install .
npu-port patch tests/fixtures/one_step --dry-run
```

默认目标是昇腾。ROCm 的 PyTorch 接口保留了许多 `torch.cuda` 用法，可以用 `--target rocm` 切换规则。要在 CPU 上验证一次实际的优化器更新，可安装验证依赖并运行迁移后的副本。

```sh
python -m pip install ".[verify]"
npu-port patch tests/fixtures/one_step --apply --output-dir dist/one-step-npu
npu-port verify dist/one-step-npu/train.py
```

## CI/CD 自动修复 PR 机器人

```mermaid
flowchart LR
    P[PR 或 MR 的基线与源提交] --> D[Git 差异与 Python 源文件]
    D --> S[LibCST 扫描与 AST 性能审计]
    R[昇腾或 ROCm 规则] --> S
    S --> N[变更行新增诊断]
    N --> G[GitHub 汇总与 L1 修复建议]
    N --> L[GitLab MR 评论与 Code Quality]
    N --> Q[可选 L1 门禁]
    S --> C[CLI 迁移补丁]
    C --> V[CPU Mock 验证]
```

L1 定位设备、导入和 API 映射。L2 提示需要复核的性能与精度决策。L3 标记原生扩展、注意力内核等需要适配的依赖。性能预警可定位循环内回读标量等问题，实际吞吐需到目标卡测量。

两个机器人读取源提交中的 Python 文件，解析完整文件以保留作用域，仅汇总锚定在新增行的诊断。删除文件、未变行、同一差异块删改两侧匹配的既有诊断均排除。GitHub 一键建议使用源提交的行号，并包含生效所需的导入；无法独立应用的联动改写会保留在汇总中。正常完成返回 `0`，触发 L1 门禁返回 `1`，扫描不完整或评论发布出错返回 `2`。

### GitHub

仓库自带的 Linux 工作流监听 PR，申请 `contents: read` 与 `pull-requests: write`。每个硬件目标维护一条汇总，同一源提交复跑会复用已有建议。将 `review` 设为分支必需检查即可拦截新增 L1。普通 `pull_request` 上的只读 fork 与 Dependabot PR 使用作业摘要并执行相同门禁。[审查工作流](.github/workflows/port-review.yml) · [Composite Action](integrations/github-action/action.yml)

接入外部仓库时，在 **`origin` 指向 GitHub 且已推送的集成仓库检出目录**运行下列命令，用输出的步骤替换示例工作流中的两个本地步骤。该引用固定到当前提交，Action 会自行获取审查所需的源码。

```sh
slug=$(git remote get-url origin | sed -E 's#^.*[:/]([^/:]+/[^/]+)$#\1#; s#\.git$##')
printf '      - uses: %s/integrations/github-action@%s\n        with:\n          fail-on-l1: "true"\n' "$slug" "$(git rev-parse HEAD)"
```

Action 支持 `target`、`fail-on-l1`、`token` 和 `bot-login`。自有机器人令牌需搭配其登录名，以便复跑时更新自己的评论。若 fork 审查也需要写评论，可由受信任的 `pull_request_target` 工作流直接调用固定 SHA 的外部 Action。它以裸 Git 仓库读取源码，整个分析过程无需执行贡献者代码。

### GitLab 私有部署

把模板按原路径复制到消费仓库，在 `.gitlab-ci.yml` 中引入。默认镜像包含 Python 和 Git。作业在 MR 流水线中分析源分支，并在默认分支提供空的增量基线。[GitLab CI 模板](integrations/gitlab-ci/.gitlab-ci-port.yml)

```yaml
include:
  - local: '/integrations/gitlab-ci/.gitlab-ci-port.yml'

npu-port-review:
  variables:
    NPU_PORT_TARGET: ascend
    NPU_PORT_FAIL_ON_L1: 'true'
```

默认安装 `npu-port==0.6.0`。请先将 wheel 发布到作业使用的包源，或用 `NPU_PORT_PACKAGE` 指定 wheel 路径。即使门禁拦截合并，作业仍会上载 `gl-code-quality-report.json`，供 GitLab 按文件、行号和指纹展示诊断。需要 MR 评论时，在受信任的流水线中配置掩码变量 `NPU_PORT_GITLAB_TOKEN`，令牌需有 `api` scope 和在目标项目评论的权限。报告和门禁均可独立运行。

## 30 仓库实测 Benchmark

评测固定了五个赛道、30 个仓库的提交和组件范围。Ascend 和 ROCm 分别从同一份源码开始迁移，共 205 个 Python 文件、69,895 行。每个 Mock 探针在 CPU 上导入迁移后的组件并校验输出。完整训练和真卡吞吐需另行测量。

| 后端 | 完整扫描 | L1 迁移前 → 后 | L1 平均清零率 | AST 解析通过 | 二次迁移字节一致 | CPU Mock 通过 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Ascend | 30/30 | 87 → 0 | 100% | 205/205 | 30/30 | 30/30 |
| ROCm | 30/30 | 6 → 0 | 100% | 205/205 | 30/30 | 30/30 |

清零率按迁移前有 L1 命中的仓库取算术平均，Ascend 为 18 个，ROCm 为 5 个。报告列出运行环境、逐仓库的提交、扫描范围和探针入口。[完整评测报告](benchmarks/BENCHMARK_REPORT.md) · [离线 HTML](benchmarks/report.html) · [原始 JSON](benchmarks/results.json)

## 企业级 Web 控制台

在仓库根目录运行下列命令。首次启动会用 Python 3.10+、Node.js 20.19+ 或 22.12+ 和 npm 安装依赖并构建前端。Windows 未安装 Make 时可运行 `python web/scripts/demo_web.py`。

```sh
make demo-web
```

打开 **http://127.0.0.1:8000/#benchmarks** 即可进入 30-Repo Benchmark。切换赛道或后端会同步更新指标和明细表，点击提交号可查看上游源码。侧栏可离线打开 nanoGPT、BLIP 和 DiT。选择 **New scan** 可提交本地项目、公开 Git 地址或 ZIP，检查代码差异，并下载补丁、迁移后源码、HTML 或 PDF 报告。

容器部署运行 `docker compose up --build`。Compose 监听本机回环地址，用命名卷保存任务记录，默认将宿主机的 `tests/fixtures` 以只读方式挂载到容器内的 `/projects`。启动前可用 `PORT_SOURCE_ROOT` 指定宿主机源码目录，用 `PORT_WEB_PORT` 更改端口。运行 `docker compose down` 即可停止服务。[Compose 配置](docker-compose.yml)

## Open-Core 能力对比

| 能力 | 免费核心版 | 企业自托管部署 |
| --- | --- | --- |
| 诊断与改写 | 昇腾和 ROCm 规则、Markdown、JSON、SARIF、HTML、确定性补丁 | 同一引擎加载团队算子映射与诊断规则 |
| 验证与 L2/L3 重构 | CPU Mock、离线提案模板 | 私有 OpenAI 兼容端点与项目验证命令 |
| 代码审查 | GitHub Action、GitLab 模板、可选 L1 门禁 | 私有 Runner、内网 wheel 源、组织合并策略 |
| 分发 | 源码、wheel 和 sdist | 在内部制品库镜像同一构建产物 |

企业列列出团队可以使用本仓库的软件包在自有基础设施上部署的能力。

## 开发与发布

```sh
python -m pip install -e ".[dev,verify,web]"
ruff check . && ruff format --check .
mypy src/
python -m pytest -v --cov=src --cov-fail-under=90
```

CI 覆盖 Python 3.10–3.13。首次发布前在 PyPI 为实际仓库、`release.yml` 和 GitHub 的 `pypi` 环境配置 Trusted Publisher。推送与包版本一致的 `v` 标签后，工作流将运行 CI，构建并检查 wheel 与 sdist，通过 OIDC 发布到 PyPI，再将同批制品附到 GitHub Release。[CI 工作流](.github/workflows/ci.yml) · [发布工作流](.github/workflows/release.yml)

将 `npu-port`、asciinema 2.4 和 `agg` 放入 PATH 后，可运行以下命令重新录制并生成 README 动图。

```sh
bash scripts/record_demo.sh
```

[演示脚本](scripts/record_demo.sh) · [迁移、计分与无卡验证详解](docs/migration_CN.md)
