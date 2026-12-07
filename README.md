# npu-port v0.6.0

Find CUDA dependencies in PyTorch code, turn deterministic fixes into reviewable patches, and check the migrated paths on CPU before reserving Ascend or ROCm hardware.

[简体中文](README_CN.md)

![Terminal session showing two CUDA findings, the migration diff and a clean rescan](docs/assets/npu-port.gif)

## Try it in 30 seconds

From the root of this checkout with Python 3.10 or newer, scan the bundled training step. The JSON report contains file names, line numbers and rule IDs.

```sh
uvx --from . npu-port scan tests/fixtures/one_step --format json --output dist/scan.json
```

With pip, install in your virtual environment and preview the same project's patch.

```sh
python -m pip install .
npu-port patch tests/fixtures/one_step --dry-run
```

The default target is Ascend. On ROCm, PyTorch keeps much of the `torch.cuda` API. Select `--target rocm` to use its compatibility rules. To exercise an actual optimizer step on CPU, install the verification extra and run a migrated copy.

```sh
python -m pip install ".[verify]"
npu-port patch tests/fixtures/one_step --apply --output-dir dist/one-step-npu
npu-port verify dist/one-step-npu/train.py
```

## CI/CD automated fixes for pull requests

```mermaid
flowchart LR
    P[PR or MR base and head] --> D[Git diff and Python blobs]
    D --> S[LibCST scanner and AST performance audit]
    R[Ascend or ROCm rules] --> S
    S --> N[New findings on changed lines]
    N --> G[GitHub summary and L1 suggestions]
    N --> L[GitLab MR note and Code Quality]
    N --> Q[Optional L1 gate]
    S --> C[CLI migration patch]
    C --> V[CPU Mock verification]
```

L1 identifies device, import and API mappings. L2 flags performance or precision decisions. L3 identifies dependencies such as native extensions and attention kernels that need porting work. Performance warnings locate potential regressions such as a host read inside a loop. Actual throughput requires measurement on the target hardware.

Both bots read the source commit, parse whole changed Python files for scope, and report findings anchored on added lines. They exclude deleted files, unchanged lines and matching findings on the removed side of the same hunk. GitHub suggestions include any required imports and use head-side line numbers. Coupled rewrites that cannot be applied independently stay in the summary. Exit codes are `0` for a completed review, `1` for a triggered L1 gate and `2` for an incomplete review or publishing error.

### GitHub

The included Linux workflow runs on pull requests with `contents: read` and `pull-requests: write`. It refreshes one summary per hardware target and attaches one suggestion review per head. Make the `review` job a required check to enforce the gate. Read-only fork and Dependabot PRs on `pull_request` receive a job summary and the same gate. [Workflow](.github/workflows/port-review.yml) · [Composite Action](integrations/github-action/action.yml)

To use the action in another repository, run this from a **pushed checkout of the integration repository** whose `origin` is the GitHub mirror. It prints the SHA-pinned step to substitute for the example workflow's two local steps. The action fetches the review inputs itself.

```sh
slug=$(git remote get-url origin | sed -E 's#^.*[:/]([^/:]+/[^/]+)$#\1#; s#\.git$##')
printf '      - uses: %s/integrations/github-action@%s\n        with:\n          fail-on-l1: "true"\n' "$slug" "$(git rev-parse HEAD)"
```

The action accepts `target`, `fail-on-l1`, `token` and `bot-login`. For a custom bot token, set `bot-login` to its login so reruns can locate its comments. For write-enabled fork reviews, a trusted `pull_request_target` workflow can invoke the SHA-pinned external action directly. Its bare Git fetch reads source blobs without executing contributor code.

### GitLab Self-Managed

Copy the template into your consuming repository at the same path, then include it from `.gitlab-ci.yml`. The image includes Python and Git. The template runs on MR pipelines and supplies an empty incremental baseline on the default branch. [GitLab CI template](integrations/gitlab-ci/.gitlab-ci-port.yml)

```yaml
include:
  - local: '/integrations/gitlab-ci/.gitlab-ci-port.yml'

npu-port-review:
  variables:
    NPU_PORT_TARGET: ascend
    NPU_PORT_FAIL_ON_L1: 'true'
```

The job installs `npu-port==0.6.0`. Publish the wheel to your configured index first, or set `NPU_PORT_PACKAGE` to its wheel path. The job uploads `gl-code-quality-report.json` even when L1 blocks the MR. GitLab uses the fingerprints, paths and line numbers in its Code Quality view. To add an MR note, supply a masked `NPU_PORT_GITLAB_TOKEN` with `api` scope and permission to comment in the MR project, in pipelines whose configuration you trust. The artifact and gate also work without a token.

## 30-repository benchmark

The recorded run covers pinned components from five tracks across 30 repositories. Both backends started from the same 205 Python files (69,895 lines). Each Mock probe imported a migrated component and checked its output on CPU. Hardware throughput and full-model training require separate runs.

| Backend | Repositories scanned | L1 before → after | Mean L1 clearance | AST parsed | Byte-identical second pass | CPU Mock passed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Ascend | 30/30 | 87 → 0 | 100% | 205/205 | 30/30 | 30/30 |
| ROCm | 30/30 | 6 → 0 | 100% | 205/205 | 30/30 | 30/30 |

The mean covers repositories with baseline L1 findings (18 on Ascend, 5 on ROCm). The recorded environment, selected files, probe entry points and commit hashes accompany the results. [Full benchmark report](benchmarks/BENCHMARK_REPORT.md) · [Standalone HTML](benchmarks/report.html) · [Recorded JSON](benchmarks/results.json)

## Enterprise web console

Run the following from the checkout with Python 3.10+, Node.js 20.19+ or 22.12+ and npm. The first run installs dependencies and builds the UI. On Windows without Make, use `python web/scripts/demo_web.py`.

```sh
make demo-web
```

Open **http://127.0.0.1:8000/#benchmarks** for the 30-Repo Benchmark. Select a track and backend to update the totals and inspect individual commits. The nanoGPT, BLIP and DiT snapshots open offline. Open **New scan** for a local project, public Git URL or ZIP, then inspect the changes and download the patch, migrated sources, HTML or PDF.

For a container deployment, run `docker compose up --build`. Compose binds to loopback, persists jobs in a named volume and mounts `tests/fixtures` read-only at `/projects`. Set `PORT_SOURCE_ROOT` to a different host directory or `PORT_WEB_PORT` to change the port before starting. Use `docker compose down` to stop. [Compose configuration](docker-compose.yml)

## Open-Core capabilities

| Capability | Free core | Enterprise self-hosted deployment |
| --- | --- | --- |
| Diagnosis and migration | Ascend and ROCm rules, Markdown, JSON, SARIF and HTML, deterministic patches | Same engine with organization-specific operator mappings and diagnostics |
| Verification and L2/L3 proposals | CPU Mock and offline proposal templates | Private OpenAI-compatible endpoint and project verification commands |
| Code review | GitHub Action, GitLab template, optional L1 gate | Private runners, internal wheel index, repository merge policies |
| Distribution | Source, wheel and sdist | Mirror the same artifacts in an internal registry |

The enterprise column describes features teams can operate from this checkout on their own infrastructure.

## Development and releases

```sh
python -m pip install -e ".[dev,verify,web]"
ruff check . && ruff format --check .
mypy src/
python -m pytest -v --cov=src --cov-fail-under=90
```

CI runs Python 3.10–3.13. To publish, configure a PyPI Trusted Publisher for this repository, `release.yml` and the `pypi` GitHub environment. Pushing a `v` tag matching the package version runs CI, builds and validates the wheel and sdist, publishes to PyPI via OIDC, then attaches the distributions to a GitHub Release. [CI](.github/workflows/ci.yml) · [Release workflow](.github/workflows/release.yml)

With `npu-port`, asciinema 2.4 and `agg` on your PATH, regenerate the GIF from the actual scanner and patcher.

```sh
bash scripts/record_demo.sh
```

[Recording script](scripts/record_demo.sh) · [Detailed migration and verification guide (Chinese)](docs/migration_CN.md)
