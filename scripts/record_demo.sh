#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

if [[ ${1:-} == --session ]]; then
  cd "$NPU_PORT_DEMO_WORK"
  show() {
    printf '\n\033[1;36m$ %s\033[0m\n' "$*"
    sleep 0.7
    "$@"
    sleep 1.3
  }
  show cat model/train.py
  show npu-port scan model
  show npu-port patch model --dry-run
  show npu-port patch model --apply --output-dir migrated
  show npu-port scan migrated
  touch finished
  exit 0
fi

for tool in npu-port asciinema agg; do
  command -v "$tool" >/dev/null || { echo "Missing command: $tool" >&2; exit 1; }
done
mkdir -p dist docs/assets
work=$(mktemp -d "$PWD/dist/demo.XXXXXXXX")
trap 'rm -rf -- "$work"' EXIT
export NPU_PORT_DEMO_WORK="$work"
mkdir "$work/model"
cat > "$work/model/train.py" <<'PY'
import torch

def train_step(batch):
    inputs = batch.cuda()
    return torch.ones_like(inputs, device="cuda")
PY
asciinema rec --cols 104 --rows 27 --overwrite -c 'bash scripts/record_demo.sh --session' "$work/demo.cast"
test -f "$work/finished"
agg --theme github-dark --font-size 19 --idle-time-limit 2 \
  --font-family 'DejaVu Sans Mono,Consolas,Noto Sans Mono CJK SC,Microsoft YaHei' \
  "$work/demo.cast" "$work/demo.gif"
mv -f -- "$work/demo.gif" docs/assets/npu-port.gif
printf '%s\n' 'docs/assets/npu-port.gif'
