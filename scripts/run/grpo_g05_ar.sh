#!/usr/bin/env bash
# Single-GPU YAML-driven G05 AR LoRA-GRPO launcher.
#
# Usage:
#   DRY_RUN=1 bash scripts/run/grpo_g05_ar.sh
#   CONFIG_YAML=configs/grpo/libero_g05_ar_lora_grpo_smoke_4090.yaml RUN_ID=my_run bash scripts/run/grpo_g05_ar.sh
#
# Environment:
#   CONFIG_YAML  (required) path to the GRPO YAML (single source of truth)
#   RUN_ID       run name (default: automatic timestamp)
#   OUT_ROOT     output root (default: /mnt/shared/smoke)
#   DRY_RUN=1    validate and print the final command without creating dirs/loading GPU
#   SMOKE=1      mark run id as smoke and keep output under the smoke root
#   EXTRA_ARGS   optional extra CLI args (debug overrides; recorded in effective_config.json)
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
cd "$PROJECT_ROOT"

if [ -f .env ]; then
  set +u
  # shellcheck disable=SC1091
  source .env
  set -u
fi

CONFIG_YAML="${CONFIG_YAML:-configs/grpo/libero_g05_ar_lora_grpo_smoke_4090.yaml}"
if [ ! -f "$CONFIG_YAML" ]; then
  echo "[error] missing CONFIG_YAML: $CONFIG_YAML" >&2
  exit 1
fi
PYTHON_BIN="${G05_PYTHON:-$PROJECT_ROOT/.venv/bin/python}"
if [ ! -x "$PYTHON_BIN" ]; then
  PYTHON_BIN="$(command -v python)"
fi
RUN_ID="${RUN_ID:-g05_ar_grpo_$(date +%Y%m%d_%H%M%S)}"
OUT_ROOT="${OUT_ROOT:-/mnt/shared/smoke}"
if [ "${SMOKE:-0}" = "1" ]; then
  OUT_ROOT="/mnt/shared/smoke"
  case "$RUN_ID" in *smoke*) ;; *) RUN_ID="${RUN_ID}_smoke" ;; esac
fi
RUN_DIR="${RUN_DIR:-$OUT_ROOT/GalaxeaVLA__g05_ar_grpo__${RUN_ID}}"
MAX_STEPS_ENV="${GRPO_MAX_STEPS:-${MAX_STEPS:-}}"
EXTRA_ARGS="${EXTRA_ARGS:-}"
if [ -n "$MAX_STEPS_ENV" ]; then
  EXTRA_ARGS="$EXTRA_ARGS --max-steps $MAX_STEPS_ENV"
fi

# Resolve key YAML paths for preflight via python/OmegaConf (read-only).
readarray -t PREFLIGHT < <("$PYTHON_BIN" - "$CONFIG_YAML" <<'PY'
import sys
from omegaconf import OmegaConf
cfg = OmegaConf.load(sys.argv[1])
print(cfg.policy.checkpoint)
print(cfg.reward.vla_wm_root)
print(cfg.reward.vjepa_checkpoint)
print(cfg.reward.world_model_checkpoint)
print(cfg.reward.action_stats_json)
print(cfg.reward.demo_actions_path)
PY
)
if [ ${#PREFLIGHT[@]} -lt 6 ]; then
  echo "[error] failed to resolve paths from $CONFIG_YAML" >&2
  exit 1
fi
for p in "${PREFLIGHT[@]}"; do
  if [ ! -e "$p" ]; then
    echo "[error] missing asset referenced by YAML: $p" >&2
    exit 1
  fi
done
if ! command -v nvidia-smi >/dev/null 2>&1 || ! nvidia-smi >/dev/null 2>&1; then
  echo "[error] no working GPU / nvidia-smi" >&2
  exit 1
fi
GPU_NAME="$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
echo "[grpo-launcher] config=$CONFIG_YAML"
echo "[grpo-launcher] run_id=$RUN_ID run_dir=$RUN_DIR gpu=$GPU_NAME"
echo "[grpo-launcher] python=$PYTHON_BIN"

CMD=("$PYTHON_BIN" "$PROJECT_ROOT/scripts/grpo_g05_ar.py" --config "$CONFIG_YAML" --run-dir "$RUN_DIR")
if [ -n "$EXTRA_ARGS" ]; then
  # shellcheck disable=SC2206
  ARGS_ARR=($EXTRA_ARGS)
  CMD+=("${ARGS_ARR[@]}")
fi
if [ "${DRY_RUN:-0}" = "1" ]; then
  printf '[dry-run] '
  printf '%q ' "${CMD[@]}"
  printf '\n'
  exit 0
fi

mkdir -p "$RUN_DIR"
cp "$CONFIG_YAML" "$RUN_DIR/config.yaml"
cp "$0" "$RUN_DIR/launcher.sh"
git rev-parse HEAD > "$RUN_DIR/git_commit.txt" 2>/dev/null || true
{
  echo "date=$(date -Is)"
  echo "host=$(hostname)"
  echo "gpu=$GPU_NAME"
  echo "python=$PYTHON_BIN"
  echo "config=$CONFIG_YAML"
  echo "run_dir=$RUN_DIR"
  echo "extra_args=$EXTRA_ARGS"
  echo "cuda_visible_devices=${CUDA_VISIBLE_DEVICES:-}"
} > "$RUN_DIR/launch_env.txt"
"${CMD[@]}" 2>&1 | tee "$RUN_DIR/train_stdout.log"
RC=${PIPESTATUS[0]}
if [ ! -f "$RUN_DIR/final_report.md" ]; then
  cat > "$RUN_DIR/final_report.md" <<EOF
# ${RUN_ID} 训练最终报告

> **最终状态**：failed｜**RUN_ID**：\`${RUN_ID}\`｜**生成时间**：$(date '+%Y-%m-%d %H:%M:%S')
> **一句话结论**：启动器检测到训练进程退出码 ${RC} 且未生成报告。
> **最终权重位置**：N/A　**训练数据集**：LIBERO task9 prompt states

## 1. 摘要
- 训练状态：failed（exit code ${RC}）
- 详细日志：\`${RUN_DIR}/train_stdout.log\`
- 复现命令：\`CONFIG_YAML=${CONFIG_YAML} RUN_ID=${RUN_ID} OUT_ROOT=${OUT_ROOT} bash scripts/run/grpo_g05_ar.sh\`
EOF
fi
exit "$RC"
