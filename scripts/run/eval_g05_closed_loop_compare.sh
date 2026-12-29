#!/usr/bin/env bash
# Run held-out task9 closed-loop eval for base AR20k, RL final adapter and optional RL best adapter.
# Usage:
#   CKPT=/path/to/base_last.pt ADAPTER=/path/to/lora_adapter.pt BEST=/path/to/lora_best.pt \
#   INIT_START=20 TRIALS=20 PARALLEL=8 bash scripts/run/eval_g05_closed_loop_compare.sh
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PY="${PY:-$ROOT/.venv/bin/python}"
CKPT="${CKPT:?set CKPT to the G0.5 AR base checkpoint}"
TASK_CONFIG="${TASK_CONFIG:-}"
ADAPTER="${ADAPTER:?set ADAPTER to lora_adapter.pt}"
BEST="${BEST:-}"
OUT_ROOT="${OUT_ROOT:-$ROOT/results/task9_rl_closed_loop}"
INIT_START="${INIT_START:-20}"
TRIALS="${TRIALS:-20}"
PARALLEL="${PARALLEL:-8}"
ACTIONS="${ACTIONS:-10}"
BASE_PORT="${BASE_PORT:-8780}"
RL_PORT="${RL_PORT:-8781}"
BEST_PORT="${BEST_PORT:-8782}"
cd "$ROOT"
source .env 2>/dev/null || true

echo "[compare] base -> $OUT_ROOT/base_init${INIT_START}_${TRIALS}t"
"$PY" scripts/eval_g05_closed_loop.py --checkpoint "$CKPT" --task_config "$TASK_CONFIG" --label base \
  --task-suite libero_goal --task-id 7 --init-state-start "$INIT_START" \
  --num-trials "$TRIALS" --num-parallel "$PARALLEL" --action-steps "$ACTIONS" \
  --port "$BASE_PORT" --out-dir "$OUT_ROOT/base_init${INIT_START}_${TRIALS}t"

echo "[compare] rl final -> $OUT_ROOT/rl_final_init${INIT_START}_${TRIALS}t"
"$PY" scripts/eval_g05_closed_loop.py --checkpoint "$CKPT" --task_config "$TASK_CONFIG" --adapter "$ADAPTER" --label rl_final \
  --task-suite libero_goal --task-id 7 --init-state-start "$INIT_START" \
  --num-trials "$TRIALS" --num-parallel "$PARALLEL" --action-steps "$ACTIONS" \
  --port "$RL_PORT" --out-dir "$OUT_ROOT/rl_final_init${INIT_START}_${TRIALS}t"

if [[ -n "$BEST" && -f "$BEST" ]]; then
  echo "[compare] rl best -> $OUT_ROOT/rl_best_init${INIT_START}_${TRIALS}t"
  "$PY" scripts/eval_g05_closed_loop.py --checkpoint "$CKPT" --task_config "$TASK_CONFIG" --adapter "$BEST" --label rl_best \
    --task-suite libero_goal --task-id 7 --init-state-start "$INIT_START" \
    --num-trials "$TRIALS" --num-parallel "$PARALLEL" --action-steps "$ACTIONS" \
    --port "$BEST_PORT" --out-dir "$OUT_ROOT/rl_best_init${INIT_START}_${TRIALS}t"
fi
