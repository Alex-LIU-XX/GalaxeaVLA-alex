#!/usr/bin/env bash
# Finetune entry for VLA training.
#
# The launcher is intentionally the single training entrypoint:
#   - auto-loads repo-local .env (unless G05_LOAD_DOTENV=0) while preserving
#     explicit caller variables;
#   - fails fast on missing YAML / Python deps / GPU / weights / datasets;
#   - archives the launch recipe, original YAML, commit and environment;
#   - supports DRY_RUN=1 / --dry-run (print final command and exit, no GPU load);
#   - supports SMOKE=1 (smoke output tier, unique run id, short training) and
#     always invokes the fixed final-report + open-loop hook after training.
#
# Usage:
#   # Single-node
#   bash scripts/run/finetune.sh <num_gpus> <task_config> [options...] [hydra_overrides...]
#
#   # Multi-node / cluster env mode (GPU count from $NPROC_PER_NODE or $MLP_WORKER_GPU)
#   bash scripts/run/finetune.sh <task_config> [options...] [hydra_overrides...]
#
# Positional args:
#   <num_gpus>
#       Number of local GPUs passed to torchrun `--nproc-per-node`.
#   <task_config>
#       Supports all of the following forms as long as the yaml is under
#       `configs/task/`:
#         - Hydra shorthand: `libero`
#         - repo-relative yaml: `configs/task/libero.yaml`
#         - task-relative yaml: `task/libero.yaml`
#         - absolute yaml: `/abs/path/to/configs/task/libero.yaml`
#
# Options:
#   --test
#       Quick debug mode. Sets logger.mode=offline, MAX_EMBODIMENTS=5, and
#       defaults MAX_DATASETS=1 unless overridden; uses a unique `test_<ts>`
#       run id.
#   --dry-run
#       Resolve the effective key values, print the final launch command and
#       exit without creating a run directory, loading a model or using a GPU.
#       Implies debug/test-style config; also enabled by DRY_RUN=1.
#   --max_datasets N
#       Keep only the first N `dataset_dirs` for each dataset group.
#   --overfit_batch N
#       Friendly wrapper for Hydra `++overfit_batch=N`.
#   --overfit_mode MODE
#       Friendly wrapper for Hydra `+overfit_mode=MODE`.
#   --dataset PATH
#       Override task data with a single dataset yaml under `configs/data/`.
#   --mixture PATH
#       Override task data with a data yaml under `configs/data/`.
#
# Environment switches:
#   G05_OUTPUT_DIR    Required output root. Defaults to repo-local .env if set.
#   EXP_NAME          Run id. Generated when omitted; preserved when caller sets it.
#   SMOKE=1           Use a smoke-tier output root and short run, then run the
#                     same report/open-loop hook. Also accepts --smoke.
#   DRY_RUN=1         Same as --dry-run.
#   G05_OPEN_LOOP=0   Explicitly skip the automatic open-loop evaluation; the
#                     final report will record the skip reason and status.
#   OPEN_LOOP_MAX_BATCHES  Max batches for the automatic open-loop eval
#                     (default 4; 0 = evaluate the whole selected episode/range).
#   G05_LOAD_DOTENV=0 Do not auto-load .env.
#   G05_ALLOW_EXISTING_RUN=1  Allow writing into an existing non-empty run dir.
#
# Hydra overrides:
#   Any trailing `key=value` or `+key=value` / `++key=value` arguments are passed
#   through to Hydra unchanged. `task=` and `hydra.run.dir=` are rejected because
#   they would break the launcher's run-id / report path contract. Use the
#   positional task and G05_OUTPUT_DIR / EXP_NAME instead.
#
# Common examples:
#   bash scripts/run/finetune.sh 1 libero --overfit_batch 5
#   bash scripts/run/finetune.sh 1 configs/task/libero.yaml --max_datasets 1
#   DRY_RUN=1 bash scripts/run/finetune.sh 1 libero --max_datasets 1
#   SMOKE=1 bash scripts/run/finetune.sh 1 libero --max_datasets 1

set -euo pipefail

SCRIPT_PATH="$(realpath "${BASH_SOURCE[0]}")"
SCRIPT_DIR="$(dirname "$SCRIPT_PATH")"
PROJECT_ROOT="$(realpath "$SCRIPT_DIR/../..")"
cd "$PROJECT_ROOT"

ORIGINAL_ARGS=("$@")

# ---------------------------------------------------------------------------
# Optional repo-local environment. Explicit caller variables win over .env.
# ---------------------------------------------------------------------------
_PRESERVE_VARS=(
  G05_OUTPUT_DIR EXP_NAME WANDB_PROJECT WANDB_ENTITY WANDB_MODE
  HF_HOME HF_HUB_CACHE HF_DATASETS_CACHE TORCH_HOME PIP_CACHE_DIR
  LIBERO_CONFIG_PATH CUDA_VISIBLE_DEVICES NPROC_PER_NODE MLP_WORKER_GPU
  WORLD_SIZE RANK MASTER_ADDR MASTER_PORT
  SMOKE DRY_RUN G05_OPEN_LOOP MAX_DATASETS MAX_EMBODIMENTS
)
declare -A _SAVED_ENV=()
_SAVED_VARS=()
for _var in "${_PRESERVE_VARS[@]}"; do
  if [[ -v "$_var" ]]; then
    _SAVED_VARS+=("$_var")
    _SAVED_ENV["$_var"]="${!_var}"
  fi
done

if [[ "${G05_LOAD_DOTENV:-1}" == "1" && -f "$PROJECT_ROOT/.env" && -r "$PROJECT_ROOT/.env" ]]; then
  echo "[env] loading $PROJECT_ROOT/.env"
  set +u
  # shellcheck disable=SC1091
  if ! source "$PROJECT_ROOT/.env"; then
    set -u
    echo "Error: failed to load $PROJECT_ROOT/.env" >&2
    exit 1
  fi
  set -u
fi
for _var in "${_SAVED_VARS[@]}"; do
  export "$_var=${_SAVED_ENV[$_var]}"
done
unset _var _PRESERVE_VARS _SAVED_VARS _SAVED_ENV

export HYDRA_FULL_ERROR="${HYDRA_FULL_ERROR:-1}"
export OC_CAUSE="${OC_CAUSE:-1}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-0}"
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export PYTHONPATH="${PROJECT_ROOT}:${PYTHONPATH:-}"

PYTHON_BIN="${G05_PYTHON:-python}"

usage() {
  cat <<EOF
Usage:
  Single-node: $0 <num_gpus> <task_config> [options...] [hydra_overrides...]
  Multi-node:  $0 <task_config> [options...] [hydra_overrides...]
               (GPU count from \$NPROC_PER_NODE / \$MLP_WORKER_GPU or local detection)

Options:
  --test              Fast debug mode (offline logger, unique test_<ts> run id)
  --dry-run           Print effective preflight values + final command and exit
  --smoke             Smoke mode (same as SMOKE=1)
  --max_datasets N    Truncate each dataset config to first N dataset_dirs
  --overfit_batch N   Wrapper for Hydra ++overfit_batch=N
  --overfit_mode M    Wrapper for Hydra +overfit_mode=M
  --dataset PATH      Data config (e.g. libero or configs/data/libero.yaml)
  --mixture PATH      Data config (same accepted format as --dataset)
  hydra_override      Any Hydra override (key=value)

Environment:
  G05_OUTPUT_DIR      Required output root (auto-loaded from repo .env)
  EXP_NAME            Run id (generated when omitted)
  SMOKE=1             Smoke-tier output root + short training + report hook
  G05_OPEN_LOOP=0     Explicitly skip automatic open-loop evaluation
  OPEN_LOOP_MAX_BATCHES  Auto open-loop batch cap (default 4; 0 = full)
  G05_LOAD_DOTENV=0   Do not auto-load .env

Examples:
  DRY_RUN=1 $0 1 libero --max_datasets 1
  SMOKE=1   $0 1 libero --max_datasets 1
  $0 1 configs/task/libero.yaml --mixture libero
EOF
}

if [[ $# -lt 1 ]]; then
  echo "Error: Insufficient arguments" >&2
  usage >&2
  exit 1
fi
if [[ "$1" == "-h" || "$1" == "--help" ]]; then
  usage
  exit 0
fi

resolve_task_config() {
  local input="$1"
  local resolved=""
  local rel=""
  local task_root="$PROJECT_ROOT/configs/task"
  local normalized="$input"

  normalized="${normalized#./}"
  normalized="${normalized#configs/task/}"
  normalized="${normalized#task/}"
  normalized="${normalized#configs/}"

  local candidates=()
  if [[ "$input" == /* ]]; then
    candidates+=("$input")
    if [[ "$input" != *.yaml ]]; then
      candidates+=("${input}.yaml")
    fi
  else
    candidates+=(
      "$input"
      "$PROJECT_ROOT/$input"
      "$task_root/$input"
      "$task_root/$normalized"
    )
    if [[ "$input" != *.yaml ]]; then
      candidates+=(
        "${input}.yaml"
        "$PROJECT_ROOT/${input}.yaml"
        "$task_root/${input}.yaml"
        "$task_root/${normalized}.yaml"
      )
    fi
  fi

  for candidate in "${candidates[@]}"; do
    if [[ -f "$candidate" ]]; then
      resolved="$(realpath "$candidate")"
      break
    fi
  done

  if [[ -n "$resolved" ]]; then
    if [[ "$resolved" != "$task_root/"* ]]; then
      echo "Error: task config yaml must be under $task_root" >&2
      echo "Got: $resolved" >&2
      exit 1
    fi
    rel="${resolved#$task_root/}"
    rel="${rel%.yaml}"
    echo "$rel"
    return
  fi

  rel="$normalized"
  rel="${rel%.yaml}"
  echo "$rel"
}

_detect_local_gpus() {
  if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi -L 2>/dev/null | wc -l || true
  else
    echo 0
  fi
}

_detect_visible_gpus() {
  if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
    awk -F',' '{count=0; for (i=1; i<=NF; i++) if ($i != "") count++; print count}' \
      <<< "$CUDA_VISIBLE_DEVICES"
  elif command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi -L 2>/dev/null | wc -l || true
  else
    echo 0
  fi
}

# ---------------------------------------------------------------------------
# Positional args
# ---------------------------------------------------------------------------
if [[ "$1" =~ ^[0-9]+$ ]]; then
  if [[ $# -lt 2 ]]; then
    echo "Error: Missing <task_config>" >&2
    exit 1
  fi
  GPU="$1"
  config="$2"
  shift 2
else
  GPU="${NPROC_PER_NODE:-${MLP_WORKER_GPU:-$(_detect_local_gpus)}}"
  if [[ -z "$GPU" || "$GPU" -lt 1 ]]; then
    GPU=1
  fi
  config="$1"
  shift 1
fi

if [[ ! "$GPU" =~ ^[0-9]+$ ]] || [[ "$GPU" -lt 1 ]]; then
  echo "Error: invalid GPU count '$GPU' (set NPROC_PER_NODE / MLP_WORKER_GPU or pass <num_gpus>)" >&2
  exit 1
fi

config="$(resolve_task_config "$config")"
TASK_YAML="$PROJECT_ROOT/configs/task/${config}.yaml"
if [[ ! -f "$TASK_YAML" ]]; then
  echo "Error: task config not found: $TASK_YAML" >&2
  exit 1
fi

# ---------------------------------------------------------------------------
# Flag parsing
# ---------------------------------------------------------------------------
TEST_MODE=0
SMOKE_MODE="${SMOKE:-0}"
DRY_RUN_MODE="${DRY_RUN:-0}"
HAS_LOGGER_MODE=0
HAS_MAX_STEPS=0
CLI_EXP_NAME=""
MAX_DATASETS_VALUE=""
OVERFIT_BATCH_VALUE=""
OVERFIT_MODE_VALUE=""
DATASET_PATH=""
MIXTURE_PATH=""
ARGS=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --test)
      TEST_MODE=1
      shift
      ;;
    --dry-run)
      DRY_RUN_MODE=1
      shift
      ;;
    --smoke)
      SMOKE_MODE=1
      shift
      ;;
    --max_datasets=*)
      MAX_DATASETS_VALUE="${1#--max_datasets=}"
      shift
      ;;
    --max_datasets)
      MAX_DATASETS_VALUE="$2"
      shift 2
      ;;
    --overfit_batch=*)
      OVERFIT_BATCH_VALUE="${1#--overfit_batch=}"
      shift
      ;;
    --overfit_batch)
      OVERFIT_BATCH_VALUE="$2"
      shift 2
      ;;
    --overfit_mode=*)
      OVERFIT_MODE_VALUE="${1#--overfit_mode=}"
      shift
      ;;
    --overfit_mode)
      OVERFIT_MODE_VALUE="$2"
      shift 2
      ;;
    --dataset=*)
      DATASET_PATH="${1#--dataset=}"
      shift
      ;;
    --dataset)
      DATASET_PATH="$2"
      shift 2
      ;;
    --mixture=*)
      MIXTURE_PATH="${1#--mixture=}"
      shift
      ;;
    --mixture)
      MIXTURE_PATH="$2"
      shift 2
      ;;
    exp_name=*)
      CLI_EXP_NAME="${1#exp_name=}"
      ARGS+=("$1")
      shift
      ;;
    task=*|hydra.run.dir=*|++hydra.run.dir=*)
      echo "Error: '$1' is managed by the launcher. Use the positional task and G05_OUTPUT_DIR / EXP_NAME instead." >&2
      exit 1
      ;;
    logger.mode=*)
      HAS_LOGGER_MODE=1
      ARGS+=("$1")
      shift
      ;;
    model.max_steps=*|++model.max_steps=*)
      HAS_MAX_STEPS=1
      ARGS+=("$1")
      shift
      ;;
    *)
      ARGS+=("$1")
      shift
      ;;
  esac
done

if [[ "$SMOKE_MODE" != "0" && "$SMOKE_MODE" != "1" ]]; then
  echo "Error: SMOKE must be 0 or 1 (got '$SMOKE_MODE')" >&2
  exit 1
fi
if [[ "$DRY_RUN_MODE" != "0" && "$DRY_RUN_MODE" != "1" ]]; then
  echo "Error: DRY_RUN must be 0 or 1 (got '$DRY_RUN_MODE')" >&2
  exit 1
fi

if [[ "$DRY_RUN_MODE" == "1" ]]; then
  TEST_MODE=1
fi
if [[ "$SMOKE_MODE" == "1" ]]; then
  TEST_MODE=1
  export SMOKE=1
fi

if [[ "$TEST_MODE" == "1" ]]; then
  if [[ -z "$MAX_DATASETS_VALUE" && -z "${MAX_DATASETS:-}" ]]; then
    export MAX_DATASETS=1
  fi
  export MAX_EMBODIMENTS="${MAX_EMBODIMENTS:-5}"
  if [[ "$HAS_LOGGER_MODE" == "0" ]]; then
    ARGS+=("logger.mode=offline")
  fi
fi

if [[ "$SMOKE_MODE" == "1" && "$HAS_MAX_STEPS" == "0" ]]; then
  ARGS+=("model.max_steps=${SMOKE_STEPS:-2}")
fi

if [[ -n "$MAX_DATASETS_VALUE" ]]; then
  export MAX_DATASETS="$MAX_DATASETS_VALUE"
fi
if [[ -n "$OVERFIT_BATCH_VALUE" ]]; then
  ARGS+=("++overfit_batch=$OVERFIT_BATCH_VALUE")
fi
if [[ -n "$OVERFIT_MODE_VALUE" ]]; then
  ARGS+=("+overfit_mode=$OVERFIT_MODE_VALUE")
fi

# ---------------------------------------------------------------------------
# Output root, run id, and data overrides
# ---------------------------------------------------------------------------
if [[ -z "${G05_OUTPUT_DIR:-}" ]]; then
  echo "Error: G05_OUTPUT_DIR is required. Set it in the environment or repo .env." >&2
  exit 1
fi

OUT_ROOT="${G05_OUTPUT_DIR%/}"
if [[ -z "$OUT_ROOT" ]]; then
  echo "Error: G05_OUTPUT_DIR must not be '/'." >&2
  exit 1
fi

if [[ "$SMOKE_MODE" == "1" ]]; then
  if [[ -n "${G05_SMOKE_OUTPUT_DIR:-}" ]]; then
    OUT_ROOT="${G05_SMOKE_OUTPUT_DIR%/}"
  elif [[ "$OUT_ROOT" != /mnt/shared/smoke/* && "$OUT_ROOT" != /mnt/data/ora/smoke/* ]]; then
    OUT_ROOT="/mnt/shared/smoke/GalaxeaVLA__smoke__$(date +%Y%m%d-%H%M%S)"
  fi
  if [[ -z "$OUT_ROOT" ]]; then
    echo "Error: smoke output root resolved to empty." >&2
    exit 1
  fi
fi

_OUT_REAL="$(realpath -m "$OUT_ROOT")"
_REPO_REAL="$(realpath -m "$PROJECT_ROOT")"
if [[ "$_OUT_REAL" == "$_REPO_REAL" || "$_OUT_REAL" == "$_REPO_REAL/"* ]]; then
  echo "Error: output root must be outside the repository (refusing repo-local output)." >&2
  exit 1
fi
export G05_OUTPUT_DIR="$OUT_ROOT"

if [[ -n "$CLI_EXP_NAME" ]]; then
  EXP_NAME="$CLI_EXP_NAME"
fi
if [[ -z "${EXP_NAME:-}" ]]; then
  _RUN_TS="$(date +%Y-%m-%d_%H-%M-%S)"
  if [[ "$SMOKE_MODE" == "1" ]]; then
    EXP_NAME="smoke_${_RUN_TS}"
  elif [[ "$TEST_MODE" == "1" ]]; then
    EXP_NAME="test_${_RUN_TS}"
  else
    EXP_NAME="${_RUN_TS}"
  fi
fi
if [[ "$EXP_NAME" == *"/"* || "$EXP_NAME" == *".."* ]]; then
  echo "Error: EXP_NAME must be a single run-id segment without '/' or '..' (got '$EXP_NAME')." >&2
  exit 1
fi
export EXP_NAME

RUN_DIR="${OUT_ROOT}/${config}/${EXP_NAME}"
RUN_DIR_REAL="$(realpath -m "$RUN_DIR")"
if [[ "$RUN_DIR_REAL" != "$_OUT_REAL/"* ]]; then
  echo "Error: resolved run dir escapes output root: $RUN_DIR_REAL" >&2
  exit 1
fi

if [[ -n "$DATASET_PATH" && -n "$MIXTURE_PATH" ]]; then
  echo "Error: --dataset and --mixture are mutually exclusive" >&2
  exit 1
fi
if [[ -n "$DATASET_PATH" ]]; then
  DATASET_PATH="${DATASET_PATH#configs/data/}"
  DATASET_PATH="${DATASET_PATH%.yaml}"
  export OVERRIDE_DATASET="$DATASET_PATH"
  echo "[Data Override] Using dataset: $DATASET_PATH (will be patched in Python)"
elif [[ -n "$MIXTURE_PATH" ]]; then
  MIXTURE_PATH="${MIXTURE_PATH#configs/data/}"
  MIXTURE_PATH="${MIXTURE_PATH%.yaml}"
  ARGS+=("data=$MIXTURE_PATH")
  echo "[Data Override] Using mixture: $MIXTURE_PATH"
fi

MODE="train"
if [[ "$SMOKE_MODE" == "1" ]]; then
  MODE="smoke"
elif [[ "$TEST_MODE" == "1" ]]; then
  MODE="test"
fi

# ---------------------------------------------------------------------------
# Preflight: Python, deps, GPUs, task/weights/datasets
# ---------------------------------------------------------------------------
if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
  echo "Error: Python interpreter '$PYTHON_BIN' not found. source .env or set G05_PYTHON." >&2
  exit 1
fi
if ! "$PYTHON_BIN" -c 'import hydra, torch, accelerate' >/dev/null 2>&1; then
  echo "Error: Python environment is missing training dependencies (hydra/torch/accelerate)." >&2
  echo "       source .env / activate the project venv, or set G05_PYTHON to the correct interpreter." >&2
  exit 1
fi

if [[ "$DRY_RUN_MODE" != "1" ]]; then
  AVAILABLE_GPUS="$(_detect_visible_gpus)"
  AVAILABLE_GPUS="${AVAILABLE_GPUS// /}"
  if [[ -z "$AVAILABLE_GPUS" || "$AVAILABLE_GPUS" -lt 1 ]]; then
    echo "Error: no visible GPUs (check CUDA_VISIBLE_DEVICES / nvidia-smi)." >&2
    exit 1
  fi
  if [[ "$GPU" -gt "$AVAILABLE_GPUS" ]]; then
    echo "Error: requested $GPU local GPU(s), but only $AVAILABLE_GPUS are visible." >&2
    exit 1
  fi
fi

if [[ "$DRY_RUN_MODE" != "1" && -d "$RUN_DIR" ]] && \
   [[ -n "$(find "$RUN_DIR" -mindepth 1 -maxdepth 1 -print -quit 2>/dev/null)" ]]; then
  if [[ "${G05_ALLOW_EXISTING_RUN:-0}" != "1" ]]; then
    echo "Error: run dir already exists and is non-empty: $RUN_DIR" >&2
    echo "       Use a new EXP_NAME/G05_OUTPUT_DIR or set G05_ALLOW_EXISTING_RUN=1 to resume." >&2
    exit 1
  fi
  echo "[warn] G05_ALLOW_EXISTING_RUN=1: writing into existing run dir $RUN_DIR"
fi

"$PYTHON_BIN" scripts/utils/preflight_train.py "$config" "${ARGS[@]}"

# ---------------------------------------------------------------------------
# Torchrun args + dry-run
# ---------------------------------------------------------------------------
MULTINODE=0
NNODES="${WORLD_SIZE:-${MLP_WORKER_NUM:-1}}"
TORCHRUN_ARGS=()
if [[ "$NNODES" =~ ^[0-9]+$ ]] && [[ "$NNODES" -gt 1 ]]; then
  MULTINODE=1
  NODE_RANK="${RANK:-${MLP_ROLE_INDEX:-0}}"
  MASTER_ADDR_VAL="${MASTER_ADDR:-${MLP_WORKER_0_HOST:-127.0.0.1}}"
  MASTER_PORT_VAL="${MASTER_PORT:-${MLP_WORKER_0_PORT:-23456}}"
  TORCHRUN_ARGS=(
    --nproc-per-node "$GPU"
    --nnodes "$NNODES"
    --node_rank "$NODE_RANK"
    --master_addr "$MASTER_ADDR_VAL"
    --master_port "$MASTER_PORT_VAL"
  )
else
  TORCHRUN_ARGS=(
    --standalone
    --nnodes 1
    --nproc-per-node "$GPU"
  )
fi

if [[ "$DRY_RUN_MODE" == "1" ]]; then
  echo "[dry-run] task        = $config"
  echo "[dry-run] run_id      = $EXP_NAME"
  echo "[dry-run] mode        = $MODE"
  echo "[dry-run] output_root = $G05_OUTPUT_DIR"
  echo "[dry-run] run_dir     = $RUN_DIR"
  echo "[dry-run] no directory, model, checkpoint or report will be written"
  printf '[dry-run] command     = '
  printf '%q ' "$PYTHON_BIN" -m torch.distributed.run "${TORCHRUN_ARGS[@]}" \
    scripts/finetune.py "task=$config" "${ARGS[@]}"
  printf '\n'
  exit 0
fi

# ---------------------------------------------------------------------------
# Archive the reproducible run recipe before training starts
# ---------------------------------------------------------------------------
mkdir -p "$RUN_DIR/archive" "$RUN_DIR/logs"
cp "$TASK_YAML" "$RUN_DIR/archive/task.yaml"
cp "$SCRIPT_PATH" "$RUN_DIR/archive/finetune.sh"

printf '%q ' "${ORIGINAL_ARGS[@]}" > "$RUN_DIR/archive/caller_args.txt"
printf '\n' >> "$RUN_DIR/archive/caller_args.txt"
printf '%q ' "$PYTHON_BIN" -m torch.distributed.run "${TORCHRUN_ARGS[@]}" \
  scripts/finetune.py "task=$config" "${ARGS[@]}" > "$RUN_DIR/archive/launch_command.txt"
printf '\n' >> "$RUN_DIR/archive/launch_command.txt"

{
  printf 'G05_OUTPUT_DIR=%s\n' "$G05_OUTPUT_DIR"
  printf 'EXP_NAME=%s\n' "$EXP_NAME"
  printf 'MODE=%s\n' "$MODE"
  printf 'GPU_COUNT=%s\n' "$GPU"
  printf 'CUDA_VISIBLE_DEVICES=%s\n' "${CUDA_VISIBLE_DEVICES:-}"
  printf 'NPROC_PER_NODE=%s\n' "${NPROC_PER_NODE:-}"
  printf 'SMOKE=%s\n' "$SMOKE_MODE"
  printf 'DRY_RUN=%s\n' "$DRY_RUN_MODE"
  printf 'HF_HUB_OFFLINE=%s\n' "${HF_HUB_OFFLINE:-}"
} > "$RUN_DIR/archive/run_env.txt"

if command -v git >/dev/null 2>&1 && git -C "$PROJECT_ROOT" rev-parse --git-dir >/dev/null 2>&1; then
  git -C "$PROJECT_ROOT" rev-parse HEAD > "$RUN_DIR/archive/git_commit.txt"
  git -C "$PROJECT_ROOT" rev-parse --abbrev-ref HEAD > "$RUN_DIR/archive/git_branch.txt"
  git -C "$PROJECT_ROOT" status --short > "$RUN_DIR/archive/git_status.txt"
  git -C "$PROJECT_ROOT" diff > "$RUN_DIR/archive/git_diff.patch"
else
  echo "unknown" > "$RUN_DIR/archive/git_commit.txt"
  echo "unknown" > "$RUN_DIR/archive/git_branch.txt"
  : > "$RUN_DIR/archive/git_status.txt"
  : > "$RUN_DIR/archive/git_diff.patch"
fi

if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader \
    > "$RUN_DIR/archive/gpus.txt" 2>/dev/null || true
else
  echo "nvidia-smi not available" > "$RUN_DIR/archive/gpus.txt"
fi

"$PYTHON_BIN" - > "$RUN_DIR/archive/software.txt" 2>/dev/null <<'PY'
import platform
import sys

print(f"python={sys.version.split()[0]}")
print(f"platform={platform.platform()}")
for name in ("torch", "transformers", "accelerate", "hydra", "flash_attn"):
    try:
        mod = __import__(name)
        print(f"{name}={getattr(mod, '__version__', 'unknown')}")
    except Exception:
        print(f"{name}=not-installed")
try:
    import torch
    print(f"cuda={torch.version.cuda}")
    print(f"cuda_available={torch.cuda.is_available()}")
except Exception:
    pass
PY

echo "[run] mode=$MODE run_id=$EXP_NAME"
echo "[run] run_dir=$RUN_DIR"
echo "[run] console_log=$RUN_DIR/logs/train_console.log"
if [[ "$MULTINODE" == "1" ]]; then
  echo "[run] launch multi-node: nnodes=$NNODES node_rank=$NODE_RANK master=$MASTER_ADDR_VAL:$MASTER_PORT_VAL gpus_per_node=$GPU"
else
  echo "[run] launch single-node: gpus=$GPU"
fi
printf '[run] command='
cat "$RUN_DIR/archive/launch_command.txt"

CONSOLE_LOG="$RUN_DIR/logs/train_console.log"
STARTED_AT="$(date -Iseconds)"
printf '%s\n' "$STARTED_AT" > "$RUN_DIR/archive/start_time.txt"

# ---------------------------------------------------------------------------
# Exit hook: always emit the fixed final report (success/failure/interrupt)
# ---------------------------------------------------------------------------
on_exit() {
  local exit_code=$?
  trap - EXIT INT TERM
  set +e

  local status="success"
  if [[ "$exit_code" -eq 130 || "$exit_code" -eq 143 ]]; then
    status="interrupted"
  elif [[ "$exit_code" -ne 0 ]]; then
    status="failed"
  fi

  date -Iseconds > "$RUN_DIR/archive/end_time.txt"
  printf '%s\n' "$exit_code" > "$RUN_DIR/archive/train_rc.txt"
  printf '%s\n' "$status" > "$RUN_DIR/archive/train_status.txt"
  echo "[report] training status=$status exit_code=$exit_code"
  echo "[report] generating final report ..."

  local report_rc=0
  "$PYTHON_BIN" scripts/utils/final_report.py \
    --run-dir "$RUN_DIR" \
    --run-id "$EXP_NAME" \
    --task "$config" \
    --task-yaml "$TASK_YAML" \
    --train-script "$SCRIPT_PATH" \
    --archive-dir "$RUN_DIR/archive" \
    --console-log "$CONSOLE_LOG" \
    --status "$status" \
    --exit-code "$exit_code" \
    --mode "$MODE" \
    --gpu-count "$GPU" \
    --started-at "$STARTED_AT" \
    --finished-at "$(date -Iseconds)" \
    --open-loop "${G05_OPEN_LOOP:-1}" \
    --open-loop-max-datasets "${OPEN_LOOP_MAX_DATASETS:-1}" \
    --open-loop-episodes "${OPEN_LOOP_EPISODES:-1}" \
    --open-loop-max-batches "${OPEN_LOOP_MAX_BATCHES:-4}" \
    --open-loop-timeout "${OPEN_LOOP_TIMEOUT:-3600}" \
    || report_rc=$?

  if [[ "$exit_code" -eq 0 && "$report_rc" -ne 0 ]]; then
    echo "[report] ERROR: final report hook failed (rc=$report_rc)" >&2
    exit "$report_rc"
  fi
  exit "$exit_code"
}

trap on_exit EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

# ---------------------------------------------------------------------------
# Launch
# ---------------------------------------------------------------------------
set +e
"$PYTHON_BIN" -m torch.distributed.run "${TORCHRUN_ARGS[@]}" \
  scripts/finetune.py "task=$config" "${ARGS[@]}" 2>&1 | tee "$CONSOLE_LOG"
_PIPE_RC=("${PIPESTATUS[@]}")
set -e
TRAIN_RC="${_PIPE_RC[0]}"
if [[ "${_PIPE_RC[1]:-0}" -ne 0 && "$TRAIN_RC" -eq 0 ]]; then
  TRAIN_RC="${_PIPE_RC[1]}"
fi
unset _PIPE_RC
exit "$TRAIN_RC"
