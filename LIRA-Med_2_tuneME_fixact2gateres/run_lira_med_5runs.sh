#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
DATASET="${DATASET:-MIMIC-III}"

ROOT="${ROOT:-/root/autodl-tmp/lira_med_033_5runs}"
SEEDS="${SEEDS:-42,142,242,342,442}"
EPOCHS="${EPOCHS:-50}"
BATCH_SIZE="${BATCH_SIZE:-64}"
LR="${LR:-0.00075}"
DROPOUT="${DROPOUT:-0.45}"
WEIGHT_DECAY="${WEIGHT_DECAY:-0.0001}"
THRESHOLD="${THRESHOLD:-0.4}"
BENCHMARK_DIR="${BENCHMARK_DIR:-$PROJECT_ROOT/data/$DATASET/common}"
RUN_GT_EVAL="${RUN_GT_EVAL:-1}"
RUN_FREQ_EVAL="${RUN_FREQ_EVAL:-1}"
EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE:-$BATCH_SIZE}"
EVAL_DEVICE="${EVAL_DEVICE:-cuda}"
FREQ_SOURCE="${FREQ_SOURCE:-train}"
NUM_GROUPS="${NUM_GROUPS:-5}"

mkdir -p "$ROOT"
RUN_STAMP="$(date +%Y%m%d_%H%M%S)"
LOG="$ROOT/lira_med_033_5runs_${RUN_STAMP}.log"
LATEST_LOG="$ROOT/lira_med_033_5runs_latest.log"
touch "$LOG"

OMP_NUM_THREADS=1
MKL_NUM_THREADS=1
OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS MKL_NUM_THREADS OPENBLAS_NUM_THREADS
export PYTHONIOENCODING="${PYTHONIOENCODING:-utf-8}"
export LANG="${LANG:-C.UTF-8}"
export LC_ALL="${LC_ALL:-C.UTF-8}"

CMD=(
  python main.py run
  --runs 5
  --seeds "$SEEDS"
  --epochs "$EPOCHS"
  --batch_size "$BATCH_SIZE"
  --lr "$LR"
  --dropout "$DROPOUT"
  --weight_decay "$WEIGHT_DECAY"
  --threshold "$THRESHOLD"
  --output_dir "$ROOT"
)

if [ -n "$BENCHMARK_DIR" ]; then
  CMD+=(--benchmark_dir "$BENCHMARK_DIR")
fi

echo "[RUN] ${CMD[*]}" | tee -a "$LOG"
set +e
"${CMD[@]}" 2>&1 | tee -a "$LOG"
TRAIN_RC=${PIPESTATUS[0]}
set -e
cp "$LOG" "$LATEST_LOG"

if [ "$TRAIN_RC" -ne 0 ]; then
  echo "[ERROR] Training/test pipeline failed with return code $TRAIN_RC; skip GT/frequency eval." | tee -a "$LOG"
  cp "$LOG" "$LATEST_LOG"
  exit "$TRAIN_RC"
fi

if ! find "$ROOT" -name best_model.pt -print -quit | grep -q .; then
  echo "[ERROR] No best_model.pt found under ROOT=$ROOT; skip GT/frequency eval." | tee -a "$LOG"
  cp "$LOG" "$LATEST_LOG"
  exit 1
fi

if [ "$RUN_GT_EVAL" = "1" ]; then
  GT_LOG="$ROOT/gt_cardinality_top_y_eval_${RUN_STAMP}.log"
  GT_LATEST_LOG="$ROOT/gt_cardinality_top_y_eval_latest.log"
  echo "[GT_EVAL_START] $(date)" | tee -a "$LOG"
  (
    ROOT="$ROOT"
    OUT_DIR="$ROOT/gt_cardinality_top_y_eval"
    BATCH_SIZE="$EVAL_BATCH_SIZE"
    DEVICE="$EVAL_DEVICE"
    BENCHMARK_DIR="$BENCHMARK_DIR"
    bash run_eval_lira_gt_cardinality_topk.sh
  ) 2>&1 | tee "$GT_LOG"
  cp "$GT_LOG" "$GT_LATEST_LOG"
  echo "[GT_EVAL_LOG] $GT_LOG" | tee -a "$LOG"
  echo "[GT_EVAL_LATEST_LOG] $GT_LATEST_LOG" | tee -a "$LOG"
fi

if [ "$RUN_FREQ_EVAL" = "1" ]; then
  FREQ_LOG="$ROOT/frequency_group_eval_${RUN_STAMP}.log"
  FREQ_LATEST_LOG="$ROOT/frequency_group_eval_latest.log"
  echo "[FREQ_EVAL_START] $(date)" | tee -a "$LOG"
  (
    ROOT="$ROOT"
    OUT_DIR="$ROOT/frequency_group_eval"
    THRESHOLD="$THRESHOLD"
    BATCH_SIZE="$EVAL_BATCH_SIZE"
    FREQ_SOURCE="$FREQ_SOURCE"
    NUM_GROUPS="$NUM_GROUPS"
    BENCHMARK_DIR="$BENCHMARK_DIR"
    bash run_eval_lira_frequency_groups.sh
  ) 2>&1 | tee "$FREQ_LOG"
  cp "$FREQ_LOG" "$FREQ_LATEST_LOG"
  echo "[FREQ_EVAL_LOG] $FREQ_LOG" | tee -a "$LOG"
  echo "[FREQ_EVAL_LATEST_LOG] $FREQ_LATEST_LOG" | tee -a "$LOG"
fi

echo "[FINISH] $(date)" | tee -a "$LOG"
cp "$LOG" "$LATEST_LOG"
echo "[LOG] $LOG"
echo "[LATEST_LOG] $LATEST_LOG"
