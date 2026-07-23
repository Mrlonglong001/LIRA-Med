#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
DATASET="${DATASET:-MIMIC-III}"

ROOT="${ROOT:-/root/autodl-tmp/lira_med_5runs}"
OUT_DIR="${OUT_DIR:-$ROOT/frequency_group_eval}"
BENCHMARK_DIR="${BENCHMARK_DIR:-$PROJECT_ROOT/data/$DATASET/common}"
THRESHOLD="${THRESHOLD:-0.4}"
BATCH_SIZE="${BATCH_SIZE:-64}"
FREQ_SOURCE="${FREQ_SOURCE:-train}"
NUM_GROUPS="${NUM_GROUPS:-5}"

cmd=(
  python eval_frequency_groups.py
  --model_dir "$ROOT"
  --output_dir "$OUT_DIR"
  --threshold "$THRESHOLD"
  --batch_size "$BATCH_SIZE"
  --freq_source "$FREQ_SOURCE"
  --num_groups "$NUM_GROUPS"
  --eval_all_runs
)

if [ -n "$BENCHMARK_DIR" ]; then
  cmd+=(--benchmark_dir "$BENCHMARK_DIR")
fi

echo "[RUN] ${cmd[*]}"
"${cmd[@]}"
