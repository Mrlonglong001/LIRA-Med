#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
DATASET="${DATASET:-MIMIC-III}"

RUN_STAMP="$(date +%Y%m%d_%H%M%S)"
ROOT="${ROOT:-/root/autodl-tmp/lira_dynamic_router_search_$RUN_STAMP}"
SEEDS="${SEEDS:-42}"
RUNS="${RUNS:-1}"
CONFIG_IDS="${CONFIG_IDS:-}"
EPOCHS="${EPOCHS:-50}"
BATCH_SIZE="${BATCH_SIZE:-64}"
LR="${LR:-0.00075}"
DROPOUT="${DROPOUT:-0.45}"
WEIGHT_DECAY="${WEIGHT_DECAY:-0.0001}"
THRESHOLD="${THRESHOLD:-0.4}"
PENALTY="${PENALTY:-0.15}"
BENCHMARK_DIR="${BENCHMARK_DIR:-$PROJECT_ROOT/data/$DATASET/common}"

mkdir -p "$ROOT"
MANIFEST="$ROOT/search_manifest.tsv"
printf 'id\trouter_dim\trouter_hidden\trouter_dropout\tprior_strength\tprior_lambda\tgate_temperature\tmore_rank\n' > "$MANIFEST"

# Seven bounded trials. R0 is the proposed default; every other row changes
# one routing factor so the result remains interpretable.
CONFIGS=(
  'R0_default|32|64|0.10|0.25|0.001|1.0|25'
  'R1_weaker_prior|32|64|0.10|0.10|0.001|1.0|25'
  'R2_stronger_prior|32|64|0.10|0.50|0.001|1.0|25'
  'R3_no_prior_loss|32|64|0.10|0.25|0.0|1.0|25'
  'R4_stronger_prior_loss|32|64|0.10|0.25|0.005|1.0|25'
  'R5_softer_gate|32|64|0.10|0.25|0.001|1.5|25'
  'R6_rank16|32|64|0.10|0.25|0.001|1.0|16'
)

for spec in "${CONFIGS[@]}"; do
  IFS='|' read -r ID ROUTER_DIM ROUTER_HIDDEN ROUTER_DROPOUT PRIOR_STRENGTH PRIOR_LAMBDA GATE_TEMP MORE_RANK <<< "$spec"
  if [ -n "$CONFIG_IDS" ] && [[ ",$CONFIG_IDS," != *",$ID,"* ]]; then
    continue
  fi
  OUT="$ROOT/$ID"
  LOG="$ROOT/${ID}.log"
  mkdir -p "$OUT"
  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
    "$ID" "$ROUTER_DIM" "$ROUTER_HIDDEN" "$ROUTER_DROPOUT" \
    "$PRIOR_STRENGTH" "$PRIOR_LAMBDA" "$GATE_TEMP" "$MORE_RANK" >> "$MANIFEST"

  CMD=(
    python main.py run
    --runs "$RUNS"
    --seeds "$SEEDS"
    --epochs "$EPOCHS"
    --batch_size "$BATCH_SIZE"
    --lr "$LR"
    --dropout "$DROPOUT"
    --weight_decay "$WEIGHT_DECAY"
    --threshold "$THRESHOLD"
    --penalty "$PENALTY"
    --benchmark_dir "$BENCHMARK_DIR"
    --output_dir "$OUT"
    --router_dim "$ROUTER_DIM"
    --router_hidden "$ROUTER_HIDDEN"
    --router_dropout "$ROUTER_DROPOUT"
    --router_prior_strength "$PRIOR_STRENGTH"
    --router_prior_lambda "$PRIOR_LAMBDA"
    --router_gate_temperature "$GATE_TEMP"
    --more_rank "$MORE_RANK"
  )
  echo "[SEARCH] $ID" | tee "$LOG"
  echo "[CMD] ${CMD[*]}" | tee -a "$LOG"
  (
    cd "$SCRIPT_DIR"
    "${CMD[@]}"
  ) 2>&1 | tee -a "$LOG"
done

if [ "$(wc -l < "$MANIFEST")" -le 1 ]; then
  echo "[ERROR] CONFIG_IDS did not match any registered search configuration" >&2
  exit 2
fi

python "$SCRIPT_DIR/summarize_dynamic_router_search.py" --root "$ROOT"
echo "[DONE] Search report: $ROOT/dynamic_router_search_summary.md"
