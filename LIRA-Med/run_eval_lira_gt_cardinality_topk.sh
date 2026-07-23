#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
DATASET="${DATASET:-MIMIC-III}"

ROOT="${ROOT:-/root/autodl-tmp/lira_med_5runs}"
OUT_DIR="${OUT_DIR:-$ROOT/gt_cardinality_top_y_eval}"
BATCH_SIZE="${BATCH_SIZE:-64}"
BENCHMARK_DIR="${BENCHMARK_DIR:-$PROJECT_ROOT/data/$DATASET/common}"
DEVICE="${DEVICE:-cuda}"
EVAL_LOGIT_ADJUSTMENT_TAU="${EVAL_LOGIT_ADJUSTMENT_TAU:-}"
EVAL_DISABLE_LOGIT_ADJUSTMENT="${EVAL_DISABLE_LOGIT_ADJUSTMENT:-0}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
STAMP="$(date +%Y%m%d_%H%M%S)"
SUMMARY_CSV="$OUT_DIR/gt_cardinality_top_y_summary_${STAMP}.csv"
AGG_CSV="$OUT_DIR/gt_cardinality_top_y_mean_std_${STAMP}.csv"
mkdir -p "$OUT_DIR/per_run"

mapfile -t CKPTS < <(find "$ROOT" -type f -name best_model.pt | sort)
if [ "${#CKPTS[@]}" -eq 0 ]; then
  echo "No best_model.pt found under ROOT=$ROOT" >&2
  exit 1
fi

echo "Found ${#CKPTS[@]} checkpoints under ROOT=$ROOT"
echo "Summary CSV: $SUMMARY_CSV"
echo "Aggregate CSV: $AGG_CSV"

for ckpt in "${CKPTS[@]}"; do
  model_dir="$(dirname "$ckpt")"
  rel="${model_dir#$ROOT/}"
  tag="${rel//\//__}"
  config_name="${rel%%/*}"
  run_out="$OUT_DIR/per_run/$tag"
  mkdir -p "$run_out"

  cmd=(python "$SCRIPT_DIR/eval_gt_cardinality_topk.py"
    --model_dir "$model_dir"
    --batch_size "$BATCH_SIZE"
    --device "$DEVICE"
    --output_dir "$run_out"
    --tag "$tag"
    --config_name "$config_name"
    --append_csv "$SUMMARY_CSV")
  if [ -n "$BENCHMARK_DIR" ]; then
    cmd+=(--benchmark_dir "$BENCHMARK_DIR")
  fi
  if [ -n "$EVAL_LOGIT_ADJUSTMENT_TAU" ]; then
    cmd+=(--eval_logit_adjustment_tau "$EVAL_LOGIT_ADJUSTMENT_TAU")
  fi
  if [ "$EVAL_DISABLE_LOGIT_ADJUSTMENT" = "1" ]; then
    cmd+=(--eval_disable_logit_adjustment)
  fi

  echo "[EVAL] $tag"
  "${cmd[@]}" 2>&1 | tee "$run_out/eval.log"
done

python - "$SUMMARY_CSV" "$AGG_CSV" <<'PY'
import csv
import sys
from collections import defaultdict
from statistics import mean, stdev

src, dst = sys.argv[1], sys.argv[2]
with open(src, newline='', encoding='utf-8') as f:
    rows = list(csv.DictReader(f))

numeric = [
    'jaccard', 'f1_samples', 'f1_micro', 'f1_macro',
    'precision_samples', 'recall_samples',
    'prauc_samples', 'prauc_macro', 'ddi_rate',
    'avg_gt_meds', 'avg_pred_meds', 'avg_true_positives_in_top_y',
    'cardinality_mae', 'exact_cardinality_rate',
    'prob_pos_bottom20', 'prob_neg_top20', 'marginB20', 'rankRate',
]

groups = defaultdict(list)
for row in rows:
    groups[row.get('config_name') or 'unknown'].append(row)

fields = ['config_name', 'n_runs']
for name in numeric:
    fields.extend([f'{name}_mean', f'{name}_std', f'{name}_best'])

with open(dst, 'w', newline='', encoding='utf-8') as f:
    writer = csv.DictWriter(f, fieldnames=fields)
    writer.writeheader()
    for config, items in sorted(groups.items()):
        out = {'config_name': config, 'n_runs': len(items)}
        for name in numeric:
            vals = []
            for item in items:
                try:
                    vals.append(float(item[name]))
                except (KeyError, TypeError, ValueError):
                    pass
            out[f'{name}_mean'] = mean(vals) if vals else ''
            out[f'{name}_std'] = stdev(vals) if len(vals) > 1 else 0.0 if vals else ''
            out[f'{name}_best'] = max(vals) if vals else ''
        writer.writerow(out)

print(f'Aggregate CSV: {dst}')
PY

echo "Done."
