#!/usr/bin/env bash
set -Eeuo pipefail

# Train seven baselines on the shared MIMIC-III ordered split with one seed,
# then run GT-cardinality Top-|Y| and train-frequency-group evaluation.
# Completed train/eval stages are skipped on rerun.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
DATAHUB="${BASELINE_DATAHUB:-$PROJECT_ROOT/data}"
DATASET="MIMIC-III"
COMMON_DATA="$DATAHUB/$DATASET/common"
MOLEREC_DATA="$DATAHUB/$DATASET/molerec"
export PYTHONPATH="$SCRIPT_DIR${PYTHONPATH:+:$PYTHONPATH}"
export BASELINE_COMMON_DATA="$COMMON_DATA"

SEED="${SEED:-42}"
CUDA_ID="${CUDA_ID:-0}"
CONFIG_ID="${CONFIG_ID:-paper_fairv3_mimiciii_seed42}"
RUN_ROOT="${RUN_ROOT:-/root/autodl-tmp/lira_med_baselines_mimiciii_seed42}"
BASELINES="${BASELINES:-safedrug molerec raremed cognet vita carmen medalign}"
EXPECTED_AVG_GT="${EXPECTED_AVG_GT:-19.774734982332156}"
AVG_GT_TOL="${AVG_GT_TOL:-0.02}"
EVAL_THRESHOLD="${EVAL_THRESHOLD:-0.5}"

SAFEDRUG_EPOCHS="${SAFEDRUG_EPOCHS:-50}"
MOLEREC_EPOCHS="${MOLEREC_EPOCHS:-50}"
RAREMED_PRETRAIN_EPOCHS="${RAREMED_PRETRAIN_EPOCHS:-30}"
RAREMED_FINETUNE_EPOCHS="${RAREMED_FINETUNE_EPOCHS:-50}"
COGNET_EPOCHS="${COGNET_EPOCHS:-50}"
VITA_EPOCHS="${VITA_EPOCHS:-100}"
CARMEN_EPOCHS="${CARMEN_EPOCHS:-400}"
MEDALIGN_EPOCHS="${MEDALIGN_EPOCHS:-1000}"

LOG_DIR="$RUN_ROOT/logs"
SUMMARY_DIR="$RUN_ROOT/summary"
mkdir -p "$LOG_DIR" "$SUMMARY_DIR"
exec > >(tee -a "$LOG_DIR/all7_seed${SEED}_$(date +%Y%m%d_%H%M%S).log") 2>&1

run_dir() {
  printf '%s/%s/%s/%s/seed_%s' "$RUN_ROOT" "$DATASET" "$1" "$CONFIG_ID" "$SEED"
}

model_name() {
  case "$1" in
    safedrug) printf 'SafeDrug_seed%s_%s' "$SEED" "$CONFIG_ID" ;;
    molerec) printf 'MoleRec_seed%s_%s' "$SEED" "$CONFIG_ID" ;;
    raremed) printf 'RAREMed_seed%s_%s' "$SEED" "$CONFIG_ID" ;;
    cognet) printf 'COGNet_seed%s_%s' "$SEED" "$CONFIG_ID" ;;
    vita) printf 'VITA_seed%s_%s' "$SEED" "$CONFIG_ID" ;;
    carmen) printf 'Carmen_seed%s_%s' "$SEED" "$CONFIG_ID" ;;
    medalign) printf 'MedAlign_seed%s_%s' "$SEED" "$CONFIG_ID" ;;
  esac
}

selected() {
  [[ " $BASELINES " == *" $1 "* ]]
}

require_file() {
  [[ -s "$1" ]] || { echo "[ERROR] required file missing: $1" >&2; return 1; }
}

require_patch() {
  local path="$1" marker="$2" label="$3"
  require_file "$path"
  if ! grep -Fq -- "$marker" "$path"; then
    echo "[ERROR] stale baseline adapter: $label" >&2
    echo "        file: $path" >&2
    echo "        missing marker: $marker" >&2
    echo "        Sync the complete local src/baselines directory before running." >&2
    return 1
  fi
}

preflight_adapters() {
  local failed=0
  require_patch "$SCRIPT_DIR/SafeDrug-mian/src/run.py" 'parser.add_argument("--seeds"' 'SafeDrug single-seed CLI' || failed=1
  require_patch "$SCRIPT_DIR/SafeDrug-mian/src/run.py" 'BASELINE_PRED_DIR' 'SafeDrug prediction export' || failed=1
  require_patch "$SCRIPT_DIR/SafeDrug-mian/src/SafeDrug.py" 'args = parser.parse_args([])' 'SafeDrug import-safe argument parser' || failed=1
  require_patch "$SCRIPT_DIR/MoleRec-master/src/training.py" 'BASELINE_PRED_NPZ' 'MoleRec prediction export' || failed=1
  require_patch "$SCRIPT_DIR/COGNet-master/src/recommend.py" 'BASELINE_PRED_NPZ' 'COGNet ranking-score export' || failed=1
  require_patch "$SCRIPT_DIR/COGNet-master/src/run.py" "'best.model'" 'COGNet best checkpoint' || failed=1
  require_patch "$SCRIPT_DIR/COGNet-master/src/run.py" 'train-only EHR adjacency' 'COGNet leakage-free EHR graph' || failed=1
  require_patch "$SCRIPT_DIR/VITA-main/codes/recommend_gumbel.py" 'BASELINE_PRED_NPZ' 'VITA ranking-score export' || failed=1
  require_patch "$SCRIPT_DIR/VITA-main/codes/run.py" 'unified ordered split' 'VITA canonical split adapter' || failed=1
  require_patch "$SCRIPT_DIR/VITA-main/codes/run.py" 'train-only EHR adjacency' 'VITA leakage-free EHR graph' || failed=1
  require_patch "$SCRIPT_DIR/Carmen-main/src/run.py" 'BASELINE_PRED_NPZ' 'Carmen prediction export' || failed=1
  require_patch "$SCRIPT_DIR/Carmen-main/src/run.py" 'DDI message-dispelling encoder enabled' 'Carmen paper DDI encoder' || failed=1
  require_patch "$SCRIPT_DIR/MedAlign-main/src/trainer.py" 'BASELINE_PRED_NPZ' 'MedAlign prediction export' || failed=1
  require_patch "$SCRIPT_DIR/RAREMed-main/src/evaluate.py" '--save_predictions' 'RAREMed prediction export' || failed=1
  require_patch "$SCRIPT_DIR/eval_npz_gt_frequency.py" 'canonical ordered test split' 'shared ordered-label alignment check' || failed=1
  if selected carmen && ! python -c 'import dgl' >/dev/null 2>&1; then
    echo "[ERROR] Carmen requires the upstream DGL dependency, but 'import dgl' failed." >&2
    failed=1
  fi
  if (( failed )); then
    echo "[ERROR] baseline adapter preflight failed; training was not started." >&2
    return 1
  fi
  echo "[CHECK] all seven baseline adapters are synchronized"
}

echo "[INFO] DATAHUB=$DATAHUB"
echo "[INFO] RUN_ROOT=$RUN_ROOT"
echo "[INFO] BASELINES=$BASELINES"
echo "[INFO] seed=$SEED cuda=$CUDA_ID"
echo "[INFO] SafeDrug paper: lr=2e-4 dim=64 dropout=0.5 target_ddi=0.06 kp=0.05"
echo "[INFO] MoleRec paper/release: lr=5e-4 dim=64 dropout=0.7 target_ddi=0.06 coef=2.5"
echo "[INFO] RAREMed paper: SMP=30 + SR=30, finetune=50, dim=512, layers=3, heads=4"
echo "[INFO] COGNet paper: lr=1e-4 batch=16 dim=64 beam=4 max_len=45 epochs=50"
echo "[INFO] VITA: supplied paper omits Appendix values; use official release defaults"
echo "[INFO] Carmen: paper omits optimizer table; use official release defaults"
echo "[INFO] MedAlign paper: lr=5e-4 batch=32 dim=64 lambda=0.95 tau=0.08 epsilon=0.06"

preflight_adapters

python -u "$SCRIPT_DIR/run_baseline.py" doctor \
  --dataset "$DATASET" \
  --data-root "$DATAHUB" \
  --output "$SUMMARY_DIR/data_doctor.json"

python - "$COMMON_DATA" "$EXPECTED_AVG_GT" "$AVG_GT_TOL" <<'PY'
import dill, sys, numpy as np
from pathlib import Path
root, expected, tol = Path(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3])
records = dill.load(open(root / 'records_final.pkl', 'rb'))
cut = int(len(records) * 2 / 3)
test_n = int(len(records[cut:]) / 2)
test = records[cut:cut + test_n]
counts = [len(adm[2]) for patient in test for adm in patient]
avg = float(np.mean(counts))
print(f'[CHECK] test patients={len(test)} visits={len(counts)} AvgGT={avg:.6f}')
if len(counts) != 2264 or abs(avg - expected) > tol:
    raise SystemExit('public MIMIC-III test split check failed')
PY

train_model() {
  local id="$1"; shift
  local dir marker
  dir="$(run_dir "$id")"
  marker="$dir/.train_complete"
  if [[ -s "$marker" ]]; then
    echo "[SKIP][TRAIN] $id already complete"
    return
  fi
  echo "[TRAIN] $id"
  PYTHONUNBUFFERED=1 PYTHONIOENCODING=utf-8 \
  python -u "$SCRIPT_DIR/run_baseline.py" train \
    --model "$id" --dataset "$DATASET" --data-root "$DATAHUB" \
    --output-root "$RUN_ROOT" --config-id "$CONFIG_ID" \
    --seed "$SEED" --device "$CUDA_ID" "$@"
  mkdir -p "$dir"
  printf 'completed %s\n' "$(date -Is)" > "$marker"
}

best_molerec_checkpoint() {
  local save_dir="$1" epoch checkpoint
  epoch="$(tail -n 1 "$save_dir/best.txt" | tr -d '[:space:]')"
  checkpoint="$(find "$save_dir" -maxdepth 1 -type f -name "Epoch_${epoch}_TARGET_*.model" | sort | tail -n 1)"
  require_file "$checkpoint"
  printf '%s' "$checkpoint"
}

has_native_prediction() {
  python - "$1" <<'PY'
import sys
import numpy as np
with np.load(sys.argv[1]) as data:
    raise SystemExit(0 if "y_pred_native" in data.files else 1)
PY
}

test_model() {
  local id="$1" dir work pred name checkpoint model_root latest_model latest_dir prefix
  dir="$(run_dir "$id")"
  work="$dir/work"
  pred="$dir/predictions/${id}_seed${SEED}_predictions.npz"
  name="$(model_name "$id")"
  mkdir -p "$dir/predictions"
  if [[ -s "$pred" ]]; then
    if [[ "$id" != "cognet" && "$id" != "vita" ]] || has_native_prediction "$pred"; then
      echo "[SKIP][TEST] $id compatible prediction NPZ exists"
      return
    fi
    echo "[REBUILD][TEST] $id NPZ predates native prediction export"
  fi
  echo "[TEST] $id -> $pred"
  case "$id" in
    safedrug|medalign)
      echo "[ERROR] $id should export predictions during its final test" >&2
      return 1
      ;;
    molerec)
      checkpoint="$(best_molerec_checkpoint "$dir/saved/$name")"
      (
        cd "$work"
        BASELINE_DATAHUB="$DATAHUB" BASELINE_DATASET="$DATASET" \
        BASELINE_MOLEREC_DATA="$MOLEREC_DATA" BASELINE_PRED_NPZ="$pred" \
        CUDA_VISIBLE_DEVICES="$CUDA_ID" python -u "$SCRIPT_DIR/MoleRec-master/src/run.py" \
          --Test --resume_path "$checkpoint" --seed "$SEED" --model_name "$name" \
          --device 0 --dim 64 --lr 0.0005 --dp 0.7 --target_ddi 0.06 --coef 2.5
      )
      ;;
    raremed)
      model_root="$work/log/mimic-iii/$name"
      latest_model="$(find "$model_root" -mindepth 2 -maxdepth 2 -type f -name 'Epoch_*_JA_*.model' \
        -printf '%T@ %p\n' | sort -n | tail -n 1 | cut -d' ' -f2-)"
      require_file "$latest_model"
      latest_dir="$(dirname "$latest_model")"
      prefix="$(basename "$latest_dir" | sed -E 's/^(log[0-9]+)_.*/\1/')"
      BASELINE_DATAHUB="$DATAHUB" BASELINE_DATASET="$DATASET" \
      CUDA_VISIBLE_DEVICES="$CUDA_ID" python -u \
        "$SCRIPT_DIR/RAREMed-main/src/evaluate.py" \
          --model_root "$model_root" --data_dir "$COMMON_DATA" \
          --output_dir "$dir/native_gt_export" --log_prefixes "$prefix" \
          --cuda 0 --batch_size 1 --save_predictions \
          --embed_dim 512 --encoder_layers 3 --nhead 4 --adapter_dim 128 \
          --lr 0.00001 --dropout 0.3 --weight_decay 0.1 \
          --weight_multi 0.03 --weight_ddi 0.7 \
          --expected_avg_gt "$EXPECTED_AVG_GT" --avg_gt_tol "$AVG_GT_TOL"
      checkpoint="$(find "$dir/native_gt_export/per_run" -maxdepth 1 -type f \
        -name '*_gt_cardinality_top_y_predictions.npz' | sort | tail -n 1)"
      require_file "$checkpoint"
      cp "$checkpoint" "$pred"
      ;;
    cognet)
      checkpoint="$work/saved/$name/best.model"
      require_file "$checkpoint"
      (
        cd "$work"
        BASELINE_DATAHUB="$DATAHUB" BASELINE_DATASET="$DATASET" \
        BASELINE_COGNET_DATA="$COMMON_DATA" BASELINE_PRED_NPZ="$pred" \
        CUDA_VISIBLE_DEVICES="$CUDA_ID" python -u "$SCRIPT_DIR/COGNet-master/src/run.py" \
          --Test --resume_path "$checkpoint" --model_name "$name" --seed "$SEED" \
          --epochs "$COGNET_EPOCHS" --lr 0.0001 --batch_size 16 \
          --emb_dim 64 --max_len 45 --beam_size 4
      )
      ;;
    vita)
      checkpoint="$work/saved/$name/best.model"
      require_file "$checkpoint"
      (
        cd "$work"
        BASELINE_DATAHUB="$DATAHUB" BASELINE_DATASET="$DATASET" \
        BASELINE_VITA_DATA="$COMMON_DATA" BASELINE_PRED_NPZ="$pred" \
        CUDA_VISIBLE_DEVICES="$CUDA_ID" python -u "$SCRIPT_DIR/VITA-main/codes/run.py" \
          --Test --resume_path "$checkpoint" --model_name "$name" --seed "$SEED" \
          --epochs "$VITA_EPOCHS" --lr 0.001 --batch_size 16 \
          --emb_dim 64 --gumbel_tau 0.6 --max_len 45 --beam_size 4
      )
      ;;
    carmen)
      checkpoint="$work/saved/$name/best.model"
      require_file "$checkpoint"
      (
        cd "$work"
        BASELINE_DATAHUB="$DATAHUB" BASELINE_DATASET="$DATASET" \
        BASELINE_CARMEN_DATA="$COMMON_DATA" BASELINE_PRED_NPZ="$pred" \
        CUDA_VISIBLE_DEVICES="$CUDA_ID" python -u "$SCRIPT_DIR/Carmen-main/src/run.py" \
          --Test --resume_path "$checkpoint" --model_name "$name" --seed "$SEED" \
          --cuda 0 --MIMIC 3 --epoch "$CARMEN_EPOCHS" --early_stop 30 \
          --lr 0.0005 --weight_decay 0.00001 --dim 64 --target_ddi 0.005 \
          --kp 0.05 --encoder main --num_layer 5 --gnn_type gat --dropout_ratio 0 \
          --ddi_encoding --p_or_m minus --JK last
      )
      ;;
  esac
  require_file "$pred"
}

evaluate_model() {
  local id="$1" dir pred out
  dir="$(run_dir "$id")"
  pred="$dir/predictions/${id}_seed${SEED}_predictions.npz"
  out="$dir/evaluation"
  if [[ -s "$out/same_metrics.csv" && \
        -s "$out/gt_cardinality_top_y_metrics.csv" && \
        -s "$out/frequency_group_metrics.csv" && \
        -s "$out/gt_cardinality_frequency_group_metrics.csv" ]]; then
    echo "[SKIP][EVAL] $id already complete"
    return
  fi
  require_file "$pred"
  python -u "$SCRIPT_DIR/eval_npz_gt_frequency.py" \
    --npz "$pred" --data_dir "$COMMON_DATA" --out_dir "$out" \
    --tag "${id}_seed${SEED}" --num_groups 5 \
    --threshold "$EVAL_THRESHOLD" \
    --expected_avg_gt "$EXPECTED_AVG_GT" --avg_gt_tol "$AVG_GT_TOL"
  printf 'completed %s\n' "$(date -Is)" > "$out/.eval_complete"
}

if selected safedrug; then
  train_model safedrug --epochs "$SAFEDRUG_EPOCHS" --lr 0.0002
fi
if selected molerec; then
  train_model molerec --epochs "$MOLEREC_EPOCHS" --lr 0.0005 --dropout 0.7
fi
if selected raremed; then
  train_model raremed --epochs "$RAREMED_FINETUNE_EPOCHS" --lr 0.00001 \
    --batch-size 1 --dropout 0.3 --weight-decay 0.1 \
    --set pretrain_epochs="$RAREMED_PRETRAIN_EPOCHS"
fi
if selected cognet; then
  train_model cognet --epochs "$COGNET_EPOCHS" --lr 0.0001 --batch-size 16
fi
if selected vita; then
  train_model vita --epochs "$VITA_EPOCHS" --lr 0.001 --batch-size 16
fi
if selected carmen; then
  train_model carmen --epochs "$CARMEN_EPOCHS" --lr 0.0005 --dropout 0 \
    --weight-decay 0.00001
fi
if selected medalign; then
  train_model medalign --epochs "$MEDALIGN_EPOCHS" --lr 0.0005 \
    --batch-size 32 --weight-decay 0
fi

for id in $BASELINES; do
  test_model "$id"
  evaluate_model "$id"
done

python - "$RUN_ROOT" "$DATASET" "$CONFIG_ID" "$SEED" "$SUMMARY_DIR" <<'PY'
import csv, json, sys
from pathlib import Path

root, dataset, config_id, seed, out = Path(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4], Path(sys.argv[5])
out.mkdir(parents=True, exist_ok=True)
base = root / dataset
same_rows, gt_rows, freq_rows, gt_freq_rows = [], [], [], []
for model_dir in sorted(p for p in base.iterdir() if p.is_dir()):
    eval_dir = model_dir / config_id / f'seed_{seed}' / 'evaluation'
    same_path = eval_dir / 'same_metrics.csv'
    gt_path = eval_dir / 'gt_cardinality_top_y_metrics.csv'
    freq_path = eval_dir / 'frequency_group_metrics.csv'
    gt_freq_path = eval_dir / 'gt_cardinality_frequency_group_metrics.csv'
    if same_path.is_file():
        with same_path.open(newline='', encoding='utf-8-sig') as handle:
            row = next(csv.DictReader(handle))
        row['baseline'] = model_dir.name
        same_rows.append(row)
    if gt_path.is_file():
        with gt_path.open(newline='', encoding='utf-8-sig') as handle:
            row = next(csv.DictReader(handle))
        row['baseline'] = model_dir.name
        gt_rows.append(row)
    if freq_path.is_file():
        with freq_path.open(newline='', encoding='utf-8-sig') as handle:
            for row in csv.DictReader(handle):
                row['baseline'] = model_dir.name
                freq_rows.append(row)
    if gt_freq_path.is_file():
        with gt_freq_path.open(newline='', encoding='utf-8-sig') as handle:
            for row in csv.DictReader(handle):
                row['baseline'] = model_dir.name
                gt_freq_rows.append(row)

def write_csv(path, rows):
    if not rows:
        return
    keys = ['baseline'] + [k for k in rows[0] if k != 'baseline']
    with path.open('w', newline='', encoding='utf-8-sig') as handle:
        writer = csv.DictWriter(handle, fieldnames=keys, extrasaction='ignore')
        writer.writeheader(); writer.writerows(rows)

write_csv(out / 'all7_seed42_same_metrics.csv', same_rows)
write_csv(out / 'all7_seed42_gt_cardinality_top_y.csv', gt_rows)
write_csv(out / 'all7_seed42_frequency_groups.csv', freq_rows)
write_csv(out / 'all7_seed42_gt_cardinality_frequency_groups.csv', gt_freq_rows)

lines = ['# Seven Baselines - MIMIC-III Seed42', '', '## Native Prediction', '',
         '| Baseline | Policy | Jaccard | F1-samples | PRAUC-samples | DDI | AvgGT | AvgPred |',
         '|---|---|---:|---:|---:|---:|---:|---:|']
for row in same_rows:
    lines.append(
        f"| {row['baseline']} | {row['prediction_policy']} | {float(row['jaccard']):.4f} | "
        f"{float(row['f1_samples']):.4f} | {float(row['prauc_samples']):.4f} | "
        f"{100*float(row['ddi_rate']):.3f}% | {float(row['avg_gt_meds']):.4f} | "
        f"{float(row['avg_pred_meds']):.4f} |"
    )
lines += ['', '## GT-cardinality Top-|Y|', '',
         '| Baseline | Jaccard | F1-samples | PRAUC-samples | DDI | AvgGT | AvgPred |',
         '|---|---:|---:|---:|---:|---:|---:|']
for row in gt_rows:
    lines.append(
        f"| {row['baseline']} | {float(row['jaccard']):.4f} | {float(row['f1_samples']):.4f} | "
        f"{float(row['prauc_samples']):.4f} | {100*float(row['ddi_rate']):.3f}% | "
        f"{float(row['avg_gt_meds']):.4f} | {float(row['avg_pred_meds']):.4f} |"
    )
lines += ['', 'GT Top-|Y| uses oracle ground-truth cardinality and is a diagnostic ranking evaluation.',
          'The main frequency-group table uses native predictions; a separate GT-cardinality group table is also saved.',
          'Frequency groups are fitted from training labels only.']
(out / 'all7_seed42_summary.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
print(f'[SAVED] {out / "all7_seed42_gt_cardinality_top_y.csv"}')
print(f'[SAVED] {out / "all7_seed42_same_metrics.csv"}')
print(f'[SAVED] {out / "all7_seed42_frequency_groups.csv"}')
print(f'[SAVED] {out / "all7_seed42_summary.md"}')
PY

echo "[DONE] logs: $LOG_DIR"
echo "[DONE] summary: $SUMMARY_DIR"
