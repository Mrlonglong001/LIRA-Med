#!/usr/bin/env bash
set -Eeuo pipefail

# Validation-only grid search for the seven MIMIC-III baselines.
# Defaults are conservative for one RTX 3080 10 GB GPU.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

DATAHUB="${BASELINE_DATAHUB:-$PROJECT_ROOT/data}"
RUN_ROOT="${RUN_ROOT:-/root/autodl-tmp/lira_med_baseline_grid_mimiciii_seed42}"
DATASET="MIMIC-III"
SEED="${SEED:-42}"
CUDA_ID="${CUDA_ID:-0}"
GRID_VERSION="${GRID_VERSION:-fairv3}"

# Newest-to-oldest default order. Override with a space-separated subset.
BASELINES="${BASELINES:-medalign raremed carmen molerec cognet vita safedrug}"
MAX_JOBS="${MAX_JOBS:-1}"
GPU_MIN_FREE_MB="${GPU_MIN_FREE_MB:-7000}"
PROGRESS_INTERVAL="${PROGRESS_INTERVAL:-30}"
TRIAL_LIMIT_PER_MODEL="${TRIAL_LIMIT_PER_MODEL:-0}"
RETRY_FAILED="${RETRY_FAILED:-1}"
DRY_RUN="${DRY_RUN:-0}"

LOG_DIR="$RUN_ROOT/logs"
STATE_DIR="$RUN_ROOT/grid_state"
SUMMARY_DIR="$RUN_ROOT/summary"
PLAN_FILE="$SUMMARY_DIR/grid_plan.tsv"
DURATION_FILE="$SUMMARY_DIR/trial_durations.tsv"
MASTER_LOG="$LOG_DIR/grid_master_$(date +%Y%m%d_%H%M%S).log"
declare -a ACTIVE_PIDS=()
ACTIVE_COUNT=0

mkdir -p "$LOG_DIR" "$STATE_DIR" "$SUMMARY_DIR"
touch "$DURATION_FILE"
exec > >(tee -a "$MASTER_LOG") 2>&1

export PYTHONUNBUFFERED=1
export PYTHONIOENCODING=utf-8
export PYTHONPATH="$SCRIPT_DIR${PYTHONPATH:+:$PYTHONPATH}"
export BASELINE_DATAHUB="$DATAHUB"
export BASELINE_COMMON_DATA="$DATAHUB/$DATASET/common"
export BASELINE_GRID_SEARCH=1

if ! [[ "$MAX_JOBS" =~ ^[1-9][0-9]*$ ]]; then
  echo "[ERROR] MAX_JOBS must be a positive integer" >&2
  exit 2
fi
if ! [[ "$TRIAL_LIMIT_PER_MODEL" =~ ^[0-9]+$ ]]; then
  echo "[ERROR] TRIAL_LIMIT_PER_MODEL must be a non-negative integer" >&2
  exit 2
fi

if (( MAX_JOBS > 1 )); then
  echo "[WARN] $MAX_JOBS jobs will share one GPU. RTX 3080 10 GB may OOM or slow down."
  echo "[WARN] Heavy models should normally use MAX_JOBS=1."
fi

selected() {
  [[ " $BASELINES " == *" $1 "* ]]
}

value_tag() {
  printf '%s' "$1" | sed -e 's/-/m/g' -e 's/\./p/g' -e 's/+//g'
}

emit_trial() {
  local model="$1" config_id="$2" epochs="$3" args="$4"
  if (( TRIAL_LIMIT_PER_MODEL > 0 && MODEL_TRIAL_COUNT >= TRIAL_LIMIT_PER_MODEL )); then
    return
  fi
  config_id="${GRID_VERSION}_${config_id}"
  printf '%s\t%s\t%s\t%s\n' "$model" "$config_id" "$epochs" "$args" >> "$PLAN_FILE.tmp"
  MODEL_TRIAL_COUNT=$((MODEL_TRIAL_COUNT + 1))
}

generate_plan() {
  : > "$PLAN_FILE.tmp"
  local model lr dropout target kp coef dim batch weight_ddi weight_multi weight_decay gumbel_tau id

  for model in medalign raremed carmen molerec cognet vita safedrug; do
    selected "$model" || continue
    MODEL_TRIAL_COUNT=0
    case "$model" in
      medalign)
        for lr in 0.0003 0.0005 0.001; do
          for target in 0.05 0.06 0.08; do
            for kp in 0.05 0.08 0.10; do
              id="grid_lr$(value_tag "$lr")_ddi$(value_tag "$target")_kp$(value_tag "$kp")"
              emit_trial "$model" "$id" 1000 "--lr $lr --set target_ddi=$target --set kp=$kp"
            done
          done
        done
        ;;
      raremed)
        for lr in 0.000005 0.00001 0.00002; do
          for weight_multi in 0.01 0.03 0.05; do
            for weight_ddi in 0.3 0.7; do
              id="grid_lr$(value_tag "$lr")_wmulti$(value_tag "$weight_multi")_wddi$(value_tag "$weight_ddi")"
              emit_trial "$model" "$id" 50 "--lr $lr --dropout 0.3 --set weight_multi=$weight_multi --set weight_ddi=$weight_ddi --set pretrain_epochs=30"
            done
          done
        done
        ;;
      carmen)
        for lr in 0.0003 0.0005 0.001; do
          for dropout in 0.0 0.2 0.4; do
            for weight_decay in 0 0.00001 0.0001; do
              id="grid_lr$(value_tag "$lr")_do$(value_tag "$dropout")_wd$(value_tag "$weight_decay")"
              emit_trial "$model" "$id" 400 "--lr $lr --dropout $dropout --weight-decay $weight_decay"
            done
          done
        done
        ;;
      molerec)
        for lr in 0.0003 0.0005 0.001; do
          for dropout in 0.5 0.7 0.8; do
            for coef in 1.0 2.5 5.0; do
              id="grid_lr$(value_tag "$lr")_do$(value_tag "$dropout")_coef$(value_tag "$coef")"
              emit_trial "$model" "$id" 50 "--lr $lr --dropout $dropout --set coef=$coef"
            done
          done
        done
        ;;
      cognet)
        for lr in 0.00005 0.0001 0.0002; do
          for dim in 64 128; do
            for batch in 8 16 32; do
              id="grid_lr$(value_tag "$lr")_d${dim}_bs${batch}"
              emit_trial "$model" "$id" 50 "--lr $lr --batch-size $batch --set emb_dim=$dim"
            done
          done
        done
        ;;
      vita)
        for lr in 0.0005 0.001 0.002; do
          for batch in 8 16 32; do
            for gumbel_tau in 0.4 0.6; do
              id="grid_lr$(value_tag "$lr")_bs${batch}_gtau$(value_tag "$gumbel_tau")"
              emit_trial "$model" "$id" 100 "--lr $lr --batch-size $batch --set emb_dim=64 --set gumbel_tau=$gumbel_tau"
            done
          done
        done
        ;;
      safedrug)
        for lr in 0.0001 0.0002 0.0005; do
          for target in 0.05 0.06 0.08; do
            for kp in 0.03 0.05 0.08; do
              id="grid_lr$(value_tag "$lr")_ddi$(value_tag "$target")_kp$(value_tag "$kp")"
              emit_trial "$model" "$id" 50 "--lr $lr --set target_ddi=$target --set kp=$kp"
            done
          done
        done
        ;;
    esac
    echo "[PLAN] $model trials=$MODEL_TRIAL_COUNT"
  done

  mv "$PLAN_FILE.tmp" "$PLAN_FILE"
}

human_seconds() {
  local total="${1:-0}" days hours mins
  (( total < 0 )) && total=0
  days=$((total / 86400))
  hours=$(((total % 86400) / 3600))
  mins=$(((total % 3600) / 60))
  if (( days > 0 )); then
    printf '%dd %02dh %02dm' "$days" "$hours" "$mins"
  else
    printf '%02dh %02dm' "$hours" "$mins"
  fi
}

gpu_status() {
  if ! command -v nvidia-smi >/dev/null 2>&1; then
    printf 'nvidia-smi unavailable'
    return
  fi
  nvidia-smi --query-gpu=memory.used,memory.free,utilization.gpu \
    --format=csv,noheader,nounits -i "$CUDA_ID" 2>/dev/null | \
    awk -F',' '{gsub(/ /, "", $0); printf "used=%sMB free=%sMB util=%s%%", $1, $2, $3}'
}

count_statuses() {
  PLAN_DONE=0
  PLAN_FAILED=0
  PLAN_TOTAL=0
  local model config_id epochs args
  while IFS=$'\t' read -r model config_id epochs args; do
    [[ -n "$model" ]] || continue
    PLAN_TOTAL=$((PLAN_TOTAL + 1))
    [[ -s "$STATE_DIR/$model/$config_id.done" ]] && PLAN_DONE=$((PLAN_DONE + 1))
    [[ -s "$STATE_DIR/$model/$config_id.failed" ]] && PLAN_FAILED=$((PLAN_FAILED + 1))
  done < "$PLAN_FILE"
  return 0
}

refresh_jobs() {
  local running_list pid
  local -a alive=()
  running_list="$(jobs -pr)"
  for pid in "${ACTIVE_PIDS[@]:-}"; do
    [[ -n "$pid" ]] || continue
    if grep -qx "$pid" <<< "$running_list"; then
      alive+=("$pid")
    else
      wait "$pid" 2>/dev/null || true
    fi
  done
  ACTIVE_PIDS=("${alive[@]:-}")
  if [[ -n "${ACTIVE_PIDS[0]:-}" ]]; then
    ACTIVE_COUNT="${#ACTIVE_PIDS[@]}"
  else
    ACTIVE_PIDS=()
    ACTIVE_COUNT=0
  fi
}

print_progress() {
  count_statuses
  local running pending now elapsed avg eta successful_seconds successful_count
  refresh_jobs
  running="$ACTIVE_COUNT"
  pending=$((PLAN_TOTAL - PLAN_DONE - PLAN_FAILED - running))
  (( pending < 0 )) && pending=0
  now="$(date +%s)"
  elapsed=$((now - SCRIPT_START))
  successful_seconds="$(awk -F'\t' '$4=="DONE" {s+=$3; n++} END {print s+0}' "$DURATION_FILE")"
  successful_count="$(awk -F'\t' '$4=="DONE" {n++} END {print n+0}' "$DURATION_FILE")"
  if (( successful_count > 0 )); then
    avg=$((successful_seconds / successful_count))
    eta=$(((pending + running) * avg / MAX_JOBS))
    printf '[PROGRESS] done=%d/%d running=%d failed=%d pending=%d elapsed=%s observed_eta=%s | %s\n' \
      "$PLAN_DONE" "$PLAN_TOTAL" "$running" "$PLAN_FAILED" "$pending" \
      "$(human_seconds "$elapsed")" "$(human_seconds "$eta")" "$(gpu_status)"
  else
    printf '[PROGRESS] done=%d/%d running=%d failed=%d pending=%d elapsed=%s eta=calibrating | %s\n' \
      "$PLAN_DONE" "$PLAN_TOTAL" "$running" "$PLAN_FAILED" "$pending" \
      "$(human_seconds "$elapsed")" "$(gpu_status)"
  fi
}

wait_for_gpu() {
  (( DRY_RUN == 1 )) && return
  command -v nvidia-smi >/dev/null 2>&1 || return
  local free
  while true; do
    free="$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits \
      -i "$CUDA_ID" 2>/dev/null | head -n1 | tr -dc '0-9')"
    if [[ -n "$free" ]] && (( free >= GPU_MIN_FREE_MB )); then
      return
    fi
    echo "[GPU-WAIT] free=${free:-unknown}MB, need >=${GPU_MIN_FREE_MB}MB"
    print_progress
    sleep "$PROGRESS_INTERVAL"
  done
}

wait_for_slot() {
  while true; do
    refresh_jobs
    (( ACTIVE_COUNT < MAX_JOBS )) && return
    print_progress
    sleep "$PROGRESS_INTERVAL"
  done
}

run_trial() {
  local model="$1" config_id="$2" epochs="$3"
  shift 3
  local state_model="$STATE_DIR/$model"
  local done_marker="$state_model/$config_id.done"
  local failed_marker="$state_model/$config_id.failed"
  local dry_marker="$state_model/$config_id.dryrun_ok"
  local trial_log="$LOG_DIR/${model}_${config_id}.log"
  local started finished seconds rc validation_metrics
  local -a command

  mkdir -p "$state_model"
  if [[ -s "$done_marker" ]]; then
    echo "[SKIP] $model/$config_id already complete"
    return 0
  fi
  if [[ -s "$failed_marker" && "$RETRY_FAILED" != "1" ]]; then
    echo "[SKIP] $model/$config_id previously failed; RETRY_FAILED=0"
    return 0
  fi
  rm -f "$failed_marker" "$dry_marker"

  command=(
    python -u "$SCRIPT_DIR/run_baseline.py" train
    --model "$model"
    --dataset "$DATASET"
    --data-root "$DATAHUB"
    --output-root "$RUN_ROOT"
    --config-id "$config_id"
    --seed "$SEED"
    --device "$CUDA_ID"
    --epochs "$epochs"
    "$@"
  )
  (( DRY_RUN == 1 )) && command+=(--dry-run)

  echo "[START] model=$model config=$config_id epochs=$epochs"
  printf '[COMMAND]'
  printf ' %q' "${command[@]}"
  printf '\n'
  started="$(date +%s)"
  set +e
  stdbuf -oL -eL "${command[@]}" 2>&1 | \
    sed -u "s/^/[$model][$config_id] /" | tee -a "$trial_log"
  rc="${PIPESTATUS[0]}"
  set -e
  finished="$(date +%s)"
  seconds=$((finished - started))

  if (( DRY_RUN == 1 )); then
    if (( rc == 0 )); then
      printf 'dry-run completed %s\n' "$(date -Is)" > "$dry_marker"
      printf '%s\t%s\t%s\tDRYRUN\n' "$model" "$config_id" "$seconds" >> "$DURATION_FILE"
      echo "[DRY-RUN-OK] $model/$config_id"
    else
      printf 'dry-run failed rc=%s %s\n' "$rc" "$(date -Is)" > "$failed_marker"
      printf '%s\t%s\t%s\tFAILED\n' "$model" "$config_id" "$seconds" >> "$DURATION_FILE"
      echo "[FAILED] $model/$config_id rc=$rc"
    fi
    return 0
  fi

  validation_metrics="$RUN_ROOT/$DATASET/$model/$config_id/seed_$SEED/validation_metrics.json"
  if (( rc == 0 )) && [[ ! -s "$validation_metrics" ]]; then
    echo "[FAILED] $model/$config_id produced no validation_metrics.json" >&2
    rc=3
  fi
  if (( rc == 0 )) && ! python -c 'import json,math,sys; x=json.load(open(sys.argv[1], encoding="utf-8")); keys=("best_validation_epoch","best_validation_jaccard","validation_prauc","validation_ddi_rate"); assert all(k in x for k in keys); assert all(math.isfinite(float(x[k])) for k in keys[1:])' "$validation_metrics"; then
    echo "[FAILED] $model/$config_id produced invalid validation metrics" >&2
    rc=4
  fi

  if (( rc == 0 )); then
    printf 'completed %s seconds=%s\n' "$(date -Is)" "$seconds" > "$done_marker"
    printf '%s\t%s\t%s\tDONE\n' "$model" "$config_id" "$seconds" >> "$DURATION_FILE"
    echo "[DONE] $model/$config_id runtime=$(human_seconds "$seconds")"
  else
    printf 'failed rc=%s %s seconds=%s\n' "$rc" "$(date -Is)" "$seconds" > "$failed_marker"
    printf '%s\t%s\t%s\tFAILED\n' "$model" "$config_id" "$seconds" >> "$DURATION_FILE"
    echo "[FAILED] $model/$config_id rc=$rc runtime=$(human_seconds "$seconds")"
  fi
  return 0
}

wait_for_model_jobs() {
  refresh_jobs
  while (( ACTIVE_COUNT > 0 )); do
    print_progress
    sleep "$PROGRESS_INTERVAL"
    refresh_jobs
  done
}

summarize_grid() {
  python - "$PLAN_FILE" "$STATE_DIR" "$RUN_ROOT" "$SUMMARY_DIR" "$DATASET" "$SEED" <<'PY'
import csv
import json
import math
import re
import sys
from pathlib import Path

plan_path, state_root, run_root, summary_root, dataset, seed = sys.argv[1:]
plan_path = Path(plan_path)
state_root = Path(state_root)
run_root = Path(run_root)
summary_root = Path(summary_root)
summary_root.mkdir(parents=True, exist_ok=True)

rows = []
ja_ddi_re = re.compile(r"JA_([0-9]+(?:\.[0-9]+)?)_DDI_([0-9]+(?:\.[0-9]+)?)")

with plan_path.open(encoding="utf-8") as handle:
    for line in handle:
        model, config_id, epochs, args = line.rstrip("\n").split("\t", 3)
        done = state_root / model / f"{config_id}.done"
        failed = state_root / model / f"{config_id}.failed"
        status = "done" if done.exists() else "failed" if failed.exists() else "pending"
        trial_dir = run_root / dataset / model / config_id / f"seed_{seed}"
        val_ja = math.nan
        val_ddi = math.nan
        val_prauc = math.nan
        best_epoch = ""
        evidence = ""

        metrics_files = list(trial_dir.rglob("validation_metrics.json")) if trial_dir.exists() else []
        if metrics_files:
            metrics_path = metrics_files[0]
            try:
                metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
                val_ja = float(metrics["best_validation_jaccard"])
                val_ddi = float(metrics.get("validation_ddi_rate", math.nan))
                val_prauc = float(metrics.get("validation_prauc", math.nan))
                best_epoch = metrics.get("best_validation_epoch", "")
                evidence = str(metrics_path)
            except Exception:
                pass

        if math.isnan(val_ja) and trial_dir.exists():
            candidates = []
            for path in trial_dir.rglob("*"):
                if not path.is_file():
                    continue
                match = ja_ddi_re.search(path.name)
                if match:
                    candidates.append((float(match.group(1)), float(match.group(2)), path))
            if candidates:
                val_ja, val_ddi, path = max(candidates, key=lambda item: item[0])
                epoch_match = re.search(r"Epoch_([0-9]+)", path.name)
                best_epoch = epoch_match.group(1) if epoch_match else ""
                evidence = str(path)

        rows.append({
            "model": model,
            "config_id": config_id,
            "status": status,
            "validation_jaccard": "" if math.isnan(val_ja) else f"{val_ja:.8f}",
            "validation_prauc": "" if math.isnan(val_prauc) else f"{val_prauc:.8f}",
            "validation_ddi_rate": "" if math.isnan(val_ddi) else f"{val_ddi:.8f}",
            "best_epoch": best_epoch,
            "max_epochs": epochs,
            "args": args,
            "evidence": evidence,
        })

fields = list(rows[0]) if rows else []
csv_path = summary_root / "grid_results.csv"
with csv_path.open("w", newline="", encoding="utf-8-sig") as handle:
    writer = csv.DictWriter(handle, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)

model_order = []
for row in rows:
    if row["model"] not in model_order:
        model_order.append(row["model"])

best_rows = []
for model in model_order:
    available = [
        r for r in rows
        if r["model"] == model and r["status"] == "done" and r["validation_jaccard"]
    ]
    if available:
        max_jaccard = max(float(r["validation_jaccard"]) for r in available)
        near_best = [
            r for r in available
            if max_jaccard - float(r["validation_jaccard"]) < 0.001
        ]
        def selection_key(row):
            prauc = float(row["validation_prauc"]) if row["validation_prauc"] else -math.inf
            ddi = float(row["validation_ddi_rate"]) if row["validation_ddi_rate"] else math.inf
            return prauc, -ddi, float(row["validation_jaccard"])
        best_rows.append(max(near_best, key=selection_key))

best_path = summary_root / "best_by_model.csv"
with best_path.open("w", newline="", encoding="utf-8-sig") as handle:
    writer = csv.DictWriter(handle, fieldnames=fields)
    writer.writeheader()
    writer.writerows(best_rows)

md = ["# Baseline Grid Search Results", ""]
md.append("Selection uses validation Jaccard with a <0.001 near-tie band, then higher validation PRAUC and lower validation DDI. Empty rows are pending or failed trials.")
md.append("")
md.append("| Model | Best config | Val Jaccard | Val PRAUC | Val DDI | Best epoch |")
md.append("|---|---|---:|---:|---:|---:|")
for row in best_rows:
    md.append(
        f"| {row['model']} | `{row['config_id']}` | {row['validation_jaccard']} | "
        f"{row['validation_prauc'] or '-'} | {row['validation_ddi_rate'] or '-'} | "
        f"{row['best_epoch'] or '-'} |"
    )
md.append("")
md.append("Full trial-level results are stored in `grid_results.csv`.")
(summary_root / "grid_results.md").write_text("\n".join(md) + "\n", encoding="utf-8")

print(f"[SUMMARY] {csv_path}")
print(f"[SUMMARY] {best_path}")
print(f"[SUMMARY] {summary_root / 'grid_results.md'}")
PY
}

trap 'echo "[INTERRUPT] stopping child jobs"; for pid in "${ACTIVE_PIDS[@]:-}"; do kill "$pid" 2>/dev/null || true; done; exit 130' INT TERM

SCRIPT_START="$(date +%s)"
echo "============================================================"
echo " MIMIC-III baseline validation grid"
echo " seed=$SEED gpu=$CUDA_ID max_jobs=$MAX_JOBS min_free=${GPU_MIN_FREE_MB}MB"
echo " protocol=$GRID_VERSION"
echo " models=$BASELINES"
echo " output=$RUN_ROOT"
echo " grid mode: validation only; test evaluation disabled"
echo "============================================================"

if selected carmen && ! python -c 'import dgl' >/dev/null 2>&1; then
  echo "[ERROR] Carmen requires the upstream DGL dependency, but 'import dgl' failed." >&2
  exit 2
fi

python -u "$SCRIPT_DIR/run_baseline.py" doctor \
  --dataset "$DATASET" --data-root "$DATAHUB" \
  --output "$SUMMARY_DIR/data_doctor.json"

generate_plan
count_statuses
echo "[PLAN] total=$PLAN_TOTAL file=$PLAN_FILE"
print_progress

CURRENT_MODEL=""
while IFS=$'\t' read -r model config_id epochs arg_string; do
  [[ -n "$model" ]] || continue
  if [[ "$CURRENT_MODEL" != "$model" ]]; then
    if [[ -n "$CURRENT_MODEL" ]]; then
      wait_for_model_jobs
      summarize_grid
      echo "[MODEL-DONE] $CURRENT_MODEL"
    fi
    CURRENT_MODEL="$model"
    echo "============================================================"
    echo "[MODEL-START] $model"
    echo "============================================================"
  fi

  if [[ -s "$STATE_DIR/$model/$config_id.done" ]]; then
    echo "[SKIP] $model/$config_id already complete"
    continue
  fi
  wait_for_slot
  wait_for_gpu
  read -r -a extra_args <<< "$arg_string"
  run_trial "$model" "$config_id" "$epochs" "${extra_args[@]}" &
  ACTIVE_PIDS+=("$!")
done < "$PLAN_FILE"

wait_for_model_jobs
[[ -n "$CURRENT_MODEL" ]] && echo "[MODEL-DONE] $CURRENT_MODEL"
summarize_grid
print_progress

count_statuses
if (( DRY_RUN == 1 )); then
  echo "[DRY-RUN-COMPLETE] commands and run manifests were generated; no training was started"
  exit 0
fi
if (( PLAN_FAILED > 0 )); then
  echo "[COMPLETE-WITH-FAILURES] failed=$PLAN_FAILED; rerun with RETRY_FAILED=1"
  exit 1
fi
echo "[COMPLETE] all planned trials finished"
