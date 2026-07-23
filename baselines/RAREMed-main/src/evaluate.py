# -*- coding: utf-8 -*-
"""GT-cardinality-controlled Top-|Y| evaluation for RAREMed.

For every test visit i, predict exactly |Y_i| medicines by selecting the
highest-probability labels. This is a post-hoc ranking diagnostic and does not
retrain or tune a threshold.
"""

import argparse
import csv
import json
import os
import re
import sys
from pathlib import Path

import dill
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    jaccard_score,
    precision_score,
    recall_score,
)

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from models.RAREMed import RAREMed


def _default_data_dir():
    hub = os.environ.get('BASELINE_DATAHUB')
    if hub:
        dataset = os.environ.get('BASELINE_DATASET', 'MIMIC-III')
        aliases = {'mimic-iii': 'MIMIC-III', 'mimic3': 'MIMIC-III', 'mimic-iv': 'MIMIC-IV', 'mimic4': 'MIMIC-IV'}
        dataset = aliases.get(str(dataset).lower(), dataset)
        return str(Path(hub) / dataset / 'common')
    cur = SCRIPT_DIR
    for _ in range(10):
        candidate = cur / 'data'
        if (candidate / 'MIMIC-III').is_dir() and (candidate / 'MIMIC-IV').is_dir():
            return str(candidate / 'MIMIC-III' / 'common')
        if cur.parent == cur:
            break
        cur = cur.parent
    return str(SCRIPT_DIR.parents[2] / 'data' / 'MIMIC-III' / 'common')


def parse_args():
    parser = argparse.ArgumentParser(description="RAREMed GT-cardinality Top-|Y| evaluator")
    parser.add_argument("--model_root", default="/root/autodl-tmp/RAREMed-main/src/log/mimic-iii/RAREMed")
    parser.add_argument("--data_dir", default=_default_data_dir())
    parser.add_argument("--output_dir", default=None)
    parser.add_argument("--log_prefixes", default="log0,log2,log4,log6,log8",
                        help="Comma-separated training log prefixes, or 'all'.")
    parser.add_argument("--cuda", type=int, default=0)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--save_predictions", action="store_true")
    parser.add_argument("--expected_avg_gt", type=float, default=19.774734982332156)
    parser.add_argument("--avg_gt_tol", type=float, default=0.02)
    parser.add_argument("--threshold", type=float, default=0.5)

    # Architecture/training args needed to rebuild the checkpointed RAREMed model.
    parser.add_argument("--model_name", default="RAREMed")
    parser.add_argument("--dataset", default="mimic-iii")
    parser.add_argument("--embed_dim", type=int, default=512)
    parser.add_argument("--encoder_layers", type=int, default=3)
    parser.add_argument("--nhead", type=int, default=4)
    parser.add_argument("--adapter_dim", type=int, default=128)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--weight_decay", type=float, default=0.1)
    parser.add_argument("--weight_multi", type=float, default=0.03)
    parser.add_argument("--weight_ddi", type=float, default=0.7)
    parser.add_argument("--patient_seperate", action="store_true")
    parser.add_argument("--seg_rel_emb", action="store_false", default=True)
    parser.add_argument("--seed", type=int, default=1203)
    return parser.parse_args()


def torch_load(path, map_location):
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=map_location)


def add_mask_token(voc):
    voc.word2idx["[MASK]"] = len(voc.word2idx)
    voc.idx2word[len(voc.idx2word)] = "[MASK]"


def load_test_data(data_dir, batch_size):
    data_dir = Path(data_dir)
    data = dill.load(open(data_dir / "records_final.pkl", "rb"))
    voc = dill.load(open(data_dir / "voc_final.pkl", "rb"))
    ddi_adj = dill.load(open(data_dir / "ddi_A_final.pkl", "rb"))

    diag_voc, pro_voc, med_voc = voc["diag_voc"], voc["pro_voc"], voc["med_voc"]
    add_mask_token(diag_voc)
    add_mask_token(pro_voc)

    split_point = int(len(data) * 2 / 3)
    val_len = int(len(data[split_point:]) / 2)
    # Align with LIRA-Med/HAC-Rec public-data protocol:
    # train=first 2/3, test=first half of the remainder, val=second half.
    data_test_patients = data[split_point:split_point + val_len]
    data_test_visits = [visit for patient in data_test_patients for visit in patient]
    data_test_batches = [
        data_test_visits[i:min(i + batch_size, len(data_test_visits))]
        for i in range(0, len(data_test_visits), batch_size)
    ]
    voc_size = (len(diag_voc.idx2word), len(pro_voc.idx2word), len(med_voc.idx2word))
    return data_test_batches, voc_size, ddi_adj


def log_sort_key(path):
    match = re.match(r"log(\d+)_", path.name)
    return int(match.group(1)) if match else 10**9


def discover_model_paths(model_root, log_prefixes):
    root = Path(model_root)
    if not root.exists():
        raise FileNotFoundError(f"model_root does not exist: {root}")

    if log_prefixes.strip().lower() == "all":
        dirs = [p for p in root.iterdir() if p.is_dir() and re.match(r"log\d+_Seed_", p.name)]
    else:
        dirs = []
        for prefix in [x.strip() for x in log_prefixes.split(",") if x.strip()]:
            matched = sorted([p for p in root.iterdir() if p.is_dir() and p.name.startswith(prefix + "_")])
            if not matched:
                raise FileNotFoundError(f"No directory found for prefix {prefix} under {root}")
            dirs.append(matched[0])

    model_paths = []
    for d in sorted(dirs, key=log_sort_key):
        candidates = [p for p in d.iterdir() if p.is_file() and p.name.endswith(".model") and not p.name.endswith(".pretrained_model")]
        if not candidates:
            raise FileNotFoundError(f"No .model file found in {d}")
        model_paths.append(max(candidates, key=lambda p: p.stat().st_mtime))
    return model_paths


def make_top_y_pred(y_true, y_prob):
    y_true = (y_true > 0.5).astype(np.int8)
    y_pred = np.zeros_like(y_true, dtype=np.int8)
    n_labels = y_true.shape[1]
    labels = []
    for i in range(y_true.shape[0]):
        k = int(y_true[i].sum())
        if k <= 0:
            labels.append([])
            continue
        k = min(k, n_labels)
        if k == n_labels:
            idx = np.arange(n_labels)
        else:
            idx = np.argpartition(-y_prob[i], k - 1)[:k]
        idx = sorted(int(x) for x in idx)
        y_pred[i, idx] = 1
        labels.append(idx)
    return y_pred, labels


def calc_ddi_rate_from_pred(y_pred, ddi_adj):
    all_pairs, ddi_pairs = 0, 0
    for row in y_pred:
        meds = np.where(row == 1)[0]
        for a in range(len(meds)):
            for b in range(a + 1, len(meds)):
                i, j = int(meds[a]), int(meds[b])
                all_pairs += 1
                if ddi_adj[i, j] == 1 or ddi_adj[j, i] == 1:
                    ddi_pairs += 1
    return float(ddi_pairs / all_pairs) if all_pairs else 0.0


def prauc_macro(y_true, y_prob):
    vals = []
    for j in range(y_true.shape[1]):
        if np.sum(y_true[:, j]) > 0:
            vals.append(average_precision_score(y_true[:, j], y_prob[:, j]))
    return float(np.mean(vals)) if vals else 0.0


def rank_diagnostics(y_true, y_prob, frac=0.20):
    pos_bottom_means, neg_top_means, margins, rank_rates = [], [], [], []
    for yt, yp in zip(y_true, y_prob):
        pos_scores = yp[yt > 0.5]
        neg_scores = yp[yt <= 0.5]
        if pos_scores.size == 0 or neg_scores.size == 0:
            continue
        n_pos = max(1, int(np.ceil(pos_scores.size * frac)))
        n_neg = max(1, int(np.ceil(neg_scores.size * frac)))
        pos_bottom = np.sort(pos_scores)[:n_pos]
        neg_top = np.sort(neg_scores)[-n_neg:]
        pos_mean = float(np.mean(pos_bottom))
        neg_mean = float(np.mean(neg_top))
        pos_bottom_means.append(pos_mean)
        neg_top_means.append(neg_mean)
        margins.append(pos_mean - neg_mean)
        pair_cmp = pos_scores[:, None] - neg_scores[None, :]
        rank_rates.append(float(np.mean((pair_cmp > 0).astype(float) + 0.5 * (pair_cmp == 0))))
    if not pos_bottom_means:
        return {"prob_pos_bottom20": 0.0, "prob_neg_top20": 0.0, "marginB20": 0.0, "rankRate": 0.0}
    return {
        "prob_pos_bottom20": float(np.mean(pos_bottom_means)),
        "prob_neg_top20": float(np.mean(neg_top_means)),
        "marginB20": float(np.mean(margins)),
        "rankRate": float(np.mean(rank_rates)),
    }


def evaluate_one(args, model_path, data_test, voc_size, ddi_adj, device):
    model = RAREMed(args, voc_size, ddi_adj)
    state = torch_load(model_path, map_location=device)
    model.load_state_dict(state)
    model.to(device=device)
    model.eval()

    y_true_rows, y_prob_rows = [], []
    with torch.no_grad():
        for batch in data_test:
            result, _ = model(batch)
            probs = F.sigmoid(result).detach().cpu().numpy()
            for adm, prob in zip(batch, probs):
                y = np.zeros(voc_size[2], dtype=np.int8)
                y[adm[2]] = 1
                y_true_rows.append(y)
                y_prob_rows.append(prob.astype(np.float32))

    y_true = np.vstack(y_true_rows)
    y_prob = np.vstack(y_prob_rows)
    y_pred, pred_labels = make_top_y_pred(y_true, y_prob)
    y_pred_native = (y_prob >= args.threshold).astype(np.int8)

    true_counts = y_true.sum(axis=1)
    pred_counts = y_pred.sum(axis=1)
    tp_counts = (y_true * y_pred).sum(axis=1)
    metrics = {
        "run_name": model_path.parent.name,
        "model_path": str(model_path),
        "n_samples": int(y_true.shape[0]),
        "n_labels": int(y_true.shape[1]),
        "avg_gt_meds": float(true_counts.mean()),
        "avg_pred_meds": float(pred_counts.mean()),
        "cardinality_mae": float(np.abs(pred_counts - true_counts).mean()),
        "exact_cardinality_rate": float(np.mean(pred_counts == true_counts)),
        "avg_true_positives_in_top_y": float(tp_counts.mean()),
        "jaccard": float(jaccard_score(y_true, y_pred, average="samples", zero_division=0)),
        "f1_samples": float(f1_score(y_true, y_pred, average="samples", zero_division=0)),
        "f1_micro": float(f1_score(y_true, y_pred, average="micro", zero_division=0)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "precision_samples": float(precision_score(y_true, y_pred, average="samples", zero_division=0)),
        "recall_samples": float(recall_score(y_true, y_pred, average="samples", zero_division=0)),
        "prauc_samples": float(average_precision_score(y_true, y_prob, average="samples")),
        "prauc_macro": prauc_macro(y_true, y_prob),
        "ddi_rate": calc_ddi_rate_from_pred(y_pred, ddi_adj),
    }
    metrics.update(rank_diagnostics(y_true, y_prob))
    return metrics, y_true, y_prob, y_pred, y_pred_native, pred_labels


def append_csv(path, rows, fieldnames):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def summarize(rows):
    numeric = [k for k, v in rows[0].items() if isinstance(v, (int, float)) and k not in {"n_samples", "n_labels"}]
    summary = {}
    for key in numeric:
        vals = np.asarray([float(r[key]) for r in rows], dtype=np.float64)
        summary[key] = {
            "mean": float(vals.mean()),
            "std": float(vals.std(ddof=1)) if len(vals) > 1 else 0.0,
            "min": float(vals.min()),
            "max": float(vals.max()),
        }
    return summary


def main():
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("RAREMed code expects CUDA because the model builds cuda:{args.cuda} tensors.")
    device = torch.device(f"cuda:{args.cuda}")

    output_dir = Path(args.output_dir or Path(args.model_root) / "same_metric_eval_5runs" / "gt_cardinality_top_y_eval")
    per_run_dir = output_dir / "per_run"
    per_run_dir.mkdir(parents=True, exist_ok=True)

    data_test, voc_size, ddi_adj = load_test_data(args.data_dir, args.batch_size)
    avg_gt = float(np.mean([len(adm[2]) for batch in data_test for adm in batch]))
    if abs(avg_gt - args.expected_avg_gt) > args.avg_gt_tol:
        raise RuntimeError(
            f"Unexpected GT cardinality: {avg_gt:.6f}. "
            f"Expected {args.expected_avg_gt:.6f} +/- {args.avg_gt_tol}. "
            "Check that the evaluator is using the public MIMIC-III test split."
        )
    model_paths = discover_model_paths(args.model_root, args.log_prefixes)
    print(f"Found {len(model_paths)} model files")
    print(f"Test visits: {sum(len(x) for x in data_test)} | voc_size={voc_size}")
    print(f"Output: {output_dir}")

    rows = []
    for model_path in model_paths:
        print(f"[EVAL] {model_path}")
        metrics, y_true, y_prob, y_pred, y_pred_native, pred_labels = evaluate_one(
            args, model_path, data_test, voc_size, ddi_adj, device
        )
        rows.append(metrics)
        run_json = per_run_dir / f"{metrics['run_name']}_gt_cardinality_top_y_metrics.json"
        with open(run_json, "w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=2)
        if args.save_predictions:
            np.savez_compressed(
                per_run_dir / f"{metrics['run_name']}_gt_cardinality_top_y_predictions.npz",
                y_true=y_true.astype(np.int8),
                y_prob=y_prob.astype(np.float32),
                y_pred=y_pred.astype(np.int8),
                y_pred_native=y_pred_native.astype(np.int8),
                score_semantics=np.asarray(['sigmoid_probability']),
                prediction_policy=np.asarray([f'fixed_threshold_{args.threshold:g}']),
            )
        print(
            f"  J={metrics['jaccard']:.4f} F1s={metrics['f1_samples']:.4f} "
            f"PRAUCs={metrics['prauc_samples']:.4f} DDI={metrics['ddi_rate']:.4%} "
            f"AvgPred={metrics['avg_pred_meds']:.2f}"
        )

    fieldnames = list(rows[0].keys())
    summary_csv = output_dir / "gt_cardinality_top_y_summary.csv"
    append_csv(summary_csv, rows, fieldnames)

    summary = summarize(rows)
    summary_json = output_dir / "gt_cardinality_top_y_mean_std.json"
    with open(summary_json, "w", encoding="utf-8") as f:
        json.dump({"runs": rows, "statistics": summary}, f, indent=2)

    agg_csv = output_dir / "gt_cardinality_top_y_mean_std.csv"
    agg_fields = ["metric", "mean", "std", "min", "max"]
    with open(agg_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=agg_fields)
        writer.writeheader()
        for key, stat in summary.items():
            writer.writerow({"metric": key, **stat})

    print("\nSummary")
    for key in ["jaccard", "f1_samples", "f1_micro", "f1_macro", "prauc_samples", "prauc_macro", "ddi_rate", "avg_pred_meds", "avg_gt_meds"]:
        stat = summary[key]
        if key == "ddi_rate":
            print(f"  {key}: {stat['mean']*100:.3f}% +/- {stat['std']*100:.3f}%")
        else:
            print(f"  {key}: {stat['mean']:.4f} +/- {stat['std']:.4f}")
    print(f"Saved: {summary_csv}")
    print(f"Saved: {agg_csv}")


if __name__ == "__main__":
    main()
