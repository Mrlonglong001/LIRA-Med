#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Post-hoc GT Top-|Y| and frequency-group evaluation from y_true/y_prob NPZ."""

import argparse
import csv
import json
import os
from pathlib import Path

import dill
import numpy as np
from sklearn.metrics import average_precision_score, f1_score, jaccard_score


def load_records(data_dir):
    data_dir = Path(data_dir)
    records = dill.load(open(data_dir / "records_final.pkl", "rb"))
    voc = dill.load(open(data_dir / "voc_final.pkl", "rb"))
    ddi = dill.load(open(data_dir / "ddi_A_final.pkl", "rb"))
    return records, voc, np.asarray(ddi)


def split_patients(records):
    split_point = int(len(records) * 2 / 3)
    eval_len = int(len(records[split_point:]) / 2)
    train = records[:split_point]
    test = records[split_point:split_point + eval_len]
    val = records[split_point + eval_len:]
    return train, test, val


def top_y_pred(y_true, y_prob):
    y_true = (y_true > 0.5).astype(np.int8)
    pred = np.zeros_like(y_true, dtype=np.int8)
    for i in range(y_true.shape[0]):
        k = int(y_true[i].sum())
        if k <= 0:
            continue
        idx = np.argpartition(-y_prob[i], min(k, y_prob.shape[1]) - 1)[:k]
        pred[i, idx] = 1
    return pred


def ddi_rate(y_pred, ddi):
    all_pairs = 0
    hits = 0
    for row in y_pred:
        meds = np.where(row > 0)[0]
        for a in range(len(meds)):
            for b in range(a + 1, len(meds)):
                all_pairs += 1
                i, j = int(meds[a]), int(meds[b])
                if ddi[i, j] == 1 or ddi[j, i] == 1:
                    hits += 1
    return float(hits / all_pairs) if all_pairs else 0.0


def prauc_macro(y_true, y_prob):
    vals = [
        average_precision_score(y_true[:, j], y_prob[:, j])
        for j in range(y_true.shape[1])
        if np.sum(y_true[:, j]) > 0
    ]
    return float(np.mean(vals)) if vals else 0.0


def metrics(y_true, y_prob, y_pred, ddi):
    true_counts = y_true.sum(axis=1)
    pred_counts = y_pred.sum(axis=1)
    supported = true_counts > 0
    sample_prauc = (
        average_precision_score(y_true[supported], y_prob[supported], average="samples")
        if np.any(supported) else 0.0
    )
    return {
        "n_samples": int(y_true.shape[0]),
        "n_supported_samples": int(supported.sum()),
        "n_labels": int(y_true.shape[1]),
        "jaccard": float(jaccard_score(y_true, y_pred, average="samples", zero_division=0)),
        "f1_samples": float(f1_score(y_true, y_pred, average="samples", zero_division=0)),
        "f1_micro": float(f1_score(y_true, y_pred, average="micro", zero_division=0)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "prauc_samples": float(sample_prauc),
        "prauc_macro": prauc_macro(y_true, y_prob),
        "ddi_rate": ddi_rate(y_pred, ddi),
        "avg_gt_meds": float(true_counts.mean()),
        "avg_pred_meds": float(pred_counts.mean()),
        "cardinality_mae": float(np.abs(pred_counts - true_counts).mean()),
        "exact_cardinality_rate": float(np.mean(pred_counts == true_counts)),
    }


def train_freq(records, n_labels):
    freq = np.zeros(n_labels, dtype=np.int64)
    for patient in records:
        for adm in patient:
            for med in adm[2]:
                if 0 <= int(med) < n_labels:
                    freq[int(med)] += 1
    return freq


def frequency_groups(freq, num_groups):
    ranked = np.argsort(-freq)
    return np.array_split(ranked, num_groups)


def group_rows(y_true, y_prob, y_pred, ddi, freq, num_groups):
    rows = []
    for i, idx in enumerate(frequency_groups(freq, num_groups), start=1):
        yt = y_true[:, idx]
        yp = y_prob[:, idx]
        yd = y_pred[:, idx]
        row = metrics(yt, yp, yd, ddi[np.ix_(idx, idx)])
        row.update({
            "group": f"G{i}",
            "n_drugs": int(len(idx)),
            "freq_min": int(freq[idx].min()) if len(idx) else 0,
            "freq_max": int(freq[idx].max()) if len(idx) else 0,
            "freq_mean": float(freq[idx].mean()) if len(idx) else 0.0,
        })
        rows.append(row)
    return rows


def write_csv(path, rows):
    if not rows:
        return
    keys = list(rows[0].keys())
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def npz_text(arr, key, default):
    if key not in arr:
        return default
    value = np.asarray(arr[key]).reshape(-1)
    return str(value[0]) if value.size else default


def native_prediction(arr, y_prob, threshold):
    if "y_pred_native" in arr:
        pred = np.asarray(arr["y_pred_native"])
        source = npz_text(arr, "prediction_policy", "exported_native_prediction")
    else:
        pred = y_prob >= threshold
        source = f"fixed_threshold_{threshold:g}"
    return (pred > 0.5).astype(np.int8), source


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--npz", required=True)
    parser.add_argument("--data_dir", required=True)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--tag", default="baseline")
    parser.add_argument("--num_groups", type=int, default=5)
    parser.add_argument("--threshold", type=float, default=0.5,
                        help="Fallback threshold when the NPZ has no y_pred_native.")
    parser.add_argument("--expected_avg_gt", type=float, default=19.774734982332156)
    parser.add_argument("--avg_gt_tol", type=float, default=0.02)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    arr = np.load(args.npz)
    y_true = (arr["y_true"] > 0.5).astype(np.int8)
    y_prob = arr["y_prob"].astype(np.float32)
    y_pred_native, native_policy = native_prediction(arr, y_prob, args.threshold)
    records, _voc, ddi = load_records(args.data_dir)
    train, test, _val = split_patients(records)

    expected_rows = []
    for patient in test:
        for adm in patient:
            row = np.zeros(y_true.shape[1], dtype=np.int8)
            row[np.asarray(adm[2], dtype=np.int64)] = 1
            expected_rows.append(row)
    expected_y_true = np.asarray(expected_rows, dtype=np.int8)
    if y_true.shape != expected_y_true.shape:
        raise SystemExit(
            f"Prediction/label shape mismatch: NPZ={y_true.shape}, "
            f"canonical test={expected_y_true.shape}"
        )
    if y_prob.shape != y_true.shape:
        raise SystemExit(f"Score shape mismatch: y_prob={y_prob.shape}, y_true={y_true.shape}")
    if y_pred_native.shape != y_true.shape:
        raise SystemExit(
            f"Native prediction shape mismatch: y_pred={y_pred_native.shape}, y_true={y_true.shape}"
        )
    if not np.array_equal(y_true, expected_y_true):
        mismatch = int(np.sum(np.any(y_true != expected_y_true, axis=1)))
        raise SystemExit(
            f"NPZ y_true is not aligned with the canonical ordered test split: "
            f"{mismatch} visit rows differ"
        )

    score_semantics = npz_text(arr, "score_semantics", "unspecified_score")
    native = metrics(y_true, y_prob, y_pred_native, ddi)
    native.update({
        "tag": args.tag,
        "mode": "native_prediction",
        "prediction_policy": native_policy,
        "score_semantics": score_semantics,
    })

    y_pred = top_y_pred(y_true, y_prob)
    gt = metrics(y_true, y_prob, y_pred, ddi)
    gt["tag"] = args.tag
    gt["mode"] = "gt_cardinality_top_y"
    gt["avg_gt_expected"] = float(args.expected_avg_gt)
    gt["avg_gt_abs_error"] = float(abs(gt["avg_gt_meds"] - args.expected_avg_gt))
    gt["avg_gt_check_pass"] = bool(gt["avg_gt_abs_error"] <= args.avg_gt_tol)

    if not gt["avg_gt_check_pass"]:
        raise SystemExit(
            f"Avg GT check failed: got {gt['avg_gt_meds']:.6f}, "
            f"expected {args.expected_avg_gt:.6f} +/- {args.avg_gt_tol}"
        )

    freq = train_freq(train, y_true.shape[1])
    native_groups = group_rows(y_true, y_prob, y_pred_native, ddi, freq, args.num_groups)
    gt_groups = group_rows(y_true, y_prob, y_pred, ddi, freq, args.num_groups)
    for row in native_groups:
        row.update({"mode": "native_prediction", "prediction_policy": native_policy})
    for row in gt_groups:
        row.update({"mode": "gt_cardinality_top_y"})
    summary = {
        "same_metrics": native,
        "gt": gt,
        "frequency_groups": native_groups,
        "gt_frequency_groups": gt_groups,
    }

    with open(out_dir / "same_metrics.json", "w", encoding="utf-8") as f:
        json.dump(native, f, indent=2, ensure_ascii=False)
    write_csv(out_dir / "same_metrics.csv", [native])
    with open(out_dir / "gt_cardinality_top_y_metrics.json", "w", encoding="utf-8") as f:
        json.dump(gt, f, indent=2, ensure_ascii=False)
    write_csv(out_dir / "gt_cardinality_top_y_metrics.csv", [gt])
    with open(out_dir / "frequency_group_metrics.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    write_csv(out_dir / "frequency_group_metrics.csv", native_groups)
    write_csv(out_dir / "gt_cardinality_frequency_group_metrics.csv", gt_groups)

    print(
        f"[NATIVE] policy={native_policy} AvgGT={native['avg_gt_meds']:.4f} "
        f"AvgPred={native['avg_pred_meds']:.4f} J={native['jaccard']:.4f} "
        f"F1s={native['f1_samples']:.4f} DDI={native['ddi_rate']:.4%}"
    )
    print(f"[GT] AvgGT={gt['avg_gt_meds']:.4f} AvgPred={gt['avg_pred_meds']:.4f} "
          f"J={gt['jaccard']:.4f} F1s={gt['f1_samples']:.4f} DDI={gt['ddi_rate']:.4%}")
    print(f"[SAVED] {out_dir}")


if __name__ == "__main__":
    main()
