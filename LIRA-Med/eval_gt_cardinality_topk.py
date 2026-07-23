# -*- coding: utf-8 -*-
"""
Post-hoc GT-cardinality-controlled Top-|Y| evaluation for HACRec.

For each test sample i, this script predicts exactly |Y_i| drugs by taking the
highest-probability labels. It does not retrain or tune a threshold.
"""

import argparse
import csv
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    jaccard_score,
    precision_score,
    recall_score,
)
from torch.amp import autocast
from torch.utils.data import DataLoader

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from config import CFG
from data import (
    HACRecAssignGroups,
    HACRecCollate,
    HACRecComputeFrameFrequencies,
    HACRecDataset,
    HACRecLoadBenchmark,
    _load_pickle_compat,
)
from main import HACRecBuildLRMPriors
from model import HACRecModel
from modules import ATC_L1_CLASSES
import modules as _mod


def _torch_load(path, map_location):
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=map_location)


def _restore_cfg_from_checkpoint(ckpt):
    saved_cfg = ckpt.get("global_cfg") or {}
    for section_name in ("enabled", "modules"):
        section = saved_cfg.get(section_name) or {}
        target = getattr(CFG, section_name)
        for key, value in section.items():
            if hasattr(target, key):
                setattr(target, key, value)


def _as_numpy(value):
    if value is None:
        return None
    if torch.is_tensor(value):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def _make_top_y_pred(y_true, y_prob):
    y_true = (y_true > 0.5).astype(np.int8)
    y_pred = np.zeros_like(y_true, dtype=np.int8)
    n_labels = y_true.shape[1]
    for i in range(y_true.shape[0]):
        k = int(y_true[i].sum())
        if k <= 0:
            continue
        k = min(k, n_labels)
        if k == n_labels:
            idx = np.arange(n_labels)
        else:
            idx = np.argpartition(-y_prob[i], k - 1)[:k]
        y_pred[i, idx] = 1
    return y_pred


def _calc_rank_diagnostics(y_true, y_prob, frac=0.20):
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
        return {
            "prob_pos_bottom20": 0.0,
            "prob_neg_top20": 0.0,
            "marginB20": 0.0,
            "rankRate": 0.0,
        }
    return {
        "prob_pos_bottom20": float(np.mean(pos_bottom_means)),
        "prob_neg_top20": float(np.mean(neg_top_means)),
        "marginB20": float(np.mean(margins)),
        "rankRate": float(np.mean(rank_rates)),
    }


def _calc_prauc_macro(y_true, y_prob):
    values = []
    for j in range(y_true.shape[1]):
        if np.sum(y_true[:, j]) <= 0:
            continue
        score = y_prob[:, j]
        valid = ~(np.isnan(score) | np.isinf(score))
        if np.sum(valid) > 0 and np.sum(y_true[:, j][valid]) > 0:
            values.append(average_precision_score(y_true[:, j][valid], score[valid]))
    return float(np.mean(values)) if values else 0.0


def _calc_prauc_samples(y_true, y_prob):
    if y_prob.shape[1] <= 0:
        return 0.0
    try:
        return float(average_precision_score(y_true, y_prob, average="samples"))
    except ValueError:
        return 0.0


def _calc_ddi_rate(y_pred, ddi_matrix):
    if ddi_matrix is None:
        return 0.0
    ddi = _as_numpy(ddi_matrix)
    all_pairs, hits = 0, 0
    max_i, max_j = ddi.shape[0], ddi.shape[1]
    for i in range(y_pred.shape[0]):
        idx = np.where(y_pred[i] == 1)[0]
        for a in range(len(idx)):
            for b in range(a + 1, len(idx)):
                da, db = int(idx[a]), int(idx[b])
                if da >= max_i or db >= max_j:
                    continue
                all_pairs += 1
                if ddi[da, db] == 1:
                    hits += 1
    return float(hits / all_pairs) if all_pairs > 0 else 0.0


def _calc_top_y_metrics(y_true, y_prob, ddi_matrix=None):
    y_true = (y_true > 0.5).astype(np.int8)
    y_pred = _make_top_y_pred(y_true, y_prob)
    true_counts = y_true.sum(axis=1)
    pred_counts = y_pred.sum(axis=1)
    tp_counts = (y_true * y_pred).sum(axis=1)

    metrics = {
        "mode": "gt_cardinality_top_y",
        "n_samples": int(y_true.shape[0]),
        "n_labels": int(y_true.shape[1]),
        "avg_gt_meds": float(true_counts.mean()) if true_counts.size else 0.0,
        "avg_pred_meds": float(pred_counts.mean()) if pred_counts.size else 0.0,
        "cardinality_mae": float(np.abs(pred_counts - true_counts).mean()) if true_counts.size else 0.0,
        "exact_cardinality_rate": float(np.mean(pred_counts == true_counts)) if true_counts.size else 0.0,
        "avg_true_positives_in_top_y": float(tp_counts.mean()) if tp_counts.size else 0.0,
        "jaccard": float(jaccard_score(y_true, y_pred, average="samples", zero_division=0)),
        "f1_samples": float(f1_score(y_true, y_pred, average="samples", zero_division=0)),
        "f1_micro": float(f1_score(y_true, y_pred, average="micro", zero_division=0)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "precision_samples": float(precision_score(y_true, y_pred, average="samples", zero_division=0)),
        "recall_samples": float(recall_score(y_true, y_pred, average="samples", zero_division=0)),
        "prauc_macro": _calc_prauc_macro(y_true, y_prob),
        "prauc_samples": _calc_prauc_samples(y_true, y_prob),
        "ddi_rate": _calc_ddi_rate(y_pred, ddi_matrix),
    }
    metrics.update(_calc_rank_diagnostics(y_true, y_prob))
    return metrics, y_pred


def _build_eval_state(model_dir, benchmark_dir, batch_size, device, eval_logit_adjustment_tau=None, eval_disable_logit_adjustment=False):
    ckpt_path = os.path.join(model_dir, "best_model.pt")
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"best_model.pt not found: {ckpt_path}")

    ckpt = _torch_load(ckpt_path, map_location="cpu")
    _restore_cfg_from_checkpoint(ckpt)
    if eval_logit_adjustment_tau is not None:
        CFG.modules.logit_adjustment_tau = float(eval_logit_adjustment_tau)
        print(f"[Eval Override] logit_adjustment_tau={CFG.modules.logit_adjustment_tau}")
    if eval_disable_logit_adjustment:
        CFG.enabled.logit_adjustment = False
        print("[Eval Override] Logit Adjustment disabled")

    cfg_dict = ckpt.get("train_config") or {}
    d_model = int(cfg_dict.get("d_model", 256))
    d_ff = int(cfg_dict.get("d_ff", 1024))
    n_heads = int(cfg_dict.get("n_heads", 8))
    n_layers = int(cfg_dict.get("n_layers", 2))
    dropout = float(cfg_dict.get("dropout", 0.3))
    max_visit = int(cfg_dict.get("max_visit", 50))

    benchmark_dir = benchmark_dir or CFG.benchmark_dir
    records_df, drug_embed_map, _, _, vocab_sizes = HACRecLoadBenchmark(benchmark_dir)
    drug_id_list = sorted(drug_embed_map.keys())

    saved_atc2 = cfg_dict.get("atc2_classes")
    if saved_atc2 is not None:
        atc2_classes = list(saved_atc2)
    else:
        atc2_classes = sorted(set(did[:3] for did in drug_id_list if len(did) >= 3))
    _mod.ATC_L2_CLASSES = atc2_classes
    _mod.ATC_L2_TO_IDX = {c: i for i, c in enumerate(atc2_classes)}
    _mod.N_ATC_L2 = len(atc2_classes)

    n = len(records_df)
    split_point = int(n * 2 / 3)
    eval_len = int((n - split_point) / 2)
    train_df = records_df.iloc[:split_point].copy()
    test_df = records_df.iloc[split_point: split_point + eval_len].copy()

    saved_stats = ckpt.get("data_statistics") or {}
    saved_ids = list(saved_stats.get("drug_id_list") or [])
    if saved_ids and saved_ids != drug_id_list:
        raise ValueError("Checkpoint drug order does not match benchmark drug order")

    drug_group_map = dict(saved_stats.get("drug_group_map") or {})
    freq_map = dict(saved_stats.get("drug_freq_map") or {})
    total_train_visits = int(saved_stats.get("total_train_visits") or 0)
    if not drug_group_map or not freq_map or total_train_visits <= 0:
        freq_map = HACRecComputeFrameFrequencies(train_df, drug_id_list)
        drug_group_map = HACRecAssignGroups(drug_id_list, freq_map)
        total_train_visits = sum(len(row["visits"]) for _, row in train_df.iterrows())

    test_ds = HACRecDataset(test_df, drug_embed_map, drug_id_list, drug_group_map)
    test_ds.relabel_l2(_mod.ATC_L2_TO_IDX)
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=HACRecCollate,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
    )

    ddi_path = os.path.join(benchmark_dir, "ddi_A_final.pkl")
    ddi_mat = _load_pickle_compat(ddi_path) if os.path.exists(ddi_path) else None

    model = HACRecModel(
        num_drugs=len(drug_embed_map),
        drug_embed_dim=400,
        diag_vocab_size=vocab_sizes["diag"],
        proc_vocab_size=vocab_sizes["proc"],
        d_model=d_model,
        n_heads=n_heads,
        n_transformer_layers=n_layers,
        d_ff=d_ff,
        dropout=dropout,
        max_visit=max_visit,
    )
    model.setup_grouper(drug_id_list, drug_group_map, freq_map, total_visits=total_train_visits)

    global_emb = torch.from_numpy(
        np.stack([drug_embed_map[did] for did in drug_id_list], axis=0).astype(np.float32)
    )
    drug_to_atc = dict(zip(drug_embed_map.keys(), drug_embed_map.keys()))
    tail_drugs = [did for did, group in drug_group_map.items() if group == "G_Tail"]
    model.setup_module4(drug_to_atc, tail_drugs, ddi_mat, drug_id_list, global_emb)

    l1_counts = np.asarray(saved_stats.get("l1_counts") or [], dtype=np.float64)
    l2_counts = np.asarray(saved_stats.get("l2_counts") or [], dtype=np.float64)
    l3_counts = np.asarray(saved_stats.get("l3_counts") or [], dtype=np.float64)
    lrm_support = _as_numpy(saved_stats.get("lrm_support_matrix"))
    lrm_tail_prior = _as_numpy(saved_stats.get("lrm_tail_prior"))
    counts_valid = (
        l1_counts.size == len(ATC_L1_CLASSES)
        and l2_counts.size == len(atc2_classes)
        and l3_counts.size == len(drug_id_list)
    )
    if not counts_valid:
        train_ds = HACRecDataset(train_df, drug_embed_map, drug_id_list, drug_group_map)
        train_ds.relabel_l2(_mod.ATC_L2_TO_IDX)
        l1_counts = np.maximum(train_ds.l1_sample_counts, 1)
        l2_counts = np.maximum(train_ds.l2_sample_counts, 1)
        l3_counts = np.maximum(train_ds.l3_sample_counts, 1)
        lrm_support, lrm_tail_prior = HACRecBuildLRMPriors(train_ds, drug_id_list)
    else:
        l1_counts = np.maximum(l1_counts, 1)
        l2_counts = np.maximum(l2_counts, 1)
        l3_counts = np.maximum(l3_counts, 1)

    model.setup_lrm_priors(lrm_support, lrm_tail_prior)
    model.setup_module5(drug_id_list, ATC_L1_CLASSES, l1_counts, atc2_classes, l2_counts, l3_counts)

    if model.predictor is not None:
        embeds_to_set = global_emb.to(next(model.parameters()).device)
        if model.drug_embed_proj is not None:
            embeds_to_set = model.drug_embed_proj(embeds_to_set)
        model.predictor.set_global_drug_embeds(embeds_to_set.detach().cpu())
        if hasattr(model.predictor, "set_original_drug_embeds"):
            model.predictor.set_original_drug_embeds(global_emb)

    missing, unexpected = model.load_state_dict(ckpt["model_state_dict"], strict=False)
    if missing or unexpected:
        print(f"[load_state_dict] missing={len(missing)} unexpected={len(unexpected)}")
    model.to(device)
    model.eval()

    meta = {
        "model_dir": os.path.abspath(model_dir),
        "checkpoint": os.path.abspath(ckpt_path),
        "benchmark_dir": os.path.abspath(benchmark_dir),
        "best_val_loss": ckpt.get("best_val_loss", None),
        "d_model": d_model,
        "d_ff": d_ff,
        "n_heads": n_heads,
        "n_layers": n_layers,
        "dropout": dropout,
        "max_visit": max_visit,
        "drug_emb_strategy": getattr(CFG.modules, "drug_emb_strategy", None),
        "drug_emb_dim": getattr(CFG.modules, "drug_emb_dim", None),
        "logit_adjustment_enabled": bool(getattr(CFG.enabled, "logit_adjustment", False)),
        "logit_adjustment_tau": getattr(CFG.modules, "logit_adjustment_tau", None),
        "test_patients": int(len(test_df)),
        "test_samples": int(len(test_ds)),
    }
    return model, test_loader, ddi_mat, meta


def _infer(model, loader, device):
    y_true, y_prob = [], []
    with torch.no_grad():
        for batch in loader:
            batch = {k: v.to(device, non_blocking=True) if torch.is_tensor(v) else v for k, v in batch.items()}
            with autocast("cuda", enabled=(device.type == "cuda")):
                out = model(batch, return_all_losses=False)
            y_true.append(out["y_true"].detach().cpu().numpy())
            y_prob.append(out["y_prob"].detach().cpu().numpy())
    return np.vstack(y_true), np.vstack(y_prob)


def _append_csv(path, row):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists() and path.stat().st_size > 0
    fieldnames = list(row.keys())
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def parse_args():
    parser = argparse.ArgumentParser(description="GT-cardinality-controlled Top-|Y| evaluator")
    parser.add_argument("--model_dir", required=True, help="Directory containing best_model.pt")
    parser.add_argument("--benchmark_dir", default=None, help="Benchmark directory; defaults to CFG.benchmark_dir")
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output_dir", default=None)
    parser.add_argument("--tag", default=None)
    parser.add_argument("--config_name", default=None)
    parser.add_argument("--append_csv", default=None)
    parser.add_argument("--save_predictions", action="store_true")
    parser.add_argument("--eval_logit_adjustment_tau", type=float, default=None,
                        help="Override Logit Adjustment tau only for evaluation")
    parser.add_argument("--eval_disable_logit_adjustment", action="store_true",
                        help="Disable Logit Adjustment only for evaluation")
    return parser.parse_args()


def main():
    args = parse_args()
    device = torch.device(args.device if args.device != "cuda" or torch.cuda.is_available() else "cpu")
    model_dir = os.path.abspath(args.model_dir)
    tag = args.tag or Path(model_dir).name
    config_name = args.config_name or tag.split("__", 1)[0]
    output_dir = Path(args.output_dir or model_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 72)
    print("GT-cardinality-controlled Top-|Y| evaluation")
    print(f"model_dir: {model_dir}")
    print(f"device   : {device}")
    print("=" * 72)

    model, loader, ddi_mat, meta = _build_eval_state(
        model_dir, args.benchmark_dir, args.batch_size, device,
        eval_logit_adjustment_tau=args.eval_logit_adjustment_tau,
        eval_disable_logit_adjustment=args.eval_disable_logit_adjustment,
    )
    y_true, y_prob = _infer(model, loader, device)
    metrics, y_pred = _calc_top_y_metrics(y_true, y_prob, ddi_mat)

    result = {
        "tag": tag,
        "config_name": config_name,
        **meta,
        **metrics,
    }

    json_path = output_dir / "gt_cardinality_top_y_metrics.json"
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    if args.save_predictions:
        np.savez_compressed(
            output_dir / "gt_cardinality_top_y_predictions.npz",
            y_true=y_true.astype(np.int8),
            y_prob=y_prob.astype(np.float32),
            y_pred=y_pred.astype(np.int8),
        )

    if args.append_csv:
        _append_csv(args.append_csv, result)

    print(f"samples       : {metrics['n_samples']}")
    print(f"Avg GT/Pred   : {metrics['avg_gt_meds']:.2f} / {metrics['avg_pred_meds']:.2f}")
    print(f"Jaccard       : {metrics['jaccard']:.4f}")
    print(f"F1 samples    : {metrics['f1_samples']:.4f}")
    print(f"F1 micro/macro: {metrics['f1_micro']:.4f} / {metrics['f1_macro']:.4f}")
    print(f"PRAUC s/macro : {metrics['prauc_samples']:.4f} / {metrics['prauc_macro']:.4f}")
    print(f"DDI rate      : {metrics['ddi_rate']:.4%}")
    print(f"saved         : {json_path}")


if __name__ == "__main__":
    main()