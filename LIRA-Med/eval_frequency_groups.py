# -*- coding: utf-8 -*-
"""
Evaluate HACRec by equal-sized drug-frequency groups.

G1-G5 are built by sorting ATC-3 drugs by occurrence frequency from high to low
and splitting the drug vocabulary into five groups with nearly equal numbers of
classes. G1 is the most frequent group; G5 is the rarest group.

Example:
    python eval_frequency_groups.py --model_dir outputs/hacrec_atc3_xxx
    python eval_frequency_groups.py --model_dir outputs/hacrec_atc3_xxx --freq_source train
    python eval_frequency_groups.py --eval_all_runs
"""

import argparse
import csv
import json
import os
import sys
from collections import Counter
from datetime import datetime

import numpy as np
import torch
from sklearn.metrics import average_precision_score, f1_score, jaccard_score
from torch.amp import autocast
from torch.utils.data import DataLoader

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

DEFAULT_BEST_TRIAL_DIR = (
    '/root/autodl-tmp/exp5_hdcia_promoted5_5runs/'
    'p03_t09_dual_all_l000_a005'
)
DEFAULT_BEST_TRIAL_NAME = 'p03_t09_dual_all_l000_a005'

from config import CFG  # noqa: E402
from data import (  # noqa: E402
    HACRecAssignGroups,
    HACRecCollate,
    HACRecComputeFrameFrequencies,
    HACRecDataset,
    HACRecLoadBenchmark,
    _load_pickle_compat,
)
from model import HACRecModel  # noqa: E402
from modules import ATC_L1_CLASSES  # noqa: E402
import modules as _mod  # noqa: E402


def build_lrm_priors(train_ds, drug_id_list):
    """Build train-only co-occurrence support and tail prior for LIRA-Med fallback."""
    n_drugs = len(drug_id_list)
    counts = np.asarray(
        getattr(train_ds, 'l3_sample_counts', np.zeros(n_drugs)),
        dtype=np.float64,
    )
    cooc = np.zeros((n_drugs, n_drugs), dtype=np.float64)
    for rec in getattr(train_ds, 'records', []):
        idxs = sorted({
            train_ds.drug_to_idx[m]
            for m in rec.get('target_meds', [])
            if m in train_ds.drug_to_idx
        })
        if idxs:
            cooc[np.ix_(idxs, idxs)] += 1.0

    metric = getattr(CFG.modules, 'lrm_support_metric', 'cond')
    min_count = max(int(getattr(CFG.modules, 'lrm_support_min_count', 1)), 1)
    keep_pair = cooc >= float(min_count)
    if metric == 'cond':
        support = np.divide(
            cooc,
            np.maximum(counts[None, :], 1.0),
            out=np.zeros_like(cooc),
            where=counts[None, :] > 0,
        )
    elif metric == 'ppmi':
        total = max(float(len(getattr(train_ds, 'records', []))), 1.0)
        pjk = (cooc + 1.0) / (total + n_drugs * n_drugs)
        pj = (counts + 1.0) / (total + n_drugs)
        pmi = np.log(pjk / np.maximum(pj[:, None] * pj[None, :], 1e-12))
        support = np.maximum(pmi, 0.0)
        max_val = float(support[keep_pair].max()) if np.any(keep_pair) else 0.0
        if max_val > 0:
            support = support / max_val
    else:
        union = counts[:, None] + counts[None, :] - cooc
        support = np.divide(
            cooc,
            np.maximum(union, 1.0),
            out=np.zeros_like(cooc),
            where=union > 0,
        )

    support = np.where(keep_pair, support, 0.0)
    np.fill_diagonal(support, 0.0)
    support = np.clip(support, 0.0, 1.0).astype(np.float32)

    log_counts = np.log1p(counts)
    denom = max(float(log_counts.max() - log_counts.min()), 1e-8)
    tail_prior = 1.0 - (log_counts - log_counts.min()) / denom
    tail_prior = np.clip(tail_prior, 0.0, 1.0).astype(np.float32)
    nonzero = support[support > 0]
    print(
        f'[LIRA-Med] train-only priors rebuilt: metric={metric}, min_count={min_count}, '
        f'support_mean={(float(nonzero.mean()) if nonzero.size else 0.0):.4f}, '
        f'tail_mean={float(tail_prior.mean()):.4f}'
    )
    return support, tail_prior


def overlay_cfg_from_checkpoint(ckpt):
    """Restore module switches saved during training before building the model."""
    saved_cfg = ckpt.get('global_cfg')
    if not saved_cfg:
        print('[Warning] checkpoint has no global_cfg; using current config defaults.')
        return
    for section_name in ('enabled', 'modules'):
        section = saved_cfg.get(section_name, {})
        target = getattr(CFG, section_name, None)
        if target is None:
            continue
        for key, value in section.items():
            if hasattr(target, key):
                setattr(target, key, value)


def split_records(records_df):
    """Use the same patient-level split as main.py: train/test/val = 2/3, 1/6, 1/6."""
    n = len(records_df)
    split_point = int(n * 2 / 3)
    eval_len = int((n - split_point) / 2)
    train_df = records_df.iloc[:split_point].copy()
    test_df = records_df.iloc[split_point: split_point + eval_len].copy()
    val_df = records_df.iloc[split_point + eval_len:].copy()
    return train_df, test_df, val_df


def count_visit_frequency(records_df, drug_id_list):
    """Count ATC-3 occurrences in a DataFrame returned by HACRecLoadBenchmark."""
    allowed = set(drug_id_list)
    counter = Counter({did: 0 for did in drug_id_list})
    for _, row in records_df.iterrows():
        for visit in row.get('visits', []):
            for med in visit.get('med_strs', []):
                if med in allowed:
                    counter[med] += 1
    return dict(counter)


def build_frequency_map(freq_source, records_df, drug_id_list, loaded_freq_map):
    train_df, test_df, val_df = split_records(records_df)
    if freq_source == 'train':
        return count_visit_frequency(train_df, drug_id_list), 'train patients'
    if freq_source == 'test':
        return count_visit_frequency(test_df, drug_id_list), 'test patients (diagnostic only; leaks test distribution)'
    if freq_source == 'val':
        return count_visit_frequency(val_df, drug_id_list), 'validation patients (diagnostic only)'
    if freq_source == 'all_recount':
        return count_visit_frequency(records_df, drug_id_list), 'all patients, recounted from records_df (diagnostic only; leaks held-out distribution)'
    return {did: int(loaded_freq_map.get(did, 0)) for did in drug_id_list}, 'benchmark freq_map (diagnostic only; may include held-out distribution)'


def assert_split_matches_checkpoint(ckpt, train_df, drug_id_list):
    """Fail loudly if the reconstructed train split differs from checkpoint stats."""
    saved_stats = ckpt.get('data_statistics') or {}
    if not saved_stats:
        print('[Split check] checkpoint has no data_statistics; cannot verify split identity.')
        return

    saved_total = int(saved_stats.get('total_train_visits') or 0)
    actual_total = sum(len(row['visits']) for _, row in train_df.iterrows())
    if saved_total > 0 and saved_total != actual_total:
        raise ValueError(
            'Reconstructed train split does not match checkpoint: '
            f'total_train_visits checkpoint={saved_total}, current={actual_total}. '
            'Use the same benchmark ordering/split as training or pass the correct benchmark_dir.'
        )

    saved_freq = saved_stats.get('drug_freq_map') or {}
    if saved_freq:
        actual_freq = count_visit_frequency(train_df, drug_id_list)
        mismatches = [
            did for did in drug_id_list
            if int(saved_freq.get(did, 0)) != int(actual_freq.get(did, 0))
        ]
        if mismatches:
            examples = ', '.join(
                f'{did}:ckpt={int(saved_freq.get(did, 0))}/now={int(actual_freq.get(did, 0))}'
                for did in mismatches[:8]
            )
            raise ValueError(
                'Reconstructed train frequency map does not match checkpoint. '
                f'Mismatched drugs={len(mismatches)}. Examples: {examples}'
            )
    print('[Split check] reconstructed train split matches checkpoint train statistics.')
def make_equal_frequency_groups(drug_id_list, freq_map, n_groups=5):
    """Rank drugs by frequency and split into equal-sized vocabulary groups."""
    ranked = sorted(drug_id_list, key=lambda did: (-int(freq_map.get(did, 0)), did))
    chunks = np.array_split(np.array(ranked, dtype=object), n_groups)
    groups = {}
    for i, chunk in enumerate(chunks, start=1):
        name = f'G{i}'
        drugs = [str(x) for x in chunk.tolist()]
        freqs = [int(freq_map.get(d, 0)) for d in drugs]
        groups[name] = {
            'name': name,
            'drugs': drugs,
            'rank_start': int(sum(len(c) for c in chunks[:i - 1]) + 1) if drugs else 0,
            'rank_end': int(sum(len(c) for c in chunks[:i])) if drugs else 0,
            'freq_max': int(max(freqs)) if freqs else 0,
            'freq_min': int(min(freqs)) if freqs else 0,
            'freq_mean': float(np.mean(freqs)) if freqs else 0.0,
            'freq_sum': int(sum(freqs)),
        }
    return groups


def safe_average_precision(y_true, y_score, average=None):
    if y_true.size == 0 or np.sum(y_true) <= 0:
        return 0.0
    try:
        return float(average_precision_score(y_true, y_score, average=average))
    except ValueError:
        return 0.0


def calc_overall_metrics(y_true, y_prob, threshold):
    y_pred = (y_prob >= threshold).astype(np.int32)
    prauc_per_class = [
        average_precision_score(y_true[:, i], y_prob[:, i])
        for i in range(y_true.shape[1])
        if np.sum(y_true[:, i]) > 0
    ]
    prauc_per_sample = [
        average_precision_score(y_true[i], y_prob[i])
        for i in range(y_true.shape[0])
        if np.sum(y_true[i]) > 0
    ]
    rank_diag = calc_rank_diagnostics(y_true, y_prob)
    return {
        'jaccard_samples': float(jaccard_score(y_true, y_pred, average='samples', zero_division=0)),
        'f1_samples': float(f1_score(y_true, y_pred, average='samples', zero_division=0)),
        'f1_micro': float(f1_score(y_true, y_pred, average='micro', zero_division=0)),
        'f1_macro': float(f1_score(y_true, y_pred, average='macro', zero_division=0)),
        'prauc_macro': float(np.mean(prauc_per_class)) if prauc_per_class else 0.0,
        'prauc_samples': float(np.mean(prauc_per_sample)) if prauc_per_sample else 0.0,
        'avg_gt_med': float(np.sum(y_true) / max(y_true.shape[0], 1)),
        'avg_pred_med': float(np.sum(y_pred) / max(y_pred.shape[0], 1)),
        **rank_diag,
    }


def calc_rank_diagnostics(y_true, y_prob, frac=0.20):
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
            'prob_pos_bottom20': 0.0,
            'prob_neg_top20': 0.0,
            'marginB20': 0.0,
            'rankRate': 0.0,
        }
    return {
        'prob_pos_bottom20': float(np.mean(pos_bottom_means)),
        'prob_neg_top20': float(np.mean(neg_top_means)),
        'marginB20': float(np.mean(margins)),
        'rankRate': float(np.mean(rank_rates)),
    }


def calc_ddi_rate_from_prediction(y_pred, ddi_matrix, indices=None):
    if ddi_matrix is None:
        return 0.0
    all_pairs, ddi_hits = 0, 0
    allowed = set(indices) if indices is not None else None
    max_i, max_j = ddi_matrix.shape[0], ddi_matrix.shape[1]
    for row in y_pred:
        pred_idx = np.where(row == 1)[0]
        if allowed is not None:
            pred_idx = np.array([idx for idx in pred_idx if idx in allowed], dtype=np.int64)
        for a in range(len(pred_idx)):
            for b in range(a + 1, len(pred_idx)):
                i, j = int(pred_idx[a]), int(pred_idx[b])
                if i >= max_i or j >= max_j:
                    continue
                all_pairs += 1
                if ddi_matrix[i, j] == 1 or ddi_matrix[j, i] == 1:
                    ddi_hits += 1
    return float(ddi_hits / all_pairs) if all_pairs > 0 else 0.0


def calc_group_metrics(y_true, y_prob, group_info, drug_to_idx, threshold, ddi_matrix=None):
    indices = [drug_to_idx[d] for d in group_info['drugs'] if d in drug_to_idx]
    if not indices:
        row = dict(group_info)
        row.update({
            'n_drugs': 0, 'true_pos': 0, 'pred_pos': 0, 'tp': 0,
            'precision': 0.0, 'recall': 0.0, 'f1_binary': 0.0,
            'jaccard_samples': 0.0, 'f1_samples': 0.0,
            'f1_micro': 0.0, 'f1_macro': 0.0,
            'prauc_macro': 0.0, 'prauc_micro': 0.0,
            'avg_gt_med': 0.0, 'avg_pred_med': 0.0,
            'ddi_rate_in_group': 0.0,
            'pred_drug_coverage': 0.0, 'hit_drug_coverage': 0.0,
        })
        return row

    yt = y_true[:, indices]
    yp = y_prob[:, indices]
    yhat = (yp >= threshold).astype(np.int32)

    tp = int(np.logical_and(yt == 1, yhat == 1).sum())
    true_pos = int(yt.sum())
    pred_pos = int(yhat.sum())
    precision = tp / pred_pos if pred_pos > 0 else 0.0
    recall = tp / true_pos if true_pos > 0 else 0.0
    f1_binary = 2 * precision * recall / (precision + recall) if precision + recall > 0 else 0.0

    prauc_per_class = [
        average_precision_score(yt[:, i], yp[:, i])
        for i in range(yt.shape[1])
        if np.sum(yt[:, i]) > 0
    ]
    pred_drug_coverage = float(np.mean(yhat.sum(axis=0) > 0)) if yhat.shape[1] else 0.0
    hit_drug_coverage = float(np.mean(np.logical_and(yt == 1, yhat == 1).sum(axis=0) > 0)) if yhat.shape[1] else 0.0

    row = dict(group_info)
    row.update({
        'n_drugs': int(len(indices)),
        'true_pos': true_pos,
        'pred_pos': pred_pos,
        'tp': tp,
        'precision': float(precision),
        'recall': float(recall),
        'f1_binary': float(f1_binary),
        'jaccard_samples': float(jaccard_score(yt, yhat, average='samples', zero_division=0)),
        'f1_samples': float(f1_score(yt, yhat, average='samples', zero_division=0)),
        'f1_micro': float(f1_score(yt, yhat, average='micro', zero_division=0)),
        'f1_macro': float(f1_score(yt, yhat, average='macro', zero_division=0)),
        'prauc_macro': float(np.mean(prauc_per_class)) if prauc_per_class else 0.0,
        'prauc_micro': safe_average_precision(yt.ravel(), yp.ravel(), average=None),
        'avg_gt_med': float(true_pos / max(yt.shape[0], 1)),
        'avg_pred_med': float(pred_pos / max(yt.shape[0], 1)),
        'ddi_rate_in_group': calc_ddi_rate_from_prediction((y_prob >= threshold).astype(np.int32), ddi_matrix, indices),
        'pred_drug_coverage': pred_drug_coverage,
        'hit_drug_coverage': hit_drug_coverage,
    })
    return row


def restore_train_statistics(ckpt, train_df, drug_embed_map, drug_id_list, atc2_classes):
    """Restore train-only frequency/group/prior statistics saved in checkpoints."""
    saved_stats = ckpt.get('data_statistics') or {}
    saved_ids = list(saved_stats.get('drug_id_list') or [])
    if saved_ids and saved_ids != drug_id_list:
        raise ValueError('Checkpoint drug order does not match benchmark drug order')

    drug_group_map = dict(saved_stats.get('drug_group_map') or {})
    freq_map = dict(saved_stats.get('drug_freq_map') or {})
    total_train_visits = int(saved_stats.get('total_train_visits') or 0)
    if not drug_group_map or not freq_map or total_train_visits <= 0:
        print('[Train stats] checkpoint incomplete; rebuilding frequency/groups from train patients')
        freq_map = HACRecComputeFrameFrequencies(train_df, drug_id_list)
        drug_group_map = HACRecAssignGroups(drug_id_list, freq_map)
        total_train_visits = sum(len(row['visits']) for _, row in train_df.iterrows())
    else:
        print('[Train stats] restored frequency/groups/visit count from checkpoint')

    l1_counts = np.asarray(saved_stats.get('l1_counts') or [], dtype=np.float64)
    l2_counts = np.asarray(saved_stats.get('l2_counts') or [], dtype=np.float64)
    l3_counts = np.asarray(saved_stats.get('l3_counts') or [], dtype=np.float64)
    lrm_support = saved_stats.get('lrm_support_matrix')
    lrm_tail_prior = saved_stats.get('lrm_tail_prior')
    counts_valid = (
        l1_counts.size == len(ATC_L1_CLASSES)
        and l2_counts.size == len(atc2_classes)
        and l3_counts.size == len(drug_id_list)
    )
    if not counts_valid:
        print('[Train stats] checkpoint lacks class counts; rebuilding priors from train patients')
        train_ds = HACRecDataset(train_df, drug_embed_map, drug_id_list, drug_group_map)
        train_ds.relabel_l2(_mod.ATC_L2_TO_IDX)
        l1_counts = np.maximum(train_ds.l1_sample_counts, 1)
        l2_counts = np.maximum(train_ds.l2_sample_counts, 1)
        l3_counts = np.maximum(train_ds.l3_sample_counts, 1)
        lrm_support, lrm_tail_prior = build_lrm_priors(train_ds, drug_id_list)
    else:
        l1_counts = np.maximum(l1_counts, 1)
        l2_counts = np.maximum(l2_counts, 1)
        l3_counts = np.maximum(l3_counts, 1)

    return {
        'drug_group_map': drug_group_map,
        'freq_map': freq_map,
        'total_train_visits': total_train_visits,
        'l1_counts': l1_counts,
        'l2_counts': l2_counts,
        'l3_counts': l3_counts,
        'lrm_support': lrm_support,
        'lrm_tail_prior': lrm_tail_prior,
    }


def build_model(args, ckpt, drug_embed_map, train_stats, vocab_sizes, drug_id_list, atc2_classes, ddi_mat):
    cfg_dict = ckpt.get('train_config', {})
    d_model = cfg_dict.get('d_model', 256)
    d_ff = cfg_dict.get('d_ff', 1024)
    n_heads = cfg_dict.get('n_heads', 8)
    n_layers = cfg_dict.get('n_layers', 2)
    dropout = cfg_dict.get('dropout', 0.3)
    max_visit = cfg_dict.get('max_visit', 50)

    model = HACRecModel(
        num_drugs=len(drug_embed_map),
        drug_embed_dim=400,
        diag_vocab_size=vocab_sizes['diag'],
        proc_vocab_size=vocab_sizes['proc'],
        d_model=d_model,
        n_heads=n_heads,
        n_transformer_layers=n_layers,
        d_ff=d_ff,
        dropout=dropout,
        max_visit=max_visit,
    )
    drug_group_map = train_stats['drug_group_map']
    freq_map = train_stats['freq_map']
    model.setup_grouper(
        drug_id_list, drug_group_map, freq_map,
        total_visits=train_stats['total_train_visits'])

    global_emb = torch.from_numpy(
        np.stack([drug_embed_map[did] for did in drug_id_list], axis=0).astype(np.float32)
    )
    drug_to_atc = dict(zip(drug_embed_map.keys(), drug_embed_map.keys()))
    tail_drugs = [did for did, group in drug_group_map.items() if group == 'G_Tail']
    model.setup_module4(drug_to_atc, tail_drugs, ddi_mat, drug_id_list, global_emb)

    l1_counts = train_stats['l1_counts']
    l2_counts = train_stats['l2_counts']
    l3_counts = train_stats['l3_counts']
    model.setup_lrm_priors(train_stats['lrm_support'], train_stats['lrm_tail_prior'])
    model.setup_module5(drug_id_list, ATC_L1_CLASSES, l1_counts, atc2_classes, l2_counts, l3_counts)

    if model.predictor is not None and global_emb is not None:
        embeds_to_set = global_emb.to(next(model.parameters()).device)
        if model.drug_embed_proj is not None:
            embeds_to_set = model.drug_embed_proj(embeds_to_set)
        model.predictor.set_global_drug_embeds(embeds_to_set.detach().cpu())
        if hasattr(model.predictor, 'set_original_drug_embeds'):
            model.predictor.set_original_drug_embeds(global_emb.detach().cpu())

    missing, unexpected = model.load_state_dict(ckpt['model_state_dict'], strict=False)
    if missing:
        print(f'[Warning] Missing keys when loading checkpoint: {len(missing)}')
    if unexpected:
        print(f'[Warning] Unexpected keys when loading checkpoint: {len(unexpected)}')
    return model


def run_inference(model, loader, device):
    model.to(device)
    if hasattr(model, 'eval'):
        model.eval()
    y_true, y_prob = [], []
    with torch.no_grad():
        for batch in loader:
            batch = {key: value.to(device, non_blocking=True) if torch.is_tensor(value) else value
                     for key, value in batch.items()}
            with autocast('cuda', enabled=(device.type == 'cuda')):
                out = model(batch, return_all_losses=False)
            y_true.append(out['y_true'].detach().cpu().numpy())
            y_prob.append(out['y_prob'].detach().cpu().numpy())
    return np.vstack(y_true), np.vstack(y_prob)


def write_outputs(output_dir, rows, overall, group_meta, args):
    os.makedirs(output_dir, exist_ok=True)
    stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    csv_path = os.path.join(output_dir, f'frequency_group_metrics_{stamp}.csv')
    json_path = os.path.join(output_dir, f'frequency_group_metrics_{stamp}.json')

    columns = [
        'name', 'rank_start', 'rank_end', 'n_drugs', 'freq_min', 'freq_max', 'freq_mean', 'freq_sum',
        'true_pos', 'pred_pos', 'tp', 'precision', 'recall', 'f1_binary',
        'jaccard_samples', 'f1_samples', 'f1_micro', 'f1_macro', 'prauc_macro', 'prauc_micro',
        'avg_gt_med', 'avg_pred_med', 'ddi_rate_in_group', 'pred_drug_coverage', 'hit_drug_coverage',
    ]
    with open(csv_path, 'w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, '') for key in columns})

    payload = {
        'args': vars(args),
        'overall': overall,
        'groups': rows,
        'grouping': group_meta,
    }
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    return csv_path, json_path


def print_table(rows, overall):
    print('\n' + '=' * 118)
    print('Overall metrics')
    print('=' * 118)
    print(
        f"Jaccard={overall['jaccard_samples']:.4f} | "
        f"F1(samples)={overall['f1_samples']:.4f} | "
        f"F1(micro)={overall['f1_micro']:.4f} | "
        f"F1(macro)={overall['f1_macro']:.4f} | "
        f"PRAUC(macro)={overall['prauc_macro']:.4f} | "
        f"PRAUC(samples)={overall['prauc_samples']:.4f} | "
        f"marginB20={overall['marginB20']:.4f} | "
        f"rankRate={overall['rankRate']:.4f} | "
        f"AvgPred={overall['avg_pred_med']:.2f} | AvgGT={overall['avg_gt_med']:.2f} | "
        f"DDI={overall.get('ddi_rate', 0.0):.4%}"
    )

    print('\n' + '=' * 118)
    print('Frequency group metrics: G1 high frequency -> G5 low frequency')
    print('=' * 118)
    header = (
        f"{'Group':<5} {'Rank':<9} {'Drugs':>5} {'Freq[min,max]':>15} "
        f"{'GT':>7} {'Pred':>7} {'TP':>7} {'Prec':>8} {'Rec':>8} {'F1':>8} "
        f"{'Jacc':>8} {'PRAUC':>8} {'AvgPred':>8} {'DDI':>8}"
    )
    print(header)
    print('-' * len(header))
    for row in rows:
        rank = f"{row['rank_start']}-{row['rank_end']}"
        frange = f"{row['freq_min']},{row['freq_max']}"
        print(
            f"{row['name']:<5} {rank:<9} {row['n_drugs']:>5d} {frange:>15} "
            f"{row['true_pos']:>7d} {row['pred_pos']:>7d} {row['tp']:>7d} "
            f"{row['precision']:>8.4f} {row['recall']:>8.4f} {row['f1_binary']:>8.4f} "
            f"{row['jaccard_samples']:>8.4f} {row['prauc_macro']:>8.4f} "
            f"{row['avg_pred_med']:>8.2f} {row['ddi_rate_in_group']:>8.4%}"
        )

    if len(rows) >= 5:
        print('\nHead-tail gap (G1 - G5):')
        g1, g5 = rows[0], rows[-1]
        print(
            f"  Recall gap={g1['recall'] - g5['recall']:.4f}, "
            f"F1 gap={g1['f1_binary'] - g5['f1_binary']:.4f}, "
            f"PRAUC gap={g1['prauc_macro'] - g5['prauc_macro']:.4f}"
        )


def resolve_checkpoint_dirs(model_dir, eval_all_runs=False):
    """Return checkpoint directories for either a single run or a 5-run trial root."""
    model_dir = os.path.abspath(os.path.expanduser(model_dir))
    direct_ckpt = os.path.join(model_dir, 'best_model.pt')

    if os.path.exists(direct_ckpt) and not eval_all_runs:
        return [model_dir]

    found = []
    for root, _, files in os.walk(model_dir):
        if 'best_model.pt' in files:
            found.append(root)

    found = sorted(dict.fromkeys(found))
    if found:
        return found
    return []


def infer_run_label(model_dir, model_root, index):
    """Make a compact, stable run label for output folders and aggregate tables."""
    try:
        rel = os.path.relpath(model_dir, model_root)
    except ValueError:
        rel = os.path.basename(model_dir)
    if rel in ('.', ''):
        return f'run_{index + 1:02d}'
    return rel.replace(os.sep, '__')


def write_aggregate_outputs(output_dir, results, args):
    """Write mean/std summaries when evaluating all checkpoints under a trial root."""
    os.makedirs(output_dir, exist_ok=True)
    stamp = datetime.now().strftime('%Y%m%d_%H%M%S')

    overall_keys = [
        'jaccard_samples', 'f1_samples', 'f1_micro', 'f1_macro',
        'prauc_macro', 'prauc_samples',
        'prob_pos_bottom20', 'prob_neg_top20', 'marginB20', 'rankRate',
        'avg_gt_med', 'avg_pred_med', 'ddi_rate',
    ]
    group_keys = [
        'precision', 'recall', 'f1_binary', 'jaccard_samples', 'f1_samples',
        'f1_micro', 'f1_macro', 'prauc_macro', 'prauc_micro',
        'avg_gt_med', 'avg_pred_med', 'ddi_rate_in_group',
        'pred_drug_coverage', 'hit_drug_coverage',
    ]

    overall_csv = os.path.join(output_dir, f'frequency_group_overall_runs_{stamp}.csv')
    with open(overall_csv, 'w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=['run_label', 'model_dir'] + overall_keys)
        writer.writeheader()
        for result in results:
            row = {'run_label': result['run_label'], 'model_dir': result['model_dir']}
            row.update({key: result['overall'].get(key, '') for key in overall_keys})
            writer.writerow(row)

    group_runs_csv = os.path.join(output_dir, f'frequency_group_group_runs_{stamp}.csv')
    group_columns = [
        'run_label', 'model_dir', 'name', 'rank_start', 'rank_end', 'n_drugs',
        'freq_min', 'freq_max', 'freq_mean', 'freq_sum',
    ] + group_keys
    with open(group_runs_csv, 'w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=group_columns)
        writer.writeheader()
        for result in results:
            for group_row in result['groups']:
                row = {
                    'run_label': result['run_label'],
                    'model_dir': result['model_dir'],
                }
                row.update({key: group_row.get(key, '') for key in group_columns if key not in row})
                writer.writerow(row)

    by_group = {}
    for result in results:
        for row in result['groups']:
            by_group.setdefault(row['name'], []).append(row)

    meanstd_csv = os.path.join(output_dir, f'frequency_group_group_meanstd_{stamp}.csv')
    meanstd_columns = [
        'name', 'n_runs', 'rank_start', 'rank_end', 'n_drugs',
        'freq_min', 'freq_max', 'freq_mean', 'freq_sum',
    ]
    for key in group_keys:
        meanstd_columns.extend([f'{key}_mean', f'{key}_std'])

    group_summary = []
    with open(meanstd_csv, 'w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=meanstd_columns)
        writer.writeheader()
        for name in sorted(by_group.keys(), key=lambda x: int(x[1:]) if x[1:].isdigit() else x):
            rows = by_group[name]
            first = rows[0]
            out = {
                'name': name,
                'n_runs': len(rows),
                'rank_start': first.get('rank_start', ''),
                'rank_end': first.get('rank_end', ''),
                'n_drugs': first.get('n_drugs', ''),
                'freq_min': first.get('freq_min', ''),
                'freq_max': first.get('freq_max', ''),
                'freq_mean': first.get('freq_mean', ''),
                'freq_sum': first.get('freq_sum', ''),
            }
            for key in group_keys:
                values = np.array([float(row.get(key, 0.0)) for row in rows], dtype=np.float64)
                out[f'{key}_mean'] = float(values.mean())
                out[f'{key}_std'] = float(values.std(ddof=0))
            writer.writerow(out)
            group_summary.append(out)

    aggregate_json = os.path.join(output_dir, f'frequency_group_aggregate_{stamp}.json')
    payload = {
        'args': vars(args),
        'n_runs': len(results),
        'overall_runs': [
            {
                'run_label': result['run_label'],
                'model_dir': result['model_dir'],
                'overall': result['overall'],
                'csv_path': result['csv_path'],
                'json_path': result['json_path'],
            }
            for result in results
        ],
        'group_meanstd': group_summary,
    }
    with open(aggregate_json, 'w', encoding='utf-8') as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    print('\nAggregate saved files:')
    print(f'  Overall runs : {overall_csv}')
    print(f'  Group runs   : {group_runs_csv}')
    print(f'  Group meanstd: {meanstd_csv}')
    print(f'  JSON         : {aggregate_json}')
    return {
        'overall_csv': overall_csv,
        'group_runs_csv': group_runs_csv,
        'group_meanstd_csv': meanstd_csv,
        'aggregate_json': aggregate_json,
    }


def parse_args():
    parser = argparse.ArgumentParser(description='Evaluate HACRec on equal-sized drug-frequency groups.')
    parser.add_argument('--model_dir', type=str, default=DEFAULT_BEST_TRIAL_DIR,
                        help=(
                            'Directory containing best_model.pt or a trial root containing run subdirectories. '
                            f'Default: Exp5 HDCIA P03/t09 trial ({DEFAULT_BEST_TRIAL_NAME}).'
                        ))
    parser.add_argument('--benchmark_dir', type=str, default=CFG.benchmark_dir,
                        help='ATC-3 benchmark directory. Defaults to config.CFG.benchmark_dir')
    parser.add_argument('--output_dir', type=str, default=None,
                        help='Where to save CSV/JSON. Defaults to model_dir/frequency_group_eval for trial roots.')
    parser.add_argument('--threshold', type=float, default=0.4)
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--freq_source', type=str, default='train',
                        choices=['train', 'all', 'all_recount', 'test', 'val'],
                        help='Frequency source used for ranking drugs into G1-G5. Default: train-only frequencies.')
    parser.add_argument('--allow_leaky_freq_source', action='store_true',
                        help='Allow all/all_recount/test/val frequency sources for diagnostic analysis-112 only.')
    parser.add_argument('--num_groups', type=int, default=5,
                        help='Number of equal-sized frequency groups. Default: 5.')
    parser.add_argument('--save_predictions', action='store_true',
                        help='Also save y_true/y_prob numpy arrays into output_dir.')
    parser.add_argument('--eval_all_runs', action='store_true',
                        help='Evaluate every nested best_model.pt under model_dir and write aggregate summaries.')
    return parser.parse_args()


def evaluate_one(args, model_dir, output_dir):
    model_dir = os.path.abspath(os.path.expanduser(model_dir))
    ckpt_path = os.path.join(model_dir, 'best_model.pt')
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f'best_model.pt not found: {ckpt_path}')

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print('=' * 80)
    print('HACRec frequency-group evaluation')
    print(f'Model dir    : {model_dir}')
    print(f'Benchmark dir: {args.benchmark_dir}')
    print(f'Device       : {device}')
    print(f'Threshold    : {args.threshold}')
    print('=' * 80)

    ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    overlay_cfg_from_checkpoint(ckpt)
    if args.freq_source != 'train' and not args.allow_leaky_freq_source:
        raise ValueError(
            f'--freq_source {args.freq_source!r} may use held-out distribution information. '
            'Use --freq_source train for formal evaluation, or add '
            '--allow_leaky_freq_source for diagnostic-only analysis-112.'
        )

    records_df, drug_embed_map, _loaded_group_map, loaded_freq_map, vocab_sizes = HACRecLoadBenchmark(args.benchmark_dir)
    drug_id_list = sorted(drug_embed_map.keys())
    train_df, test_df, _ = split_records(records_df)
    assert_split_matches_checkpoint(ckpt, train_df, drug_id_list)

    cfg_dict = ckpt.get('train_config', {})
    saved_atc2 = cfg_dict.get('atc2_classes')
    if saved_atc2 is not None:
        atc2_classes = list(saved_atc2)
        print(f'[ATC-2] restored from checkpoint: {len(atc2_classes)} classes')
    else:
        atc2_classes = sorted(set(did[:3] for did in drug_id_list if len(did) >= 3))
        print(f'[ATC-2] rebuilt from drug list: {len(atc2_classes)} classes')
    _mod.ATC_L2_CLASSES = atc2_classes
    _mod.ATC_L2_TO_IDX = {code: i for i, code in enumerate(atc2_classes)}
    _mod.N_ATC_L2 = len(atc2_classes)

    train_stats = restore_train_statistics(ckpt, train_df, drug_embed_map, drug_id_list, atc2_classes)

    test_ds = HACRecDataset(test_df, drug_embed_map, drug_id_list, train_stats['drug_group_map'])
    test_ds.relabel_l2(_mod.ATC_L2_TO_IDX)
    test_loader = DataLoader(
        test_ds,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=HACRecCollate,
        num_workers=0,
        pin_memory=(device.type == 'cuda'),
    )

    ddi_path = os.path.join(args.benchmark_dir, 'ddi_A_final.pkl')
    ddi_mat = _load_pickle_compat(ddi_path) if os.path.exists(ddi_path) else None

    model = build_model(
        args, ckpt, drug_embed_map, train_stats, vocab_sizes,
        drug_id_list, atc2_classes, ddi_mat,
    )
    if hasattr(model, 'load_sim_memory_state'):
        model.load_sim_memory_state(ckpt.get('sim_memory_state'), device)

    print(f'[Split] train patients={len(train_df)}, test patients={len(test_df)}, test samples={len(test_ds)}')
    print('[Infer] running model...')
    y_true, y_prob = run_inference(model, test_loader, device)
    y_pred = (y_prob >= args.threshold).astype(np.int32)

    freq_map, freq_desc = build_frequency_map(args.freq_source, records_df, drug_id_list, loaded_freq_map)
    groups = make_equal_frequency_groups(drug_id_list, freq_map, args.num_groups)
    drug_to_idx = {did: i for i, did in enumerate(drug_id_list)}

    overall = calc_overall_metrics(y_true, y_prob, args.threshold)
    overall['ddi_rate'] = calc_ddi_rate_from_prediction(y_pred, ddi_mat)

    rows = [
        calc_group_metrics(y_true, y_prob, groups[name], drug_to_idx, args.threshold, ddi_mat)
        for name in sorted(groups.keys(), key=lambda x: int(x[1:]))
    ]

    output_dir = os.path.abspath(output_dir)
    group_meta = {
        'definition': 'Drugs are ranked by occurrence frequency descending and split into equal-sized vocabulary groups.',
        'freq_source': args.freq_source,
        'freq_source_description': freq_desc,
        'num_groups': args.num_groups,
        'drug_order': drug_id_list,
    }
    csv_path, json_path = write_outputs(output_dir, rows, overall, group_meta, args)

    if args.save_predictions:
        npz_path = os.path.join(output_dir, 'frequency_group_predictions.npz')
        np.savez_compressed(npz_path, y_true=y_true, y_prob=y_prob, drug_id_list=np.array(drug_id_list, dtype=object))
        print(f'[Saved] predictions: {npz_path}')

    print_table(rows, overall)
    print('\nSaved files:')
    print(f'  CSV : {csv_path}')
    print(f'  JSON: {json_path}')
    return {
        'model_dir': model_dir,
        'overall': overall,
        'groups': rows,
        'csv_path': csv_path,
        'json_path': json_path,
    }


def main():
    args = parse_args()
    model_root = os.path.abspath(os.path.expanduser(args.model_dir))
    checkpoint_dirs = resolve_checkpoint_dirs(model_root, args.eval_all_runs)
    if not checkpoint_dirs:
        raise FileNotFoundError(
            f'No best_model.pt found under {model_root}. '
            'Pass a run directory directly or a 5-run trial root.'
        )

    direct_ckpt = os.path.join(model_root, 'best_model.pt')
    is_trial_root = len(checkpoint_dirs) > 1 or not os.path.exists(direct_ckpt)
    base_output_dir = os.path.abspath(
        args.output_dir or (
            os.path.join(model_root, 'frequency_group_eval') if is_trial_root else model_root
        )
    )

    if is_trial_root:
        print('=' * 80)
        print('Batch frequency-group evaluation')
        print(f'Trial root       : {model_root}')
        print(f'Found checkpoints: {len(checkpoint_dirs)}')
        print(f'Output root      : {base_output_dir}')
        print('=' * 80)

    results = []
    for idx, ckpt_dir in enumerate(checkpoint_dirs):
        run_label = infer_run_label(ckpt_dir, model_root, idx)
        run_output_dir = os.path.join(base_output_dir, run_label) if is_trial_root else base_output_dir
        result = evaluate_one(args, ckpt_dir, run_output_dir)
        result['run_label'] = run_label
        results.append(result)

    if len(results) > 1:
        write_aggregate_outputs(base_output_dir, results, args)


if __name__ == '__main__':
    main()

