# -*- coding: utf-8 -*-
"""
HACRec 统一入口
================

修改时间: 2026-04-23

使用方法:
    python main.py train [args...]   # 训练
    python main.py eval [args...]    # 评估
    python main.py run [args...]     # 多折实验

子命令说明:
    train: 加载数据 → 构建模型 → 训练 → 保存 best_model.pt
    eval:  加载 best_model.pt → 推理 → 输出指标
    run:   自动执行N次train+eval → 汇总均值±标准差
"""

import os
import sys
import argparse
import subprocess
import json
import re
import numpy as np
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ.setdefault('PYTHONIOENCODING', 'utf-8')
import torch
from torch.utils.data import DataLoader
from torch.amp import autocast

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from config import CFG, add_args, update_from_args
from data import (
    HACRecDataset, HACRecCollate, HACRecLoadBenchmark,
    HACRecComputeFrameFrequencies, HACRecAssignGroups, _load_pickle_compat,
)
from model import HACRecModel, HACRecTrainer
from modules import ATC_L1_CLASSES, ATC_L2_CLASSES, ATC_L2_TO_IDX, N_ATC_L2
import modules as _mod

from sklearn.metrics import jaccard_score, f1_score, average_precision_score

torch.backends.cudnn.benchmark = True
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True


def HACRecBuildLRMPriors(train_ds, drug_id_list):
    """Build train-only co-occurrence support and tail prior for LIRA-Med."""
    n_drugs = len(drug_id_list)
    counts = np.asarray(getattr(train_ds, 'l3_sample_counts', np.zeros(n_drugs)), dtype=np.float64)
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
            cooc, np.maximum(counts[None, :], 1.0),
            out=np.zeros_like(cooc), where=counts[None, :] > 0)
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
            cooc, np.maximum(union, 1.0),
            out=np.zeros_like(cooc), where=union > 0)

    support = np.where(keep_pair, support, 0.0)
    np.fill_diagonal(support, 0.0)
    support = np.clip(support, 0.0, 1.0).astype(np.float32)

    log_counts = np.log1p(counts)
    denom = max(float(log_counts.max() - log_counts.min()), 1e-8)
    tail_prior = 1.0 - (log_counts - log_counts.min()) / denom
    tail_prior = np.clip(tail_prior, 0.0, 1.0).astype(np.float32)
    nonzero = support[support > 0]
    print(
        f"  [LIRA-Med] train-only priors: metric={metric}, min_count={min_count}, "
        f"support_mean={(float(nonzero.mean()) if nonzero.size else 0.0):.4f}, "
        f"tail_mean={float(tail_prior.mean()):.4f}")
    return support, tail_prior


# ================================================================
# Train 子命令
# ================================================================

def cmd_train(args):
    """训练入口"""
    update_from_args(args)

    np.random.seed(CFG.seed)
    torch.manual_seed(CFG.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(CFG.seed)

    print("=" * 70)
    print("  LIRA-Med ATC-3 training")
    print(f"  Final model: 033_A_train_guidance_lr0p00075_do0p45_b0p55")
    print(f"  Seed: {CFG.seed}")
    print(f"  Loss: BCE + MORE + LIRA reliability guidance")
    print(f"  Drug encoding: {CFG.modules.drug_emb_strategy}, dim={CFG.modules.drug_emb_dim}")
    print(f"  LR={CFG.train.lr}, dropout={CFG.model.dropout}, weight_decay={CFG.train.weight_decay}")
    print("=" * 70)

    # ── 1. 加载数据 ──
    records_df, drug_embed_map, _, _, vocab_sizes = \
        HACRecLoadBenchmark(CFG.benchmark_dir)
    if len(records_df) == 0:
        print("❌ 数据为空")
        return

    drug_id_list = sorted(drug_embed_map.keys())

    # ── 2. 患者维度切分 2/3:1/6:1/6 ──
    # 路线A: 按患者ID顺序切分，而非打散
    n = len(records_df)
    split_point = int(n * 2 / 3)
    eval_len = int((n - split_point) / 2)
    train_df = records_df.iloc[:split_point]
    test_df = records_df.iloc[split_point: split_point + eval_len]
    val_df = records_df.iloc[split_point + eval_len:]
    print(f"  [切分] Train={len(train_df)}人, Test={len(test_df)}人, Val={len(val_df)}人")

    # All label-derived statistics are fitted on training patients only.
    freq_map = HACRecComputeFrameFrequencies(train_df, drug_id_list)
    drug_group_map = HACRecAssignGroups(drug_id_list, freq_map)
    tail_drugs = [did for did, group in drug_group_map.items() if group == 'G_Tail']
    group_counts = {
        group: sum(value == group for value in drug_group_map.values())
        for group in ('G_Head', 'G_Middle', 'G_Tail')
    }
    print(
        "  [训练集药频] "
        f"Head={group_counts['G_Head']}, Middle={group_counts['G_Middle']}, "
        f"Tail={group_counts['G_Tail']}")

    # ── 3. 动态构建 ATC-2 列表 ──
    # ATC-2 由 ATC-3 列表自动提取前3位前缀
    all_atc2 = sorted(set(did[:3] for did in drug_id_list if len(did) >= 3))

    # 从训练数据中提取实际出现的ATC-2
    train_atc2 = set()
    for _, row in train_df.iterrows():
        for visit in row.get('visits', []):
            for med in visit.get('med_strs', []):
                if len(med) >= 3:
                    train_atc2.add(med[:3])

    # 使用训练集中出现的ATC-2，如果太少则回退到全部
    if len(train_atc2) >= 10:
        atc2_classes = sorted(train_atc2)
        print(f"  [L2塔] 使用训练集ATC-2: {len(atc2_classes)}个 (全部ATC-2: {len(all_atc2)}个)")
    else:
        atc2_classes = all_atc2
        print(f"  [L2塔] 使用全部ATC-2: {len(atc2_classes)}个")

    _mod.ATC_L2_CLASSES = atc2_classes
    _mod.ATC_L2_TO_IDX = {c: i for i, c in enumerate(atc2_classes)}
    _mod.N_ATC_L2 = len(atc2_classes)
    print(f"  [L2塔] ATC-2 类别数: {len(atc2_classes)}, 示例: {atc2_classes[:5]}")

    # ── 4. 构建 Dataset ──
    train_ds = HACRecDataset(train_df, drug_embed_map, drug_id_list, drug_group_map)
    test_ds = HACRecDataset(test_df, drug_embed_map, drug_id_list, drug_group_map)
    val_ds = HACRecDataset(val_df, drug_embed_map, drug_id_list, drug_group_map)

    # 修正 L2 标签和样本计数: 用动态构建的ATC-2映射重新标注
    for ds in [train_ds, test_ds, val_ds]:
        ds.relabel_l2(_mod.ATC_L2_TO_IDX)

    print(f"  [样本] Train={len(train_ds)}, Test={len(test_ds)}, Val={len(val_ds)}")

    # ── 5. DataLoader ──
    nw = 4 if os.name != 'nt' else 0  # Windows不支持多进程
    train_loader = DataLoader(
        train_ds, batch_size=CFG.train.batch_size, shuffle=True,
        collate_fn=HACRecCollate, num_workers=0, pin_memory=False)
    val_loader = DataLoader(
        val_ds, batch_size=CFG.train.batch_size, shuffle=False,
        collate_fn=HACRecCollate, num_workers=0, pin_memory=False)
    test_loader = DataLoader(
        test_ds, batch_size=CFG.train.batch_size, shuffle=False,
        collate_fn=HACRecCollate, num_workers=0, pin_memory=False)

    # ── 6. 构建模型 ──
    model = HACRecModel(
        num_drugs=len(drug_embed_map),
        drug_embed_dim=400,
        diag_vocab_size=vocab_sizes['diag'],
        proc_vocab_size=vocab_sizes['proc'],
        d_model=CFG.model.d_model,
        n_heads=CFG.model.n_heads,
        n_transformer_layers=CFG.model.n_layers,
        d_ff=CFG.model.d_ff,
        dropout=CFG.model.dropout,
    )

    # [修复]: 补上 total_visits 参数，确保计算真实的先验概率 π
    total_train_visits = sum(len(r['visits']) for _, r in train_df.iterrows())
    model.setup_grouper(drug_id_list, drug_group_map, freq_map, total_visits=total_train_visits)
    lrm_support, lrm_tail_prior = HACRecBuildLRMPriors(train_ds, drug_id_list)
    model.setup_lrm_priors(lrm_support, lrm_tail_prior)

    # ── 7. DDI矩阵 ──
    ddi_path = os.path.join(CFG.benchmark_dir, 'ddi_A_final.pkl')
    ddi_mat = _load_pickle_compat(ddi_path) if os.path.exists(ddi_path) else None
    if ddi_mat is not None:
        print(f"  DDI矩阵: {ddi_mat.shape}, 冲突数: {int(ddi_mat.sum())}")

    # ── 8. 全局药物嵌入 ──
    global_drug_tensor = torch.from_numpy(
        np.stack([drug_embed_map[did] for did in drug_id_list], axis=0).astype(np.float32))

    drug_to_atc = dict(zip(drug_embed_map.keys(), drug_embed_map.keys()))
    model.setup_module4(drug_to_atc, tail_drugs, ddi_mat, drug_id_list, global_drug_tensor)

    # ── 9. 三塔预测器 ──
    l1_counts = np.maximum(train_ds.l1_sample_counts, 1)
    l2_counts = np.maximum(train_ds.l2_sample_counts, 1)
    l3_counts = np.maximum(train_ds.l3_sample_counts, 1)
    model.setup_module5(drug_id_list, ATC_L1_CLASSES, l1_counts,
                        atc2_classes, l2_counts, l3_counts)

    # 为预测器设置全局药物嵌入；若启用 128d slimming，必须先投影到当前预测空间。
    if model.predictor is not None and global_drug_tensor is not None:
        embeds_to_set = global_drug_tensor.to(next(model.parameters()).device)
        if model.drug_embed_proj is not None:
            embeds_to_set = model.drug_embed_proj(embeds_to_set)
        model.predictor.set_global_drug_embeds(embeds_to_set.detach().cpu())
        if hasattr(model.predictor, 'set_original_drug_embeds'):
            model.predictor.set_original_drug_embeds(global_drug_tensor)

    total_params = sum(p.numel() for p in model.parameters())
    print(f"  总参数量: {total_params:,}")

    # ── 10. 训练 ──
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    trainer = HACRecTrainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        epochs=CFG.train.epochs,
        lr=CFG.train.lr,
        weight_decay=CFG.train.weight_decay,
        max_grad_norm=CFG.train.max_grad_norm,
        use_swa=CFG.train.use_swa,
        swa_start_epoch=CFG.train.swa_start_epoch,
        swa_lr=CFG.train.swa_lr,
        device=device,
        output_dir=CFG.output_dir,
        experiment_name='hacrec_atc3',
        diagnostic_threshold=getattr(CFG.train, 'diagnostic_threshold', 0.4),
    )
    trainer.train(ddi_matrix=ddi_mat)


# ================================================================
# Eval 子命令
# ================================================================

def HACRecDDISafeMask(y_prob, ddi_matrix, threshold=0.5, penalty=0.0):
    """DDI安全屏障: 降低DDI冲突对中概率较低者的概率"""
    safe = y_prob.copy()
    if ddi_matrix is not None:
        max_ddi = min(ddi_matrix.shape[0], ddi_matrix.shape[1])
    else:
        max_ddi = 0
    for i in range(safe.shape[0]):
        idx = np.where(safe[i] >= threshold)[0]
        for a in range(len(idx)):
            for b in range(a + 1, len(idx)):
                da, db = idx[a], idx[b]
                if ddi_matrix is not None and da < max_ddi and db < max_ddi:
                    if ddi_matrix[da, db] == 1 or ddi_matrix[db, da] == 1:
                        safe[i, da if safe[i, da] < safe[i, db] else db] = penalty
    return safe


def HACRecCalcMetrics(y_true, y_prob, threshold=0.5):
    """
    计算推荐指标
    - Jaccard: 集合Jaccard系数 (samples平均)
    - F1-Samples/Micro/Macro: 多标签F1
    - PRAUC: 平均精确率-召回率曲线下面积 (macro平均)
    - PRAUC_samples: 逐样本PRAUC后取平均
    - Avg Meds: 平均预测/真实药物数
    """
    y_pred = (y_prob >= threshold).astype(int)
    ja = jaccard_score(y_true, y_pred, average='samples', zero_division=0)
    f1_s = f1_score(y_true, y_pred, average='samples', zero_division=0)
    f1_mic = f1_score(y_true, y_pred, average='micro', zero_division=0)
    f1_mac = f1_score(y_true, y_pred, average='macro', zero_division=0)
    # PRAUC macro: 逐类别计算
    prauc_list = [average_precision_score(y_true[:, i], y_prob[:, i])
                  for i in range(y_true.shape[1]) if np.sum(y_true[:, i]) > 0]
    prauc = np.mean(prauc_list) if prauc_list else 0.0
    # PRAUC samples: 逐样本计算
    prauc_samples_list = [average_precision_score(y_true[i], y_prob[i])
                          for i in range(y_true.shape[0]) if np.sum(y_true[i]) > 0]
    prauc_samples = np.mean(prauc_samples_list) if prauc_samples_list else 0.0
    avg_med = np.sum(y_pred) / y_pred.shape[0]
    avg_gt = np.sum(y_true) / y_true.shape[0]
    rank_diag = HACRecCalcRankDiagnostics(y_true, y_prob)
    return {'jaccard': ja, 'f1_samples': f1_s, 'f1_micro': f1_mic,
            'f1_macro': f1_mac, 'prauc': prauc, 'prauc_samples': prauc_samples,
            'avg_med': avg_med, 'avg_gt_med': avg_gt, **rank_diag}


def HACRecCalcRankDiagnostics(y_true, y_prob, frac=0.20):
    """Patient-wise ranking diagnostics for weak positives vs hard negatives."""
    pos_bottom_means = []
    neg_top_means = []
    margins = []
    rank_rates = []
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


def cmd_eval(args):
    """评估入口"""
    # [修复]: 同步命令行传入的架构参数到全局配置，否则模型会退化为默认的普通塔！
    update_from_args(args)

    print("=" * 60)
    print(f"  HACRec 评估: {args.model_dir}")
    print("=" * 60)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    ckpt_path = os.path.join(args.model_dir, 'best_model.pt')
    if not os.path.exists(ckpt_path):
        print(f"❌ 未找到: {ckpt_path}")
        return

    ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)

    # =========================================================================
    # [核心修复]：强制使用 checkpoint 中的全局配置覆盖当前 CFG！
    # =========================================================================
    if 'global_cfg' in ckpt:
        saved_cfg = ckpt['global_cfg']
        if 'enabled' in saved_cfg:
            for k, v in saved_cfg['enabled'].items():
                if hasattr(CFG.enabled, k):
                    setattr(CFG.enabled, k, v)
        if 'modules' in saved_cfg:
            for k, v in saved_cfg['modules'].items():
                if hasattr(CFG.modules, k):
                    setattr(CFG.modules, k, v)
    else:
        print("⚠️ 警告: checkpoint 中未找到 global_cfg，可能会导致评估架构不匹配！")

    # Eval-time calibration ablation. Checkpoint config is restored above to
    # preserve architecture compatibility, so command-line LA overrides must be
    # applied after loading global_cfg.
    if getattr(args, 'eval_logit_adjustment_tau', None) is not None:
        CFG.modules.logit_adjustment_tau = float(args.eval_logit_adjustment_tau)
        print(f"  [Eval Override] logit_adjustment_tau={CFG.modules.logit_adjustment_tau}")
    if getattr(args, 'eval_disable_logit_adjustment', False):
        CFG.enabled.logit_adjustment = False
        print("  [Eval Override] Logit Adjustment disabled")

    cfg_dict = ckpt.get('train_config', {'d_model': 256, 'd_ff': 1024})
    d_model = cfg_dict.get('d_model', 256)
    d_ff = cfg_dict.get('d_ff', 1024)
    n_heads = cfg_dict.get('n_heads', 8)
    n_layers = cfg_dict.get('n_layers', 2)
    dropout = cfg_dict.get('dropout', 0.3)
    max_visit = cfg_dict.get('max_visit', 50)
    print(f"  配置: d_model={d_model}, d_ff={d_ff}, n_heads={n_heads}, n_layers={n_layers}")

    # ── 加载数据和模型 ──
    benchmark_dir = args.benchmark_dir or CFG.benchmark_dir
    records_df, drug_embed_map, _, _, vocab_sizes = \
        HACRecLoadBenchmark(benchmark_dir)
    drug_id_list = sorted(drug_embed_map.keys())

    # 优先使用训练时保存的ATC-2列表，避免与checkpoint中的参数维度不匹配
    saved_atc2 = cfg_dict.get('atc2_classes', None)
    if saved_atc2 is not None:
        atc2_classes = list(saved_atc2)
        print(f"  [L2塔] 使用checkpoint中的ATC-2: {len(atc2_classes)}个")
    else:
        atc2_classes = sorted(set(did[:3] for did in drug_id_list if len(did) >= 3))
        print(f"  [L2塔] 从全量数据重建ATC-2: {len(atc2_classes)}个")
    _mod.ATC_L2_CLASSES = atc2_classes
    _mod.ATC_L2_TO_IDX = {c: i for i, c in enumerate(atc2_classes)}
    _mod.N_ATC_L2 = len(atc2_classes)

    # Patient split (identical to training). Test labels are never used to
    # reconstruct frequencies, class counts, groups, or reliability priors.
    n = len(records_df)
    sp = int(n * 2 / 3)
    el = int((n - sp) / 2)
    train_df = records_df.iloc[:sp].copy()
    test_df = records_df.iloc[sp: sp + el].copy()

    saved_stats = ckpt.get('data_statistics') or {}
    saved_ids = list(saved_stats.get('drug_id_list') or [])
    if saved_ids and saved_ids != drug_id_list:
        raise ValueError('Checkpoint drug order does not match benchmark drug order')

    drug_group_map = dict(saved_stats.get('drug_group_map') or {})
    freq_map = dict(saved_stats.get('drug_freq_map') or {})
    total_train_visits = int(saved_stats.get('total_train_visits') or 0)
    if not drug_group_map or not freq_map or total_train_visits <= 0:
        print("  [训练统计] 旧checkpoint未保存完整统计，使用训练患者重新构建")
        freq_map = HACRecComputeFrameFrequencies(train_df, drug_id_list)
        drug_group_map = HACRecAssignGroups(drug_id_list, freq_map)
        total_train_visits = sum(len(row['visits']) for _, row in train_df.iterrows())
    else:
        print("  [训练统计] 从checkpoint恢复药频、分组和训练就诊数")

    test_ds = HACRecDataset(test_df, drug_embed_map, drug_id_list, drug_group_map)
    test_ds.relabel_l2(_mod.ATC_L2_TO_IDX)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False,
                             collate_fn=HACRecCollate, num_workers=0, pin_memory=True)

    ddi_path = os.path.join(benchmark_dir, 'ddi_A_final.pkl')
    ddi_mat = _load_pickle_compat(ddi_path) if os.path.exists(ddi_path) else None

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
    model.setup_grouper(
        drug_id_list, drug_group_map, freq_map,
        total_visits=total_train_visits)

    global_emb = torch.from_numpy(
        np.stack([drug_embed_map[did] for did in drug_id_list], axis=0).astype(np.float32))
    drug_to_atc = dict(zip(drug_embed_map.keys(), drug_embed_map.keys()))
    tail_drugs = [did for did, g in drug_group_map.items() if g == 'G_Tail']
    model.setup_module4(drug_to_atc, tail_drugs, ddi_mat, drug_id_list, global_emb)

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
        print("  [训练统计] 旧checkpoint缺少类别计数，使用train_df重新构建")
        train_ds = HACRecDataset(
            train_df, drug_embed_map, drug_id_list, drug_group_map)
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
    model.setup_module5(drug_id_list, ATC_L1_CLASSES, l1_counts,
                        atc2_classes, l2_counts, l3_counts)

    if model.predictor is not None and global_emb is not None:
        embeds_to_set = global_emb.to(next(model.parameters()).device)
        if model.drug_embed_proj is not None:
            embeds_to_set = model.drug_embed_proj(embeds_to_set)
        model.predictor.set_global_drug_embeds(embeds_to_set.detach().cpu())
        if hasattr(model.predictor, 'set_original_drug_embeds'):
            model.predictor.set_original_drug_embeds(global_emb)

    model.load_state_dict(ckpt['model_state_dict'], strict=False)
    model.to(device)
    model.eval()
    print(f"  权重已加载: Val Loss = {ckpt.get('best_val_loss', 'N/A')}")

    # ── 推理 ──
    y_true, y_prob = [], []
    with torch.no_grad():
        for batch in test_loader:
            batch = {k: v.to(device, non_blocking=True) if torch.is_tensor(v) else v
                     for k, v in batch.items()}
            with autocast('cuda', enabled=(device.type == 'cuda')):
                out = model(batch, return_all_losses=False)
            y_true.append(out['y_true'].cpu().numpy())
            y_prob.append(out['y_prob'].cpu().numpy())
    y_true = np.vstack(y_true)
    y_prob = np.vstack(y_prob)

    # ── 基准指标 ──
    base = HACRecCalcMetrics(y_true, y_prob, args.threshold)
    base['ddi_rate'] = 0.0
    if ddi_mat is not None:
        all_p, hits = 0, 0
        y_pred = (y_prob >= args.threshold).astype(int)
        for i in range(y_pred.shape[0]):
            idx = np.where(y_pred[i] == 1)[0]
            for a in range(len(idx)):
                for b in range(a + 1, len(idx)):
                    if idx[a] >= ddi_mat.shape[0] or idx[b] >= ddi_mat.shape[1]:
                        continue
                    all_p += 1
                    if ddi_mat[idx[a], idx[b]] == 1: hits += 1
        base['ddi_rate'] = hits / all_p if all_p > 0 else 0.0

    # ── DDI安全屏障 ──
    safe = None
    if ddi_mat is not None:
        safe_prob = HACRecDDISafeMask(y_prob, ddi_mat, args.threshold, args.penalty)
        safe = HACRecCalcMetrics(y_true, safe_prob, args.threshold)
        all_p, hits = 0, 0
        safe_pred = (safe_prob >= args.threshold).astype(int)
        for i in range(safe_pred.shape[0]):
            idx = np.where(safe_pred[i] == 1)[0]
            for a in range(len(idx)):
                for b in range(a + 1, len(idx)):
                    if idx[a] >= ddi_mat.shape[0] or idx[b] >= ddi_mat.shape[1]:
                        continue
                    all_p += 1
                    if ddi_mat[idx[a], idx[b]] == 1: hits += 1
        safe['ddi_rate'] = hits / all_p if all_p > 0 else 0.0

    print("\n" + "=" * 60)
    print(f"  基线 (threshold={args.threshold})")
    print("=" * 60)
    print(f"   Avg GT Meds : {base['avg_gt_med']:.2f}")
    print(f"   Avg Pred Meds: {base['avg_med']:.2f}")
    print(f"   Jaccard     : {base['jaccard']:.4f}")
    print(f"   F1 (samples): {base['f1_samples']:.4f}")
    print(f"   F1 (micro)  : {base['f1_micro']:.4f}")
    print(f"   F1 (macro)  : {base['f1_macro']:.4f}")
    print(f"   PRAUC (macro): {base['prauc']:.4f}")
    print(f"   PRAUC (samples): {base['prauc_samples']:.4f}")
    print(f"   prob_pos_bottom20: {base['prob_pos_bottom20']:.4f}")
    print(f"   prob_neg_top20   : {base['prob_neg_top20']:.4f}")
    print(f"   marginB20        : {base['marginB20']:.4f}")
    print(f"   rankRate         : {base['rankRate']:.4f}")
    print(f"   DDI Rate    : {base['ddi_rate']:.4%}")

    if safe:
        print("\n" + "=" * 60)
        print(f"  DDI 安全屏障 (penalty={args.penalty})")
        print("=" * 60)
        print(f"   Avg Pred Meds: {base['avg_med']:.2f} -> {safe['avg_med']:.2f}")
        print(f"   Jaccard     : {base['jaccard']:.4f} -> {safe['jaccard']:.4f}")
        print(f"   F1 (samples): {base['f1_samples']:.4f} -> {safe['f1_samples']:.4f}")
        print(f"   F1 (micro)  : {base['f1_micro']:.4f} -> {safe['f1_micro']:.4f}")
        print(f"   F1 (macro)  : {base['f1_macro']:.4f} -> {safe['f1_macro']:.4f}")
        print(f"   PRAUC (macro): {base['prauc']:.4f} -> {safe['prauc']:.4f}")
        print(f"   PRAUC (samples): {base['prauc_samples']:.4f} -> {safe['prauc_samples']:.4f}")
        print(f"   prob_pos_bottom20: {base['prob_pos_bottom20']:.4f} -> {safe['prob_pos_bottom20']:.4f}")
        print(f"   prob_neg_top20   : {base['prob_neg_top20']:.4f} -> {safe['prob_neg_top20']:.4f}")
        print(f"   marginB20        : {base['marginB20']:.4f} -> {safe['marginB20']:.4f}")
        print(f"   rankRate         : {base['rankRate']:.4f} -> {safe['rankRate']:.4f}")
        print(f"   DDI Rate    : {base['ddi_rate']:.4%} -> {safe['ddi_rate']:.4%}")

    print("\n" + "=" * 60)
    print("  评估完成")
    print("=" * 60)


# ================================================================
# Run 子命令 (多折实验)
# ================================================================

def _parse_eval_output(text):
    """从eval输出中提取指标"""
    patterns = {
        'jaccard': r'Jaccard\s*:\s*([\d.]+)',
        'f1_sample': r'F1 \(samples\)\s*:\s*([\d.]+)',
        'f1_micro': r'F1 \(micro\)\s*:\s*([\d.]+)',
        'f1_macro': r'F1 \(macro\)\s*:\s*([\d.]+)',
        'prauc': r'PRAUC \(macro\)\s*:\s*([\d.]+)',
        'prauc_samples': r'PRAUC \(samples\)\s*:\s*([\d.]+)',
        'prob_pos_bottom20': r'prob_pos_bottom20\s*:\s*([\d.]+)',
        'prob_neg_top20': r'prob_neg_top20\s*:\s*([\d.]+)',
        'marginB20': r'marginB20\s*:\s*([-\d.]+)',
        'rankRate': r'rankRate\s*:\s*([\d.]+)',
        'ddi_rate': r'DDI Rate\s*:\s*([\d.]+)%',
        'avg_pred': r'Avg Pred Meds\s*:\s*([\d.]+)',
        'avg_true': r'Avg GT Meds\s*:\s*([\d.]+)',
    }
    result = {}
    for k, p in patterns.items():
        m = re.search(p, text)
        if m:
            v = float(m.group(1))
            if k == 'ddi_rate':  # 输出格式 .4% → 值×100，需除回
                v /= 100.0
            result[k] = v
    return result


def _run_and_log(cmd, cwd, log_path, env=None):
    """Run a child process while streaming and saving combined stdout/stderr."""
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    with open(log_path, 'w', encoding='utf-8', errors='replace') as f:
        f.write("[CMD] " + " ".join(map(str, cmd)) + "\n")
        f.flush()
        proc = subprocess.Popen(
            cmd,
            cwd=cwd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding='utf-8',
            errors='replace',
            env=env,
            bufsize=1,
        )
        chunks = []
        for line in proc.stdout:
            print(line, end='')
            f.write(line)
            chunks.append(line)
        rc = proc.wait()
        f.write(f"\n[RETURN_CODE] {rc}\n")
    return rc, ''.join(chunks)


def cmd_run(args):
    """多折实验入口"""
    # 内置固定的5个种子
    DEFAULT_SEEDS = [42, 142, 242, 342, 442]
    if args.seeds:
        seeds = [int(s.strip()) for s in args.seeds.split(',')]
    else:
        seeds = DEFAULT_SEEDS[:args.runs] if args.runs <= 5 else DEFAULT_SEEDS + [42 + i * 100 for i in
                                                                                  range(5, args.runs)]
    n_runs = len(seeds)

    exp_root = args.output_dir or os.path.join(SCRIPT_DIR, 'exp_results')
    os.makedirs(exp_root, exist_ok=True)
    log_dir = os.path.join(exp_root, 'logs')
    os.makedirs(log_dir, exist_ok=True)

    benchmark_dir = args.benchmark_dir or CFG.benchmark_dir

    # 构建透传参数
    skip = {
        'runs', 'seeds', 'output_dir', 'threshold', 'penalty', 'command',
        'model_dir', 'func', 'benchmark_dir', 'diagnostic_threshold'
    }
    train_extra_args = []
    for k, v in vars(args).items():
        if k in skip or v is None: continue
        if isinstance(v, bool):
            if v: train_extra_args.append(f'--{k}')
        else:
            train_extra_args.extend([f'--{k}', str(v)])
    train_extra_args.extend(['--diagnostic_threshold', str(args.threshold)])
    train_extra_str = ' '.join(train_extra_args)

    ts = __import__('datetime').datetime.now().strftime('%m%d_%H%M')
    all_metrics = []
    summary_path = os.path.join(exp_root, f'summary_{ts}.json')

    print("=" * 60)
    print(f"  HACRec 多折实验 ({n_runs} runs)")
    print(f"  种子: {seeds}")
    print(f"  阈值: {args.threshold}, DDI惩罚: {args.penalty}")
    print(f"  输出: {exp_root}")
    if train_extra_str: print(f"  训练参数: {train_extra_str}")
    print("=" * 60)

    for i, seed in enumerate(seeds):
        print(f"\n{'★' * 60}\n  Run {i + 1}/{n_runs} | seed={seed}\n{'★' * 60}")

        # 训练
        train_cmd = [
            sys.executable, os.path.join(SCRIPT_DIR, 'main.py'), 'train',
            '--seed', str(seed),
            '--output_dir', exp_root,
            '--benchmark_dir', benchmark_dir,
            *train_extra_args,
        ]
        train_log = os.path.join(log_dir, f'run{i + 1:02d}_seed{seed}_train.log')
        print(f"  Train log: {train_log}")
        train_env = os.environ.copy()
        train_env['OMP_NUM_THREADS'] = '1'
        train_env['MKL_NUM_THREADS'] = '1'
        train_env['OPENBLAS_NUM_THREADS'] = '1'
        train_env.setdefault('PYTHONIOENCODING', 'utf-8')
        train_rc, _ = _run_and_log(train_cmd, SCRIPT_DIR, train_log, env=train_env)
        if train_rc != 0:
            print(f"\n  ❌ 训练失败 seed={seed}")
            all_metrics.append(None)
            continue

        # 找最新目录
        candidates = [
            (os.path.getmtime(os.path.join(exp_root, d)), os.path.join(exp_root, d))
            for d in os.listdir(exp_root)
            if os.path.isdir(os.path.join(exp_root, d))
               and d.startswith('hacrec_atc3')
               and os.path.exists(os.path.join(exp_root, d, 'best_model.pt'))
        ]
        if not candidates:
            print(f"\n  ❌ 未找到 best_model.pt")
            all_metrics.append(None)
            continue
        candidates.sort(reverse=True)
        run_dir = candidates[0][1]
        print(f"\n  📂 评估: {run_dir}")

        # 评估
        # [修复]: 将训练时的附加架构参数 (train_extra_str) 传递给 eval 脚本
        eval_cmd = [
            sys.executable, os.path.join(SCRIPT_DIR, 'main.py'), 'eval',
            '--model_dir', run_dir,
            '--benchmark_dir', benchmark_dir,
            '--threshold', str(args.threshold),
            '--penalty', str(args.penalty),
            *train_extra_args,
        ]
        eval_env = os.environ.copy()
        eval_env['OMP_NUM_THREADS'] = '1'
        eval_env['MKL_NUM_THREADS'] = '1'
        eval_env['OPENBLAS_NUM_THREADS'] = '1'
        eval_env.setdefault('PYTHONIOENCODING', 'utf-8')
        eval_log = os.path.join(log_dir, f'run{i + 1:02d}_seed{seed}_eval.log')
        print(f"  Eval log : {eval_log}")
        eval_rc, eval_output = _run_and_log(eval_cmd, SCRIPT_DIR, eval_log, env=eval_env)
        if eval_rc != 0:
            print(f"\n  Eval failed seed={seed}, returncode={eval_rc}")
            all_metrics.append(None)
            continue
        metrics = _parse_eval_output(eval_output)
        metrics['seed'] = seed
        metrics['run_dir'] = run_dir
        all_metrics.append(metrics)

    # ── 汇总 ──
    valid = [m for m in all_metrics if m and 'jaccard' in m]
    print(f"\n{'═' * 60}\n  汇总 ({len(valid)}/{n_runs} 成功)\n{'═' * 60}")

    if valid:
        keys = ['jaccard', 'f1_sample', 'f1_micro', 'f1_macro', 'prauc', 'prauc_samples',
                'prob_pos_bottom20', 'prob_neg_top20', 'marginB20', 'rankRate',
                'ddi_rate', 'avg_pred', 'avg_true']
        summary = {}
        print(f"  {'指标':<16} {'均值':>10} {'标准差':>10} {'最小':>10} {'最大':>10}")
        print(f"  {'─' * 56}")
        for k in keys:
            vals = [m.get(k, float('nan')) for m in valid if k in m]
            if vals:
                arr = np.array(vals)
                mean, std, vmin, vmax = arr.mean(), arr.std(), arr.min(), arr.max()
                print(f"  {k:<16} {mean:>10.4f} {std:>10.4f} {vmin:>10.4f} {vmax:>10.4f}")
                summary[k] = {'mean': float(mean), 'std': float(std),
                              'min': float(vmin), 'max': float(vmax)}

        # 简洁格式: 平均值±标准差
        print(f"\n{'─' * 60}")
        print(f"  【评估结果(平均值±标准差)】")
        print(f"{'─' * 60}")
        j = summary.get('jaccard', {})
        f1s = summary.get('f1_sample', {})
        f1m = summary.get('f1_micro', {})
        f1ma = summary.get('f1_macro', {})
        pr = summary.get('prauc', {})
        prs = summary.get('prauc_samples', {})
        ppb = summary.get('prob_pos_bottom20', {})
        pnt = summary.get('prob_neg_top20', {})
        mb = summary.get('marginB20', {})
        rr = summary.get('rankRate', {})
        ddi = summary.get('ddi_rate', {})
        print(f"  Jaccard     : {j.get('mean', 0):.4f} ± {j.get('std', 0):.4f}")
        print(f"  F1-samples  : {f1s.get('mean', 0):.4f} ± {f1s.get('std', 0):.4f}")
        print(f"  F1-micro    : {f1m.get('mean', 0):.4f} ± {f1m.get('std', 0):.4f}")
        print(f"  F1-macro    : {f1ma.get('mean', 0):.4f} ± {f1ma.get('std', 0):.4f}")
        print(f"  PRAUC-macro : {pr.get('mean', 0):.4f} ± {pr.get('std', 0):.4f}")
        print(f"  PRAUC-samples: {prs.get('mean', 0):.4f} ± {prs.get('std', 0):.4f}")
        print(f"  prob_pos_bottom20: {ppb.get('mean', 0):.4f} ± {ppb.get('std', 0):.4f}")
        print(f"  prob_neg_top20   : {pnt.get('mean', 0):.4f} ± {pnt.get('std', 0):.4f}")
        print(f"  marginB20        : {mb.get('mean', 0):.4f} ± {mb.get('std', 0):.4f}")
        print(f"  rankRate         : {rr.get('mean', 0):.4f} ± {rr.get('std', 0):.4f}")
        print(f"  DDI-Rate    : {ddi.get('mean', 0) * 100:.2f}% ± {ddi.get('std', 0) * 100:.2f}%")
        print(f"{'─' * 60}")

        print(f"\n  各次详情:")
        for i, m in enumerate(valid):
            print(f"    Run {i + 1} (seed={m.get('seed', '?'):>4}): "
                  f"J={m.get('jaccard', 0):.4f} "
                  f"F1s={m.get('f1_sample', 0):.4f} "
                  f"F1m={m.get('f1_micro', 0):.4f} "
                  f"PRAUC={m.get('prauc', 0):.4f} "
                  f"PRAUC_s={m.get('prauc_samples', 0):.4f} "
                  f"mB20={m.get('marginB20', 0):.4f} "
                  f"rank={m.get('rankRate', 0):.4f} "
                  f"DDI={m.get('ddi_rate', 0) * 100:.2f}%")

        summary['config'] = {'n_runs': n_runs, 'seeds': seeds,
                             'threshold': args.threshold, 'penalty': args.penalty,
                             'benchmark_dir': benchmark_dir}
        summary['per_run'] = valid
        with open(summary_path, 'w', encoding='utf-8') as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)
        print(f"\n  📄 汇总保存: {summary_path}")

    print(f"\n{'═' * 60}\n  实验结束\n{'═' * 60}")


    if len(valid) != n_runs:
        print(f"[ERROR] Only {len(valid)}/{n_runs} runs succeeded.")
        raise SystemExit(1)


# ================================================================
# 入口
# ================================================================

def main():
    parser = argparse.ArgumentParser(
        description='HACRec ATC-3 统一入口',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  python main.py train
  python main.py train --epochs 50 --lr 7.5e-4 --dropout 0.45
  python main.py eval --model_dir ./exp_results/hacrec_atc3_20260423_120000
  python main.py run --runs 5 --threshold 0.4 --penalty 0.15
        """)
    subparsers = parser.add_subparsers(dest='command', help='可用命令')

    # ── train ──
    p_train = subparsers.add_parser('train', help='训练模型')
    add_args(p_train)
    p_train.set_defaults(func=cmd_train)

    # ── eval ──
    p_eval = subparsers.add_parser('eval', help='评估模型')
    p_eval.add_argument('--model_dir', type=str, required=True)
    p_eval.add_argument('--threshold', type=float, default=0.4)
    p_eval.add_argument('--penalty', type=float, default=0.1)
    p_eval.add_argument('--batch_size', type=int, default=CFG.train.batch_size)
    p_eval.add_argument('--eval_logit_adjustment_tau', type=float, default=None,
                        help='Override LA tau only for checkpoint re-evaluation')
    p_eval.add_argument('--eval_disable_logit_adjustment', action='store_true',
                        help='Disable Logit Adjustment only for checkpoint re-evaluation')
    # [修复]: 注册所有模型架构参数，允许 eval 脚本正确构建 MORE/Multi-Expert 模型
    add_args(p_eval, skip_args={'model_dir', 'threshold', 'penalty', 'batch_size'})
    p_eval.set_defaults(func=cmd_eval)

    # ── run ──
    p_run = subparsers.add_parser('run', help='多折实验')
    p_run.add_argument('--runs', type=int, default=5)
    p_run.add_argument('--seeds', type=str, default=None)
    p_run.add_argument('--output_dir', type=str, default=None)
    p_run.add_argument('--threshold', type=float, default=0.4)
    p_run.add_argument('--penalty', type=float, default=0.15)
    p_run.add_argument('--benchmark_dir', type=str, default=None)
    # 复用 add_args 注册全部 train 参数，跳过已注册的冲突参数
    add_args(p_run, skip_args={'benchmark_dir', 'output_dir', 'seed'})
    p_run.set_defaults(func=cmd_run)

    args = parser.parse_args()
    if args.command is None:
        parser.print_help()
        return
    args.func(args)


if __name__ == '__main__':
    main()

