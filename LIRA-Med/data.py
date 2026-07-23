# -*- coding: utf-8 -*-
"""
HACRec 数据加载模块
====================
Dataset构建、Collate函数、Benchmark工具函数。

修改时间: 2026-04-23

数据路线说明:
  - 路线A (绝对对齐): 保留所有就诊，t从0开始(含零历史预测)，样本数对齐SafeDrug标准
  - 患者维度切分: 按患者ID顺序切分 2/3:1/6:1/6，而非打散
  - 数据格式: 每个患者含多次就诊，每次含 (诊断IDs, 操作IDs, 药物STRs)
"""

import os
import sys
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from collections import Counter
from typing import Dict, List
from collections import Counter

import dill
dill.settings['recurse'] = True

from modules import (
    ATC_L1_CLASSES, ATC_L1_TO_IDX, N_ATC_L1,
    ATC_L2_TO_IDX,
)


# ================================================================
# Dataset
# ================================================================

# 分组映射: G_Head(0) / G_Middle(1) / G_Tail(2)
_GROUP_MAP = {'G_Head': 0, 'G_Middle': 1, 'G_Tail': 2}


class HACRecDataset(Dataset):
    """
    HACRec 数据集 (路线A绝对对齐版)
    ==============================

    数据处理流程:
      1. 遍历每个患者的每次就诊 t (t从0开始，零历史也参与)
      2. 目标药物: 第t次就诊的真实药物 (med_strs)
      3. 历史序列: 就诊[0..t-1]作为患者历史

    关键设计:
      - 不过滤空药物/单次就诊 → 对齐SafeDrug的15032样本标准
      - 药物传空[]用于目标就诊 → 防止标签泄露
      - 辅助标签:
          l1_label: 主药的ATC-1首字母 → 用于L1塔分类监督
          l2_label: 主药的ATC-2前缀(前3位) → 用于L2塔分类监督
      - 样本计数 l1_sample_counts / l2_sample_counts: 用于ClassBalancedLoss

    输出字段:
      patient_data: 列表 [[diag_ids, proc_ids, hist_med_ids], ...] 长度=t+1
                   最后一个元素为目标就诊(药物为空[])
      target_meds: 目标药物ATC代码列表 (字符串)
      drug_embeddings: 目标药物嵌入 [N_target, 400]
      drug_groups: 目标药物分组 [N_target]
      labels: {'l1': int, 'l2': int}
    """

    def __init__(self, records_df: pd.DataFrame, drug_embed_map: Dict[str, np.ndarray],
                 drug_id_list: List[str], drug_freq_map: Dict[str, str],
                 max_dx: int = 30, max_proc: int = 20, max_med: int = 50,
                 embed_dim: int = 400):
        self.records = []
        self.embed_dim = embed_dim
        self.drug_id_list = drug_id_list
        self.drug_to_idx = {did: idx for idx, did in enumerate(drug_id_list)}
        # Historical-medication sequences reserve 0 for padding, while
        # prediction targets remain zero-based drug indices.
        self.drug_to_med_idx = {did: idx + 1 for idx, did in enumerate(drug_id_list)}

        # 样本计数 (用于ClassBalancedLoss)
        self.l1_sample_counts = np.zeros(N_ATC_L1, dtype=np.float64)
        # L2动态维度: 运行时由main.py修正为实际ATC-2类数
        self.l2_sample_counts = np.zeros(max(len(ATC_L2_TO_IDX), 1), dtype=np.float64)
        self.l3_sample_counts = np.zeros(len(drug_id_list), dtype=np.float64)

        n_loaded = 0
        for _, row in records_df.iterrows():
            visits = row.get('visits', [])
            # t从0开始: 零历史预测也算一条样本
            for t in range(len(visits)):
                target_visit = visits[t]
                # 过滤掉不在嵌入表中的药物
                target_meds = [m for m in target_visit['med_strs'] if m in drug_embed_map][:max_med]

                # 构建患者序列: 历史[0..t-1] + 目标[t]
                patient_data = []
                for v in visits[:t]:
                    hist_med = [self.drug_to_med_idx[m] for m in v['med_strs'] if m in drug_embed_map]
                    patient_data.append([
                        v['diag_ids'][:max_dx],
                        v['proc_ids'][:max_proc],
                        hist_med[:max_med]
                    ])
                # 目标就诊: 药物传空[] (防标签泄露!)
                patient_data.append([
                    target_visit['diag_ids'][:max_dx],
                    target_visit['proc_ids'][:max_proc],
                    []
                ])

                # 辅助标签 L1 — 根据 l1_mode 动态计算
                from config import CFG
                l1_mode = CFG.modules.l1_mode

                # 收集处方中所有 ATC-1 大类
                l1_codes = [m[0].upper() for m in target_meds if len(m) >= 1]

                # ==========================================
                # [Bug Fix] 提前提取 primary，供所有分支和 L2 标签使用
                # ==========================================
                primary = target_meds[0] if target_meds else ''

                if l1_mode in ('multi_label', 'multi_label_topk', 'multi_label_adaptive'):
                    # Build a 14-dim multi-hot L1 label.
                    # multi_label_topk keeps a fixed number of ATC-1 classes.
                    # multi_label_adaptive keeps ranked ATC-1 classes until they cover
                    # a target fraction of this prescription's ATC-3 drugs.
                    l1_label = np.zeros(N_ATC_L1, dtype=np.float32)
                    selected_codes = l1_codes
                    if l1_mode in ('multi_label_topk', 'multi_label_adaptive'):
                        counts = Counter(l1_codes)
                        ranked = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
                        if l1_mode == 'multi_label_topk':
                            topk = max(1, int(getattr(CFG.modules, 'l1_multilabel_topk', 5)))
                            selected_codes = [code for code, _ in ranked[:topk]]
                        else:
                            coverage = float(getattr(CFG.modules, 'l1_adaptive_coverage', 0.70))
                            coverage = min(max(coverage, 1e-6), 1.0)
                            target = max(1, int(np.ceil(len(l1_codes) * coverage)))
                            selected_codes = []
                            covered = 0
                            for code, count in ranked:
                                selected_codes.append(code)
                                covered += int(count)
                                if covered >= target:
                                    break
                    for code in selected_codes:
                        idx = ATC_L1_TO_IDX.get(code, -1)
                        if idx >= 0:
                            l1_label[idx] = 1.0
                            self.l1_sample_counts[idx] += 1
                elif l1_mode == 'most_freq':
                    # 统计出现次数最多的 ATC-1 大类
                    counts = Counter(l1_codes)
                    if counts:
                        most_common_code = counts.most_common(1)[0][0]
                        l1_label = ATC_L1_TO_IDX.get(most_common_code, -1)
                    else:
                        l1_label = -1
                    if l1_label >= 0:
                        self.l1_sample_counts[l1_label] += 1
                else:  # 'first' (默认)
                    # 这里不再需要重新定义 primary 了
                    l1_label = -1
                    if primary and len(primary) >= 1:
                        l1_label = ATC_L1_TO_IDX.get(primary[0].upper(), -1)
                        if l1_label >= 0:
                            self.l1_sample_counts[l1_label] += 1

                # 构建 L2 标签 (现在无论什么模式，primary 都已经安全定义了)
                l2_label = -1
                if primary and len(primary) >= 3:
                    l2_label = ATC_L2_TO_IDX.get(primary[:3], -1)
                    if 0 <= l2_label < len(self.l2_sample_counts):
                        self.l2_sample_counts[l2_label] += 1
                for m in target_meds:
                    idx = self.drug_to_idx.get(m)
                    if idx is not None:
                        self.l3_sample_counts[idx] += 1

                # 药物嵌入
                if target_meds:
                    embeds = np.array([drug_embed_map[m] for m in target_meds], dtype=np.float32)
                else:
                    embeds = np.zeros((0, embed_dim), dtype=np.float32)

                self.records.append({
                    'patient_data': patient_data,
                    'target_meds': target_meds,
                    'drug_embeddings': embeds,
                    'drug_groups': [drug_freq_map.get(m, 'G_Middle') for m in target_meds],
                    'labels': {'l1': l1_label, 'l2': l2_label},
                })
                n_loaded += 1

        print(f"[Dataset] 加载完成: {n_loaded} 条样本")

    def __len__(self): return len(self.records)
    def __getitem__(self, idx): return self.records[idx]

    def relabel_l2(self, atc2_to_idx: Dict[str, int]):
        """用更新后的ATC-2映射重新计算L2标签和样本计数"""
        self.l2_sample_counts = np.zeros(len(atc2_to_idx), dtype=np.float64)
        for rec in self.records:
            target_meds = rec['target_meds']
            primary = target_meds[0] if target_meds else ''
            l2_label = -1
            if primary and len(primary) >= 3:
                l2_label = atc2_to_idx.get(primary[:3], -1)
                if 0 <= l2_label < len(self.l2_sample_counts):
                    self.l2_sample_counts[l2_label] += 1
            rec['labels']['l2'] = l2_label


def HACRecCollate(batch: List[Dict]) -> Dict:
    """
    Collate函数: 将单样本列表合并为batch张量
    ========================
    处理变长数据 (不同患者的就诊次数、药物数不同):
      - 对角/操作/历史药物序列填充0
      - 创建mask标记有效位置
      - 记录drug_atc_ids用于后续PLD/对比学习

    输入: batch = [sample1, sample2, ...]
    输出: {
        diag_seq [B, T, max_dx]: 诊断序列 (填充0)
        proc_seq [B, T, max_proc]: 操作序列 (填充0)
        med_seq [B, T, max_hist_med]: 历史药物序列 (填充0)
        visit_mask [B, T]: 就诊是否有效
        drug_embeddings [B, max_target_med, 400]: 目标药物嵌入
        drug_groups [B, max_target_med]: 目标药物分组 (0/1/2)
        med_mask [B, max_target_med]: 药物是否有效
        labels_l1 [B]: L1辅助标签
        labels_l2 [B]: L2辅助标签
        batch_size [B]: batch大小
        drug_atc_ids [B, List[str]]: 每条样本的ATC代码列表
    }
    """
    B = len(batch)
    max_med = max(len(r['target_meds']) for r in batch) if B > 0 else 0
    D = batch[0]['drug_embeddings'].shape[1] if B > 0 and len(batch[0]['drug_embeddings']) > 0 else 400

    med_emb = torch.zeros(B, max_med, D)
    group_pad = torch.zeros(B, max_med, dtype=torch.long)
    med_mask = torch.zeros(B, max_med, dtype=torch.bool)

    # 自动检测 L1 标签模式：array → 多标签 [B,14] float，标量 → 单标签 [B] long
    first_l1 = batch[0]['labels']['l1'] if B > 0 else -1
    is_multi_l1 = isinstance(first_l1, (np.ndarray, list))
    if is_multi_l1:
        l1_dim = len(first_l1) if isinstance(first_l1, (list, tuple)) else first_l1.shape[0]
        labels_l1 = torch.zeros((B, l1_dim), dtype=torch.float32)
    else:
        labels_l1 = torch.full((B,), -1, dtype=torch.long)
    labels_l2 = torch.full((B,), -1, dtype=torch.long)
    drug_atc_ids = []

    # 序列维度
    max_v = max(len(r['patient_data']) for r in batch) if B > 0 else 1
    max_dx = max([len(v[0]) for r in batch for v in r['patient_data']] + [1])
    max_proc = max([len(v[1]) for r in batch for v in r['patient_data']] + [1])
    max_hm = max([len(v[2]) for r in batch for v in r['patient_data']] + [1])

    diag_seq = torch.zeros(B, max_v, max_dx, dtype=torch.long)
    proc_seq = torch.zeros(B, max_v, max_proc, dtype=torch.long)
    med_seq = torch.zeros(B, max_v, max_hm, dtype=torch.long)
    visit_mask = torch.zeros(B, max_v, dtype=torch.bool)

    for i, r in enumerate(batch):
        n = len(r['target_meds'])
        if n > 0:
            med_emb[i, :n] = torch.from_numpy(r['drug_embeddings'])
            med_mask[i, :n] = True
            group_pad[i, :n] = torch.tensor(
                [_GROUP_MAP.get(g, 0) for g in r['drug_groups']], dtype=torch.long)
        if is_multi_l1:
            v = r['labels']['l1']
            if isinstance(v, np.ndarray):
                labels_l1[i] = torch.from_numpy(v.astype(np.float32))
        else:
            labels_l1[i] = r['labels']['l1']
        labels_l2[i] = r['labels'].get('l2', -1)
        drug_atc_ids.append(r['target_meds'])

        for t, v in enumerate(r['patient_data']):
            visit_mask[i, t] = True
            if v[0]: diag_seq[i, t, :len(v[0])] = torch.tensor(v[0], dtype=torch.long)
            if v[1]: proc_seq[i, t, :len(v[1])] = torch.tensor(v[1], dtype=torch.long)
            if v[2]: med_seq[i, t, :len(v[2])] = torch.tensor(v[2], dtype=torch.long)

    return {
        'diag_seq': diag_seq, 'proc_seq': proc_seq, 'med_seq': med_seq,
        'visit_mask': visit_mask, 'drug_embeddings': med_emb,
        'drug_groups': group_pad, 'med_mask': med_mask,
        'labels_l1': labels_l1, 'labels_l2': labels_l2,
        'batch_size': B, 'drug_atc_ids': drug_atc_ids,
    }


# ================================================================
# Benchmark 工具
# ================================================================

def _load_pickle_compat(filepath):
    """兼容新旧pickle/dill格式的加载"""
    try:
        with open(filepath, 'rb') as f:
            return dill.load(f)
    except Exception:
        import pickle
        class _FM:
            def __getattr__(self, name): return pd
        sys.modules.setdefault('pandas.core.common', _FM())
        with open(filepath, 'rb') as f:
            return pickle.load(f)


def HACRecAggregateEmbeddings(embed_csv: str, atc3_classes: List[str]) -> Dict[str, np.ndarray]:
    """
    将DRKG ATC-7嵌入聚合为ATC-3级别
    =================================
    方法: MeanPooling (同一ATC-3前缀下的ATC-7嵌入取均值)

    输入: DRKG_ATC7_Combined_Embeddings.csv (ATC-7, dim_0, ..., dim_399)
    输出: {atc3_code: mean_embed [400d]}
    """
    print(f"[嵌入聚合] {embed_csv}")
    df = pd.read_csv(embed_csv)
    cols = [c for c in df.columns if c != 'ATC7']
    atc3_set = set(atc3_classes)
    buckets: Dict[str, list] = {}
    for _, row in df.iterrows():
        code = row['ATC7'][:4]  # ATC-7前4位 = ATC-3
        if code in atc3_set:
            buckets.setdefault(code, []).append(row[cols].values.astype(np.float32))
    result = {k: np.mean(v, axis=0).astype(np.float32) for k, v in buckets.items()}
    print(f"  聚合: {len(result)} 个 ATC-3")
    return result


def HACRecComputeFrequencies(records_raw, med_voc) -> Dict[str, int]:
    """
    统计药物出现频率
    ==================
    遍历每条记录的每次就诊，统计每个ATC-3代码的出现次数
    用于: DrugFrequencyGrouper的Head/Middle/Tail分组
    """
    freq = Counter()
    idx2word = med_voc.idx2word if isinstance(med_voc.idx2word, dict) else dict(med_voc.idx2word)
    for record in records_raw:
        visits = record
        if visits and isinstance(visits[0], (list, tuple)) and visits[0]:
            is_sv = len(visits) == 1 and isinstance(visits[0][0], (list, tuple, np.ndarray))
            is_mv = len(visits) > 1 and isinstance(visits[0][0], (list, tuple, np.ndarray))
            if not (is_sv or is_mv):
                visits = visits[0] if len(visits) == 1 \
                    else [v[0] if isinstance(v, list) and len(v) == 1 else v for v in visits]
        for visit in visits:
            if not isinstance(visit, (list, tuple)) or len(visit) < 3: continue
            if isinstance(visit[2], (list, tuple, np.ndarray)):
                for m in visit[2]:
                    freq[str(idx2word.get(int(m), m))] += 1
    return dict(freq)


def HACRecAssignGroups(drug_id_list, freq_map, head_ratio=0.3, tail_ratio=0.3) -> Dict[str, str]:
    """
    按频率分配Head/Middle/Tail分组
    =================================
    方法:
      1. 按频率降序排序
      2. 前head_ratio(30%) → Head
      3. 后tail_ratio(30%) → Tail
      4. 其余 → Middle

    返回: {atc_code: 'G_Head'|'G_Middle'|'G_Tail'}
    """
    freqs = sorted([(did, freq_map.get(did, 0)) for did in drug_id_list], key=lambda x: -x[1])
    n = len(freqs)
    n_head, n_tail = max(1, int(n * head_ratio)), max(1, int(n * tail_ratio))
    gmap = {}
    for i, (did, _) in enumerate(freqs):
        gmap[did] = 'G_Head' if i < n_head else ('G_Tail' if i >= n - n_tail else 'G_Middle')
    return gmap


def HACRecComputeFrameFrequencies(records_df: pd.DataFrame,
                                  drug_id_list: List[str]) -> Dict[str, int]:
    """Count per-visit drug presence from an already selected patient split."""
    allowed = set(drug_id_list)
    freq = Counter({did: 0 for did in drug_id_list})
    for _, row in records_df.iterrows():
        for visit in row.get('visits', []):
            present = {
                med for med in visit.get('med_strs', [])
                if med in allowed
            }
            freq.update(present)
    return dict(freq)


def HACRecLoadBenchmark(benchmark_dir: str):
    """
    加载ATC-3 Benchmark
    ===================
    加载文件:
      - voc_final.pkl: 诊断/操作/药物词汇表
      - records_final.pkl: 患者就诊记录
      - DRKG_ATC3_Aggregated_Embeddings.csv (优先): 预聚合的ATC-3嵌入
      - DRKG_ATC7_Combined_Embeddings.csv (备用): ATC-7嵌入，需聚合
      - ddi_A_final.pkl: DDI禁忌矩阵 (由evaluate.py单独加载)

    患者切分 (路线A绝对对齐):
      - 全体患者按ID顺序排列
      - 前2/3 → Train
      - 后1/3中的前半 → Test
      - 后1/3中的后半 → Val
    (切分在train.py中执行，这里只返回records_df)

    Drug frequency statistics are deliberately deferred until after the
    patient split. Empty maps are returned in the legacy tuple positions.

    返回: (records_df, drug_embed_map, {}, {}, vocab_sizes)
    """
    print(f"\n[数据加载] {benchmark_dir}")

    # 加载词汇表
    voc = _load_pickle_compat(os.path.join(benchmark_dir, 'voc_final.pkl'))
    records_raw = _load_pickle_compat(os.path.join(benchmark_dir, 'records_final.pkl'))

    def _to_dict(x): return x if isinstance(x, dict) else dict(x)
    diag_i2w = _to_dict(voc['diag_voc'].idx2word)
    proc_i2w = _to_dict(voc['pro_voc'].idx2word)
    med_i2w  = _to_dict(voc['med_voc'].idx2word)
    vocab_sizes = {'diag': len(diag_i2w), 'proc': len(proc_i2w), 'med': len(med_i2w)}

    # 构建records_df
    rows = []
    for pid, record in enumerate(records_raw):
        visits = record
        if visits and isinstance(visits[0], (list, tuple)) and visits[0]:
            is_sv = len(visits) == 1 and isinstance(visits[0][0], (list, tuple, np.ndarray))
            is_mv = len(visits) > 1 and isinstance(visits[0][0], (list, tuple, np.ndarray))
            if not (is_sv or is_mv):
                visits = visits[0] if len(visits) == 1 \
                    else [v[0] if isinstance(v, list) and len(v) == 1 else v for v in visits]
        hvs = []
        for v in visits:
            if not isinstance(v, (list, tuple)) or len(v) < 3: continue
            hvs.append({
                'diag_ids': [int(d) for d in v[0]] if isinstance(v[0], (list, tuple, np.ndarray)) else [],
                'proc_ids': [int(p) for p in v[1]] if isinstance(v[1], (list, tuple, np.ndarray)) else [],
                'med_strs': [str(med_i2w.get(int(m), m)) for m in v[2]]
                    if isinstance(v[2], (list, tuple, np.ndarray)) else [],
            })
        rows.append({'patient_id': pid, 'visits': hvs})

    records_df = pd.DataFrame(rows)
    drug_id_list = sorted(med_i2w.values())
    print(f"  med_voc: {len(drug_id_list)} 个 ATC-3 药物")

    # Frequency/group statistics must be built from train_df after splitting.
    freq_map = {}
    drug_group_map = {}
    print("  药频与Head/Middle/Tail分组: 延迟到患者切分后，仅使用训练集")

    # 加载药物嵌入
    atc3_csv = os.path.join(benchmark_dir, 'DRKG_ATC3_Aggregated_Embeddings.csv')
    atc7_csv = os.path.join(benchmark_dir, 'DRKG_ATC7_Combined_Embeddings.csv')
    if os.path.exists(atc3_csv):
        df_emb = pd.read_csv(atc3_csv)
        cols = [c for c in df_emb.columns if c != 'ATC3']
        atc3_set = set(drug_id_list)
        drug_embed_map = {str(row['ATC3']): row[cols].values.astype(np.float32)
                         for _, row in df_emb.iterrows() if str(row['ATC3']) in atc3_set}
        print(f"  [嵌入] 覆盖 {len(drug_embed_map)}/{len(drug_id_list)}")
    elif os.path.exists(atc7_csv):
        drug_embed_map = HACRecAggregateEmbeddings(atc7_csv, drug_id_list)
    else:
        drug_embed_map = {did: np.random.randn(400).astype(np.float32) * 0.02 for did in drug_id_list}
        print("  [警告] 未找到DRKG嵌入，使用随机初始化")

    return records_df, drug_embed_map, drug_group_map, freq_map, vocab_sizes
