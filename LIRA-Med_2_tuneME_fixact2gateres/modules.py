# -*- coding: utf-8 -*-
"""Core LIRA-Med neural modules for the fixed 033 architecture."""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, List, Optional, Tuple
from config import CFG

# ================================================================
# ATC 常量
# ================================================================

ATC_L1_CLASSES = ['A', 'B', 'C', 'D', 'G', 'H', 'J', 'L', 'M', 'N', 'P', 'R', 'S', 'V']
ATC_L1_TO_IDX = {c: i for i, c in enumerate(ATC_L1_CLASSES)}
N_ATC_L1 = 14
# ATC-2 动态列表 (运行时由data.py根据drug_id_list自动填充)
ATC_L2_CLASSES: List[str] = []
ATC_L2_TO_IDX: Dict[str, int] = {}
N_ATC_L2: int = 0


# ================================================================
# 模块1: 患者表征模块
# ================================================================

class HACRecPositionalEncoding(nn.Module):
    """
    正弦位置编码 (Sinusoidal Positional Encoding)
    ---------------------------------------------
    用正弦/余弦函数生成固定位置编码，与Transformer中的标准PE相同。
    PE(pos, 2i)   = sin(pos / 10000^(2i/d_model))
    PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))

    用于编码就诊的时间顺序，让Transformer感知不同就诊的相对/绝对位置。
    """

    def __init__(self, d_model: int, max_len: int = 100, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)


class HACRecVisitEncoder(nn.Module):
    """
    单次就诊编码器 (Visit Encoder)
    ------------------------------
    输入: 就诊中的诊断/操作ID序列 [B*T, max_codes]
    方法: Embedding + AttentionPooling
      1. Embedding: 查表得到 d_model 维向量序列
      2. AttentionPooling: 可学习的注意力权重，对序列加权求和得到单次就诊向量
    输出: [B*T, d_model] 每条记录一个向量
    """

    def __init__(self, vocab_size: int, d_model: int, dropout: float = 0.1, pooling: str = 'attention'):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.pooling = pooling
        self.dropout = nn.Dropout(dropout)
        if pooling == 'attention':
            self.attn_pool = nn.Sequential(
                nn.Linear(d_model, d_model // 4), nn.Tanh(), nn.Linear(d_model // 4, 1))

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        emb = self.dropout(self.embedding(ids))
        if self.pooling == 'mean':
            mask = (ids != 0).float().unsqueeze(-1)
            pooled = (emb * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
        elif self.pooling == 'attention':
            attn_weights = F.softmax(self.attn_pool(emb), dim=1)
            pooled = (emb * attn_weights).sum(dim=1)
        else:
            pooled = emb.sum(dim=1)
        return pooled


class HACRecMedicationEncoder(nn.Module):
    """Medication-history encoder for the fixed shared_projected strategy."""

    def __init__(self, cfg, num_drugs, tail_drug_indices=None):
        super().__init__()
        self.cfg = cfg
        self.strategy = "shared_projected"
        self.out_dim = int(cfg.modules.drug_emb_dim)
        self.num_drugs = num_drugs

    def forward(self, med_seq, global_drug_embeds=None, return_unpooled=False):
        if global_drug_embeds is None:
            raise ValueError("shared_projected medication encoding requires global_drug_embeds")
        is_2d = med_seq.dim() == 2
        if is_2d:
            med_seq = med_seq.unsqueeze(1)
        med_repr = F.embedding(med_seq, global_drug_embeds.to(med_seq.device))
        if return_unpooled or is_2d:
            return med_repr.squeeze(1) if is_2d else med_repr
        med_mask = (med_seq > 0).float().unsqueeze(-1)
        return (med_repr * med_mask).sum(dim=2) / med_mask.sum(dim=2).clamp(min=1.0)


class HACRecTemporalTransformer(nn.Module):
    """
    时序Transformer (Temporal Transformer)
    ------------------------------------
    核心: 2层全连接Transformer编码器 (d_model=128, nhead=4)
    方法: 位置编码 → TransformerEncoderLayer(norm_first=True) × 2 → LayerNorm
    输入: 就诊序列 [B, T, d_model] + 就诊掩码 [B, T]
    处理:
      1. 注入正弦位置编码
      2. Transformer: 自注意力建模同一患者不同就诊间的时间依赖关系
         每个就诊的向量受历史所有就诊的上下文信息影响
      3. 取最后一次就诊的隐状态作为最终患者表征 (last_hidden)
    输出:
      - last_hidden: [B, d_model] 最后一次就诊的Transformer输出
      - all_hidden:  [B, T, d_model] 所有就诊的隐状态 (用于调试/可视化)
      - mean_hidden: [B, d_model] 所有就诊的均值池化
    """

    def __init__(self, d_model: int = 128, nhead: int = 4, num_layers: int = 2,
                 dim_feedforward: int = 256, max_visit: int = 50, dropout: float = 0.1):
        super().__init__()
        self.d_model = d_model
        self.pos_encoder = HACRecPositionalEncoding(d_model, max_visit, dropout)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward,
            dropout=dropout, activation='gelu', batch_first=True, norm_first=True)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.layer_norm = nn.LayerNorm(d_model)

    def forward(self, visit_seq: torch.Tensor, visit_mask: torch.Tensor = None) -> Tuple:
        B, T, D = visit_seq.shape
        if visit_mask is None:
            visit_mask = torch.ones(B, T, dtype=torch.bool, device=visit_seq.device)
        x = self.pos_encoder(visit_seq)
        src_key_pad = ~visit_mask
        x = self.transformer(x, src_key_padding_mask=src_key_pad)
        x = self.layer_norm(x)
        lengths = visit_mask.sum(dim=1).long().clamp(min=1) - 1
        last_hidden = x[torch.arange(B, device=x.device), lengths]
        mask_f = visit_mask.unsqueeze(-1).float()
        mean_hidden = (x * mask_f).sum(dim=1) / mask_f.sum(dim=1).clamp(min=1)
        return last_hidden, x, mean_hidden


class HACRecCrossModalAttention(nn.Module):
    """
    跨模态注意力 (Cross-Modal Attention)
    ------------------------------------
    目的: 融合诊断(diag)和操作(proc)信息，捕捉两者之间的语义关联
    方法: 双向交叉注意力 (Bidirectional Cross-Attention)
      - diag → proc attn: 以诊断为Query，操作为Key/Value，让诊断关注相关操作
      - proc → diag attn: 以操作为Query，诊断为Key/Value，让操作关注相关诊断
      - 原始特征 + 上下文特征拼接后通过MLP融合
    输出: 融合后的单次就诊向量 [B*T, d_model]
    """

    def __init__(self, d_model: int, nhead: int = 4, dropout: float = 0.1):
        super().__init__()
        self.d_model = d_model
        # 诊断→操作交叉注意力
        self.diag_to_proc_attn = nn.MultiheadAttention(
            embed_dim=d_model, num_heads=nhead, dropout=dropout, batch_first=True)
        # 操作→诊断交叉注意力
        self.proc_to_diag_attn = nn.MultiheadAttention(
            embed_dim=d_model, num_heads=nhead, dropout=dropout, batch_first=True)
        # 融合层: [diag_orig, proc_orig, diag_context, proc_context] → d_model
        self.fusion = nn.Sequential(
            nn.Linear(d_model * 4, d_model * 2), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model), nn.LayerNorm(d_model))

    @staticmethod
    def _masked_mean(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        mask_f = mask.unsqueeze(-1).float()
        return (x * mask_f).sum(dim=1) / mask_f.sum(dim=1).clamp(min=1)

    def forward(self, diag_emb: torch.Tensor, proc_emb: torch.Tensor,
                diag_mask: torch.Tensor = None, proc_mask: torch.Tensor = None) -> torch.Tensor:
        # 确保mask是bool类型，避免CUDA同步问题
        if diag_mask is not None:
            diag_mask = diag_mask.bool()
        if proc_mask is not None:
            proc_mask = proc_mask.bool()

        # key_padding_mask: True表示要mask的位置
        # 确保至少保留一个有效位置，避免全True导致CUDA非法内存访问
        if diag_mask is not None:
            # 确保mask是2D [B, L]
            if diag_mask.dim() == 1:
                diag_mask = diag_mask.unsqueeze(0)
            # 检查是否有全False的样本（全是padding），强制保留第一个位置
            diag_mask = diag_mask.clone()
            all_pad = ~diag_mask.any(dim=1)
            if all_pad.any():
                diag_mask[all_pad, 0] = True
            diag_key_pad = ~diag_mask  # True = mask
            # 确保每行至少一个False
            all_masked = diag_key_pad.all(dim=1, keepdim=True)
            if all_masked.any():
                first_unmasked = (~diag_key_pad).long().argmax(dim=1)
                diag_key_pad.scatter_(1, first_unmasked.unsqueeze(1), False)
        else:
            diag_key_pad = None

        if proc_mask is not None:
            if proc_mask.dim() == 1:
                proc_mask = proc_mask.unsqueeze(0)
            proc_mask = proc_mask.clone()
            all_pad = ~proc_mask.any(dim=1)
            if all_pad.any():
                proc_mask[all_pad, 0] = True
            proc_key_pad = ~proc_mask
            all_masked = proc_key_pad.all(dim=1, keepdim=True)
            if all_masked.any():
                first_unmasked = (~proc_key_pad).long().argmax(dim=1)
                proc_key_pad.scatter_(1, first_unmasked.unsqueeze(1), False)
        else:
            proc_key_pad = None

        # diag关注proc的上下文
        diag_context, _ = self.diag_to_proc_attn(
            query=diag_emb, key=proc_emb, value=proc_emb,
            key_padding_mask=proc_key_pad, need_weights=False)
        # proc关注diag的上下文
        proc_context, _ = self.proc_to_diag_attn(
            query=proc_emb, key=diag_emb, value=diag_emb,
            key_padding_mask=diag_key_pad, need_weights=False)
        # 池化
        diag_pooled = self._masked_mean(diag_context, diag_mask)
        proc_pooled = self._masked_mean(proc_context, proc_mask)
        diag_orig = self._masked_mean(diag_emb, diag_mask)
        proc_orig = self._masked_mean(proc_emb, proc_mask)
        # 四路拼接: [原始diag, 原始proc, 上下文diag, 上下文proc]
        combined = torch.cat([diag_orig, proc_orig, diag_pooled, proc_pooled], dim=-1)
        return self.fusion(combined)


class HACRecTypeLevelSelfAttention(nn.Module):
    """Type/level-biased self-attention used by the Line2 residual adapter."""

    def __init__(self, d_model: int, num_heads: int, num_types: int = 6,
                 num_levels: int = 4, dropout: float = 0.1):
        super().__init__()
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"
        self.num_heads = num_heads
        self.d_head = d_model // num_heads
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.type_bias = nn.Parameter(torch.zeros(num_heads, num_types, num_types))
        self.level_bias = nn.Parameter(torch.zeros(num_heads, num_levels, num_levels))
        nn.init.normal_(self.type_bias, std=0.02)
        nn.init.normal_(self.level_bias, std=0.02)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, type_ids: torch.Tensor,
                level_ids: torch.Tensor, key_padding_mask: torch.Tensor = None) -> torch.Tensor:
        B, L, _ = x.shape
        q = self.q_proj(x).view(B, L, self.num_heads, self.d_head).transpose(1, 2)
        k = self.k_proj(x).view(B, L, self.num_heads, self.d_head).transpose(1, 2)
        v = self.v_proj(x).view(B, L, self.num_heads, self.d_head).transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_head)
        tb = self.type_bias[:, type_ids][:, :, type_ids]
        lb = self.level_bias[:, level_ids][:, :, level_ids]
        scores = scores + tb.unsqueeze(0) + lb.unsqueeze(0)

        if key_padding_mask is not None:
            scores = scores.masked_fill(key_padding_mask.unsqueeze(1).unsqueeze(2), float("-inf"))

        attn = self.dropout(F.softmax(scores, dim=-1))
        out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(B, L, -1)
        return self.out_proj(out)


class HACRecTypeAwareHierarchicalBlock(nn.Module):
    """Pre-norm Transformer block with type-pair and hierarchy-level biases."""

    def __init__(self, d_model: int, num_heads: int, dropout: float = 0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = HACRecTypeLevelSelfAttention(d_model, num_heads, dropout=dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, type_ids: torch.Tensor, level_ids: torch.Tensor,
                key_padding_mask: torch.Tensor = None) -> torch.Tensor:
        x = x + self.dropout(self.attn(self.norm1(x), type_ids, level_ids, key_padding_mask))
        x = x + self.dropout(self.ffn(self.norm2(x)))
        return x


class HACRecTypeAwareHierarchicalAdapter(nn.Module):
    """
    Line2 adapter: a small residual Type-aware Hierarchical Interaction Transformer.

    It works on compact patient-view tokens after the original encoder has produced
    stable representations. The scalar gate is initialized small so the adapter can
    learn useful interactions without immediately disrupting the strong base model.
    """

    def __init__(self, d_model: int, num_heads: int = 4, num_layers: int = 1,
                 gate_init: float = 0.12, dropout: float = 0.1,
                 num_types: int = 6, num_levels: int = 4):
        super().__init__()
        gate_init = min(max(gate_init, 1e-4), 1 - 1e-4)
        self.type_emb = nn.Embedding(num_types, d_model)
        self.level_emb = nn.Embedding(num_levels, d_model)
        self.blocks = nn.ModuleList([
            HACRecTypeAwareHierarchicalBlock(d_model, num_heads, dropout)
            for _ in range(max(1, num_layers))
        ])
        self.norm = nn.LayerNorm(d_model)
        self.delta_proj = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
        )
        self.gate_logit = nn.Parameter(torch.tensor(math.log(gate_init / (1.0 - gate_init))))

    def forward(self, patient_repr: torch.Tensor, tokens: torch.Tensor,
                type_ids: torch.Tensor, level_ids: torch.Tensor,
                key_padding_mask: torch.Tensor = None) -> Tuple[torch.Tensor, torch.Tensor]:
        x = tokens + self.type_emb(type_ids).unsqueeze(0) + self.level_emb(level_ids).unsqueeze(0)
        for block in self.blocks:
            x = block(x, type_ids, level_ids, key_padding_mask)
        delta = self.delta_proj(self.norm(x[:, 0]))
        gate = torch.sigmoid(self.gate_logit)
        return patient_repr + gate * delta, gate


class HACRecPatientRepresentation(nn.Module):
    """
    患者表征模块 (顶层封装)
    ======================
    处理流程:
      1. [B*T, max_dx] → VisitEncoder → [B*T, d_model]  诊断编码
      2. [B*T, max_proc] → VisitEncoder → [B*T, d_model] 操作编码
      3. 诊断+操作 → CrossModalAttention → [B*T, d_model] 跨模态融合
      4. 三路拼接 → VisitProj → [B, T, d_model] 就诊向量
      5. 就诊序列 → TemporalTransformer → [B, d_model] 时序编码
      6. 多视角拼接 → FinalProj → [B, d_model] 最终患者表征

    多视角设计:
      - last_hidden: 最后一次就诊 (反映近期病情)
      - mean_hidden: 所有就诊均值 (反映整体病史)
      - diag_global: 诊断全局池化 (反映诊断分布)
      - proc_global: 操作全局池化 (反映操作分布)
      - prev_med_vec: 前一次就诊的药物向量 (反映近期用药)

    输出字典:
      patient_repr [B, d_model]: 最终表征 ← 用于后续模块
      last_hidden  [B, d_model]
      mean_hidden  [B, d_model]
      visit_reprs [B, T, d_model]
      diag_global  [B, d_model]
      proc_global  [B, d_model]
    """

    def __init__(self, diag_vocab_size: int, proc_vocab_size: int, med_vocab_size: int,
                 d_model: int = 128, nhead: int = 4, transformer_layers: int = 2,
                 dim_feedforward: int = 256, max_visit: int = 50, dropout: float = 0.1,
                 include_med_in_visit: bool = False, visit_pooling: str = 'attention',
                 use_historical_med: bool = True,
                 cfg=None, tail_drug_indices=None):
        super().__init__()
        self.d_model = d_model
        self.include_med_in_visit = include_med_in_visit
        self.use_historical_med = use_historical_med

        # 诊断和操作各自独立编码
        self.diag_encoder = HACRecVisitEncoder(diag_vocab_size, d_model, dropout, visit_pooling)
        self.proc_encoder = HACRecVisitEncoder(proc_vocab_size, d_model, dropout, visit_pooling)
        # 跨模态融合
        self.cross_attention = HACRecCrossModalAttention(d_model, nhead, dropout)

        self.med_out_dim = 0  # 默认0，若启用med encoder会覆盖
        need_med = include_med_in_visit or use_historical_med
        if need_med:
            # [Feature Slimming] 新版药物编码器，支持多策略和多尺度瘦身
            self.med_encoder = HACRecMedicationEncoder(
                cfg=cfg, num_drugs=med_vocab_size, tail_drug_indices=tail_drug_indices)
            self.med_out_dim = self.med_encoder.out_dim

        visit_vec_dim = d_model * 3 + self.med_out_dim
        self.visit_proj = nn.Sequential(
            nn.Linear(visit_vec_dim, d_model * 2), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model), nn.LayerNorm(d_model))
        self.temporal_transformer = HACRecTemporalTransformer(
            d_model=d_model, nhead=nhead, num_layers=transformer_layers,
            dim_feedforward=dim_feedforward, max_visit=max_visit, dropout=dropout)

        self.cfg = cfg

        # [Feature Slimming] 药物维度可能 ≠ d_model（如128 vs 256），分开计算
        final_dim = d_model * 4 + self.med_out_dim * (int(include_med_in_visit) + int(use_historical_med))
        self.final_proj = nn.Sequential(
            nn.Linear(final_dim, d_model * 2), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model), nn.LayerNorm(d_model))

        self.type_hiformer = None
        self.type_hiformer_med_proj = None
        if cfg and getattr(cfg.enabled, 'type_hiformer', False):
            self.type_hiformer = HACRecTypeAwareHierarchicalAdapter(
                d_model=d_model,
                num_heads=cfg.modules.type_hiformer_heads,
                num_layers=cfg.modules.type_hiformer_layers,
                gate_init=cfg.modules.type_hiformer_gate_init,
                dropout=dropout,
            )
            if self.med_out_dim and self.med_out_dim != d_model:
                self.type_hiformer_med_proj = nn.Linear(self.med_out_dim, d_model)
            print(
                f"  [Line2] Type-aware Hierarchical Adapter enabled: "
                f"heads={cfg.modules.type_hiformer_heads}, "
                f"layers={cfg.modules.type_hiformer_layers}, "
                f"gate_init={cfg.modules.type_hiformer_gate_init}"
            )

    def forward(self, diag_seq: torch.Tensor, proc_seq: torch.Tensor,
                med_seq: torch.Tensor, visit_mask: torch.Tensor,
                global_drug_embeds: torch.Tensor = None) -> Dict:
        B, T, max_dx = diag_seq.shape
        _, _, max_proc = proc_seq.shape
        _, _, max_med = med_seq.shape
        device = diag_seq.device

        # 展平batch×time维度，并行编码所有就诊
        diag_flat = diag_seq.view(B * T, max_dx)
        proc_flat = proc_seq.view(B * T, max_proc)

        d_mask_flat = (diag_flat != 0)
        p_mask_flat = (proc_flat != 0)

        # Fixed LIRA-Med uses the standard diagnosis/procedure cross-modal path.
        de_seq = self.diag_encoder.dropout(self.diag_encoder.embedding(diag_flat))
        pe_seq = self.proc_encoder.dropout(self.proc_encoder.embedding(proc_flat))

        # 跨模态注意力融合
        cv_flat = self.cross_attention(de_seq, pe_seq, diag_mask=d_mask_flat, proc_mask=p_mask_flat)
        dv_flat = self.diag_encoder(diag_flat)
        pv_flat = self.proc_encoder(proc_flat)

        parts = [cv_flat, dv_flat, pv_flat]

        if self.include_med_in_visit or self.use_historical_med:
            # [Feature Slimming] 新版 med_encoder 接收3D输入 [B, T, M_max]
            mv_seq = self.med_encoder(med_seq, global_drug_embeds=global_drug_embeds)  # [B, T, med_out_dim]
            mv_flat = mv_seq.view(B * T, self.med_out_dim)

        if self.include_med_in_visit:
            parts.append(mv_flat)

        visit_vec_flat = torch.cat(parts, dim=-1)
        visit_seq = visit_vec_flat.view(B, T, -1)
        visit_seq = self.visit_proj(visit_seq)

        # 时序编码
        last_h, all_h, mean_h = self.temporal_transformer(visit_seq, visit_mask=visit_mask)

        # 全局池化
        mask_f = visit_mask.unsqueeze(-1).float()
        dv_seq = dv_flat.view(B, T, self.d_model)
        pv_seq = pv_flat.view(B, T, self.d_model)
        diag_g = (dv_seq * mask_f).sum(dim=1) / mask_f.sum(dim=1).clamp(min=1)
        proc_g = (pv_seq * mask_f).sum(dim=1) / mask_f.sum(dim=1).clamp(min=1)

        # 多视角拼接
        med_g = None
        prev_med_vec = None
        concat_parts = [last_h, mean_h, diag_g, proc_g]
        if self.include_med_in_visit:
            med_g = (mv_seq * mask_f).sum(dim=1) / mask_f.sum(dim=1).clamp(min=1)
            concat_parts.append(med_g)
        if self.use_historical_med:
            # 取倒数第二次就诊的药物向量（即目标就诊前一次的用药情况）
            lengths = visit_mask.sum(dim=1).long()
            hist_idx = torch.clamp(lengths - 2, min=0)
            prev_med_vec = mv_seq[torch.arange(B, device=device), hist_idx]
            concat_parts.append(prev_med_vec)

        multi_view = torch.cat(concat_parts, dim=-1)
        patient_repr = self.final_proj(multi_view)

        if self.type_hiformer is not None:
            token_list = [patient_repr, last_h, mean_h, diag_g, proc_g]
            type_list = [0, 1, 1, 2, 3]   # patient, temporal, temporal, diagnosis, procedure
            level_list = [0, 0, 0, 1, 1]  # patient/global, visit/global, visit/global, clinical, clinical

            if self.include_med_in_visit and med_g is not None:
                med_token = med_g
                if self.type_hiformer_med_proj is not None:
                    med_token = self.type_hiformer_med_proj(med_token)
                token_list.append(med_token)
                type_list.append(4)   # medication
                level_list.append(2)  # medication/history level

            if self.use_historical_med and prev_med_vec is not None:
                hist_token = prev_med_vec
                if self.type_hiformer_med_proj is not None:
                    hist_token = self.type_hiformer_med_proj(hist_token)
                token_list.append(hist_token)
                type_list.append(4)
                level_list.append(2)

            tokens = torch.stack(token_list, dim=1)
            type_ids = torch.tensor(type_list, dtype=torch.long, device=device)
            level_ids = torch.tensor(level_list, dtype=torch.long, device=device)
            patient_repr, line2_gate = self.type_hiformer(patient_repr, tokens, type_ids, level_ids)
        else:
            line2_gate = None

        return {
            'patient_repr': patient_repr,
            'last_hidden': last_h,
            'mean_hidden': mean_h,
            # Pre-temporal visit states keep the target visit free of history
            # mixing and are used only to estimate current/history relevance.
            'visit_inputs': visit_seq,
            'visit_reprs': all_h,
            'diag_global': diag_g,
            'proc_global': proc_g,
            'med_global': med_g,
            'prev_med': prev_med_vec,
            'type_hiformer_gate': line2_gate,
        }


# ================================================================
# ================================================================

class HACRecDrugFrequencyGrouper:
    """
    药物频率分组器 (Drug Frequency Grouper)
    ========================================
    目的: 按出现频率将药物分为 Head / Middle / Tail 三组
    方法: 基于药物在训练集中出现的总次数
      - Head (高频): 出现次数 ≥ head_threshold (默认1000)
      - Tail (低频): 出现次数 < tail_threshold (默认100)
      - Middle: 介于两者之间

    使用方式:
      - grouper.get_tail_mask(N) → [N] bool张量，Tail药物位置为True
      - grouper.get_head_mask(N) → [N] bool张量，Head+Middle药物位置为True
    """

    def __init__(self, group_csv_path=None, head_threshold=1000, tail_threshold=100):
        self.head_th = head_threshold
        self.tail_th = tail_threshold
        self.atc2group: Dict[str, int] = {}
        self.idx2group: Dict[int, int] = {}
        self.group2idxs: Dict[int, set] = {0: set(), 1: set(), 2: set()}
        if group_csv_path is not None:
            self._load_from_csv(group_csv_path)

    def _load_from_csv(self, csv_path):
        import pandas as pd
        df = pd.read_csv(csv_path)
        group_map = {'G_Head': 0, 'G_Middle': 1, 'G_Tail': 2}
        for _, row in df.iterrows():
            self.atc2group[row['atc_code']] = group_map.get(row.get('group', ''), 1)

    def build_from_voc(self, med_voc, freq_df=None):
        self.idx2group = {}
        self.group2idxs = {0: set(), 1: set(), 2: set()}
        freq_dict = dict(zip(freq_df['atc_code'], freq_df['frequency'])) if freq_df is not None else {}
        for idx in range(len(med_voc.idx2word)):
            atc = med_voc.idx2word[idx]
            freq = freq_dict.get(atc, 0)
            g = 0 if freq >= self.head_th else (2 if freq < self.tail_th else 1)
            self.idx2group[idx] = g
            self.group2idxs[g].add(idx)
        return self

    def get_tail_mask(self, n):
        m = torch.zeros(n, dtype=torch.bool)
        for i in self.group2idxs.get(2, set()):
            if i < n: m[i] = True
        return m

    def get_middle_mask(self, n):
        m = torch.zeros(n, dtype=torch.bool)
        for i in self.group2idxs.get(1, set()):
            if i < n: m[i] = True
        return m

    def get_head_mask(self, n):
        m = torch.zeros(n, dtype=torch.bool)
        for g in [0, 1]:
            for i in self.group2idxs.get(g, set()):
                if i < n: m[i] = True
        return m


# ================================================================
# 模块4: 对比学习
# ================================================================

# ================================================================
# 模块5: 三塔预测器
# ================================================================

class HACRecClassBalancedLoss(nn.Module):
    """
    类别均衡Focal Loss (Class-Balanced Focal Loss)
    ==============================================
    合并了CB(类别平衡)权重和Focal机制:
      - CB权重: 基于有效样本数，防止类别不平衡
        w_c = (1-β)^N_c / (1-β)  (N_c为类c的样本数)
      - Focal: 降低易分类样本的权重，关注难分类样本
        FL = -(1-pt)^γ × log(pt)

    用于L1(ATC-1)和L2(ATC-2)分类任务，两者均为单标签分类问题。
    """

    def __init__(self, samples_per_class=None, beta=0.999, gamma=2.0):
        super().__init__()
        if samples_per_class is not None:
            en = 1.0 - np.power(beta, samples_per_class)
            w = (1.0 - beta) / np.array(en)
            w = w / w.sum() * len(samples_per_class)
            self.register_buffer('weights', torch.tensor(w, dtype=torch.float32))
        else:
            self.weights = None
        self.gamma = gamma

    def forward(self, logits, labels):
        ce = F.cross_entropy(logits, labels, reduction='none',
                             weight=self.weights if self.weights is not None else None)
        pt = torch.exp(-ce)
        return (((1 - pt) ** self.gamma) * ce).mean()


class HACRecDrugConditionedInteractionAdapter(nn.Module):
    """Candidate-drug queries over label-free patient-view tokens."""

    def __init__(self, dim: int, num_heads: int = 2, hidden_dim: int = 128,
                 dropout: float = 0.1, alpha: float = 0.05):
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(f"DCIA dim={dim} must be divisible by heads={num_heads}")
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.alpha = float(alpha)
        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.k_proj = nn.Linear(dim, dim, bias=False)
        self.v_proj = nn.Linear(dim, dim, bias=False)
        self.context_norm = nn.LayerNorm(dim)
        self.drug_norm = nn.LayerNorm(dim)
        self.scorer = nn.Sequential(
            nn.Linear(dim * 3, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )
        # Exact identity at activation: the base logits are unchanged initially.
        nn.init.zeros_(self.scorer[-1].weight)
        nn.init.zeros_(self.scorer[-1].bias)

    def forward(self, views: torch.Tensor, drug_embeds: torch.Tensor,
                view_mask: torch.Tensor = None,
                scope_mask: torch.Tensor = None) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        batch_size, num_views, _ = views.shape
        num_drugs = drug_embeds.size(0)
        q = self.q_proj(drug_embeds).view(num_drugs, self.num_heads, self.head_dim)
        k = self.k_proj(views).view(batch_size, num_views, self.num_heads, self.head_dim)
        v = self.v_proj(views).view(batch_size, num_views, self.num_heads, self.head_dim)
        scores = torch.einsum('nhd,bshd->bnhs', q, k) / math.sqrt(self.head_dim)
        if view_mask is not None:
            valid = view_mask.to(device=scores.device, dtype=torch.bool)
            scores = scores.masked_fill(~valid[:, None, None, :], torch.finfo(scores.dtype).min)
        attn = torch.softmax(scores, dim=-1)
        context = torch.einsum('bnhs,bshd->bnhd', attn, v).reshape(
            batch_size, num_drugs, self.dim)
        context = self.context_norm(context)
        drug = self.drug_norm(drug_embeds).unsqueeze(0).expand(batch_size, -1, -1)
        interaction = torch.cat([context * drug, context - drug, context], dim=-1)
        raw_delta = self.scorer(interaction).squeeze(-1)
        delta = self.alpha * raw_delta
        if scope_mask is not None:
            delta = delta * scope_mask.to(delta).unsqueeze(0)

        entropy = -(attn.float().clamp_min(1e-8) * attn.float().clamp_min(1e-8).log()).sum(dim=-1)
        entropy = entropy / max(math.log(max(num_views, 2)), 1e-8)
        metrics = {
            'dcia_active': delta.detach().new_tensor(1.0),
            'dcia_delta_abs': delta.detach().abs().mean(),
            'dcia_delta_std': delta.detach().std(unbiased=False),
            'dcia_attention_entropy': entropy.detach().mean(),
        }
        return delta, metrics


class HACRecHierarchicalDrugConditionedInteractionAdapter(nn.Module):
    """Candidate-drug attention over target-aware longitudinal visits.

    The target visit is medication-free in HACRecDataset. Its pre-temporal
    representation supplies a patient-level relevance prior, while each drug
    independently attends the contextualized visit sequence. ``topk_history``
    counts historical visits only; the current visit is always retained.
    """

    def __init__(self, input_dim: int, dim: int, num_heads: int = 2,
                 hidden_dim: int = 64, dropout: float = 0.1,
                 alpha: float = 0.05, visit_lambda: float = 0.5,
                 topk_history: int = 0, two_way: bool = False,
                 hist_beta: float = 0.50, hist_gate_init: float = 0.50,
                 hist_support_gate: bool = False,
                 hist_support_alpha: float = 0.30):
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(f"H-DCIA dim={dim} must be divisible by heads={num_heads}")
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.alpha = float(alpha)
        self.visit_lambda = float(visit_lambda)
        self.topk_history = max(0, int(topk_history))
        self.two_way = bool(two_way)
        self.hist_beta = float(hist_beta)
        self.hist_support_gate = bool(hist_support_gate)
        self.hist_support_alpha = float(hist_support_alpha)

        self.visit_k_proj = nn.Linear(input_dim, dim, bias=False)
        self.visit_v_proj = nn.Linear(input_dim, dim, bias=False)
        self.drug_q_proj = nn.Linear(dim, dim, bias=False)
        self.relevance_q_proj = nn.Linear(input_dim, dim, bias=False)
        self.relevance_k_proj = nn.Linear(input_dim, dim, bias=False)
        self.context_norm = nn.LayerNorm(dim)
        self.drug_norm = nn.LayerNorm(dim)
        self.scorer = nn.Sequential(
            nn.Linear(dim * 3, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )
        gate_init = min(max(float(hist_gate_init), 1e-4), 1.0 - 1e-4)
        self.history_gate = nn.Sequential(
            nn.Linear(dim * 4, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )
        self.history_support_bias = None
        if self.hist_support_gate:
            self.history_support_bias = nn.Sequential(
                nn.Linear(4, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, 1),
            )
        nn.init.zeros_(self.history_gate[-1].weight)
        nn.init.constant_(self.history_gate[-1].bias, math.log(gate_init / (1.0 - gate_init)))
        if self.history_support_bias is not None:
            nn.init.zeros_(self.history_support_bias[-1].weight)
            nn.init.zeros_(self.history_support_bias[-1].bias)
        # Preserve the P03 function exactly when the branch is activated.
        nn.init.zeros_(self.scorer[-1].weight)
        nn.init.zeros_(self.scorer[-1].bias)

    def _select_visits(self, relevance: torch.Tensor, valid: torch.Tensor,
                       current_idx: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        batch_size, num_visits = valid.shape
        current_mask = torch.zeros_like(valid)
        current_mask.scatter_(1, current_idx.unsqueeze(1), True)
        history_mask = valid & ~current_mask
        if self.topk_history <= 0 or num_visits <= 1:
            return valid, history_mask

        k = min(self.topk_history, num_visits - 1)
        ranking = relevance.masked_fill(~history_mask, torch.finfo(relevance.dtype).min)
        top_idx = torch.topk(ranking, k=k, dim=1, largest=True).indices
        top_valid = history_mask.gather(1, top_idx)
        selected_history = torch.zeros_like(valid)
        selected_history.scatter_(1, top_idx, top_valid)
        return current_mask | selected_history, history_mask

    def forward(self, visit_inputs: torch.Tensor, visit_reprs: torch.Tensor,
                drug_embeds: torch.Tensor, visit_mask: torch.Tensor,
                scope_mask: torch.Tensor = None,
                history_support: torch.Tensor = None) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        batch_size, num_visits, _ = visit_reprs.shape
        num_drugs = drug_embeds.size(0)
        valid = visit_mask.to(device=visit_reprs.device, dtype=torch.bool)
        lengths = valid.sum(dim=1).clamp(min=1)
        current_idx = lengths - 1
        batch_idx = torch.arange(batch_size, device=visit_reprs.device)
        current_mask = torch.zeros_like(valid)
        current_mask.scatter_(1, current_idx.unsqueeze(1), True)

        current_raw = visit_inputs[batch_idx, current_idx]
        rel_q = self.relevance_q_proj(current_raw)
        rel_k = self.relevance_k_proj(visit_inputs)
        relevance = torch.einsum('bd,btd->bt', rel_q, rel_k) / math.sqrt(self.dim)
        relevance = torch.tanh(relevance)
        # Current/current similarity is not a historical-relevance prior.
        relevance = relevance.scatter(1, current_idx.unsqueeze(1), 0.0)
        selected, history_mask = self._select_visits(relevance, valid, current_idx)

        q = self.drug_q_proj(drug_embeds).view(
            num_drugs, self.num_heads, self.head_dim)
        k = self.visit_k_proj(visit_reprs).view(
            batch_size, num_visits, self.num_heads, self.head_dim)
        v = self.visit_v_proj(visit_reprs).view(
            batch_size, num_visits, self.num_heads, self.head_dim)

        if self.two_way:
            current_v = v[batch_idx, current_idx].reshape(batch_size, self.dim)
            context_cur = current_v[:, None, :].expand(batch_size, num_drugs, self.dim)

            history_selected = selected & history_mask
            has_history = history_selected.any(dim=1)
            safe_history_selected = history_selected.clone()
            safe_history_selected[~has_history] = current_mask[~has_history]
            hist_scores = torch.einsum('nhd,bthd->bnht', q, k) / math.sqrt(self.head_dim)
            hist_scores = hist_scores + self.visit_lambda * relevance[:, None, None, :]
            hist_scores = hist_scores.masked_fill(
                ~safe_history_selected[:, None, None, :], torch.finfo(hist_scores.dtype).min)
            hist_attn = torch.softmax(hist_scores, dim=-1)
            context_hist = torch.einsum('bnht,bthd->bnhd', hist_attn, v).reshape(
                batch_size, num_drugs, self.dim)
            context_hist = context_hist * has_history.to(context_hist).view(batch_size, 1, 1)

            drug = self.drug_norm(drug_embeds).unsqueeze(0).expand(batch_size, -1, -1)
            gate_input = torch.cat(
                [drug, context_cur, context_hist, context_cur - context_hist], dim=-1)
            gate_logit = self.history_gate(gate_input)
            support_bias_abs = gate_logit.detach().new_tensor(0.0)
            support_feat_mean = gate_logit.detach().new_tensor(0.0)
            if self.history_support_bias is not None and history_support is not None:
                support = history_support.to(device=gate_logit.device, dtype=gate_logit.dtype)
                support_bias = self.hist_support_alpha * self.history_support_bias(support)
                gate_logit = gate_logit + support_bias
                support_bias_abs = support_bias.detach().abs().mean()
                support_feat_mean = support.detach().mean()
            hist_gate = torch.sigmoid(gate_logit)
            context = context_cur + self.hist_beta * hist_gate * context_hist
            context = self.context_norm(context)
            interaction = torch.cat([context * drug, context - drug, context], dim=-1)

            gate_for_metrics = hist_gate.squeeze(-1)
            history_mass = (
                gate_for_metrics[:, :, None]
                * has_history.to(gate_for_metrics).view(batch_size, 1, 1))
            current_mass = torch.ones_like(history_mass)
            entropy = -(
                hist_attn.float().clamp_min(1e-8)
                * hist_attn.float().clamp_min(1e-8).log()).sum(dim=-1)
            entropy_denom = safe_history_selected.sum(dim=1).float().clamp(min=2.0).log()
            entropy = entropy / entropy_denom[:, None, None].clamp(min=1e-8)
            if has_history.any():
                hist_gate_mean = gate_for_metrics[has_history].detach().mean()
            else:
                hist_gate_mean = gate_for_metrics.detach().new_tensor(0.0)
        else:
            support_bias_abs = drug_embeds.detach().new_tensor(0.0)
            support_feat_mean = drug_embeds.detach().new_tensor(0.0)
            scores = torch.einsum('nhd,bthd->bnht', q, k) / math.sqrt(self.head_dim)
            scores = scores + self.visit_lambda * relevance[:, None, None, :]
            scores = scores.masked_fill(
                ~selected[:, None, None, :], torch.finfo(scores.dtype).min)
            attn = torch.softmax(scores, dim=-1)
            context = torch.einsum('bnht,bthd->bnhd', attn, v).reshape(
                batch_size, num_drugs, self.dim)
            context = self.context_norm(context)
            drug = self.drug_norm(drug_embeds).unsqueeze(0).expand(batch_size, -1, -1)
            interaction = torch.cat([context * drug, context - drug, context], dim=-1)

            current_gather = current_idx[:, None, None, None].expand(
                batch_size, num_drugs, self.num_heads, 1)
            current_mass = attn.gather(-1, current_gather).squeeze(-1)
            history_mass = (attn * history_mask[:, None, None, :].to(attn)).sum(dim=-1)
            entropy = -(
                attn.float().clamp_min(1e-8)
                * attn.float().clamp_min(1e-8).log()).sum(dim=-1)
            entropy_denom = selected.sum(dim=1).float().clamp(min=2.0).log()
            entropy = entropy / entropy_denom[:, None, None].clamp(min=1e-8)
            hist_gate_mean = drug_embeds.detach().new_tensor(0.0)

        raw_delta = self.scorer(interaction).squeeze(-1)
        delta = self.alpha * raw_delta
        if scope_mask is not None:
            delta = delta * scope_mask.to(delta).unsqueeze(0)

        history_count = history_mask.sum(dim=1).clamp(min=1).to(relevance)
        history_relevance = (
            relevance * history_mask.to(relevance)).sum(dim=1) / history_count
        metrics = {
            'hdcia_active': delta.detach().new_tensor(1.0),
            'hdcia_delta_abs': delta.detach().abs().mean(),
            'hdcia_delta_std': delta.detach().std(unbiased=False),
            'hdcia_attention_entropy': entropy.detach().mean(),
            'hdcia_current_attention': current_mass.detach().mean(),
            'hdcia_history_attention': history_mass.detach().mean(),
            'hdcia_history_relevance': history_relevance.detach().mean(),
            'hdcia_selected_history': (
                (selected & history_mask).sum(dim=1).float().detach().mean()),
            'hdcia_history_gate': hist_gate_mean,
            'hdcia_hist_support_bias_abs': support_bias_abs,
            'hdcia_hist_support_feat_mean': support_feat_mean,
            'hdcia_two_way': delta.detach().new_tensor(1.0 if self.two_way else 0.0),
        }
        return delta, metrics


class HACRecPredictionTower(nn.Module):
    """
    点积预测塔 (Dot-Product Prediction Tower)
    =========================================
    结构: FC(→hidden) → LayerNorm → ReLU → Dropout → FC(→400) → 点积

    点积检索:
      logits = patient_vec · target_embeds^T / sqrt(d)
             = [B, 400] · [400, N] / sqrt(400) = [B, N]

    设计理由:
      - 模长编码置信度: 向量模长大→置信度高，可通过点积放大
      - 使用sqrt(d)缩放防止初始化时点积过大导致Sigmoid饱和
      - bias为每个类别的可学习偏置
    """

    def __init__(self, input_dim: int, hidden_dim: int = 256,
                 target_dim: int = 400, dropout: float = 0.3):  # [HAC-Rec 维度与容错修复] target_dim 替代硬编码400
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.norm = nn.LayerNorm(hidden_dim)  # [HAC-Rec 维度与容错修复]
        self.drop = nn.Dropout(dropout)
        self.proj = nn.Linear(hidden_dim,
                              target_dim)  # [HAC-Rec 维度与容错修复] proj 输出 target_dim 维，与 drug embedding(400) 点积对齐

    def forward(self, x, target_embeds, bias=None):
        x = self.drop(F.relu(self.norm(self.fc1(x)), inplace=True))
        pv = self.proj(x)
        if target_embeds.device != pv.device:
            target_embeds = target_embeds.to(pv.device)
        # L2归一化点积检索（与Multi-Expert一致，温度tau=1.0）
        pv = F.normalize(pv, p=2, dim=-1)
        target_embeds = F.normalize(target_embeds, p=2, dim=-1)
        logits = torch.matmul(pv, target_embeds.T) / 1.0
        if bias is not None: logits = logits + bias.to(logits.device)
        return logits


class HACRecMultiExpertMOREL3(nn.Module):
    """
    [融合: MORE + Multi-Expert] L3 预测塔
    =====================================
    将 MORE 低秩分解机制注入 Multi-Expert 架构：

    - Head_Expert: 标准 MLP 投影层 → head_pv → 点积检索 → head_logits
      （Head 部分无需低秩分解，直接由通用空间学习即可）
    - Tail_Expert: MORE 结构 (proj_g + proj_t_A/B) → tail_pv_g, tail_pv_full
                    分别计算 tail_logits_g 和 tail_logits_full
    - 拼接映射回 131 维，返回 logits_full 和 logits_g

    核心设计:
      - Head: 完全独立的标准塔，不受 MORE Discrepancy Loss 干扰
      - Tail: W^t 低秩空间通过 Discrepancy Loss 专攻尾部药物
      - 解决原 HACRecTriTowerPredictor 中 MORE 与 Multi-Expert 互斥问题

    初始化技巧 (继承自 MORE):
      - B 初始化为 0，确保初始阶段 W^t 不产生干扰
      - 温度 τ=10.0，突破 L2 归一化 cos(θ)∈[-1,1] 锁死
    """

    def __init__(self, input_dim: int, num_drugs: int,
                 head_indices: list, tail_indices: list, tail_only_indices: list = None,
                 rank: int = 25, d_model: int = 256, target_dim: int = 400,
                 atc3_classes: list = None):
        super().__init__()
        self.num_drugs = num_drugs
        self.head_indices = head_indices
        self.tail_indices = tail_indices
        self.n_head = len(head_indices)
        self.n_tail = len(tail_indices)
        self.target_dim = target_dim
        self.rank = rank

        # Exp6: MORE residual feature gate. This gates tail_pv_t before drug matching.
        self.residual_feature_gate = bool(getattr(CFG.modules, 'residual_feature_gate', False))
        self.residual_gate_level = str(getattr(CFG.modules, 'residual_gate_level', 'global'))
        if self.residual_gate_level not in ('global', 'atc1', 'atc2'):
            self.residual_gate_level = 'global'
        self.residual_gate_scope = str(getattr(CFG.modules, 'residual_gate_scope', 'non_head'))
        self.residual_gate_alpha = float(getattr(CFG.modules, 'residual_gate_alpha', 0.08))
        self.residual_gate_init = float(getattr(CFG.modules, 'residual_gate_init', 0.50))
        self.residual_gate_init = min(max(self.residual_gate_init, 1e-4), 1.0 - 1e-4)
        self.residual_gate_affect_more_loss = bool(getattr(CFG.modules, 'residual_gate_affect_more_loss', False))
        atc3_classes = list(atc3_classes or [])
        if len(atc3_classes) < num_drugs:
            atc3_classes = atc3_classes + [f'UNK{i}' for i in range(len(atc3_classes), num_drugs)]

        def _facet_key(drug_idx: int) -> str:
            code = str(atc3_classes[int(drug_idx)]) if int(drug_idx) < len(atc3_classes) else 'UNK'
            if self.residual_gate_level == 'atc1':
                return code[:1] if code else 'UNK'
            if self.residual_gate_level == 'atc2':
                return code[:3] if len(code) >= 3 else code
            return 'GLOBAL'

        tail_facet_codes = [_facet_key(idx) for idx in tail_indices]
        self.residual_facet_codes = sorted(set(tail_facet_codes)) or ['GLOBAL']
        facet_to_idx = {code: i for i, code in enumerate(self.residual_facet_codes)}
        tail_facet_idx = [facet_to_idx[code] for code in tail_facet_codes]
        self.residual_num_facets = len(self.residual_facet_codes)
        self.register_buffer('tail_residual_facet_idx', torch.tensor(tail_facet_idx, dtype=torch.long))

        tail_only_indices = tail_only_indices or []
        tail_only_set = set(int(x) for x in tail_only_indices)
        tail_only_pos = [pos for pos, idx in enumerate(tail_indices) if int(idx) in tail_only_set]
        if not tail_only_pos:
            tail_only_pos = list(range(len(tail_indices)))
        self.register_buffer('tail_only_pos', torch.tensor(tail_only_pos, dtype=torch.long))
        residual_mask = torch.ones(len(tail_indices), dtype=torch.float32)
        if self.residual_gate_scope == 'tail':
            residual_mask.zero_()
            if tail_only_pos:
                residual_mask[torch.tensor(tail_only_pos, dtype=torch.long)] = 1.0
        self.register_buffer('tail_residual_scope_mask', residual_mask)
        if self.residual_feature_gate:
            residual_hidden = max(int(getattr(CFG.modules, 'residual_gate_hidden', 64)), 4)
            residual_dropout = float(getattr(CFG.modules, 'residual_gate_dropout', 0.10))
            self.residual_gate = nn.Sequential(
                nn.Linear(input_dim, residual_hidden),
                nn.LayerNorm(residual_hidden),
                nn.GELU(),
                nn.Dropout(residual_dropout),
                nn.Linear(residual_hidden, self.residual_num_facets)
            )
            residual_bias = torch.logit(torch.tensor(self.residual_gate_init)).item()
            nn.init.zeros_(self.residual_gate[-1].weight)
            nn.init.constant_(self.residual_gate[-1].bias, residual_bias)
        else:
            self.residual_gate = None
        self.group_gate = None

        # Head Expert: 标准 MLP 投影层（输出 target_dim，与标准 PredictionTower 一致）
        self.head_expert = nn.Sequential(
            nn.Linear(input_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(d_model, target_dim)
        )

        # Tail Expert: MORE 结构
        # 共享底层特征提取
        self.tail_base = nn.Sequential(
            nn.Linear(input_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(0.1),
        )
        self.proj_g = nn.Linear(d_model, target_dim)  # W^g: 通用参数空间
        self.proj_t_A = nn.Linear(d_model, rank, bias=False)  # A: [d_model → rank]
        self.proj_t_B = nn.Linear(rank, target_dim, bias=False)  # B: [rank → target_dim]
        nn.init.zeros_(self.proj_t_B.weight)  # B 初始化为 0

        self.temp = nn.Parameter(torch.ones(1) * 10.0)  # 温度缩放

        self.register_buffer('head_map', torch.tensor(head_indices, dtype=torch.long))
        self.register_buffer('tail_map', torch.tensor(tail_indices, dtype=torch.long))

    def forward(self, patient_repr, drug_embeds=None, bias=None):
        """
        Returns:
          - logits_full: 融合表征 [B, num_drugs] — 用于推理和主 Loss
          - pv_full:     融合投影向量 [B, target_dim] — 用于 Embedding 级 MORE Loss
          - pv_g:        通用投影向量 [B, target_dim] — 用于 Embedding 级 MORE Loss
        """
        B = patient_repr.shape[0]
        device = patient_repr.device

        # --- Head Expert: 标准投影 + 点积检索 ---
        head_pv = self.head_expert(patient_repr)  # [B, target_dim]

        # --- Tail Expert: MORE 结构 ---
        tail_feat = self.tail_base(patient_repr)  # [B, d_model]
        tail_pv_g = self.proj_g(tail_feat)  # [B, target_dim] 通用表征
        tail_pv_t = self.proj_t_B(self.proj_t_A(tail_feat))  # [B, target_dim] 尾部特化
        tail_pv_full = tail_pv_g + tail_pv_t  # [B, target_dim] 融合表征

        if drug_embeds is not None:
            head_embeds = drug_embeds[self.head_indices]  # [n_head, target_dim]
            tail_embeds = drug_embeds[self.tail_indices]  # [n_tail, target_dim]

            head_embeds_norm = F.normalize(head_embeds, p=2, dim=-1)
            tail_embeds_norm = F.normalize(tail_embeds, p=2, dim=-1)

            # Head logits（单一表征，通用=融合）
            head_pv_norm = F.normalize(head_pv, p=2, dim=-1)
            head_logits = torch.matmul(head_pv_norm, head_embeds_norm.T) * self.temp

            # Tail logits_g（仅通用表征）
            tail_pv_g_norm = F.normalize(tail_pv_g, p=2, dim=-1)
            tail_logits_g = torch.matmul(tail_pv_g_norm, tail_embeds_norm.T) * self.temp

            # Tail logits_full（通用 + 尾部特化）
            residual_gate_info = {}
            if self.residual_gate is not None:
                residual_prob = torch.sigmoid(self.residual_gate(patient_repr))  # [B, F]
                residual_scale = 1.0 + self.residual_gate_alpha * (residual_prob - self.residual_gate_init)
                tail_scale = residual_scale[:, self.tail_residual_facet_idx.to(device)]  # [B, n_tail]
                scope_mask = self.tail_residual_scope_mask.to(device).unsqueeze(0)
                tail_scale = 1.0 + scope_mask * (tail_scale - 1.0)
                tail_vec = tail_pv_g.unsqueeze(1) + tail_scale.unsqueeze(-1) * tail_pv_t.unsqueeze(1)
                tail_vec = F.normalize(tail_vec, p=2, dim=-1)
                tail_logits_full = (tail_vec * tail_embeds_norm.unsqueeze(0)).sum(dim=-1) * self.temp
                if self.residual_gate_affect_more_loss:
                    mean_scale = tail_scale.mean(dim=1, keepdim=True)
                    tail_pv_full = tail_pv_g + mean_scale * tail_pv_t
                residual_gate_info = {
                    'residual_gate_mean': residual_prob.detach().mean(),
                    'residual_gate_std': residual_prob.detach().std(unbiased=False),
                    'residual_gate_min': residual_prob.detach().min(),
                    'residual_gate_max': residual_prob.detach().max(),
                    'residual_scale_mean': tail_scale.detach().mean(),
                    'residual_scale_std': tail_scale.detach().std(unbiased=False),
                    'residual_scale_min': tail_scale.detach().min(),
                    'residual_scale_max': tail_scale.detach().max(),
                }
            else:
                tail_pv_full_norm = F.normalize(tail_pv_full, p=2, dim=-1)
                tail_logits_full = torch.matmul(tail_pv_full_norm, tail_embeds_norm.T) * self.temp
        else:
            # 退化模式（不推荐，仅向后兼容）
            head_logits = head_pv[:, :self.n_head]
            tail_logits_g = tail_pv_g[:, :self.n_tail]
            residual_gate_info = {}
            if self.residual_gate is not None:
                residual_prob = torch.sigmoid(self.residual_gate(patient_repr))
                residual_scale = 1.0 + self.residual_gate_alpha * (residual_prob - self.residual_gate_init)
                tail_scale = residual_scale[:, self.tail_residual_facet_idx.to(device)]
                scope_mask = self.tail_residual_scope_mask.to(device).unsqueeze(0)
                tail_scale = 1.0 + scope_mask * (tail_scale - 1.0)
                mean_scale = tail_scale.mean(dim=1, keepdim=True)
                tail_pv_full = tail_pv_g + mean_scale * tail_pv_t
                residual_gate_info = {
                    'residual_gate_mean': residual_prob.detach().mean(),
                    'residual_gate_std': residual_prob.detach().std(unbiased=False),
                    'residual_gate_min': residual_prob.detach().min(),
                    'residual_gate_max': residual_prob.detach().max(),
                    'residual_scale_mean': tail_scale.detach().mean(),
                    'residual_scale_std': tail_scale.detach().std(unbiased=False),
                    'residual_scale_min': tail_scale.detach().min(),
                    'residual_scale_max': tail_scale.detach().max(),
                }
            tail_logits_full = tail_pv_full[:, :self.n_tail]

        # 映射回 131 维
        group_gate_info = dict(residual_gate_info)

        logits_full = torch.zeros(B, self.num_drugs, device=device, dtype=head_logits.dtype)
        logits_full.scatter_(1, self.head_map.unsqueeze(0).expand(B, -1), head_logits)
        logits_full.scatter_(1, self.tail_map.unsqueeze(0).expand(B, -1), tail_logits_full)

        logits_g = torch.zeros(B, self.num_drugs, device=device, dtype=head_logits.dtype)
        logits_g.scatter_(1, self.head_map.unsqueeze(0).expand(B, -1), head_logits)
        logits_g.scatter_(1, self.tail_map.unsqueeze(0).expand(B, -1), tail_logits_g)

        if bias is not None:
            logits_full = logits_full + bias.to(logits_full.device)
            logits_g = logits_g + bias.to(logits_g.device)

        # Embedding 级 MORE Loss 用 tail 部分（head 无 MORE 结构，discrepancy=0）
        pv_full = tail_pv_full  # [B, target_dim]
        pv_g = tail_pv_g  # [B, target_dim]

        return logits_full, pv_full, pv_g, logits_g, group_gate_info


class HACRecReliabilityRoutedLowRankL3(nn.Module):
    """Patient-medication reliability-routed low-rank L3 predictor.

    All medications share one general projection. A rank-r specialist produces
    a second endpoint for every medication, and a label-free candidate-wise
    router interpolates between the two endpoint logits. Drug frequency is a
    train-only soft prior rather than a hard expert assignment.
    """

    def __init__(self, input_dim: int, num_drugs: int,
                 head_indices: list, tail_indices: list,
                 tail_only_indices: list = None, rank: int = 25,
                 d_model: int = 256, target_dim: int = 400,
                 history_dim: int = 4):
        super().__init__()
        self.num_drugs = int(num_drugs)
        self.target_dim = int(target_dim)
        self.rank = int(rank)
        self.history_dim = int(history_dim)

        self.shared_base = nn.Sequential(
            nn.Linear(input_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(0.1),
        )
        self.proj_g = nn.Linear(d_model, target_dim)
        self.proj_t_A = nn.Linear(d_model, self.rank, bias=False)
        self.proj_t_B = nn.Linear(self.rank, target_dim, bias=False)
        nn.init.zeros_(self.proj_t_B.weight)
        self.temp = nn.Parameter(torch.ones(1) * 10.0)

        router_dim = max(4, int(getattr(CFG.modules, 'router_dim', 32)))
        router_hidden = max(4, int(getattr(CFG.modules, 'router_hidden', 64)))
        router_dropout = float(getattr(CFG.modules, 'router_dropout', 0.10))
        self.router_patient = nn.Linear(input_dim, router_dim)
        self.router_drug = nn.Linear(target_dim, router_dim)
        router_in = 3 * router_dim + 2 + self.history_dim
        self.router_mlp = nn.Sequential(
            nn.Linear(router_in, router_hidden),
            nn.LayerNorm(router_hidden),
            nn.GELU(),
            nn.Dropout(router_dropout),
            nn.Linear(router_hidden, 1),
        )
        # The initial router follows only the frequency prior. Patient-drug
        # deviations are learned after the specialist endpoint starts moving.
        nn.init.zeros_(self.router_mlp[-1].weight)
        nn.init.zeros_(self.router_mlp[-1].bias)

        self.router_gate_temperature = max(
            float(getattr(CFG.modules, 'router_gate_temperature', 1.0)), 1e-3)
        self.router_prior_strength = float(
            getattr(CFG.modules, 'router_prior_strength', 0.25))
        self.router_freq_scale = float(
            getattr(CFG.modules, 'router_freq_scale', 1.0))
        self.router_uncertainty_scale = float(
            getattr(CFG.modules, 'router_uncertainty_scale', 1.0))
        self.router_history_scale = float(
            getattr(CFG.modules, 'router_history_scale', 1.0))

        # Fallback is neutral. The model replaces it with the train-only prior
        # immediately after predictor construction.
        self.register_buffer(
            'router_tail_prior', torch.full((self.num_drugs,), 0.5))

        head_mask = torch.zeros(self.num_drugs, dtype=torch.bool)
        non_head_mask = torch.zeros(self.num_drugs, dtype=torch.bool)
        tail_mask = torch.zeros(self.num_drugs, dtype=torch.bool)
        if head_indices:
            head_mask[torch.as_tensor(head_indices, dtype=torch.long)] = True
        if tail_indices:
            non_head_mask[torch.as_tensor(tail_indices, dtype=torch.long)] = True
        if tail_only_indices:
            tail_mask[torch.as_tensor(tail_only_indices, dtype=torch.long)] = True
        self.register_buffer('router_head_mask', head_mask)
        self.register_buffer('router_non_head_mask', non_head_mask)
        self.register_buffer('router_tail_mask', tail_mask)

    def set_router_tail_prior(self, tail_prior):
        prior = torch.as_tensor(
            tail_prior, dtype=self.router_tail_prior.dtype,
            device=self.router_tail_prior.device).view(-1)
        if prior.numel() != self.num_drugs:
            raise ValueError(
                f'router tail prior has {prior.numel()} values; '
                f'expected {self.num_drugs}')
        self.router_tail_prior.copy_(prior.clamp(0.0, 1.0))

    def _history_features(self, history_support, batch_size, device, dtype):
        if history_support is None:
            return torch.zeros(
                batch_size, self.num_drugs, self.history_dim,
                device=device, dtype=dtype)
        history = history_support.to(device=device, dtype=dtype)
        if history.ndim != 3 or history.size(0) != batch_size \
                or history.size(1) != self.num_drugs:
            raise ValueError(
                'history_support must have shape [B, num_drugs, K], got '
                f'{tuple(history.shape)}')
        if history.size(-1) < self.history_dim:
            history = F.pad(history, (0, self.history_dim - history.size(-1)))
        elif history.size(-1) > self.history_dim:
            history = history[..., :self.history_dim]
        return history

    @staticmethod
    def _masked_mean(values, mask):
        if mask.any():
            return values[:, mask].mean()
        return values.new_zeros(())

    def forward(self, patient_repr, drug_embeds=None, bias=None,
                history_support=None):
        if drug_embeds is None:
            raise ValueError(
                'Reliability-routed L3 prediction requires the medication table')
        batch_size = patient_repr.size(0)
        device = patient_repr.device
        dtype = patient_repr.dtype
        candidates = drug_embeds.to(device=device, dtype=dtype)
        if candidates.ndim != 2 or candidates.shape != (
                self.num_drugs, self.target_dim):
            raise ValueError(
                f'drug_embeds must be [{self.num_drugs}, {self.target_dim}], '
                f'got {tuple(candidates.shape)}')

        features = self.shared_base(patient_repr)
        q_g = self.proj_g(features)
        q_r = self.proj_t_B(self.proj_t_A(features))
        q_s = q_g + q_r

        candidate_norm = F.normalize(candidates, p=2, dim=-1)
        logits_g = torch.matmul(
            F.normalize(q_g, p=2, dim=-1), candidate_norm.T) * self.temp
        logits_s = torch.matmul(
            F.normalize(q_s, p=2, dim=-1), candidate_norm.T) * self.temp
        delta_logits = logits_s - logits_g

        patient_route = self.router_patient(patient_repr).unsqueeze(1)
        drug_route = self.router_drug(candidates).unsqueeze(0)
        patient_route = patient_route.expand(-1, self.num_drugs, -1)
        drug_route = drug_route.expand(batch_size, -1, -1)

        prob_g = torch.sigmoid(logits_g.float()).to(dtype=dtype)
        eps = torch.finfo(prob_g.dtype).eps
        uncertainty = -(
            prob_g.clamp(eps, 1.0 - eps) * prob_g.clamp(eps, 1.0 - eps).log()
            + (1.0 - prob_g).clamp(eps, 1.0 - eps)
            * (1.0 - prob_g).clamp(eps, 1.0 - eps).log()
        ) / math.log(2.0)

        prior = self.router_tail_prior.to(device=device, dtype=dtype).clamp(
            1e-4, 1.0 - 1e-4)
        normalized_log_frequency = (1.0 - prior).view(1, -1, 1)
        history = self._history_features(
            history_support, batch_size, device, dtype)
        router_input = torch.cat([
            patient_route,
            drug_route,
            patient_route * drug_route,
            self.router_freq_scale * normalized_log_frequency.expand(
                batch_size, -1, -1),
            self.router_uncertainty_scale * uncertainty.unsqueeze(-1),
            self.router_history_scale * history,
        ], dim=-1)
        dynamic_logit = self.router_mlp(router_input).squeeze(-1)
        frequency_logit = torch.logit(prior).view(1, -1)
        gate = torch.sigmoid((
            dynamic_logit + self.router_prior_strength * frequency_logit
        ) / self.router_gate_temperature)

        logits_full = logits_g + gate * delta_logits
        if bias is not None:
            bias_value = bias.to(device=logits_full.device, dtype=logits_full.dtype)
            logits_full = logits_full + bias_value
            logits_g = logits_g + bias_value

        prior_loss = F.mse_loss(
            gate, prior.view(1, -1).expand_as(gate), reduction='mean')
        middle_mask = self.router_non_head_mask & ~self.router_tail_mask
        with torch.no_grad():
            qg_norm = q_g.norm(dim=-1)
            qr_norm = q_r.norm(dim=-1)
            metrics = {
                'router_prior_loss': prior_loss,
                'router_gate_matrix': gate.detach(),
                'router_gate_mean': gate.detach().mean(),
                'router_gate_std': gate.detach().std(unbiased=False),
                'router_gate_min': gate.detach().min(),
                'router_gate_max': gate.detach().max(),
                'router_gate_head_mean': self._masked_mean(
                    gate.detach(), self.router_head_mask),
                'router_gate_middle_mean': self._masked_mean(
                    gate.detach(), middle_mask),
                'router_gate_tail_mean': self._masked_mean(
                    gate.detach(), self.router_tail_mask),
                'router_gate_low_ratio': (gate.detach() < 0.1).float().mean(),
                'router_gate_high_ratio': (gate.detach() > 0.9).float().mean(),
                'router_delta_abs': delta_logits.detach().abs().mean(),
                'more_qg_norm': qg_norm.mean(),
                'more_qr_norm': qr_norm.mean(),
                'more_qf_norm': q_s.norm(dim=-1).mean(),
                'more_qr_qg_ratio': (
                    qr_norm / qg_norm.clamp_min(1e-8)).mean(),
                'more_qg_qf_cosine': F.cosine_similarity(
                    q_g, q_s, dim=-1).mean(),
            }
        # Keep the differentiable prior loss after the detached diagnostics
        # dictionary was built.
        metrics['router_prior_loss'] = prior_loss
        return logits_full, q_s, q_g, logits_g, metrics


class HACRecL1SetAttentionPool(nn.Module):
    """Seed-attention pooling for ATC-1 prototypes.

    This is PMA-style pooling: each ATC-1 class owns a learnable seed query
    that attends to the child ATC-3 drug embeddings. A per-class learnable gate
    mixes the attention prototype with the existing mean-pooled prototype.
    """

    def __init__(self, source_dim: int, target_dim: int, n_classes: int,
                 num_heads: int = 2, hidden_dim: int = 128,
                 dropout: float = 0.10, gate_init: float = 0.10):
        super().__init__()
        if source_dim % max(1, int(num_heads)) != 0:
            raise ValueError(f"L1 attention source_dim={source_dim} must be divisible by heads={num_heads}")
        self.source_dim = int(source_dim)
        self.target_dim = int(target_dim)
        self.n_classes = int(n_classes)
        self.seed = nn.Parameter(torch.empty(self.n_classes, 1, self.source_dim))
        nn.init.normal_(self.seed, std=0.02)
        self.attn = nn.MultiheadAttention(
            embed_dim=self.source_dim,
            num_heads=max(1, int(num_heads)),
            dropout=float(dropout),
            batch_first=True,
        )
        hidden = max(int(hidden_dim), self.target_dim, 4)
        self.proj = nn.Sequential(
            nn.LayerNorm(self.source_dim),
            nn.Linear(self.source_dim, hidden),
            nn.GELU(),
            nn.Dropout(float(dropout)),
            nn.Linear(hidden, self.target_dim),
            nn.LayerNorm(self.target_dim),
        )
        gate_init = min(max(float(gate_init), 1e-4), 1.0 - 1e-4)
        self.gate_logit = nn.Parameter(
            torch.full((self.n_classes, 1), math.log(gate_init / (1.0 - gate_init)))
        )

    def forward(self, drug_embeds: torch.Tensor, class_mask: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        pooled = []
        class_mask = class_mask.to(device=drug_embeds.device, dtype=torch.bool)
        for cls_idx in range(self.n_classes):
            idx = torch.nonzero(class_mask[cls_idx], as_tuple=False).view(-1)
            if idx.numel() == 0:
                pooled.append(drug_embeds.new_zeros(self.source_dim))
                continue
            kv = drug_embeds.index_select(0, idx).unsqueeze(0)
            query = self.seed[cls_idx:cls_idx + 1].to(device=drug_embeds.device, dtype=drug_embeds.dtype)
            out, _ = self.attn(query, kv, kv, need_weights=False)
            pooled.append(out.squeeze(0).squeeze(0))
        pooled = torch.stack(pooled, dim=0)
        return self.proj(pooled), torch.sigmoid(self.gate_logit).to(device=drug_embeds.device, dtype=drug_embeds.dtype)


class HACRecTriTowerPredictor(nn.Module):
    """
    三塔预测器 (Tri-Tower Predictor)
    ================================
    架构: L1(14类) → L2(动态) → L3(131类) 金字塔

    三塔设计:
      L1塔 (ATC-1 14类解剖学大类):
        - 14个类别 (A:消化系统, B:血液, C:心血管... V:杂项)
        - MeanPooling映射: L1类中心 = map_l1_to_l3 @ L3药物嵌入
        - 辅助损失: γ × CB-Focal(L1预测, L1真值)  ← 帮助粗粒度分类
        - 用于患者表征的粗粒度监督

      L2塔 (ATC-2 动态类治疗学大类):
        - 从ATC-3列表动态提取前3位前缀 (如 C09A → C09)
        - 约80个类别
        - MeanPooling映射: L2类中心 = map_l2_to_l3 @ L3药物嵌入
        - 辅助损失: β × CB-Focal(L2预测, L2真值)  ← 本次新增

      L3塔 (ATC-3 131类治疗学子类):
        - 最终推荐层，直接使用药物嵌入
        - logits_l3用于最终多标签推荐

    映射矩阵 (稀疏0/1, 行归一化):
      map_l1_to_l3[14, 131]: L1→L3均值池化
      map_l2_to_l3[n_atc2, 131]: L2→L3均值池化
      公式: embed_l1 = map_l1_to_l3 @ drug_embeds_L3

    总损失:
      L_pred = γ × L_L1_CE + β × L_L2_CE

    点积检索:
      logits = patient_vec · L3嵌入^T / sqrt(400)
    """

    def __init__(self, input_dim, atc3_classes, atc1_classes=None, l1_class_counts=None,
                 gamma_atc1=0.5, atc2_classes=None, l2_class_counts=None, beta_atc2=0.3,
                 l3_class_counts=None, delta_atc3=0.3,
                 use_multi_expert=False, head_indices=None, tail_indices=None, tail_only_indices=None,
                 expert_fusion='weighted_sum',
                 logit_adjustment=False, logit_adjustment_tau=1.0, class_priors=None,
                 l1_compress_dim=0, dropout=0.3):
        # [HAC-Rec 维度与容错修复] 防止 NoneType 异常，l2_class_counts 判空
        l2_class_counts = l2_class_counts if l2_class_counts is not None else np.zeros(0)
        l1_class_counts = l1_class_counts if l1_class_counts is not None else np.zeros(0)
        super().__init__()
        self.gamma_atc1, self.beta_atc2, self.delta_atc3 = gamma_atc1, beta_atc2, delta_atc3
        self.n_atc3 = len(atc3_classes)
        self._atc1_classes = atc1_classes or ATC_L1_CLASSES
        self.n_atc1 = len(self._atc1_classes)
        atc2_classes = atc2_classes or []  # [HAC-Rec 维度与容错修复] atc2_classes 判空保护
        self._atc2_classes = atc2_classes or sorted(set(c3[:3] for c3 in atc3_classes if len(c3) >= 3))
        self.n_atc2 = len(self._atc2_classes)

        # L1→L3 映射矩阵
        m1 = torch.zeros(self.n_atc1, len(atc3_classes))
        for i, c1 in enumerate(self._atc1_classes):
            for j, c3 in enumerate(atc3_classes):
                if c3.startswith(c1): m1[i, j] = 1.0
        self.register_buffer('l1_child_mask', m1 > 0)
        self.register_buffer('map_l1_to_l3', m1 / m1.sum(1, keepdim=True).clamp(min=1))

        # L2→L3 映射矩阵
        m2 = torch.zeros(self.n_atc2, len(atc3_classes))
        for i, c2 in enumerate(self._atc2_classes):
            for j, c3 in enumerate(atc3_classes):
                if len(c3) >= 3 and c3[:3] == c2: m2[i, j] = 1.0
        self.register_buffer('map_l2_to_l3', m2 / m2.sum(1, keepdim=True).clamp(min=1))

        # [HAC-Rec L1压缩塔] 双MLP压缩模式：药物编码与患者表征同时压缩后点积
        # 对比原方案（MeanPooling→400d直接点积），MLP可学习非线性的L3→L1映射
        self.l1_compress_dim = l1_compress_dim
        if self.l1_compress_dim > 0:
            hidden = max(self.l1_compress_dim * 2, 128)
            self.l1_drug_mlp = nn.Sequential(
                nn.Linear(input_dim, hidden),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden, self.l1_compress_dim)
            )
            self.l1_patient_mlp = nn.Sequential(
                nn.Linear(input_dim, hidden),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden, self.l1_compress_dim)
            )
            self.tower_l1 = None  # 不使用 PredictionTower
            print(f"[HAC-Rec L1压缩] compress_dim={l1_compress_dim}, hidden={hidden}")
        else:
            # Match the active drug embedding space (400d original or slimmed dim).
            self.tower_l1 = HACRecPredictionTower(input_dim, target_dim=input_dim)
        self.tower_l2 = HACRecPredictionTower(input_dim, target_dim=input_dim)

        self.l1_pooling = str(getattr(CFG.modules, 'l1_pooling', 'mean'))
        self.l1_attn_pool = None
        self._original_drug_embeds = None
        if self.l1_pooling in ('sab400_gate', 'pma400_gate'):
            self.l1_attn_pool = HACRecL1SetAttentionPool(
                source_dim=400,
                target_dim=input_dim,
                n_classes=self.n_atc1,
                num_heads=getattr(CFG.modules, 'l1_pool_heads', 2),
                hidden_dim=getattr(CFG.modules, 'l1_pool_hidden', 128),
                dropout=getattr(CFG.modules, 'l1_pool_dropout', 0.10),
                gate_init=getattr(CFG.modules, 'l1_pool_gate_init', 0.10),
            )
            print(f"[HAC-Rec L1] SAB400 gated ATC-1 prototypes enabled, gate_init={CFG.modules.l1_pool_gate_init}")
        elif self.l1_pooling in ('sab192_detach_gate', 'pma192_detach_gate'):
            self.l1_attn_pool = HACRecL1SetAttentionPool(
                source_dim=input_dim,
                target_dim=input_dim,
                n_classes=self.n_atc1,
                num_heads=getattr(CFG.modules, 'l1_pool_heads', 2),
                hidden_dim=getattr(CFG.modules, 'l1_pool_hidden', 128),
                dropout=getattr(CFG.modules, 'l1_pool_dropout', 0.10),
                gate_init=getattr(CFG.modules, 'l1_pool_gate_init', 0.10),
            )
            print(f"[HAC-Rec L1] SAB192-detach gated ATC-1 prototypes enabled, gate_init={CFG.modules.l1_pool_gate_init}")

        # [判断顺序: MORE+MultiExpert融合 -> MORE -> MultiExpert -> 传统塔]
        # Shared General + all-medication low-rank Specialist with a
        # patient-medication reliability router. Frequency groups are retained
        # only for diagnostics, not for hard expert assignment.
        self.use_more = True
        if head_indices is None or tail_indices is None:
            raise ValueError("LIRA-Med requires train-frequency indices for router diagnostics")
        self.tower_l3 = HACRecReliabilityRoutedLowRankL3(
            input_dim=input_dim,
            num_drugs=len(atc3_classes),
            head_indices=head_indices,
            tail_indices=tail_indices,
            tail_only_indices=tail_only_indices,
            rank=CFG.modules.more_rank,
            d_model=input_dim,
            target_dim=input_dim,
        )
        print(
            f"[LIRA-Med] Reliability-routed low-rank L3: "
            f"rank={CFG.modules.more_rank}, router_dim={CFG.modules.router_dim}, "
            f"prior_strength={CFG.modules.router_prior_strength}")

        # [思路二: Logit Adjustment] 先验分布调整 (ICLR 2021)
        # 原理: 通过 log(pi) 调整 logits，降低高频药物预测倾向，提升低频药物
        # 公式: adjusted_logits = logits - tau * log(pi)
        self.logit_adjustment = logit_adjustment
        self.logit_adjustment_tau = logit_adjustment_tau
        if logit_adjustment and class_priors is not None:
            safe_priors = torch.tensor(class_priors, dtype=torch.float32).clamp(min=1e-6)
            self.register_buffer('log_pi', torch.log(safe_priors))
        else:
            self.log_pi = None

        # 偏置
        self.bias_l1 = nn.Parameter(torch.zeros(self.n_atc1))
        self.bias_l2 = nn.Parameter(torch.zeros(self.n_atc2))
        self.bias_l3 = nn.Parameter(torch.zeros(len(atc3_classes)))

        self._global_drug_embeds = None

        # 损失函数 — L1 根据 l1_mode 动态选择
        if CFG.modules.l1_mode in ('multi_label', 'multi_label_topk', 'multi_label_adaptive'):
            self.loss_l1 = nn.BCEWithLogitsLoss()
        else:
            self.loss_l1 = HACRecClassBalancedLoss(l1_class_counts, 0.99)
        self.loss_l2 = HACRecClassBalancedLoss(l2_class_counts, 0.99)
        self.loss_l3 = nn.BCEWithLogitsLoss()

    def set_global_drug_embeds(self, embeds):
        """Set global drug embeddings, propagate to MORE predictor tower"""
        self._global_drug_embeds = nn.Parameter(embeds.clone().detach())
        if hasattr(self.tower_l3, 'set_global_drug_embeds'):
            self.tower_l3.set_global_drug_embeds(embeds)

    def set_original_drug_embeds(self, embeds):
        """Set fixed 400d external drug embeddings for L1 SAB/PMA400 pooling."""
        if embeds is not None:
            self._original_drug_embeds = embeds.clone().detach()

    def set_router_tail_prior(self, tail_prior):
        if hasattr(self.tower_l3, 'set_router_tail_prior'):
            self.tower_l3.set_router_tail_prior(tail_prior)

    def _l1_prototypes(self, base: torch.Tensor) -> torch.Tensor:
        e_mean = self.map_l1_to_l3.to(base.device) @ base
        if self.l1_attn_pool is None or self.l1_pooling == 'mean':
            return e_mean
        if self.l1_pooling in ('sab400_gate', 'pma400_gate'):
            if self._original_drug_embeds is None:
                return e_mean
            source = self._original_drug_embeds.to(device=base.device, dtype=base.dtype)
        elif self.l1_pooling in ('sab192_detach_gate', 'pma192_detach_gate'):
            source = base.detach()
        else:
            return e_mean
        e_attn, gate = self.l1_attn_pool(source, self.l1_child_mask)
        return (1.0 - gate) * e_mean + gate * e_attn

    def forward(self, patient_repr, labels_l1=None, labels_l2=None,
                history_support=None):
        dev = patient_repr.device
        if self._global_drug_embeds is None:
            raise ValueError("先调用 set_global_drug_embeds()")
        base = self._global_drug_embeds.to(dev)
        # MeanPooling得到各级中心
        e1 = self._l1_prototypes(base)  # [14, 400] L1类中心
        e2 = self.map_l2_to_l3.to(dev) @ base  # [n_atc2, 400] L2类中心

        # L1塔：双MLP压缩点积 或 传统PredictionTower
        if self.l1_compress_dim > 0:
            e1_c = self.l1_drug_mlp(e1)  # [14, compress_dim]
            pv1 = self.l1_patient_mlp(patient_repr)  # [B, compress_dim]
            pv1 = F.normalize(pv1, p=2, dim=-1)
            e1_c = F.normalize(e1_c, p=2, dim=-1)
            l1 = torch.matmul(pv1, e1_c.T) / 1.0 + self.bias_l1  # [B, 14]
        else:
            l1 = self.tower_l1(patient_repr, e1, self.bias_l1)  # [B, 14]
        l2 = self.tower_l2(patient_repr, e2, self.bias_l2)  # [B, n_atc2]

        # 推理 L3 (融合MORE+MultiExpert -> MORE -> MultiExpert -> 传统塔)
        # 推理 L3 (融合MORE+MultiExpert -> MORE -> MultiExpert -> 传统塔)
        pv_g = None
        pv_t = None
        pv_full = None
        logits_g = None
        group_gate_info = {}
        more_out = self.tower_l3(
            patient_repr, drug_embeds=base, bias=self.bias_l3,
            history_support=history_support)
        l3, pv_full, pv_g, logits_g, group_gate_info = more_out


        # [Bug Fix 彻底移除 Logit Adjustment 平移]
        # 多标签 BCE (Sigmoid) 配合绝对阈值 (0.4) 时，直接平移 Logit 会导致尾部药物概率被强行抬升至 90%+，
        # 从而引发预测数量爆炸 (130+个药)。
        # 因此，在这里彻底阻断 Logit 的修改，仅保留 self.pi_priors 供上层的 MORE Discrepancy Loss 作为加权权重使用。

        result = {
            'logits_l1': l1, 'logits_l2': l2, 'logits_l3': l3,
            'logits_l5': l3,  # 向后兼容别名
            'pv_full': pv_full,
            'pv_g': pv_g,
            'pv_t': pv_t,
            'logits_g': logits_g,
            'pred_loss': torch.tensor(0.0, device=dev),
            'loss_components': {},
            **group_gate_info,
        }

        # ==========================================================
        # [SOTA 修复] 恢复 Logit Adjustment，但必须且只能在推理时生效！
        # 防止训练时的 BCE Loss 产生对抗梯度摧毁长尾表征
        # ==========================================================
        if not self.training and self.logit_adjustment and hasattr(self, 'log_pi') and self.log_pi is not None:
            # l3 形状为 [B, 131], log_pi 形状为 [131]
            adjusted_l3 = l3 - self.logit_adjustment_tau * self.log_pi.unsqueeze(0)

            # 覆盖原本的 raw logits
            result['logits_l3'] = adjusted_l3
            result['logits_l5'] = adjusted_l3

        # 辅助损失计算代码保持不变...
        aux = torch.tensor(0.0, device=dev)
        has_aux = False
        if labels_l1 is not None and self.gamma_atc1 > 0:
            v = labels_l1.to(dev)
            # BCE 多标签 [B, 14] float vs CE 单标签 [B] long 自动适配
            if v.dtype == torch.float32:
                v = v.float()
                mk = (v.sum(dim=-1) >= 0)  # 多标签: 只要不全为-1就算有效
            else:
                v = v.long()
                mk = v >= 0
            if mk.any():
                lo = self.loss_l1(l1[mk], v[mk])
                aux = aux + self.gamma_atc1 * lo
                result['loss_components']['l1_ce'] = lo.item()
                has_aux = True
        if labels_l2 is not None and self.beta_atc2 > 0:
            v = labels_l2.to(dev);
            mk = v >= 0
            if mk.any():
                lo = self.loss_l2(l2[mk], v[mk])
                aux = aux + self.beta_atc2 * lo
                result['loss_components']['l2_ce'] = lo.item()
                has_aux = True
        if has_aux: result['pred_loss'] = aux
        return result


# 向后兼容别名
HACRecDualTowerPredictor = HACRecTriTowerPredictor



