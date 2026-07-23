"""
LIRA-Med model and trainer.

Core path:
  patient encoder + drug context projection + Tri-Tower predictor
  + BCE multilabel supervision + selected MORE/LIRA guidance
  + fixed A-cluster interaction modules.

The old drug-embedding reconstruction objective has been removed. A zero
rec_loss key is still returned for legacy metric aggregation compatibility.
"""

import os
import time
import json
import math
from datetime import datetime
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.amp import autocast, GradScaler
from typing import Dict

import numpy as np
from sklearn.metrics import jaccard_score, f1_score, average_precision_score

from modules import (
    HACRecPatientRepresentation,
    HACRecDrugFrequencyGrouper, HACRecTriTowerPredictor,
    HACRecDrugConditionedInteractionAdapter,
    HACRecHierarchicalDrugConditionedInteractionAdapter,
)
import modules
from config import CFG


# ================================================================
# HACRec Core Model
# ================================================================

class HACRecModel(nn.Module):
    """
    HACRec Model
    ============
    Fixed LIRA-Med final architecture controlled by config defaults.

    Forward inputs:
      batch: contains diag_seq / proc_seq / med_seq / visit_mask /
             drug_embeddings / med_mask / labels_l1 / labels_l2 / drug_atc_ids
      return_all_losses: whether to compute all losses
      epoch/total_epochs: for MORE scheduling

    Forward outputs:
      total_loss / rec_loss(compat zero) / bce_loss / pred_loss / more_loss
      y_true [B, N] / y_prob [B, N]
    """

    def __init__(self, num_drugs=131, drug_embed_dim=400, diag_vocab_size=2000,
                 proc_vocab_size=1500, d_model=256, n_heads=8, n_transformer_layers=2,
                 d_ff=1024, dropout=0.3, max_visit=50):
        super().__init__()
        self.cfg = CFG
        self.num_drugs = num_drugs
        self.d_model = d_model

        # [Feature Slimming] 根据策略确定实际药物嵌入维度
        self.effective_drug_dim = (
            self.cfg.modules.drug_emb_dim
            if self.cfg.modules.drug_emb_strategy != "original"
            else 400
        )

        # --- Module 1: Patient Representation Encoder ---
        self.patient_encoder = HACRecPatientRepresentation(
            diag_vocab_size=diag_vocab_size, proc_vocab_size=proc_vocab_size,
            med_vocab_size=num_drugs + 1,
            d_model=d_model, nhead=n_heads,
            transformer_layers=n_transformer_layers,
            dim_feedforward=d_ff,
            max_visit=max_visit, dropout=dropout,
            include_med_in_visit=True,
            use_historical_med=True,
            cfg=self.cfg,
            tail_drug_indices=None,  # 将在 setup_grouper 中补充
        )

        # --- Module 2: Drug Context Fusion ---
        # [Feature Slimming] 使用 effective_drug_dim 替代硬编码400
        self.proj_to_pred = nn.Linear(d_model, self.effective_drug_dim)
        self.drug_patient_fusion = nn.Sequential(
            nn.Linear(self.effective_drug_dim + self.effective_drug_dim, self.effective_drug_dim),
            nn.LayerNorm(self.effective_drug_dim), nn.GELU(),
        )

        # [Feature Slimming] 外部药物嵌入投影层
        # 当 batch['drug_embeddings'] 和 _global_drug_embeds 仍为400d时，
        # 自动投影到 effective_drug_dim，确保维度一致
        self.drug_embed_proj = None
        if self.effective_drug_dim != 400:
            self.drug_embed_proj = nn.Linear(400, self.effective_drug_dim)

        self.atc1_repr_adapter_enabled = bool(getattr(self.cfg.modules, 'atc1_repr_adapter', False))
        self.atc1_repr_context = str(getattr(self.cfg.modules, 'atc1_repr_context', 'multiview'))
        self.atc1_repr_alpha = float(getattr(self.cfg.modules, 'atc1_repr_alpha', 0.05))
        if self.atc1_repr_adapter_enabled:
            hidden = max(4, int(getattr(self.cfg.modules, 'atc1_repr_hidden', 64)))
            dropout_p = float(getattr(self.cfg.modules, 'atc1_repr_dropout', 0.10))
            self.atc1_repr_q = nn.Linear(self.effective_drug_dim, self.effective_drug_dim)
            self.atc1_repr_k = nn.Linear(self.effective_drug_dim, self.effective_drug_dim)
            self.atc1_repr_v = nn.Linear(self.effective_drug_dim, self.effective_drug_dim)
            self.atc1_repr_score = nn.Sequential(
                nn.Linear(self.effective_drug_dim * 4, hidden),
                nn.LayerNorm(hidden),
                nn.GELU(),
                nn.Dropout(dropout_p),
                nn.Linear(hidden, 1),
            )
            self.atc1_repr_gate = nn.Sequential(
                nn.Linear(self.effective_drug_dim * 4, hidden),
                nn.LayerNorm(hidden),
                nn.GELU(),
                nn.Dropout(dropout_p),
                nn.Linear(hidden, self.effective_drug_dim),
            )
            gate_init = min(
                max(float(getattr(self.cfg.modules, 'atc1_repr_gate_init', 0.10)), 1e-4),
                1.0 - 1e-4,
            )
            nn.init.zeros_(self.atc1_repr_gate[-1].weight)
            nn.init.constant_(self.atc1_repr_gate[-1].bias, math.log(gate_init / (1.0 - gate_init)))
            print(
                f"  [ATC1-PR] Treatment-class patient adapter enabled: "
                f"context={self.atc1_repr_context}, alpha={self.atc1_repr_alpha}, "
                f"gate_init={gate_init}"
            )

        med_view_dim = int(getattr(self.patient_encoder, 'med_out_dim', self.effective_drug_dim))
        self.interaction_med_proj = (
            nn.Identity() if med_view_dim == self.effective_drug_dim
            else nn.Linear(med_view_dim, self.effective_drug_dim)
        )
        self.dcia = None
        if getattr(self.cfg.enabled, 'dcia', False):
            self.dcia = HACRecDrugConditionedInteractionAdapter(
                dim=self.effective_drug_dim,
                num_heads=max(1, int(self.cfg.modules.dcia_heads)),
                hidden_dim=max(4, int(self.cfg.modules.dcia_hidden)),
                dropout=float(self.cfg.modules.dcia_dropout),
                alpha=float(self.cfg.modules.dcia_alpha),
            )
        self.hdcia = None
        if getattr(self.cfg.enabled, 'hdcia', False):
            self.hdcia = HACRecHierarchicalDrugConditionedInteractionAdapter(
                input_dim=d_model,
                dim=self.effective_drug_dim,
                num_heads=max(1, int(self.cfg.modules.hdcia_heads)),
                hidden_dim=max(4, int(self.cfg.modules.hdcia_hidden)),
                dropout=float(self.cfg.modules.hdcia_dropout),
                alpha=float(self.cfg.modules.hdcia_alpha),
                visit_lambda=float(self.cfg.modules.hdcia_visit_lambda),
                topk_history=max(0, int(self.cfg.modules.hdcia_topk_history)),
                two_way=bool(getattr(self.cfg.modules, 'hdcia_2way', False)),
                hist_beta=float(getattr(self.cfg.modules, 'hdcia_hist_beta', 0.50)),
                hist_gate_init=float(getattr(self.cfg.modules, 'hdcia_hist_gate_init', 0.50)),
                hist_support_gate=bool(getattr(self.cfg.modules, 'hdcia_hist_support_gate', False)),
                hist_support_alpha=float(getattr(self.cfg.modules, 'hdcia_hist_support_alpha', 0.30)),
            )
        self.interaction_arb_gate = None
        if bool(getattr(self.cfg.modules, 'interaction_arbitration', False)):
            arb_features = str(getattr(self.cfg.modules, 'interaction_arb_features', 'delta_support'))
            arb_in = 4 + (4 if arb_features == 'delta_support' else 0)
            arb_hidden = max(4, int(getattr(self.cfg.modules, 'interaction_arb_hidden', 32)))
            arb_dropout = float(getattr(self.cfg.modules, 'interaction_arb_dropout', 0.10))
            self.interaction_arb_gate = nn.Sequential(
                nn.Linear(arb_in, arb_hidden),
                nn.LayerNorm(arb_hidden),
                nn.GELU(),
                nn.Dropout(arb_dropout),
                nn.Linear(arb_hidden, 1),
            )
            gate_init = min(max(float(getattr(self.cfg.modules, 'interaction_arb_gate_init', 0.50)), 1e-4), 1.0 - 1e-4)
            nn.init.zeros_(self.interaction_arb_gate[-1].weight)
            nn.init.constant_(self.interaction_arb_gate[-1].bias, math.log(gate_init / (1.0 - gate_init)))
        self.dcia_center_rho_logit = None
        self.hdcia_center_rho_logit = None
        if bool(getattr(self.cfg.modules, 'dcia_center_learnable_rho', False)):
            self.dcia_center_rho_logit = nn.Parameter(
                torch.tensor(self._rho_to_logit(
                    getattr(self.cfg.modules, 'dcia_center_rho_init', 1.0),
                    getattr(self.cfg.modules, 'dcia_center_rho_min', 0.50)),
                    dtype=torch.float32))
        if bool(getattr(self.cfg.modules, 'hdcia_center_learnable_rho', False)):
            self.hdcia_center_rho_logit = nn.Parameter(
                torch.tensor(self._rho_to_logit(
                    getattr(self.cfg.modules, 'hdcia_center_rho_init', 1.0),
                    getattr(self.cfg.modules, 'hdcia_center_rho_min', 0.50)),
                    dtype=torch.float32))

        # --- Module placeholders ---
        self.grouper = None
        self.drug_id2idx = {}
        self.predictor = None
        self._global_drug_embeds = None
        self.register_buffer('lrm_support_matrix', torch.empty(0), persistent=False)
        self.register_buffer('lrm_tail_prior', torch.empty(0), persistent=False)
        self.register_buffer('hist_support_atc1', torch.empty(0), persistent=False)
        self.register_buffer('hist_support_atc2', torch.empty(0), persistent=False)
        self.register_buffer('hist_support_atc3', torch.empty(0), persistent=False)
        # Runtime-only EMA; keep it out of buffers so SWA does not average it.
        self.lrm_pos_ema = None
        self._last_lrm_more_scale = None
        self._last_lrm_more_score = None
        self._last_lrm_more_label_scale = None
        self._last_lrm_more_label_score = None
        self._last_lrm_more_label_scale = None
        self._last_lrm_more_label_score = None

    def _get_padded_global_drug_embeds(self, device):
        """Return embeddings aligned with historical-med ids: 0 is padding."""
        if self._global_drug_embeds is None:
            return None
        embeds = self._global_drug_embeds.to(device)
        pad = torch.zeros(1, embeds.size(1), device=device, dtype=embeds.dtype)
        return torch.cat([pad, embeds], dim=0)

    def _get_padded_history_drug_embeds(self, device):
        """Return medication-history embeddings for the active encoding strategy."""
        if self._global_drug_embeds is None:
            return None
        embeds = self._global_drug_embeds.to(device)
        if self.cfg.modules.drug_emb_strategy == 'shared_projected':
            if self.drug_embed_proj is not None:
                embeds = self.drug_embed_proj(embeds)
        pad = torch.zeros(1, embeds.size(1), device=device, dtype=embeds.dtype)
        return torch.cat([pad, embeds], dim=0)

    def _build_interaction_views(self, enc_out, projected_patient, batch):
        """Build label-free patient views in the active drug embedding space."""
        clinical = [
            projected_patient,
            self.proj_to_pred(enc_out['last_hidden']),
            self.proj_to_pred(enc_out['mean_hidden']),
            self.proj_to_pred(enc_out['diag_global']),
            self.proj_to_pred(enc_out['proc_global']),
        ]
        med_seq = batch['med_seq']
        has_history_med = (med_seq > 0).flatten(1).any(dim=1)
        optional = []
        optional_mask = []
        for key in ('med_global', 'prev_med'):
            value = enc_out.get(key)
            if value is None:
                value = projected_patient.new_zeros(projected_patient.shape)
                valid = torch.zeros(projected_patient.size(0), device=projected_patient.device, dtype=torch.bool)
            else:
                value = self.interaction_med_proj(value)
                valid = has_history_med
            optional.append(value)
            optional_mask.append(valid)
        views = torch.stack(clinical + optional, dim=1)
        core_mask = torch.ones(
            projected_patient.size(0), len(clinical),
            device=projected_patient.device, dtype=torch.bool)
        view_mask = torch.cat([core_mask] + [mask.unsqueeze(1) for mask in optional_mask], dim=1)
        return views, view_mask

    def _apply_atc1_repr_adapter(self, projected_patient, enc_out, batch):
        """Use ATC-1 prototypes as treatment semantics to refine patient state."""
        metrics = {}
        if (
            not self.atc1_repr_adapter_enabled
            or self.predictor is None
            or getattr(self.predictor, '_global_drug_embeds', None) is None
            or not hasattr(self.predictor, '_l1_prototypes')
        ):
            return projected_patient, metrics

        device = projected_patient.device
        base = self.predictor._global_drug_embeds.to(device)
        atc1_proto = self.predictor._l1_prototypes(base).to(device=device, dtype=projected_patient.dtype)
        if self.atc1_repr_context == 'patient':
            views = projected_patient.unsqueeze(1)
            view_mask = torch.ones(projected_patient.size(0), 1, device=device, dtype=torch.bool)
        else:
            views, view_mask = self._build_interaction_views(enc_out, projected_patient, batch)

        q = self.atc1_repr_q(atc1_proto).unsqueeze(0).expand(projected_patient.size(0), -1, -1)
        k = self.atc1_repr_k(views)
        v = self.atc1_repr_v(views)
        scores = torch.einsum('bkd,bsd->bks', q, k) / math.sqrt(max(1, projected_patient.size(-1)))
        scores = scores.masked_fill(~view_mask.unsqueeze(1), -1e4)
        attn = torch.softmax(scores, dim=-1)
        atc1_contexts = torch.einsum('bks,bsd->bkd', attn, v)

        h = projected_patient.unsqueeze(1).expand_as(atc1_contexts)
        pair_feat = torch.cat([h, atc1_contexts, h * atc1_contexts, h - atc1_contexts], dim=-1)
        class_weight = torch.softmax(self.atc1_repr_score(pair_feat).squeeze(-1), dim=-1)
        context = torch.einsum('bk,bkd->bd', class_weight, atc1_contexts)

        gate_feat = torch.cat(
            [projected_patient, context, projected_patient * context, projected_patient - context],
            dim=-1,
        )
        gate = torch.sigmoid(self.atc1_repr_gate(gate_feat))
        enhanced = projected_patient + self.atc1_repr_alpha * gate * context

        with torch.no_grad():
            entropy = -(class_weight.clamp_min(1e-8) * class_weight.clamp_min(1e-8).log()).sum(dim=-1).mean()
            metrics = {
                'atc1_repr_gate_mean': gate.detach().mean(),
                'atc1_repr_context_norm': context.detach().norm(dim=-1).mean(),
                'atc1_repr_delta_norm': (enhanced - projected_patient).detach().norm(dim=-1).mean(),
                'atc1_repr_class_entropy': entropy.detach(),
                'atc1_repr_view_entropy': (
                    -(attn.clamp_min(1e-8) * attn.clamp_min(1e-8).log()).sum(dim=-1).mean()
                ).detach(),
            }
        return enhanced, metrics

    def _history_drug_counts(self, med_seq, device, visit_mask=None, recency_decay=None):
        """Convert 1-based historical medication ids into [B, N] counts."""
        ids = med_seq.to(device)
        valid = (ids > 0) & (ids <= self.num_drugs)
        indices = (ids - 1).clamp(min=0, max=max(self.num_drugs - 1, 0)).flatten(1)
        values = valid.to(dtype=torch.float32)
        if recency_decay is not None:
            batch_size, num_visits = ids.shape[:2]
            if visit_mask is None:
                vm = torch.ones(batch_size, num_visits, device=device, dtype=torch.bool)
            else:
                vm = visit_mask.to(device=device, dtype=torch.bool)
            lengths = vm.sum(dim=1).clamp(min=1)
            current_idx = lengths - 1
            positions = torch.arange(num_visits, device=device).unsqueeze(0).expand(batch_size, -1)
            age = (current_idx.unsqueeze(1) - positions).clamp(min=0).to(torch.float32)
            weights = torch.exp(-float(recency_decay) * age)
            weights = weights * vm.to(weights)
            values = values * weights.unsqueeze(-1)
        values = values.flatten(1)
        history = torch.zeros(ids.size(0), self.num_drugs, device=device, dtype=torch.float32)
        history.scatter_add_(1, indices, values)
        return history

    def _history_support_features(self, med_seq, device, visit_mask=None):
        """Build [B, N, 4] same-drug/ATC history support for H-DCIA gating."""
        mode = getattr(self.cfg.modules, 'hdcia_hist_support_mode', 'binary')
        cap = max(1e-6, float(getattr(self.cfg.modules, 'hdcia_hist_support_cap', 3.0)))
        decay = float(getattr(self.cfg.modules, 'hdcia_hist_recency_decay', 0.30))
        counts = self._history_drug_counts(
            med_seq, device, visit_mask=visit_mask,
            recency_decay=decay if mode == 'recency' else None)
        if mode in ('clipped_freq', 'recency'):
            same_drug = counts.clamp(max=cap) / cap

            def atc_support(matrix):
                if matrix.numel() != self.num_drugs * self.num_drugs:
                    return torch.zeros_like(same_drug)
                vals = counts @ matrix.to(device=device, dtype=counts.dtype)
                return vals.clamp(max=cap) / cap
        else:
            same_drug = (counts > 0).to(dtype=torch.float32)

            def atc_support(matrix):
                if matrix.numel() != self.num_drugs * self.num_drugs:
                    return torch.zeros_like(same_drug)
                vals = counts @ matrix.to(device=device, dtype=counts.dtype)
                return (vals > 0).to(dtype=torch.float32)

        same_atc1 = atc_support(self.hist_support_atc1)
        same_atc2 = atc_support(self.hist_support_atc2)
        same_atc3 = atc_support(self.hist_support_atc3)
        return torch.stack([same_drug, same_atc1, same_atc2, same_atc3], dim=-1)

    @staticmethod
    def _rho_to_logit(rho, rho_min):
        rho_min = min(max(float(rho_min), 0.0), 1.0 - 1e-4)
        rho = min(max(float(rho), rho_min + 1e-4), 1.0 - 1e-4)
        scaled = (rho - rho_min) / max(1.0 - rho_min, 1e-6)
        scaled = min(max(scaled, 1e-4), 1.0 - 1e-4)
        return math.log(scaled / (1.0 - scaled))

    def _center_rho(self, adapter_name, device, dtype):
        if adapter_name == 'dcia':
            if self.dcia_center_rho_logit is not None:
                rho_min = min(max(float(getattr(self.cfg.modules, 'dcia_center_rho_min', 0.50)), 0.0), 1.0)
                return rho_min + (1.0 - rho_min) * torch.sigmoid(
                    self.dcia_center_rho_logit.to(device=device, dtype=dtype))
            return torch.tensor(
                min(max(float(getattr(self.cfg.modules, 'dcia_center_rho', 1.0)), 0.0), 1.0),
                device=device, dtype=dtype)
        if self.hdcia_center_rho_logit is not None:
            rho_min = min(max(float(getattr(self.cfg.modules, 'hdcia_center_rho_min', 0.50)), 0.0), 1.0)
            return rho_min + (1.0 - rho_min) * torch.sigmoid(
                self.hdcia_center_rho_logit.to(device=device, dtype=dtype))
        return torch.tensor(
            min(max(float(getattr(self.cfg.modules, 'hdcia_center_rho', 1.0)), 0.0), 1.0),
            device=device, dtype=dtype)

    def _center_adapter_delta(self, delta, scope, adapter_name='dcia'):
        """Partially center residual logits over a drug scope for each patient."""
        mask = self._sim_scope_mask(delta.device, scope).to(delta).view(1, -1)
        denom = mask.sum(dim=1, keepdim=True).clamp(min=1.0)
        mean = (delta * mask).sum(dim=1, keepdim=True) / denom
        rho = self._center_rho(adapter_name, delta.device, delta.dtype)
        return (delta - rho * mean) * mask, rho

    def _arbitrate_interaction_deltas(self, base_logits, dcia_delta, hdcia_delta, history_support=None):
        """Fuse DCIA and H-DCIA residuals with a candidate-wise gate."""
        if self.interaction_arb_gate is None:
            return dcia_delta + hdcia_delta, {}
        diff = hdcia_delta - dcia_delta
        inputs = [
            dcia_delta.unsqueeze(-1),
            hdcia_delta.unsqueeze(-1),
            diff.unsqueeze(-1),
            base_logits.detach().unsqueeze(-1),
        ]
        if getattr(self.cfg.modules, 'interaction_arb_features', 'delta_support') == 'delta_support':
            if history_support is None:
                support = torch.zeros(
                    dcia_delta.size(0), dcia_delta.size(1), 4,
                    device=dcia_delta.device, dtype=dcia_delta.dtype)
            else:
                support = history_support.to(device=dcia_delta.device, dtype=dcia_delta.dtype)
            inputs.append(support)
        gate_input = torch.cat(inputs, dim=-1)
        gate = torch.sigmoid(self.interaction_arb_gate(gate_input)).squeeze(-1)
        scope = getattr(self.cfg.modules, 'interaction_arb_scope', 'all')
        mask = self._sim_scope_mask(dcia_delta.device, scope).to(dcia_delta).view(1, -1)
        gate = gate * mask + 0.5 * (1.0 - mask)
        mode = getattr(self.cfg.modules, 'interaction_arb_mode', 'residual_scale')
        alpha = float(getattr(self.cfg.modules, 'interaction_arb_alpha', 0.20))
        if mode == 'convex':
            fused = (1.0 - gate) * dcia_delta + gate * hdcia_delta
        else:
            w_dcia = 1.0 + alpha * (0.5 - gate)
            w_hdcia = 1.0 + alpha * (gate - 0.5)
            fused = w_dcia * dcia_delta + w_hdcia * hdcia_delta
        metrics = {
            'interaction_arb_gate_mean': gate.detach().mean(),
            'interaction_arb_gate_std': gate.detach().std(unbiased=False),
            'interaction_arb_hdcia_weight_mean': gate.detach().mean(),
            'interaction_arb_delta_abs': fused.detach().abs().mean(),
        }
        return fused, metrics

    def _setup_history_support_matrices(self, drug_id_list):
        """Cache same-ATC prefix matrices for candidate-level history features."""
        def prefix(code, level):
            text = str(code or '')
            if level == 1:
                return text[:1]
            if level == 2:
                return text[:3]
            return text[:4]

        mats = []
        for level in (1, 2, 3):
            mat = torch.zeros(self.num_drugs, self.num_drugs, dtype=torch.float32)
            prefixes = [prefix(code, level) for code in drug_id_list]
            for i, pi in enumerate(prefixes[:self.num_drugs]):
                if not pi:
                    continue
                for j, pj in enumerate(prefixes[:self.num_drugs]):
                    if pi == pj:
                        mat[i, j] = 1.0
            mats.append(mat)
        self.hist_support_atc1 = mats[0]
        self.hist_support_atc2 = mats[1]
        self.hist_support_atc3 = mats[2]

    def setup_grouper(self, drug_id_list, drug_group_map, freq_map=None, total_visits=None):
        """Initialize train-frequency groups used by MORE/LIRA"""
        self.drug_id2idx = {did: idx for idx, did in enumerate(drug_id_list)}
        self._setup_history_support_matrices(drug_id_list)
        grouper = HACRecDrugFrequencyGrouper()
        gmap = {'G_Head': 0, 'G_Middle': 1, 'G_Tail': 2}
        for atc, gn in drug_group_map.items():
            grouper.atc2group[atc] = gmap.get(gn, 1)
        grouper.idx2group = {}
        grouper.group2idxs = {0: set(), 1: set(), 2: set()}
        for atc, idx in self.drug_id2idx.items():
            g = grouper.atc2group.get(atc, 1)
            grouper.idx2group[idx] = g
            grouper.group2idxs[g].add(idx)
        self.grouper = grouper
        # [Bug Fix] 保存 drug_group_map 和 freq_map 到 self
        self.drug_group_map = drug_group_map
        self.drug_freq_map = freq_map or {}
        self.total_train_visits = total_visits



    def setup_lrm_priors(self, support_matrix=None, tail_prior=None):
        """Attach train-only priors used by the LIRA-Med positive reliability loss."""
        if support_matrix is not None:
            support = torch.as_tensor(support_matrix, dtype=torch.float32)
            if support.ndim == 2 and support.shape[0] == self.num_drugs and support.shape[1] == self.num_drugs:
                self.lrm_support_matrix = support
                print(f"  [LIRA-Med] support prior loaded: {tuple(support.shape)}")
        if tail_prior is not None:
            tail = torch.as_tensor(tail_prior, dtype=torch.float32).view(-1)
            if tail.numel() == self.num_drugs:
                self.lrm_tail_prior = tail
                print(f"  [LIRA-Med] tail prior loaded: min={float(tail.min()):.3f}, max={float(tail.max()):.3f}")
                if self.predictor is not None and hasattr(
                        self.predictor, 'set_router_tail_prior'):
                    self.predictor.set_router_tail_prior(tail)

    def _normalize_lrm_support(self, support, mask=None):
        mode = getattr(self.cfg.modules, 'lrm_support_norm', 'patient_max')
        if mode == 'sqrt':
            return support.clamp(min=0.0).sqrt()
        if mode == 'patient_max':
            denom_source = support if mask is None else support.masked_fill(~mask, 0.0)
            denom = denom_source.max(dim=1, keepdim=True).values.clamp(min=1e-8)
            return support / denom
        if mode == 'rank':
            out = torch.zeros_like(support)
            for i in range(support.size(0)):
                valid = torch.ones_like(support[i], dtype=torch.bool) if mask is None else mask[i]
                idx = torch.nonzero(valid, as_tuple=False).view(-1)
                if idx.numel() == 0:
                    continue
                vals = support[i, idx]
                order = torch.argsort(vals)
                ranks = torch.zeros_like(vals)
                if idx.numel() > 1:
                    ranks[order] = torch.linspace(0.0, 1.0, idx.numel(), device=support.device, dtype=support.dtype)
                else:
                    ranks[order] = 1.0
                out[i, idx] = ranks
            return out
        return support

    def _compute_lrm_support_all(self, pos_mask, device, dtype):
        """Top-M mean support between every drug and current observed positives."""
        if self.lrm_support_matrix.numel() == 0:
            return torch.zeros(pos_mask.shape, device=device, dtype=dtype)
        matrix = self.lrm_support_matrix.to(device=device, dtype=dtype)
        topm = max(int(getattr(self.cfg.modules, 'lrm_support_topm', 3)), 1)
        support = torch.zeros(pos_mask.shape, device=device, dtype=dtype)
        for i in range(pos_mask.size(0)):
            idx = torch.nonzero(pos_mask[i], as_tuple=False).view(-1)
            n_pos = idx.numel()
            if n_pos == 0:
                continue
            sub = matrix.index_select(1, idx).clone()
            if n_pos > 1:
                sub[idx, torch.arange(n_pos, device=device)] = 0.0
            k = min(topm, max(n_pos - 1, 1))
            support[i] = torch.topk(sub, k=k, dim=1).values.mean(dim=1)
        return self._normalize_lrm_support(support)

    @torch.no_grad()
    def _update_lrm_pos_ema(self, logits, targets):
        if not getattr(self.cfg.enabled, 'lrm', False) or not self.training:
            return
        pos_mask = targets.float() > 0.5
        if pos_mask.sum() <= 0:
            return
        device = logits.device
        dtype = logits.dtype
        if self.lrm_pos_ema is None or self.lrm_pos_ema.numel() != self.num_drugs:
            self.lrm_pos_ema = torch.full((self.num_drugs,), 0.5, device=device, dtype=dtype)
        else:
            self.lrm_pos_ema = self.lrm_pos_ema.to(device=device, dtype=dtype)
        prob = torch.sigmoid(logits.detach().float()).to(dtype)
        counts = pos_mask.float().sum(dim=0)
        observed = counts > 0
        if observed.sum() <= 0:
            return
        batch_mean = (prob * pos_mask.float()).sum(dim=0) / counts.clamp(min=1.0)
        momentum = min(max(float(getattr(self.cfg.modules, 'lrm_ema', 0.95)), 0.0), 0.999)
        ema = self.lrm_pos_ema
        ema[observed] = ema[observed] * momentum + batch_mean[observed] * (1.0 - momentum)
        self.lrm_pos_ema = ema.detach()

    def setup_module4(self, drug_to_atc, tail_drug_ids, ddi_matrix=None,
                      drug_ids=None, global_drug_embeds=None):
        """Register external 400d drug embeddings for the fixed shared_projected path."""
        if global_drug_embeds is not None:
            self._global_drug_embeds = global_drug_embeds.to(next(self.parameters()).device)

    def _setup_frequency_diagnostic_indices(self):
        """Build train-frequency groups used only by router diagnostics."""
        if not hasattr(self, 'drug_group_map') or not self.drug_group_map:
            return
        self._head_indices = []
        self._tail_indices = []
        self._middle_indices = []
        self._real_tail_indices = []
        for i, did in enumerate(self.drug_id2idx.keys()):
            gid = self.drug_group_map.get(did, 'G_Middle')
            if gid == 'G_Head':
                self._head_indices.append(i)
            else:
                self._tail_indices.append(i)
                if gid == 'G_Tail':
                    self._real_tail_indices.append(i)
                else:
                    self._middle_indices.append(i)
        print(f"[HAC-Rec Router] Frequency diagnostics: Head={len(self._head_indices)}, "
              f"Middle={len(self._middle_indices)}, TailOnly={len(self._real_tail_indices)}, "
              f"NonHead={len(self._tail_indices)}")

    def _compute_class_priors(self):
        """Return raw per-drug visit priors aligned with self.drug_id2idx."""
        if not hasattr(self, 'drug_group_map') or not self.drug_group_map:
            return None

        if hasattr(self, '_l3_counts_for_priors') and self._l3_counts_for_priors is not None:
            total_base = (self.total_train_visits if hasattr(self, 'total_train_visits') and self.total_train_visits
                          else max(float(np.sum(self._l3_counts_for_priors)), 1.0))
            class_priors = [float(x) / total_base for x in self._l3_counts_for_priors]
        elif hasattr(self, 'drug_freq_map') and self.drug_freq_map:
            total_base = (self.total_train_visits if hasattr(self, 'total_train_visits') and self.total_train_visits
                          else max(sum(self.drug_freq_map.values()), 1))
            class_priors = []
            for did in self.drug_id2idx.keys():
                freq = self.drug_freq_map.get(did, 1)
                class_priors.append(freq / total_base)
        else:
            total = len(self.drug_group_map)
            counts = {'G_Head': 0, 'G_Middle': 0, 'G_Tail': 0}
            for gid in self.drug_group_map.values():
                counts[gid] = counts.get(gid, 0) + 1
            class_priors = []
            for did in self.drug_id2idx.keys():
                gid = self.drug_group_map.get(did, 'G_Middle')
                class_priors.append(counts.get(gid, 1) / total)

        return torch.tensor(class_priors, dtype=torch.float32).clamp(
            min=1e-6, max=1.0 - 1e-6)

    def _setup_pi_priors(self):
        """Register raw class priors for MORE, independent from logit adjustment."""
        if self.predictor is None:
            return None
        safe_priors = self._compute_class_priors()
        if safe_priors is None:
            return None
        if hasattr(self.predictor, 'pi_priors'):
            delattr(self.predictor, 'pi_priors')
        self.predictor.register_buffer('pi_priors', safe_priors)
        print(f"  [MORE] pi_priors registered for {safe_priors.numel()} drugs "
              f"(min={safe_priors.min().item():.6g}, max={safe_priors.max().item():.6g})")
        return safe_priors

    def _sim_scope_mask(self, device, scope=None):
        """Return a drug mask for a named similar-patient scope."""
        scope = scope or 'non_head'
        if self.grouper is None or scope == 'all':
            return torch.ones(self.num_drugs, device=device, dtype=torch.float32)
        if scope == 'tail':
            vals = [self.grouper.idx2group.get(i, 1) == 2 for i in range(self.num_drugs)]
        else:
            vals = [self.grouper.idx2group.get(i, 1) != 0 for i in range(self.num_drugs)]
        return torch.tensor(vals, device=device, dtype=torch.float32)

    def _compute_lrm_bce_loss(self, logits, targets, bce, epoch):
        """Fold D2 Label-wise Reliability Manager into the main L3 BCE.

        This returns a weighted BCE instead of an independent LIRA-Med auxiliary
        loss. The scalar ``lrm_lambda`` becomes an interpolation strength:

            final_weight = 1 + lambda_eff * (lrm_weight - 1)

        so lambda_eff=0 is exactly the vanilla BCE and lambda_eff=1 applies
        the full reliability weighting.
        """
        device = logits.device
        zero = logits.sum() * 0.0
        base_bce = bce.mean()
        if (not getattr(self.cfg.enabled, 'lrm', False)) or not self.training:
            return base_bce, {}
        warmup = int(getattr(self.cfg.modules, 'lrm_warmup_epochs', 0))
        if epoch < warmup:
            return base_bce, {'lrm_active': 0.0, 'lrm_lambda_eff': 0.0}
        lam = float(getattr(self.cfg.modules, 'lrm_lambda', 0.0))
        ramp_epochs = int(getattr(self.cfg.modules, 'lrm_ramp_epochs', 0))
        if ramp_epochs > 0:
            ramp = min(1.0, max(0.0, (epoch - warmup + 1) / max(ramp_epochs, 1)))
        else:
            ramp = 1.0
        lam_eff = lam * ramp
        if lam_eff <= 0 and not bool(getattr(self.cfg.modules, 'more_lrm_guidance', False)):
            return base_bce, {'lrm_active': 0.0, 'lrm_lambda_eff': 0.0}

        scope = getattr(self.cfg.modules, 'lrm_scope', 'all')
        scope_mask = self._sim_scope_mask(device, scope).bool().view(1, -1)
        pos_mask = (targets.float() > 0.5) & scope_mask
        pos_count = pos_mask.sum(dim=1)
        active = pos_count > 0
        if active.sum() == 0:
            return base_bce, {
                'lrm_active': 0.0,
                'lrm_raw_loss': float(base_bce.detach().cpu()),
                'lrm_bce_base_loss': float(base_bce.detach().cpu()),
                'lrm_bce_weighted_loss': float(base_bce.detach().cpu()),
                'lrm_lambda_eff': float(lam_eff),
            }
        pos_float = pos_mask.float()
        pos_count_f = pos_count.clamp(min=1).view(-1, 1).float()
        pos_mean = (bce * pos_float).sum(dim=1, keepdim=True) / pos_count_f
        pos_var = (((bce - pos_mean).pow(2) * pos_float).sum(dim=1, keepdim=True) / pos_count_f).clamp(min=1e-6)
        zbce = (bce - pos_mean) / pos_var.sqrt()

        support_all = self._compute_lrm_support_all(pos_mask, device, bce.dtype)
        support = support_all * pos_float
        tail_prior = torch.zeros_like(bce)
        if self.lrm_tail_prior.numel() == self.num_drugs:
            tail_prior = self.lrm_tail_prior.to(device=device, dtype=bce.dtype).view(1, -1).expand_as(bce)
        tail_gate = getattr(self.cfg.modules, 'lrm_tail_gate', 'support_product')
        support_thr = float(getattr(self.cfg.modules, 'lrm_support_threshold', 0.25))
        if tail_gate == 'support_product':
            tail_term = tail_prior * support
        elif tail_gate == 'support_threshold':
            tail_term = tail_prior * (support >= support_thr).float()
        else:
            tail_term = tail_prior

        ema_prob = torch.full((self.num_drugs,), 0.5, device=device, dtype=bce.dtype)
        if self.lrm_pos_ema is not None and self.lrm_pos_ema.numel() == self.num_drugs:
            ema_prob = self.lrm_pos_ema.to(device=device, dtype=bce.dtype)
        ema_prob = ema_prob.view(1, -1).expand_as(bce)

        a = float(getattr(self.cfg.modules, 'lrm_a_ema', 0.5))
        b = float(getattr(self.cfg.modules, 'lrm_b_zbce', 1.0))
        c = float(getattr(self.cfg.modules, 'lrm_c_support', 1.0))
        d = float(getattr(self.cfg.modules, 'lrm_d_tail', 0.05))
        reliability_logit = a * ema_prob - b * zbce + c * support + d * tail_term
        reliability = torch.sigmoid(reliability_logit).clamp(0.0, 1.0)

        more_guidance_active = torch.tensor(0.0, device=device)
        more_score_mean = torch.tensor(0.0, device=device)
        more_scale_mean = torch.tensor(1.0, device=device)
        if bool(getattr(self.cfg.modules, 'more_lrm_guidance', False)):
            more_scope = getattr(self.cfg.modules, 'more_lrm_scope', 'non_head')
            more_scope_mask = self._sim_scope_mask(device, more_scope).bool().view(1, -1)
            more_pos_mask = (targets.float() > 0.5) & more_scope_mask
            uncertainty = (1.0 - reliability).clamp(0.0, 1.0)
            signal_mode = getattr(self.cfg.modules, 'more_lrm_signal', 'uncertainty_support_tail')
            if signal_mode == 'uncertainty':
                more_signal = uncertainty
            elif signal_mode == 'uncertainty_support':
                more_signal = uncertainty * support_all.clamp(min=0.0)
            else:
                more_signal = uncertainty * support_all.clamp(min=0.0) * tail_prior.clamp(min=0.0)

            more_pos_float = more_pos_mask.float()
            more_count = more_pos_float.sum(dim=1)
            more_score = (more_signal * more_pos_float).sum(dim=1) / more_count.clamp(min=1.0)
            more_score = torch.where(more_count > 0, more_score, torch.zeros_like(more_score))
            if bool(getattr(self.cfg.modules, 'more_lrm_detach', True)):
                more_score = more_score.detach()
            beta = max(float(getattr(self.cfg.modules, 'more_lrm_beta', 0.0)), 0.0)
            max_scale = max(float(getattr(self.cfg.modules, 'more_lrm_max_scale', 2.0)), 1.0)
            more_scale = (1.0 + beta * more_score).clamp(min=1.0, max=max_scale)
            more_label_score = more_signal * more_pos_float
            if bool(getattr(self.cfg.modules, 'more_lrm_detach', True)):
                more_label_score = more_label_score.detach()
            more_label_scale = (1.0 + beta * more_label_score).clamp(min=1.0, max=max_scale)
            more_label_scale = torch.where(
                more_pos_mask,
                more_label_scale,
                torch.ones_like(more_label_scale))
            self._last_lrm_more_score = more_score
            self._last_lrm_more_scale = more_scale
            self._last_lrm_more_label_score = more_label_score
            self._last_lrm_more_label_scale = more_label_scale
            more_guidance_active = (more_count > 0).float().mean()
            more_score_mean = more_score.mean()
            more_scale_mean = more_scale.mean()

        weak_floor = min(max(float(getattr(self.cfg.modules, 'lrm_weak_floor', 0.55)), 0.0), 1.0)
        amb_floor = min(max(float(getattr(self.cfg.modules, 'lrm_amb_floor', 0.25)), 0.0), 1.0)
        min_weight = min(max(float(getattr(self.cfg.modules, 'lrm_pos_min_weight', 0.10)), 0.0), 1.0)
        weak_mask = pos_mask & (zbce > 0.0) & (support >= support_thr)
        amb_mask = pos_mask & (zbce > 0.0) & (support < support_thr)
        pos_weights = reliability
        pos_weights = torch.where(weak_mask, torch.maximum(pos_weights, torch.full_like(pos_weights, weak_floor)), pos_weights)
        pos_weights = torch.where(amb_mask, torch.maximum(pos_weights, torch.full_like(pos_weights, amb_floor)), pos_weights)
        pos_weights = pos_weights.clamp(min=min_weight, max=1.0) * pos_float

        pos_mode = getattr(self.cfg.modules, 'lrm_pos_mode', 'normalized')
        if pos_mode == 'normalized':
            pos_mean_w = pos_weights.sum(dim=1, keepdim=True) / pos_count_f
            pos_weights_for_loss = pos_weights / pos_mean_w.clamp(min=1e-8)
            pos_weights_for_loss = pos_weights_for_loss * pos_float
        else:
            pos_weights_for_loss = pos_weights

        lrm_weight = torch.ones_like(bce)
        lrm_weight = torch.where(pos_mask, pos_weights_for_loss, lrm_weight)
        pos_sample_loss = (pos_weights_for_loss * bce).sum(dim=1) / pos_count_f.view(-1).clamp(min=1.0)
        pos_raw = pos_sample_loss[active].mean()

        neg_raw = zero
        hn_ratio = torch.tensor(0.0, device=device)
        amb_neg_ratio = torch.tensor(0.0, device=device)
        neg_weight_mean = torch.tensor(0.0, device=device)
        neg_alpha = max(float(getattr(self.cfg.modules, 'lrm_neg_alpha', 0.05)), 0.0)
        if bool(getattr(self.cfg.modules, 'lrm_neg_reliability', False)):
            prob = torch.sigmoid(logits.float()).to(bce.dtype)
            neg_mask = (targets.float() <= 0.5) & scope_mask
            neg_select = torch.zeros_like(neg_mask)
            q = min(max(float(getattr(self.cfg.modules, 'lrm_neg_prob_quantile', 0.90)), 0.0), 1.0)
            topk = int(getattr(self.cfg.modules, 'lrm_neg_topk', 8))
            for i in range(logits.size(0)):
                idx = torch.nonzero(neg_mask[i], as_tuple=False).view(-1)
                if idx.numel() == 0:
                    continue
                p = prob[i, idx]
                if q > 0:
                    kth = max(1, int(math.ceil(float(idx.numel()) * (1.0 - q))))
                    thr = torch.topk(p, k=kth, largest=True).values.min()
                    local = p >= thr
                else:
                    local = torch.ones_like(p, dtype=torch.bool)
                cand = idx[local]
                if topk > 0 and cand.numel() > topk:
                    _, order = torch.topk(prob[i, cand], k=topk, largest=True)
                    cand = cand[order]
                if cand.numel() > 0:
                    neg_select[i, cand] = True

            neg_count = neg_select.sum(dim=1)
            neg_active = neg_count > 0
            if neg_active.sum() > 0:
                low_thr = float(getattr(self.cfg.modules, 'lrm_neg_support_low', 0.10))
                high_thr = float(getattr(self.cfg.modules, 'lrm_neg_support_high', 0.35))
                hn_mask = neg_select & (support_all <= low_thr)
                amb_neg_mask = neg_select & (support_all >= high_thr)
                hn_boost = max(float(getattr(self.cfg.modules, 'lrm_hn_boost', 0.10)), 0.0)
                amb_down = min(max(float(getattr(self.cfg.modules, 'lrm_amb_neg_down', 0.10)), 0.0), 0.95)
                neg_weights = torch.ones_like(bce)
                neg_weights = torch.where(hn_mask, neg_weights + hn_boost, neg_weights)
                neg_weights = torch.where(amb_neg_mask, neg_weights * (1.0 - amb_down), neg_weights)
                neg_weights = neg_weights * neg_select.float()
                neg_sample_loss = (neg_weights * bce).sum(dim=1) / neg_count.clamp(min=1).float()
                neg_raw = neg_sample_loss[neg_active].mean()
                neg_interp = 1.0 + neg_alpha * (neg_weights - 1.0)
                lrm_weight = torch.where(neg_select, neg_interp, lrm_weight)
                denom = neg_select.float().sum().clamp(min=1.0)
                hn_ratio = hn_mask.float().sum() / denom
                amb_neg_ratio = amb_neg_mask.float().sum() / denom
                neg_weight_mean = neg_weights[neg_select].mean() if neg_select.sum() > 0 else torch.tensor(0.0, device=device)

        final_weight = 1.0 + lam_eff * (lrm_weight - 1.0)
        weighted_bce = (final_weight * bce).sum() / final_weight.sum().clamp(min=1.0)
        raw = pos_raw + neg_alpha * neg_raw
        pos_weight_values = pos_weights[pos_mask]
        weak_ratio = weak_mask.float().sum() / pos_float.sum().clamp(min=1.0)
        amb_ratio = amb_mask.float().sum() / pos_float.sum().clamp(min=1.0)
        return weighted_bce, {
            'lrm_active': float(active.float().mean().detach().cpu()),
            'lrm_raw_loss': float(weighted_bce.detach().cpu()),
            'lrm_aux_equivalent_raw_loss': float(raw.detach().cpu()),
            'lrm_bce_base_loss': float(base_bce.detach().cpu()),
            'lrm_bce_weighted_loss': float(weighted_bce.detach().cpu()),
            'lrm_final_weight_mean': float(final_weight.mean().detach().cpu()),
            'lrm_final_weight_std': float(final_weight.std(unbiased=False).detach().cpu()),
            'lrm_pos_raw_loss': float(pos_raw.detach().cpu()),
            'lrm_neg_raw_loss': float(neg_raw.detach().cpu()) if torch.is_tensor(neg_raw) else float(neg_raw),
            'lrm_lambda_eff': float(lam_eff),
            'lrm_weight_mean': float(pos_weight_values.mean().detach().cpu()) if pos_weight_values.numel() else 0.0,
            'lrm_weight_min': float(pos_weight_values.min().detach().cpu()) if pos_weight_values.numel() else 0.0,
            'lrm_weak_ratio': float(weak_ratio.detach().cpu()),
            'lrm_amb_ratio': float(amb_ratio.detach().cpu()),
            'lrm_hn_ratio': float(hn_ratio.detach().cpu()),
            'lrm_amb_neg_ratio': float(amb_neg_ratio.detach().cpu()),
            'lrm_neg_weight_mean': float(neg_weight_mean.detach().cpu()),
            'lrm_support_mean': float(support[pos_mask].mean().detach().cpu()) if pos_mask.sum() > 0 else 0.0,
            'lrm_reliability_mean': float(reliability[pos_mask].mean().detach().cpu()) if pos_mask.sum() > 0 else 0.0,
            'lrm_more_guidance_active': float(more_guidance_active.detach().cpu()),
            'lrm_more_score_mean': float(more_score_mean.detach().cpu()),
            'lrm_more_scale_mean': float(more_scale_mean.detach().cpu()),
        }

    def _setup_logit_adjustment(self):
        """[思路二: Logit Adjustment] 基于训练集药物频次计算先验概率并注入预测器

        Logit Adjustment (ICLR 2021) — 多标签长尾修正:
            adjusted_logits = logits - tau * log_pi
        其中 log_pi = log(pi / (1-pi)) - mean(log(pi / (1-pi)))
        使用对数赔率 (Log-odds) + 均值中心化 (Mean Centering)，
        防止多标签稀疏性导致全局 Logit 正向偏移引发假阳性爆炸。
        """
        if not hasattr(self, 'drug_group_map') or not self.drug_group_map:
            return

        # Use the exact train Dataset counts attached by setup_module5. This
        # avoids any dependency on validation/test prescriptions and keeps the
        # numerator and denominator in the same patient split.
        class_priors = self._compute_class_priors()
        if class_priors is None:
            return

        # 注入 predictor（覆盖 __init__ 中 class_priors=None 的设置）
        if self.predictor is not None:
            self.predictor.logit_adjustment = True
            self.predictor.logit_adjustment_tau = self.cfg.modules.logit_adjustment_tau
            # Keep LA prior independent from MORE pi_priors; this restores
            # the pre-Exp12 LA behavior based on drug_freq_map/group fallback.
            safe_priors = torch.as_tensor(class_priors, dtype=torch.float32).clamp(
                min=1e-6, max=1.0 - 1e-6)

            # 1. 计算对数赔率 Log-odds (适用于 BCE Sigmoid 多标签任务)
            log_odds = safe_priors / (1.0 - safe_priors + 1e-8)
            log_pi = torch.log(log_odds.clamp(min=1e-8))

            # 2. 均值中心化 (Mean Centering)
            # 极其重要：防止多标签稀疏性导致全局 Logit 发生巨大正向偏移引发假阳性爆炸
            log_pi = log_pi - log_pi.mean()
            if hasattr(self.predictor, 'log_pi') and isinstance(self.predictor.log_pi, torch.Tensor):
                # 已存在 buffer，直接覆盖值
                self.predictor.log_pi.copy_(log_pi)
            else:
                # 删除 __init__ 中的 None 占位符，再注册为 buffer
                if hasattr(self.predictor, 'log_pi'):
                    delattr(self.predictor, 'log_pi')
                self.predictor.register_buffer('log_pi', log_pi)
            # [思路三: MORE] 额外注册 pi_priors 用于 MORE Discrepancy Loss 计算
            # 与 log_pi 不同：pi_priors 是原始概率值 (未经log变换)
            print(f"[HAC-Rec 思路二] Logit Adjustment 已启用 (τ={self.cfg.modules.logit_adjustment_tau})")

    def setup_module5(self, atc3_classes, atc1_classes=None, l1_counts=None,
                      atc2_classes=None, l2_counts=None, l3_counts=None):
        """Initialize tri-tower predictor"""
        if not self.cfg.enabled.pred:
            return
        self._l1_counts_for_priors = None if l1_counts is None else np.asarray(l1_counts, dtype=np.float64)
        self._l2_counts_for_priors = None if l2_counts is None else np.asarray(l2_counts, dtype=np.float64)
        self._l3_counts_for_priors = None if l3_counts is None else np.asarray(l3_counts, dtype=np.float64)

        # Frequency groups are diagnostics/priors only; they no longer select experts.
        self._setup_frequency_diagnostic_indices()

        self.predictor = HACRecTriTowerPredictor(
            input_dim=self.proj_to_pred.out_features,
            atc3_classes=atc3_classes,
            atc1_classes=atc1_classes,
            l1_class_counts=l1_counts,
            gamma_atc1=self.cfg.modules.pred_gamma_l1,
            atc2_classes=atc2_classes,
            l2_class_counts=l2_counts,
            beta_atc2=self.cfg.modules.pred_beta_l2,
            l3_class_counts=l3_counts,
            delta_atc3=self.cfg.modules.pred_delta_l3,
            use_multi_expert=self.cfg.enabled.multi_expert,
            head_indices=getattr(self, '_head_indices', None),
            tail_indices=getattr(self, '_tail_indices', None),
            tail_only_indices=getattr(self, '_real_tail_indices', None),
            expert_fusion=self.cfg.modules.expert_fusion,
            logit_adjustment=self.cfg.enabled.logit_adjustment,
            logit_adjustment_tau=self.cfg.modules.logit_adjustment_tau,
            class_priors=None,  # 将在 _setup_logit_adjustment 中设置
            l1_compress_dim=self.cfg.modules.l1_compress_dim,
            dropout=self.cfg.model.dropout,
        ).to(next(self.parameters()).device)

        if self.lrm_tail_prior.numel() == self.num_drugs \
                and hasattr(self.predictor, 'set_router_tail_prior'):
            self.predictor.set_router_tail_prior(self.lrm_tail_prior)

        # [思路二: Logit Adjustment] 注入先验概率
        if self.cfg.enabled.more:
            self._setup_pi_priors()

        if self.cfg.enabled.logit_adjustment:
            self._setup_logit_adjustment()

        if self._global_drug_embeds is not None:
            # [Feature Slimming] 投影全局药物嵌入到目标维度，并确保设备一致
            embeds_to_set = self._global_drug_embeds.to(next(self.parameters()).device)
            if self.drug_embed_proj is not None:
                embeds_to_set = self.drug_embed_proj(embeds_to_set)
            self.predictor.set_global_drug_embeds(embeds_to_set)
            if hasattr(self.predictor, 'set_original_drug_embeds'):
                self.predictor.set_original_drug_embeds(self._global_drug_embeds)
            n = self.predictor._global_drug_embeds.numel()
            print(f"  [Knowledge] trainable drug embeddings: {n:,} params")

    def forward(self, batch: Dict, return_all_losses=True,
                epoch=0, total_epochs=100) -> Dict:
        device = next(self.parameters()).device
        self._last_lrm_more_scale = None
        self._last_lrm_more_score = None
        B = batch['batch_size'] if isinstance(batch['batch_size'], int) \
            else batch['batch_size'].item()

        # --- Step 1: Patient Representation Encoding ---
        # [Feature Slimming] 传递全局药物嵌入给 MedicationEncoder，确保设备一致
        global_drug_embeds_device = self._get_padded_history_drug_embeds(device)
        enc_out = self.patient_encoder(
            diag_seq=batch['diag_seq'],
            proc_seq=batch['proc_seq'],
            med_seq=batch['med_seq'],
            visit_mask=batch['visit_mask'],
            global_drug_embeds=global_drug_embeds_device)
        patient_repr = enc_out['patient_repr']  # [B, d_model]

        # --- Step 2: Drug Context Fusion ---
        drug_embs = batch['drug_embeddings']  # [B, N, 400]
        # [Feature Slimming] 投影外部药物嵌入到目标维度
        if self.drug_embed_proj is not None:
            drug_embs = self.drug_embed_proj(drug_embs)

        med_mask = batch['med_mask']  # [B, N]
        proj_drug = self.proj_to_pred(patient_repr)  # [B, effective_drug_dim]
        rec_loss = torch.tensor(0.0, device=device)
        pred_patient = proj_drug
        atc1_repr_metrics = {}
        if self.atc1_repr_adapter_enabled:
            pred_patient, atc1_repr_metrics = self._apply_atc1_repr_adapter(
                proj_drug, enc_out, batch)

        # Fusion
        proj_exp = proj_drug.unsqueeze(1).expand(-1, drug_embs.shape[1], -1)
        drug_ctx = self.drug_patient_fusion(
            torch.cat([drug_embs, proj_exp], dim=-1))  # [B, N, effective_drug_dim]
        drug_ctx = drug_ctx * med_mask.unsqueeze(-1).float()

        # --- Step 3: Tri-Tower Prediction ---
        pred_loss = torch.tensor(0.0, device=device)
        logits_l3 = None
        history_support = None
        if bool(getattr(self.cfg.modules, 'dynamic_router', False)):
            history_support = self._history_support_features(
                batch['med_seq'], device,
                visit_mask=batch.get('visit_mask'))
        router_metrics = {}
        router_prior_raw_loss = torch.tensor(0.0, device=device)
        router_gate_matrix = None
        if self.predictor is not None:
            l1 = batch.get('labels_l1') if return_all_losses else None
            l2 = batch.get('labels_l2') if return_all_losses else None
            out = self.predictor(
                patient_repr=pred_patient,
                labels_l1=l1.to(device) if l1 is not None else None,
                labels_l2=l2.to(device) if l2 is not None else None,
                history_support=history_support,
            )
            logits_l3 = out.get('logits_l5')  # [B, 131]
            router_prior_raw_loss = out.get(
                'router_prior_loss', router_prior_raw_loss)
            router_gate_matrix = out.get('router_gate_matrix')
            router_metrics = {
                key: value for key, value in out.items()
                if key.startswith('router_')
                and key not in ('router_prior_loss', 'router_gate_matrix')
            }
            if return_all_losses:
                pred_loss = out.get('pred_loss', torch.tensor(0.0, device=device))

        n_dp = self.num_drugs
        if logits_l3 is None:
            logits_l3 = torch.zeros(B, n_dp, device=device)

        # Exp5 interaction adapters operate only on label-free history/current
        # clinical states and the global candidate-drug table.
        base_logits_l3 = logits_l3
        interaction_metrics = {}
        candidate_embeds = None
        dcia_delta_to_add = None
        hdcia_delta_to_add = None
        if self.predictor is not None and self.predictor._global_drug_embeds is not None:
            candidate_embeds = self.predictor._global_drug_embeds.to(device)
        if self.dcia is not None and candidate_embeds is not None:
            views, view_mask = self._build_interaction_views(enc_out, pred_patient, batch)
            dcia_scope = self._sim_scope_mask(device, self.cfg.modules.dcia_scope)
            dcia_delta, dcia_metrics = self.dcia(
                views, candidate_embeds, view_mask=view_mask, scope_mask=dcia_scope)
            if getattr(self.cfg.modules, 'dcia_center_delta', False):
                dcia_delta, dcia_rho = self._center_adapter_delta(
                    dcia_delta, getattr(self.cfg.modules, 'dcia_center_scope', 'all'),
                    adapter_name='dcia')
                dcia_metrics['dcia_centered_delta_abs'] = dcia_delta.detach().abs().mean()
                dcia_metrics['dcia_centered_delta_std'] = dcia_delta.detach().std(unbiased=False)
                dcia_metrics['dcia_center_rho'] = dcia_rho.detach()
            dcia_delta_to_add = dcia_delta
            interaction_metrics.update(dcia_metrics)
        if self.hdcia is not None and candidate_embeds is not None:
            hdcia_scope = self._sim_scope_mask(device, self.cfg.modules.hdcia_scope)
            need_support = (
                getattr(self.cfg.modules, 'hdcia_hist_support_gate', False)
                or (
                    self.interaction_arb_gate is not None
                    and getattr(self.cfg.modules, 'interaction_arb_features', 'delta_support') == 'delta_support'
                )
            )
            if need_support and history_support is None:
                history_support = self._history_support_features(
                    batch['med_seq'], device, visit_mask=batch.get('visit_mask'))
            hdcia_delta, hdcia_metrics = self.hdcia(
                enc_out['visit_inputs'], enc_out['visit_reprs'], candidate_embeds,
                visit_mask=batch['visit_mask'], scope_mask=hdcia_scope,
                history_support=history_support)
            if getattr(self.cfg.modules, 'hdcia_center_delta', False):
                hdcia_delta, hdcia_rho = self._center_adapter_delta(
                    hdcia_delta, getattr(self.cfg.modules, 'hdcia_center_scope', 'all'),
                    adapter_name='hdcia')
                hdcia_metrics['hdcia_centered_delta_abs'] = hdcia_delta.detach().abs().mean()
                hdcia_metrics['hdcia_centered_delta_std'] = hdcia_delta.detach().std(unbiased=False)
                hdcia_metrics['hdcia_center_rho'] = hdcia_rho.detach()
            hdcia_delta_to_add = hdcia_delta
            interaction_metrics.update(hdcia_metrics)
        if (
            self.interaction_arb_gate is not None
            and dcia_delta_to_add is not None
            and hdcia_delta_to_add is not None
        ):
            fused_delta, arb_metrics = self._arbitrate_interaction_deltas(
                base_logits_l3, dcia_delta_to_add, hdcia_delta_to_add,
                history_support=history_support)
            logits_l3 = logits_l3 + fused_delta
            interaction_metrics.update(arb_metrics)
        else:
            if dcia_delta_to_add is not None:
                logits_l3 = logits_l3 + dcia_delta_to_add
            if hdcia_delta_to_add is not None:
                logits_l3 = logits_l3 + hdcia_delta_to_add

        # --- Step 4: Build BCE targets ---
        targets = torch.zeros(B, n_dp, device=device)
        atc_ids = batch.get('drug_atc_ids')
        if atc_ids and self.drug_id2idx:
            bi, di = [], []
            for b_idx, codes in enumerate(atc_ids):
                for c in codes:
                    gi = self.drug_id2idx.get(c)
                    if gi is not None and gi < n_dp:
                        bi.append(b_idx)
                        di.append(gi)
            if bi:
                targets[torch.tensor(bi, device=device),
                torch.tensor(di, device=device)] = 1.0

        if router_gate_matrix is not None:
            with torch.no_grad():
                gate = router_gate_matrix.to(device=device)
                positive = targets > 0.5
                negative = ~positive
                router_metrics['router_gate_positive_mean'] = (
                    gate[positive].mean() if positive.any()
                    else torch.tensor(0.0, device=device))
                router_metrics['router_gate_negative_mean'] = (
                    gate[negative].mean() if negative.any()
                    else torch.tensor(0.0, device=device))

        # --- Step 5: BCE + LIRA reliability weighting ---
        # targets are constructed in 131-dim space: drug_atc_ids mapped to one-hot
        # Drugs not present have target=0 as correct negative labels, no extra mask needed
        # (Note: med_mask is [B, max_target_med] dim, not aligned with logits_l3 [B, 131])
        bce_loss = torch.tensor(0.0, device=device)
        lrm_loss = torch.tensor(0.0, device=device)
        lrm_metrics = {}
        if return_all_losses:
            bce_matrix = F.binary_cross_entropy_with_logits(
                logits_l3.float(), targets.float(), reduction='none')
            bce_loss = bce_matrix.mean()
            if getattr(self.cfg.enabled, 'lrm', False):
                self._update_lrm_pos_ema(logits_l3, targets)
                bce_loss, lrm_metrics = self._compute_lrm_bce_loss(
                    logits_l3, targets, bce_matrix, epoch)
        # --- Step 6: MORE Discrepancy Loss ---
        # --- Step 6.5: MORE Discrepancy Loss ---
        more_loss = torch.tensor(0.0, device=device)
        more_embedding_loss = torch.tensor(0.0, device=device)
        more_logits_loss = torch.tensor(0.0, device=device)
        more_lrm_score_mean = torch.tensor(0.0, device=device)
        more_lrm_scale_mean = torch.tensor(0.0, device=device)
        if self.cfg.enabled.more and self.training and out.get('pv_g') is not None:
            if hasattr(self.predictor, 'pi_priors'):
                pi = self.predictor.pi_priors.to(device).clamp(min=1e-6)
                gamma = max(float(getattr(self.cfg.modules, 'more_pi_gamma', 1.0)), 1e-6)
                drug_weight = pi.pow(gamma)  # Scheme C: compress head/tail prior gap.
                progress = epoch / max(total_epochs, 1)
                alpha_tau = self.cfg.modules.more_alpha_A * math.sin(math.pi * progress)
                mode = getattr(self.cfg.modules, 'more_loss_mode', 'embedding')
                lrm_apply_to = getattr(self.cfg.modules, 'more_lrm_apply_to', 'embedding')
                lrm_to_embedding = lrm_apply_to in ('embedding', 'both')
                lrm_to_logits = lrm_apply_to in ('logits', 'both')

                if mode in ('embedding', 'both'):
                    pv_full = out['pv_full']
                    pv_g = out['pv_g'].detach()
                    discrepancy = F.mse_loss(pv_full, pv_g, reduction='none').mean(dim=-1)

                    weight_mask = targets
                    if getattr(self.cfg.modules, 'more_patient_weight_scope', 'all') == 'non_head' and self.grouper is not None:
                        non_head_mask = torch.tensor(
                            [self.grouper.idx2group.get(i, 1) != 0 for i in range(n_dp)],
                            dtype=torch.float32, device=device)
                        scoped_targets = targets * non_head_mask.unsqueeze(0)
                        has_scoped = scoped_targets.sum(dim=1, keepdim=True) > 0
                        weight_mask = torch.where(has_scoped, scoped_targets, targets)

                    active_count = weight_mask.sum(dim=1).clamp(min=1.0)
                    patient_weight = (weight_mask * drug_weight.unsqueeze(0)).sum(dim=1) / active_count
                    if bool(getattr(self.cfg.modules, 'more_lrm_guidance', False)) \
                            and lrm_to_embedding \
                            and self._last_lrm_more_scale is not None \
                            and self._last_lrm_more_scale.numel() == patient_weight.numel():
                        lrm_scale = self._last_lrm_more_scale.to(device=device, dtype=patient_weight.dtype)
                        patient_weight = patient_weight * lrm_scale
                        more_lrm_scale_mean = lrm_scale.detach().mean()
                        if self._last_lrm_more_score is not None:
                            more_lrm_score_mean = self._last_lrm_more_score.to(
                                device=device, dtype=patient_weight.dtype).detach().mean()
                    more_embedding_loss = (discrepancy * patient_weight).mean()

                if mode in ('logits', 'both') and out.get('logits_g') is not None:
                    logits_g = out['logits_g']
                    if getattr(self.cfg.modules, 'more_logits_detach_g', True):
                        logits_g = logits_g.detach()
                    # Keep MORE's own discrepancy isolated from optional logit adapters.
                    logit_discrepancy = (base_logits_l3 - logits_g).pow(2)  # [B, 131]
                    loss_matrix = logit_discrepancy * targets * drug_weight.unsqueeze(0)
                    if bool(getattr(self.cfg.modules, 'more_lrm_guidance', False)) and lrm_to_logits:
                        level = getattr(self.cfg.modules, 'more_lrm_logit_level', 'label')
                        if level == 'label' \
                                and self._last_lrm_more_label_scale is not None \
                                and self._last_lrm_more_label_scale.shape == loss_matrix.shape:
                            label_scale = self._last_lrm_more_label_scale.to(
                                device=device, dtype=loss_matrix.dtype)
                            loss_matrix = loss_matrix * label_scale
                            more_lrm_scale_mean = label_scale.detach()[targets > 0.5].mean() \
                                if (targets > 0.5).any() else label_scale.detach().mean()
                        elif self._last_lrm_more_scale is not None \
                                and self._last_lrm_more_scale.numel() == loss_matrix.size(0):
                            lrm_scale = self._last_lrm_more_scale.to(
                                device=device, dtype=loss_matrix.dtype).view(-1, 1)
                            loss_matrix = loss_matrix * lrm_scale
                            more_lrm_scale_mean = lrm_scale.detach().mean()
                    active_count = targets.sum(dim=1).clamp(min=1.0)
                    more_logits_loss = (loss_matrix.sum(dim=1) / active_count).mean()

                more_loss = (more_embedding_loss + more_logits_loss) * alpha_tau

        # --- Step 7: Weighted Total Loss ---
        router_prior_lambda_eff = 0.0
        if return_all_losses and self.training:
            router_prior_lambda = max(float(getattr(
                self.cfg.modules, 'router_prior_lambda', 0.0)), 0.0)
            router_warmup = max(int(getattr(
                self.cfg.modules, 'router_prior_warmup_epochs', 0)), 0)
            router_ramp_epochs = max(int(getattr(
                self.cfg.modules, 'router_prior_ramp_epochs', 0)), 0)
            if epoch >= router_warmup:
                if router_ramp_epochs > 0:
                    router_ramp = min(
                        1.0,
                        (epoch - router_warmup + 1) / router_ramp_epochs)
                else:
                    router_ramp = 1.0
                router_prior_lambda_eff = router_prior_lambda * router_ramp
        router_prior_loss = router_prior_raw_loss * router_prior_lambda_eff
        total = bce_loss + pred_loss + more_loss + router_prior_loss
        if total.dim() > 0:
            total = total.mean()

        return {
            'total_loss': total,
            'rec_loss': rec_loss,
            'bce_loss': bce_loss,
            'pred_loss': pred_loss,
            'more_loss': more_loss,  # [新增] MORE Discrepancy Loss
            'more_embedding_loss': more_embedding_loss,
            'more_logits_loss': more_logits_loss,
            'router_prior_loss': router_prior_loss,
            'metrics_router_prior_raw_loss': router_prior_raw_loss.detach(),
            'metrics_router_prior_lambda_eff': torch.tensor(
                router_prior_lambda_eff, device=device),
            'metrics_more_lrm_score_mean': more_lrm_score_mean,
            'metrics_more_lrm_scale_mean': more_lrm_scale_mean,
            'lrm_loss': lrm_loss,
            'y_true': targets,
            'y_prob': torch.sigmoid(logits_l3),
            **{'metrics_' + k: v for k, v in lrm_metrics.items()},
            **{'metrics_' + k: v for k, v in interaction_metrics.items()},
            **{'metrics_' + k: v for k, v in atc1_repr_metrics.items()},
            **{'metrics_' + k: v for k, v in router_metrics.items()},
        }


# ================================================================
# Trainer
# ================================================================

class HACRecTrainer:
    """
    HACRec Trainer
    ==============
    Features:
    - Single-GPU training + validation
    - SWA (Stochastic Weight Averaging)
    - CosineAnnealingWarmRestarts scheduler
    - Best model saving (best_model.pt)
    - Test set evaluation + DDI safety barrier
    - Training history logging
    """

    def __init__(self, model, train_loader, val_loader, test_loader=None,
                 epochs=50, lr=1e-3, weight_decay=1e-4, max_grad_norm=1.0,
                 use_swa=True, swa_start_epoch=0.8, swa_lr=1e-4,
                 device='cuda', output_dir='./outputs',
                 experiment_name='hacrec_atc3',
                 diagnostic_threshold=0.4):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.test_loader = test_loader
        self.epochs = epochs
        self.max_grad_norm = max_grad_norm
        self.device = device
        self.output_dir = output_dir
        self.diagnostic_threshold = float(diagnostic_threshold)

        ts = datetime.now().strftime('%Y%m%d_%H%M%S')
        self.run_dir = os.path.join(output_dir, f'{experiment_name}_{ts}')
        os.makedirs(self.run_dir, exist_ok=True)

        self.optimizer = optim.AdamW(
            self.model.parameters(), lr=lr, weight_decay=weight_decay)
        self.scaler = GradScaler('cuda', enabled=(device == 'cuda'))
        self.scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(
            self.optimizer, T_0=20, T_mult=2)

        self.use_swa = use_swa
        self.swa_start_epoch = int(epochs * swa_start_epoch)
        if use_swa:
            self.swa_model = optim.swa_utils.AveragedModel(self.model)
            self.swa_scheduler = optim.swa_utils.SWALR(self.optimizer, swa_lr=swa_lr)

        self.best_val_loss = float('inf')
        self.best_epoch = 0
        self.history = {'train_loss': [], 'val_loss': [], 'lr': []}
        print(f"\n[Trainer] Device={device}, Epochs={epochs}, SWA={use_swa}")
        print(f"[Trainer] Final test threshold={self.diagnostic_threshold}")

    def _run_epoch(self, loader, training=False, epoch=0, total_epochs=100):
        self.model.train() if training else self.model.eval()
        total = {'total': 0, 'bce': 0, 'more': 0, 'lrm': 0}
        diag_keys = [
            'bce_loss', 'more_loss', 'more_embedding_loss', 'more_logits_loss',
            'router_prior_loss', 'lrm_loss',
            'metrics_lrm_bce_weighted_loss', 'metrics_lrm_final_weight_mean',
            'metrics_more_lrm_score_mean', 'metrics_more_lrm_scale_mean',
            'metrics_residual_gate_mean', 'metrics_residual_scale_mean',
            'metrics_dcia_delta_abs', 'metrics_hdcia_delta_abs',
            'metrics_interaction_arb_gate_mean', 'metrics_atc1_repr_gate_mean',
            'metrics_router_prior_raw_loss', 'metrics_router_prior_lambda_eff',
            'metrics_router_gate_mean', 'metrics_router_gate_std',
            'metrics_router_gate_head_mean', 'metrics_router_gate_middle_mean',
            'metrics_router_gate_tail_mean', 'metrics_router_gate_positive_mean',
            'metrics_router_gate_negative_mean', 'metrics_router_delta_abs',
        ]
        n_samples = 0

        for batch in loader:
            batch = {k: v.to(self.device, non_blocking=True)
            if torch.is_tensor(v) else v
                     for k, v in batch.items()}
            if training:
                self.optimizer.zero_grad()
                with autocast('cuda', enabled=(self.device == 'cuda')):
                    out = self.model(batch, return_all_losses=True,
                                     epoch=epoch, total_epochs=total_epochs)
                    loss = out['total_loss']
                    bce_loss = out.get('bce_loss')
                    if bce_loss is None or not bce_loss.requires_grad:
                        raise RuntimeError(
                            'BCE loss is detached from autograd; training cannot reproduce 033')
                self.scaler.scale(loss).backward()
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(), self.max_grad_norm)
                self.scaler.step(self.optimizer)
                self.scaler.update()
                if self.use_swa and epoch >= self.swa_start_epoch:
                    self.swa_model.update_parameters(self.model)
                    self.swa_scheduler.step()
                else:
                    self.scheduler.step()
            else:
                with torch.no_grad(), autocast('cuda', enabled=(self.device == 'cuda')):
                    out = self.model(batch, return_all_losses=True,
                                     epoch=epoch, total_epochs=total_epochs)

            B = batch['batch_size']
            if not isinstance(B, int):
                B = B.item()
            n_samples += B
            if training:
                for k, key in [('total', 'total_loss'), ('bce', 'bce_loss'),
                               ('more', 'more_loss'), ('lrm', 'lrm_loss')]:
                    v = out.get(key, torch.tensor(0.0))
                    total[k] += (v.item() if torch.is_tensor(v) else float(v)) * B
                for key in diag_keys:
                    if key in out:
                        v = out.get(key)
                        if torch.is_tensor(v):
                            v = v.detach().float().mean().item()
                        total[key] = total.get(key, 0.0) + float(v) * B
            else:
                # 验证时只关注分类损失
                v = out.get('bce_loss', torch.tensor(0.0))
                total['total'] += (v.item() if torch.is_tensor(v) else float(v)) * B

        return {k: v / max(n_samples, 1) for k, v in total.items()}

    @staticmethod
    def ddi_safe_mask(y_prob, ddi_matrix, threshold=0.5, penalty=0.0):
        """
        DDI Safety Barrier
        ==================
        Method: For predicted DDI conflicts, reduce the lower-probability drug to penalty

        For each sample:
        1. Find all drugs predicted as positive
        2. If a pair has DDI relationship, reduce the lower-probability one to penalty
        """
        safe = y_prob.copy()
        for i in range(safe.shape[0]):
            idx = np.where(safe[i] >= threshold)[0]
            for a in range(len(idx)):
                for b in range(a + 1, len(idx)):
                    da, db = idx[a], idx[b]
                    if ddi_matrix is not None and da < ddi_matrix.shape[0]:
                        if ddi_matrix[da, db] == 1 or ddi_matrix[db, da] == 1:
                            safe[i, da if safe[i, da] < safe[i, db] else db] = penalty
        return safe

    def evaluate_metrics(self, eval_model, dataloader,
                         ddi_matrix=None, threshold=0.5):
        """Evaluate metrics: Jaccard / F1-Samples / F1-Micro / F1-Macro / PRAUC / DDI Rate"""
        eval_model.eval()
        y_true, y_prob = [], []
        with torch.no_grad():
            for batch in dataloader:
                batch = {k: v.to(self.device, non_blocking=True)
                if torch.is_tensor(v) else v
                         for k, v in batch.items()}
                with autocast('cuda', enabled=(self.device == 'cuda')):
                    out = eval_model(batch, return_all_losses=False)
                y_true.append(out['y_true'].cpu().numpy())
                y_prob.append(out['y_prob'].cpu().numpy())
        y_true = np.vstack(y_true)
        y_prob = np.vstack(y_prob)
        y_pred = (y_prob >= threshold).astype(int)

        ja = jaccard_score(y_true, y_pred, average='samples', zero_division=0)
        f1_s = f1_score(y_true, y_pred, average='samples', zero_division=0)
        f1_mac = f1_score(y_true, y_pred, average='macro', zero_division=0)
        f1_mic = f1_score(y_true, y_pred, average='micro', zero_division=0)
        # PRAUC (macro): 按药物列维度逐列计算后取平均
        prauc_list = []
        for i in range(y_true.shape[1]):
            if np.sum(y_true[:, i]) > 0:
                y_score = y_prob[:, i]
                # 过滤NaN/Inf值，避免sklearn报错
                if np.any(np.isnan(y_score)) or np.any(np.isinf(y_score)):
                    valid_mask = ~(np.isnan(y_score) | np.isinf(y_score))
                    if np.sum(valid_mask) > 0 and np.sum(y_true[:, i][valid_mask]) > 0:
                        prauc_list.append(average_precision_score(
                            y_true[:, i][valid_mask], y_score[valid_mask]))
                else:
                    prauc_list.append(average_precision_score(y_true[:, i], y_score))
        prauc_macro = np.mean(prauc_list) if prauc_list else 0.0
        # PRAUC (sample): 按样本维度计算，反映每个患者处方的排序质量
        prauc_sample = average_precision_score(y_true, y_prob, average='samples') if y_prob.shape[1] > 0 else 0.0
        # 平均预测药物数量（按阈值0.5）
        avg_pred_drugs = float(y_pred.sum(axis=1).mean())
        rank_diag = self._calc_rank_diagnostics(y_true, y_prob)
        ddi = self._calc_ddi_rate(y_pred, ddi_matrix)
        return {'jaccard': ja, 'f1_sample': f1_s, 'f1_macro': f1_mac, 'f1_micro': f1_mic,
                'prauc': prauc_macro, 'prauc_sample': prauc_sample,
                'avg_pred_drugs': avg_pred_drugs, 'ddi_rate': ddi,
                **rank_diag}

    @staticmethod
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

    def train(self, ddi_matrix=None):
        print(f"\n{'=' * 70}\n  HACRec ATC-3 Training ({self.epochs} epochs)\n{'=' * 70}")
        start = time.time()
        for epoch in range(self.epochs):
            t0 = time.time()
            lr = self.optimizer.param_groups[0]['lr']
            tr = self._run_epoch(
                self.train_loader, training=True,
                epoch=epoch, total_epochs=self.epochs)
            with torch.no_grad():
                val = self._run_epoch(
                    self.val_loader, training=False,
                    epoch=epoch, total_epochs=self.epochs)
            self.history['train_loss'].append(tr['total'])
            self.history['val_loss'].append(val['total'])
            self.history['lr'].append(lr)

            is_best = val['total'] < self.best_val_loss
            if is_best:
                self.best_val_loss = val['total']
                self.best_epoch = epoch
                self._save_checkpoint('best_model.pt')
            if epoch % 5 == 0 or is_best:
                print(f"  Epoch {epoch:>3}/{self.epochs} | "
                      f"Train:{tr['total']:.4f} | Val:{val['total']:.4f} | "
                      f"LR:{lr:.6f} | {time.time() - t0:.1f}s" + (' *' if is_best else ''))
            torch.cuda.empty_cache()

        # SWA
        if self.use_swa:
            print("\n  Updating SWA BatchNorm statistics...")
            torch.optim.swa_utils.update_bn(
                self.train_loader, self.swa_model, device=self.device)

        # Load best
        bp = os.path.join(self.run_dir, 'best_model.pt')
        if os.path.exists(bp):
            print(f"\n  Loading best_model.pt (Epoch {self.best_epoch})...")
            ck = torch.load(bp, map_location=self.device, weights_only=False)
            self.model.load_state_dict(ck['model_state_dict'])

        # Evaluate
        print("\n  Test set evaluation...")
        test_m = self.evaluate_metrics(
            self.model, self.test_loader or self.val_loader, ddi_matrix,
            threshold=self.diagnostic_threshold)
        ddi_safe = None
        if ddi_matrix is not None:
            print("  DDI safety barrier...")
            self.model.eval()
            y_true, y_prob = [], []
            with torch.no_grad():
                for batch in self.test_loader or self.val_loader:
                    batch = {k: v.to(self.device, non_blocking=True)
                    if torch.is_tensor(v) else v
                             for k, v in batch.items()}
                    with autocast('cuda', enabled=(self.device == 'cuda')):
                        out = self.model(batch, return_all_losses=False)
                    y_true.append(out['y_true'].cpu().numpy())
                    y_prob.append(out['y_prob'].cpu().numpy())
            y_true = np.vstack(y_true)
            y_prob = np.vstack(y_prob)
            safe = self.ddi_safe_mask(y_prob, ddi_matrix, self.diagnostic_threshold, 0.4)
            safe_pred = (safe >= self.diagnostic_threshold).astype(int)
            # PRAUC(macro) after DDI
            prauc_list_safe = []
            for i in range(y_true.shape[1]):
                if np.sum(y_true[:, i]) > 0:
                    y_score = safe[:, i]
                    if not (np.any(np.isnan(y_score)) or np.any(np.isinf(y_score))):
                        prauc_list_safe.append(average_precision_score(y_true[:, i], y_score))
            prauc_safe = np.mean(prauc_list_safe) if prauc_list_safe else 0.0
            ddi_safe = {
                'jaccard': jaccard_score(y_true, safe_pred, average='samples', zero_division=0),
                'f1_sample': f1_score(y_true, safe_pred, average='samples', zero_division=0),
                'f1_macro': f1_score(y_true, safe_pred, average='macro', zero_division=0),
                'f1_micro': f1_score(y_true, safe_pred, average='micro', zero_division=0),
                'prauc': prauc_safe,
                'prauc_sample': average_precision_score(y_true, safe, average='samples'),
                'avg_pred_drugs': float(safe_pred.sum(axis=1).mean()),
                'ddi_rate': self._calc_ddi_rate(safe_pred, ddi_matrix),
            }

        total_time = time.time() - start
        print(f"\n{'=' * 70}")
        print(f"  Done! Time {total_time / 60:.1f} min | Best Epoch: {self.best_epoch}")
        print(f"  Jaccard: {test_m['jaccard']:.4f} | F1-Sample: {test_m['f1_sample']:.4f} "
              f"| F1-Micro: {test_m['f1_micro']:.4f} "
              f"| F1-Macro: {test_m['f1_macro']:.4f}")
        print(f"  PRAUC(macro): {test_m['prauc']:.4f} | PRAUC(sample): {test_m['prauc_sample']:.4f} "
              f"| AvgPredDrugs: {test_m['avg_pred_drugs']:.2f} | DDI: {test_m['ddi_rate']:.4%}")
        if ddi_safe:
            print(f"  After DDI: J={test_m['jaccard']:.4f}->{ddi_safe['jaccard']:.4f} "
                  f"| DDI={test_m['ddi_rate']:.4%}->{ddi_safe['ddi_rate']:.4%}")
        print(f"{'=' * 70}")

        results = {
            'best_epoch': self.best_epoch,
            'best_val_loss': self.best_val_loss,
            'total_time_min': total_time / 60,
            'test_metrics': test_m,
            'ddi_safe_metrics': ddi_safe,
            'history': self.history,
        }
        with open(os.path.join(self.run_dir, 'training_history.json'), 'w') as f:
            json.dump(results, f, indent=2)
        return results

    def _save_checkpoint(self, filename):
        # [核心修复] 提取完整的全局配置，确保 eval 时能完美复刻架构
        from config import CFG
        global_cfg_dict = {
            'enabled': {k: getattr(CFG.enabled, k) for k in dir(CFG.enabled) if not k.startswith('_')},
            'modules': {k: getattr(CFG.modules, k) for k in dir(CFG.modules) if not k.startswith('_')}
        }
        predictor = getattr(self.model, 'predictor', None)
        data_statistics = {
            'drug_id_list': list(getattr(self.model, 'drug_id2idx', {}).keys()),
            'drug_group_map': dict(getattr(self.model, 'drug_group_map', {})),
            'drug_freq_map': dict(getattr(self.model, 'drug_freq_map', {})),
            'total_train_visits': int(getattr(self.model, 'total_train_visits', 0) or 0),
            'l1_counts': (
                getattr(self.model, '_l1_counts_for_priors', np.array([])).tolist()
                if getattr(self.model, '_l1_counts_for_priors', None) is not None else []),
            'l2_counts': (
                getattr(self.model, '_l2_counts_for_priors', np.array([])).tolist()
                if getattr(self.model, '_l2_counts_for_priors', None) is not None else []),
            'l3_counts': (
                getattr(self.model, '_l3_counts_for_priors', np.array([])).tolist()
                if getattr(self.model, '_l3_counts_for_priors', None) is not None else []),
            'lrm_support_matrix': self.model.lrm_support_matrix.detach().cpu(),
            'lrm_tail_prior': self.model.lrm_tail_prior.detach().cpu(),
            'class_priors': (
                predictor.pi_priors.detach().cpu()
                if predictor is not None and hasattr(predictor, 'pi_priors')
                else torch.empty(0)),
            'log_pi': (
                predictor.log_pi.detach().cpu()
                if predictor is not None and hasattr(predictor, 'log_pi')
                and isinstance(predictor.log_pi, torch.Tensor)
                else torch.empty(0)),
        }

        torch.save(
            {
                'model_state_dict': self.model.state_dict(),
                'best_val_loss': self.best_val_loss,
                'global_cfg': global_cfg_dict,  # [新增] 保存完整的全局架构状态
                'data_statistics': data_statistics,
                'train_config': {
                    'd_model': self.model.d_model,
                    'd_ff': self.model.d_model * 4,
                    'n_heads': self.model.cfg.model.n_heads,
                    'n_layers': self.model.cfg.model.n_layers,
                    'dropout': self.model.cfg.model.dropout,
                    'max_visit': self.model.cfg.model.max_visit,
                    'num_drugs': self.model.num_drugs,
                    'drug_emb_strategy': CFG.modules.drug_emb_strategy,
                    'drug_emb_dim': CFG.modules.drug_emb_dim,
                    'l1_mode': CFG.modules.l1_mode,
                    'l1_adaptive_coverage': CFG.modules.l1_adaptive_coverage,
                    'l1_pooling': CFG.modules.l1_pooling,
                    'l1_pool_gate_init': CFG.modules.l1_pool_gate_init,
                    'atc1_repr_adapter': CFG.modules.atc1_repr_adapter,
                    'more_rank': CFG.modules.more_rank,
                    'dynamic_router': CFG.modules.dynamic_router,
                    'router_dim': CFG.modules.router_dim,
                    'router_hidden': CFG.modules.router_hidden,
                    'router_dropout': CFG.modules.router_dropout,
                    'router_gate_temperature': CFG.modules.router_gate_temperature,
                    'router_prior_strength': CFG.modules.router_prior_strength,
                    'router_prior_lambda': CFG.modules.router_prior_lambda,
                    'router_prior_warmup_epochs': CFG.modules.router_prior_warmup_epochs,
                    'router_prior_ramp_epochs': CFG.modules.router_prior_ramp_epochs,
                    'router_freq_scale': CFG.modules.router_freq_scale,
                    'router_uncertainty_scale': CFG.modules.router_uncertainty_scale,
                    'router_history_scale': CFG.modules.router_history_scale,
                    'more_loss_mode': CFG.modules.more_loss_mode,
                    'more_lrm_beta': CFG.modules.more_lrm_beta,
                    'residual_feature_gate': CFG.modules.residual_feature_gate,
                    'dcia': CFG.enabled.dcia,
                    'hdcia': CFG.enabled.hdcia,
                    'interaction_arbitration': CFG.modules.interaction_arbitration,
                    'type_hiformer': CFG.enabled.type_hiformer,
                    'lrm_support_metric': CFG.modules.lrm_support_metric,
                    'lrm_support_min_count': CFG.modules.lrm_support_min_count,
                    'atc2_classes': modules.ATC_L2_CLASSES,
                }
            },
            os.path.join(self.run_dir, filename))

    @staticmethod
    def _calc_ddi_rate(y_pred, ddi_matrix):
        all_p, hits = 0, 0
        for i in range(y_pred.shape[0]):
            idx = np.where(y_pred[i] == 1)[0]
            for a in range(len(idx)):
                for b in range(a + 1, len(idx)):
                    all_p += 1
                    if ddi_matrix[idx[a], idx[b]] == 1:
                        hits += 1
        return hits / all_p if all_p > 0 else 0.0


