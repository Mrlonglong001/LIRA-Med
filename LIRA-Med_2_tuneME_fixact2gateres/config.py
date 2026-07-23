"""Compact final configuration for LIRA-Med.

Fixed final model: 033_A_train_guidance_lr0p00075_do0p45_b0p55.
Only ordinary comparison-study knobs are exposed on the CLI.
"""

import argparse
import os
from types import SimpleNamespace




def _project_root() -> str:
    return os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))


def _default_benchmark_dir() -> str:
    data_root = os.environ.get("LIRA_DATA_ROOT") or os.path.join(_project_root(), "data")
    dataset = os.environ.get("LIRA_DATASET", "MIMIC-III")
    return (
        os.environ.get("LIRA_BENCHMARK_DIR")
        or os.environ.get("BENCHMARK_DIR")
        or os.path.join(data_root, dataset, "common")
    )


FINAL_MODEL_ID = "033_A_train_guidance_lr0p00075_do0p45_b0p55"


class AttrNamespace(SimpleNamespace):
    pass


def _set_values(ns, values):
    for key, value in values.items():
        setattr(ns, key, value)
    return ns


MODEL_DEFAULTS = {'d_ff': 1024, 'd_model': 256, 'dropout': 0.45, 'max_visit': 50, 'n_heads': 8, 'n_layers': 2}

TRAIN_DEFAULTS = {'batch_size': 64,
 'diagnostic_threshold': 0.4,
 'epochs': 50,
 'lr': 0.00075,
 'max_grad_norm': 1.0,
 'swa_lr': 0.0001,
 'swa_start_epoch': 0.8,
 'use_swa': True,
 'weight_decay': 0.0001}

ENABLED_DEFAULTS = {'dcia': True,
 'hdcia': True,
 'logit_adjustment': True,
 'lrm': True,
 'more': True,
 'multi_expert': False,
 'pred': True,
 'type_hiformer': True}

MODULE_DEFAULTS = {'atc1_repr_adapter': False,
 'atc1_repr_alpha': 0.05,
 'atc1_repr_context': 'patient',
 'atc1_repr_dropout': 0.1,
 'atc1_repr_gate_init': 0.1,
 'atc1_repr_hidden': 64,
 'dcia_alpha': 0.06,
 'dcia_center_delta': True,
 'dcia_center_learnable_rho': True,
 'dcia_center_rho': 1.0,
 'dcia_center_rho_init': 0.5,
 'dcia_center_rho_min': 0.25,
 'dcia_center_scope': 'all',
 'dcia_dropout': 0.1,
 'dcia_heads': 2,
 'dcia_hidden': 64,
 'dcia_scope': 'all',
 'drug_emb_dim': 192,
 'drug_emb_strategy': 'shared_projected',
 'expert_fusion': 'weighted_sum',
 'hdcia_2way': True,
 'hdcia_alpha': 0.08,
 'hdcia_center_delta': True,
 'hdcia_center_learnable_rho': True,
 'hdcia_center_rho': 1.0,
 'hdcia_center_rho_init': 0.5,
 'hdcia_center_rho_min': 0.25,
 'hdcia_center_scope': 'all',
 'hdcia_dropout': 0.1,
 'hdcia_heads': 2,
 'hdcia_hidden': 64,
 'hdcia_hist_beta': 1.1,
 'hdcia_hist_gate_init': 0.38,
 'hdcia_hist_recency_decay': 0.3,
 'hdcia_hist_support_alpha': 0.3,
 'hdcia_hist_support_cap': 2.0,
 'hdcia_hist_support_gate': True,
 'hdcia_hist_support_mode': 'clipped_freq',
 'hdcia_scope': 'all',
 'hdcia_topk_history': 0,
 'hdcia_visit_lambda': 0.0,
 'interaction_arb_alpha': 0.2,
 'interaction_arb_dropout': 0.1,
 'interaction_arb_features': 'delta_support',
 'interaction_arb_gate_init': 0.5,
 'interaction_arb_hidden': 64,
 'interaction_arb_mode': 'residual_scale',
 'interaction_arb_scope': 'all',
 'interaction_arbitration': True,
 'l1_adaptive_coverage': 0.6,
 'l1_compress_dim': 64,
 'l1_mode': 'multi_label_adaptive',
 'l1_pool_dropout': 0.1,
 'l1_pool_gate_init': 0.05,
 'l1_pool_heads': 2,
 'l1_pool_hidden': 128,
 'l1_pooling': 'sab192_detach_gate',
 'logit_adjustment_tau': 0.0,
 'lrm_a_ema': 0.5,
 'lrm_amb_floor': 0.25,
 'lrm_amb_neg_down': 0.1,
 'lrm_b_zbce': 0.75,
 'lrm_c_support': 1.0,
 'lrm_d_tail': 0.05,
 'lrm_ema': 0.95,
 'lrm_hn_boost': 0.1,
 'lrm_lambda': 0.0,
 'lrm_neg_alpha': 0.0,
 'lrm_neg_prob_quantile': 0.95,
 'lrm_neg_reliability': True,
 'lrm_neg_support_high': 0.55,
 'lrm_neg_support_low': 0.15,
 'lrm_neg_topk': 8,
 'lrm_pos_min_weight': 0.1,
 'lrm_pos_mode': 'normalized',
 'lrm_ramp_epochs': 12,
 'lrm_scope': 'all',
 'lrm_support_metric': 'cond',
 'lrm_support_min_count': 2,
 'lrm_support_norm': 'patient_max',
 'lrm_support_threshold': 0.25,
 'lrm_support_topm': 3,
 'lrm_tail_gate': 'support_product',
 'lrm_warmup_epochs': 8,
 'lrm_weak_floor': 0.75,
 'more_alpha_A': 1.0,
 'more_logits_detach_g': True,
 'more_loss_mode': 'both',
 'more_lrm_apply_to': 'both',
 'more_lrm_beta': 0.55,
 'more_lrm_detach': True,
 'more_lrm_guidance': True,
 'more_lrm_logit_level': 'patient',
 'more_lrm_max_scale': 1.5,
 'more_lrm_scope': 'all',
 'more_lrm_signal': 'uncertainty_support',
 'more_patient_weight_scope': 'non_head',
 'more_pi_gamma': 0.5,
 'more_rank': 25,
 'dynamic_router': True,
 'router_dim': 32,
 'router_hidden': 64,
 'router_dropout': 0.1,
 'router_gate_temperature': 1.0,
 'router_prior_strength': 0.25,
 'router_prior_lambda': 0.001,
 'router_prior_warmup_epochs': 5,
 'router_prior_ramp_epochs': 10,
 'router_freq_scale': 1.0,
 'router_uncertainty_scale': 1.0,
 'router_history_scale': 1.0,
 'pred_beta_l2': 0.0,
 'pred_delta_l3': 0.5,
 'pred_gamma_l1': 0.0,
 'residual_feature_gate': False,
 'residual_gate_affect_more_loss': False,
 'residual_gate_alpha': 0.08,
 'residual_gate_dropout': 0.1,
 'residual_gate_hidden': 128,
 'residual_gate_init': 0.5,
 'residual_gate_level': 'atc2',
 'residual_gate_scope': 'non_head',
 'type_hiformer_gate_init': 0.08,
 'type_hiformer_heads': 2,
 'type_hiformer_layers': 2}


class Config(AttrNamespace):
    pass


CFG = Config(
    model=AttrNamespace(),
    train=AttrNamespace(),
    modules=AttrNamespace(),
    enabled=AttrNamespace(),
    benchmark_dir=_default_benchmark_dir(),
    output_dir=os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs"),
    seed=42,
)


def apply_final_defaults() -> None:
    _set_values(CFG.model, MODEL_DEFAULTS)
    _set_values(CFG.train, TRAIN_DEFAULTS)
    _set_values(CFG.enabled, ENABLED_DEFAULTS)
    _set_values(CFG.modules, MODULE_DEFAULTS)


apply_final_defaults()


def add_args(parser: argparse.ArgumentParser, skip_args=None) -> argparse.ArgumentParser:
    skip = set(skip_args or [])

    g = parser.add_argument_group("comparison-study knobs")
    if "epochs" not in skip:
        g.add_argument("--epochs", type=int, default=CFG.train.epochs)
    if "batch_size" not in skip:
        g.add_argument("--batch_size", type=int, default=CFG.train.batch_size)
    if "lr" not in skip:
        g.add_argument("--lr", type=float, default=CFG.train.lr)
    if "dropout" not in skip:
        g.add_argument("--dropout", type=float, default=CFG.model.dropout)
    if "weight_decay" not in skip:
        g.add_argument("--weight_decay", type=float, default=CFG.train.weight_decay)
    if "diagnostic_threshold" not in skip:
        g.add_argument("--diagnostic_threshold", type=float, default=CFG.train.diagnostic_threshold)

    g = parser.add_argument_group("dynamic reliability router")
    if "more_rank" not in skip:
        g.add_argument("--more_rank", type=int, default=CFG.modules.more_rank)
    if "router_dim" not in skip:
        g.add_argument("--router_dim", type=int, default=CFG.modules.router_dim)
    if "router_hidden" not in skip:
        g.add_argument("--router_hidden", type=int, default=CFG.modules.router_hidden)
    if "router_dropout" not in skip:
        g.add_argument("--router_dropout", type=float, default=CFG.modules.router_dropout)
    if "router_gate_temperature" not in skip:
        g.add_argument("--router_gate_temperature", type=float, default=CFG.modules.router_gate_temperature)
    if "router_prior_strength" not in skip:
        g.add_argument("--router_prior_strength", type=float, default=CFG.modules.router_prior_strength)
    if "router_prior_lambda" not in skip:
        g.add_argument("--router_prior_lambda", type=float, default=CFG.modules.router_prior_lambda)
    if "router_prior_warmup_epochs" not in skip:
        g.add_argument("--router_prior_warmup_epochs", type=int, default=CFG.modules.router_prior_warmup_epochs)
    if "router_prior_ramp_epochs" not in skip:
        g.add_argument("--router_prior_ramp_epochs", type=int, default=CFG.modules.router_prior_ramp_epochs)
    if "router_freq_scale" not in skip:
        g.add_argument("--router_freq_scale", type=float, default=CFG.modules.router_freq_scale)
    if "router_uncertainty_scale" not in skip:
        g.add_argument("--router_uncertainty_scale", type=float, default=CFG.modules.router_uncertainty_scale)
    if "router_history_scale" not in skip:
        g.add_argument("--router_history_scale", type=float, default=CFG.modules.router_history_scale)

    g = parser.add_argument_group("paths and seed")
    if "benchmark_dir" not in skip:
        g.add_argument("--benchmark_dir", type=str, default=CFG.benchmark_dir)
    if "output_dir" not in skip:
        g.add_argument("--output_dir", type=str, default=CFG.output_dir)
    if "seed" not in skip:
        g.add_argument("--seed", type=int, default=CFG.seed)

    return parser


def update_from_args(args: argparse.Namespace):
    apply_final_defaults()

    CFG.train.epochs = int(getattr(args, "epochs", CFG.train.epochs))
    CFG.train.batch_size = int(getattr(args, "batch_size", CFG.train.batch_size))
    CFG.train.lr = float(getattr(args, "lr", CFG.train.lr))
    CFG.train.weight_decay = float(getattr(args, "weight_decay", CFG.train.weight_decay))
    CFG.train.diagnostic_threshold = float(getattr(args, "diagnostic_threshold", CFG.train.diagnostic_threshold))
    CFG.model.dropout = float(getattr(args, "dropout", CFG.model.dropout))
    CFG.modules.more_rank = int(getattr(args, "more_rank", CFG.modules.more_rank))
    CFG.modules.router_dim = int(getattr(args, "router_dim", CFG.modules.router_dim))
    CFG.modules.router_hidden = int(getattr(args, "router_hidden", CFG.modules.router_hidden))
    CFG.modules.router_dropout = float(getattr(args, "router_dropout", CFG.modules.router_dropout))
    CFG.modules.router_gate_temperature = float(getattr(
        args, "router_gate_temperature", CFG.modules.router_gate_temperature))
    CFG.modules.router_prior_strength = float(getattr(
        args, "router_prior_strength", CFG.modules.router_prior_strength))
    CFG.modules.router_prior_lambda = float(getattr(
        args, "router_prior_lambda", CFG.modules.router_prior_lambda))
    CFG.modules.router_prior_warmup_epochs = int(getattr(
        args, "router_prior_warmup_epochs", CFG.modules.router_prior_warmup_epochs))
    CFG.modules.router_prior_ramp_epochs = int(getattr(
        args, "router_prior_ramp_epochs", CFG.modules.router_prior_ramp_epochs))
    CFG.modules.router_freq_scale = float(getattr(
        args, "router_freq_scale", CFG.modules.router_freq_scale))
    CFG.modules.router_uncertainty_scale = float(getattr(
        args, "router_uncertainty_scale", CFG.modules.router_uncertainty_scale))
    CFG.modules.router_history_scale = float(getattr(
        args, "router_history_scale", CFG.modules.router_history_scale))

    if hasattr(args, "benchmark_dir") and args.benchmark_dir:
        CFG.benchmark_dir = args.benchmark_dir
    if hasattr(args, "output_dir") and args.output_dir:
        CFG.output_dir = args.output_dir
    if hasattr(args, "seed") and args.seed is not None:
        CFG.seed = int(args.seed)

    return CFG
