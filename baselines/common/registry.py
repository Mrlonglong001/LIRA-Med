"""Baseline metadata and paper/source default configurations."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class BaselineSpec:
    id: str
    display_name: str
    source_dir: str
    entrypoint: str
    data_view: str
    defaults: dict[str, Any]
    prediction_export: str

    def entrypoint_path(self, baseline_root: Path) -> Path:
        return baseline_root / self.entrypoint


SPECS = {
    "safedrug": BaselineSpec(
        id="safedrug",
        display_name="SafeDrug",
        source_dir="SafeDrug-mian",
        entrypoint="SafeDrug-mian/src/run.py",
        data_view="common",
        defaults={"epochs": 50, "dim": 64, "lr": 2e-4, "target_ddi": 0.06, "kp": 0.05},
        prediction_export="dense_npz",
    ),
    "molerec": BaselineSpec(
        id="molerec",
        display_name="MoleRec",
        source_dir="MoleRec-master",
        entrypoint="MoleRec-master/src/run.py",
        data_view="molerec",
        defaults={"epochs": 50, "dim": 64, "lr": 5e-4, "dropout": 0.7, "target_ddi": 0.06, "coef": 2.5},
        prediction_export="test_mode_dense_npz",
    ),
    "raremed": BaselineSpec(
        id="raremed",
        display_name="RAREMed",
        source_dir="RAREMed-main",
        entrypoint="RAREMed-main/src/run.py",
        data_view="common",
        defaults={
            "epochs": 50,
            "pretrain_epochs": 30,
            "pretrain_nsp": True,
            "pretrain_mask": True,
            "early_stop": 10,
            "batch_size": 1,
            "embed_dim": 512,
            "encoder_layers": 3,
            "nhead": 4,
            "adapter_dim": 128,
            "lr": 1e-5,
            "dropout": 0.3,
            "weight_decay": 0.1,
            "weight_multi": 0.03,
            "weight_ddi": 0.7,
        },
        prediction_export="model_specific_evaluator",
    ),
    "cognet": BaselineSpec(
        id="cognet",
        display_name="COGNet",
        source_dir="COGNet-master",
        entrypoint="COGNet-master/src/run.py",
        data_view="common",
        defaults={"epochs": 50, "lr": 1e-4, "batch_size": 16, "emb_dim": 64, "max_len": 45, "beam_size": 4},
        prediction_export="autoregressive_ranked_npz",
    ),
    "vita": BaselineSpec(
        id="vita",
        display_name="VITA",
        source_dir="VITA-main",
        entrypoint="VITA-main/codes/run.py",
        data_view="common",
        defaults={"epochs": 100, "lr": 1e-3, "batch_size": 16, "emb_dim": 64, "gumbel_tau": 0.6, "max_len": 45, "beam_size": 4},
        prediction_export="autoregressive_ranked_npz",
    ),
    "carmen": BaselineSpec(
        id="carmen",
        display_name="Carmen",
        source_dir="Carmen-main",
        entrypoint="Carmen-main/src/run.py",
        data_view="common",
        defaults={
            "epochs": 400,
            "early_stop": 30,
            "lr": 5e-4,
            "weight_decay": 1e-5,
            "dim": 64,
            "target_ddi": 0.005,
            "kp": 0.05,
            "encoder": "main",
            "num_layer": 5,
            "gnn_type": "gat",
            "dropout": 0.0,
            "ddi_encoding": True,
            "p_or_m": "minus",
            "JK": "last",
        },
        prediction_export="dense_npz",
    ),
    "medalign": BaselineSpec(
        id="medalign",
        display_name="MedAlign",
        source_dir="MedAlign-main",
        entrypoint="MedAlign-main/src/run.py",
        data_view="medalign",
        defaults={
            "epochs": 1000,
            "seed": 2023,
            "dim": 64,
            "lr": 5e-4,
            "batch_size": 32,
            "weight_decay": 0.0,
            "target_ddi": 0.06,
            "kp": 0.08,
            "history": 3,
        },
        prediction_export="dense_npz",
    ),
}


def get_spec(model_id: str) -> BaselineSpec:
    try:
        return SPECS[model_id.lower()]
    except KeyError as exc:
        raise ValueError(f"Unknown baseline {model_id!r}; choose from {', '.join(SPECS)}") from exc
