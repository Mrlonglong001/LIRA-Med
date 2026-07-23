"""Fast checks for the unified baseline fairness contract."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "Carmen-main" / "src"))

from common.ehr_graph import build_train_ehr_adjacency, graph_edge_count
from eval_npz_gt_frequency import native_prediction
from models_gnn import GNN


def test_train_only_graph_builder():
    train = [[[[], [], [0, 1]]], [[[], [], [1, 2]]]]
    held_out = [[[[], [], [2, 3]]]]
    train_graph = build_train_ehr_adjacency(train, 4)
    full_graph = build_train_ehr_adjacency(train + held_out, 4)
    assert graph_edge_count(train_graph) == 2
    assert graph_edge_count(full_graph) == 3
    assert train_graph[2, 3] == 0


def test_model_entrypoints_do_not_load_full_ehr_graph():
    for relative in ("COGNet-master/src/run.py", "VITA-main/codes/run.py"):
        source = (ROOT / relative).read_text(encoding="utf-8")
        assert "build_train_ehr_adjacency(data[:split_point]" in source
        assert "dill.load(open(ehr_adj_path" not in source


def test_carmen_message_dispelling_forward_and_gradient():
    edge_index = torch.tensor([[0, 1, 1, 2], [1, 0, 2, 1]], dtype=torch.long)
    model = GNN(
        p_or_m="minus",
        device=torch.device("cpu"),
        num_layer=2,
        emb_dim=8,
        gnn_type="gat",
    )
    output = model(torch.rand(3, 1), edge_index)
    assert output.shape == (3, 8)
    assert torch.isfinite(output).all()
    output.square().mean().backward()
    assert all(parameter.grad is not None for parameter in model.parameters())


def test_native_prediction_precedence():
    y_prob = np.asarray([[0.9, 0.1], [0.6, 0.4]], dtype=np.float32)
    exported = np.asarray([[0, 1], [1, 1]], dtype=np.int8)
    pred, policy = native_prediction(
        {
            "y_pred_native": exported,
            "prediction_policy": np.asarray(["autoregressive_beam_search"]),
        },
        y_prob,
        threshold=0.5,
    )
    assert np.array_equal(pred, exported)
    assert policy == "autoregressive_beam_search"


def test_grid_parameters_are_effective():
    script = (ROOT / "run_baseline_grid_mimiciii_3080.sh").read_text(encoding="utf-8")
    assert 'GRID_VERSION="${GRID_VERSION:-fairv3}"' in script
    assert "weight_multi in 0.01 0.03 0.05" in script
    assert "gumbel_tau in 0.4 0.6" in script
    assert "weight_decay in 0 0.00001 0.0001" in script
    assert "for dim in 64 128" not in script.split("vita)", 1)[1].split("safedrug)", 1)[0]
    assert "produced no validation_metrics.json" in script
    assert 'r["status"] == "done"' in script
    assert "max_jaccard - float" in script


def test_all_training_entrypoints_export_validation_evidence():
    files = (
        "SafeDrug-mian/src/run.py",
        "MoleRec-master/src/training.py",
        "RAREMed-main/src/run.py",
        "COGNet-master/src/run.py",
        "VITA-main/codes/run.py",
        "Carmen-main/src/run.py",
        "MedAlign-main/src/trainer.py",
    )
    for relative in files:
        source = (ROOT / relative).read_text(encoding="utf-8-sig")
        assert "validation_metrics.json" in source, relative


if __name__ == "__main__":
    tests = [value for name, value in globals().items() if name.startswith("test_")]
    for test in tests:
        test()
        print(f"[PASS] {test.__name__}")
