"""Portable data resolution, validation, fingerprinting, and split reporting."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from common.ehr_graph import build_train_ehr_adjacency, graph_edge_count


DATASET_ALIASES = {
    "mimic-iii": "MIMIC-III",
    "mimic3": "MIMIC-III",
    "miii": "MIMIC-III",
    "iii": "MIMIC-III",
    "mimic-iv": "MIMIC-IV",
    "mimic4": "MIMIC-IV",
    "miv": "MIMIC-IV",
    "iv": "MIMIC-IV",
}

VIEW_REQUIRED_FILES = {
    "common": (
        "records_final.pkl",
        "voc_final.pkl",
        "ddi_A_final.pkl",
        "ddi_mask_H.pkl",
        "ehr_adj_final.pkl",
        "atc3toSMILES.pkl",
    ),
    "molerec": (
        "records_final.pkl",
        "voc_final.pkl",
        "ddi_A_final.pkl",
        "ddi_mask_H.pkl",
        "atc3toSMILES.pkl",
        "idx2SMILES.pkl",
        "substructure_smiles.pkl",
    ),
    "medalign": (
        "records_final.pkl",
        "voc_final.pkl",
        "ddi_A_final.pkl",
        "ddi_mask_H.pkl",
        "atc3toSMILES.pkl",
        "drug_smile.pkl",
        "drug_text_embs.pkl",
        "smile_sub_b.pkl",
        "smile_sub_voc_b.pkl",
        "smile_sub_degree_b.pkl",
        "smile_sub_recency_b.pkl",
    ),
}

CORE_SHARED_FILES = (
    "records_final.pkl",
    "voc_final.pkl",
    "ddi_A_final.pkl",
    "atc3toSMILES.pkl",
)


def require_core_alignment(views: dict[str, Any]) -> None:
    """Fail fast when a model-specific view shadows a different task file."""
    common_hashes = views.get("common", {}).get("core_sha256", {})
    errors: list[str] = []
    for view in ("molerec", "medalign"):
        view_hashes = views.get(view, {}).get("core_sha256", {})
        for name in CORE_SHARED_FILES:
            if name in view_hashes and view_hashes[name] != common_hashes.get(name):
                errors.append(f"{view}/{name} differs from common/{name}")
    if errors:
        raise ValueError("Core dataset alignment failed: " + "; ".join(errors))


def project_root() -> Path:
    return Path(__file__).resolve().parents[3]


def normalize_dataset(value: str) -> str:
    normalized = DATASET_ALIASES.get(str(value).strip().lower(), str(value).strip())
    if normalized not in {"MIMIC-III", "MIMIC-IV"}:
        raise ValueError(f"Unsupported dataset {value!r}; expected MIMIC-III or MIMIC-IV")
    return normalized


def resolve_data_root(value: str | os.PathLike[str] | None = None) -> Path:
    candidate = value or os.environ.get("BASELINE_DATAHUB") or os.environ.get("LIRA_DATA_ROOT")
    root = Path(candidate).expanduser() if candidate else project_root() / "data"
    root = root.resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Data root does not exist: {root}")
    return root


def resolve_view(data_root: Path, dataset: str, view: str) -> Path:
    dataset = normalize_dataset(dataset)
    if view not in VIEW_REQUIRED_FILES:
        raise ValueError(f"Unknown data view {view!r}")
    path = data_root / dataset / view
    if not path.is_dir():
        raise FileNotFoundError(f"Dataset view does not exist: {path}")
    return path


def sha256(path: Path, block_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            block = handle.read(block_size)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def validate_view(path: Path, view: str) -> list[str]:
    return [name for name in VIEW_REQUIRED_FILES[view] if not (path / name).is_file()]


def ordered_split_ranges(patient_count: int) -> dict[str, dict[str, int]]:
    train_end = int(patient_count * 2 / 3)
    test_end = train_end + int((patient_count - train_end) / 2)
    return {
        "train": {"start": 0, "end": train_end, "patients": train_end},
        "test": {"start": train_end, "end": test_end, "patients": test_end - train_end},
        "validation": {
            "start": test_end,
            "end": patient_count,
            "patients": patient_count - test_end,
        },
    }


def _load_records(path: Path) -> Any:
    try:
        import dill
    except ImportError as exc:
        raise RuntimeError("dill is required to inspect records_final.pkl") from exc
    with path.open("rb") as handle:
        return dill.load(handle)


def _visit_count(patients: Iterable[Any]) -> int:
    return sum(len(patient) for patient in patients)


def _avg_medications(patients: Iterable[Any]) -> float:
    counts = [len(visit[2]) for patient in patients for visit in patient]
    return float(sum(counts) / len(counts)) if counts else 0.0


def split_manifest(common_dir: Path) -> dict[str, Any]:
    records_path = common_dir / "records_final.pkl"
    records = _load_records(records_path)
    ranges = ordered_split_ranges(len(records))
    splits: dict[str, Any] = {}
    for name, bounds in ranges.items():
        patients = records[bounds["start"] : bounds["end"]]
        splits[name] = {
            **bounds,
            "visits": _visit_count(patients),
            "avg_ground_truth_medications": _avg_medications(patients),
        }
    return {
        "policy": "ordered_patient_2_1_1",
        "description": "train=first 2/3, test=first half of remainder, validation=last half",
        "patient_count": len(records),
        "records_sha256": sha256(records_path),
        "splits": splits,
    }


def ehr_graph_audit(common_dir: Path) -> dict[str, Any]:
    records = _load_records(common_dir / "records_final.pkl")
    try:
        import dill
    except ImportError as exc:
        raise RuntimeError("dill is required to inspect ehr_adj_final.pkl") from exc
    with (common_dir / "ehr_adj_final.pkl").open("rb") as handle:
        stored = np.asarray(dill.load(handle))
    train_end = int(len(records) * 2 / 3)
    train_graph = build_train_ehr_adjacency(records[:train_end], stored.shape[0])
    full_graph = build_train_ehr_adjacency(records, stored.shape[0])
    stored_binary = stored > 0
    train_binary = train_graph > 0
    full_binary = full_graph > 0
    return {
        "runtime_policy": "rebuild_from_training_patients",
        "train_edges": graph_edge_count(train_graph),
        "full_edges": graph_edge_count(full_graph),
        "stored_edges": graph_edge_count(stored),
        "stored_matches_train": bool(np.array_equal(stored_binary, train_binary)),
        "stored_matches_full": bool(np.array_equal(stored_binary, full_binary)),
        "held_out_only_edges_excluded": int(
            np.triu(full_binary & ~train_binary, k=1).sum()
        ),
    }


def build_data_report(data_root: Path, dataset: str, selected_view: str) -> dict[str, Any]:
    dataset = normalize_dataset(dataset)
    views: dict[str, Any] = {}
    for view in VIEW_REQUIRED_FILES:
        path = data_root / dataset / view
        missing = validate_view(path, view) if path.is_dir() else list(VIEW_REQUIRED_FILES[view])
        views[view] = {
            "path": str(path),
            "exists": path.is_dir(),
            "missing_required": missing,
        }
        if path.is_dir():
            views[view]["core_sha256"] = {
                name: sha256(path / name) for name in CORE_SHARED_FILES if (path / name).is_file()
            }

    common_hashes = views["common"].get("core_sha256", {})
    core_alignment = {}
    for view in ("medalign", "molerec"):
        hashes = views[view].get("core_sha256", {})
        core_alignment[view] = {
            name: hashes.get(name) == common_hashes.get(name)
            for name in CORE_SHARED_FILES
            if name in common_hashes and name in hashes
        }

    require_core_alignment(views)

    selected_path = resolve_view(data_root, dataset, selected_view)
    missing = validate_view(selected_path, selected_view)
    if missing:
        raise FileNotFoundError(f"Missing required files in {selected_path}: {', '.join(missing)}")

    return {
        "schema_version": 1,
        "dataset": dataset,
        "data_root": str(data_root),
        "selected_view": selected_view,
        "selected_path": str(selected_path),
        "canonical_core_path": str(data_root / dataset / "common"),
        "canonical_core_files": {
            name: str(data_root / dataset / "common" / name)
            for name in CORE_SHARED_FILES
        },
        "views": views,
        "core_alignment_with_common": core_alignment,
        "split_manifest": split_manifest(data_root / dataset / "common"),
        "ehr_graph_audit": ehr_graph_audit(data_root / dataset / "common"),
        "notes": [
            "Every baseline reads records_final.pkl, voc_final.pkl, ddi_A_final.pkl and atc3toSMILES.pkl from common.",
            "Model-specific views provide only additional assets required by that algorithm.",
            "Duplicate core files in model-specific views are audited and must remain byte-identical to common.",
            "COGNet and VITA rebuild EHR adjacency from training patients; the stored full-data graph is audited but not loaded by either model.",
        ],
    }


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
