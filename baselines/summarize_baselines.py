#!/usr/bin/env python3
"""Generate CSV and Markdown tables from baseline manifests."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parent
COLUMNS = (
    "id",
    "display_name",
    "venue_year",
    "architecture",
    "history",
    "drug_knowledge",
    "prediction_mode",
    "safety",
    "objective",
    "training_stages",
    "data_view",
    "selection_metric",
    "decoding",
    "equivalence_status",
)


def nested(data: dict[str, Any], *keys: str, default: Any = "") -> Any:
    value: Any = data
    for key in keys:
        if not isinstance(value, dict):
            return default
        value = value.get(key, default)
    return value


def text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, list):
        return "; ".join(str(item) for item in value)
    return str(value)


def manifest_row(data: dict[str, Any]) -> dict[str, str]:
    venue = text(nested(data, "paper", "venue"))
    year = text(nested(data, "paper", "year"))
    schema = text(nested(data, "data", "canonical_schema"))
    return {
        "id": text(data.get("id")),
        "display_name": text(data.get("display_name")),
        "venue_year": " ".join(item for item in (venue, year) if item),
        "architecture": text(nested(data, "features", "architecture_family")),
        "history": text(nested(data, "features", "history_mechanism")),
        "drug_knowledge": text(nested(data, "features", "drug_knowledge")),
        "prediction_mode": text(nested(data, "task", "prediction_mode")),
        "safety": text(nested(data, "features", "safety_mechanism")),
        "objective": text(nested(data, "features", "objective")),
        "training_stages": text(nested(data, "features", "training_stages", default=[])),
        "data_view": schema.rsplit("/", 1)[-1] if schema else "",
        "selection_metric": text(nested(data, "selection", "metric")),
        "decoding": text(nested(data, "decoding", "policy")),
        "equivalence_status": text(data.get("equivalence_status")),
    }


def markdown(rows: list[dict[str, str]]) -> str:
    selected = (
        "display_name",
        "architecture",
        "history",
        "drug_knowledge",
        "prediction_mode",
        "safety",
        "training_stages",
        "data_view",
        "decoding",
        "equivalence_status",
    )
    labels = {
        "display_name": "Baseline",
        "architecture": "Architecture",
        "history": "History",
        "drug_knowledge": "Drug Knowledge",
        "prediction_mode": "Prediction",
        "safety": "Safety",
        "training_stages": "Stages",
        "data_view": "Data View",
        "decoding": "Decoding",
        "equivalence_status": "Status",
    }

    def clean(value: str) -> str:
        return value.replace("|", "\\|").replace("\n", " ")

    lines = [
        "# Baseline Characteristics",
        "",
        "| " + " | ".join(labels[key] for key in selected) + " |",
        "| " + " | ".join("---" for _ in selected) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(clean(row[key]) for key in selected) + " |")
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results")
    args = parser.parse_args()

    paths = sorted((ROOT / "manifests").glob("*/baseline.json"))
    rows = [manifest_row(json.loads(path.read_text(encoding="utf-8-sig"))) for path in paths]
    rows.sort(key=lambda row: row["display_name"].lower())
    args.output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.output_dir / "baseline_characteristics.csv"
    md_path = args.output_dir / "baseline_characteristics.md"
    with csv_path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    md_path.write_text(markdown(rows), encoding="utf-8")
    print(f"[SAVED] {csv_path}")
    print(f"[SAVED] {md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

