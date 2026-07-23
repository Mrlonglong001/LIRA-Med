"""Summarize dynamic-router trials without selecting on test metrics."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from statistics import mean


def latest(paths):
    paths = list(paths)
    return max(paths, key=lambda path: path.stat().st_mtime) if paths else None


def scalar(summary, key):
    value = summary.get(key, {})
    if isinstance(value, dict):
        return value.get("mean")
    return value


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    args = parser.parse_args()
    root = Path(args.root).resolve()
    manifest = root / "search_manifest.tsv"
    if not manifest.exists():
        raise FileNotFoundError(manifest)

    with manifest.open("r", encoding="utf-8", newline="") as handle:
        configs = list(csv.DictReader(handle, delimiter="\t"))

    rows = []
    for config in configs:
        trial_root = root / config["id"]
        summary_path = latest(trial_root.glob("summary_*.json"))
        histories = []
        for history_path in trial_root.glob("hacrec_atc3_*/training_history.json"):
            try:
                histories.append(json.loads(history_path.read_text(encoding="utf-8")))
            except (OSError, json.JSONDecodeError):
                pass
        best_val = [
            float(item["best_val_loss"])
            for item in histories
            if item.get("best_val_loss") is not None
        ]
        summary = {}
        if summary_path is not None:
            try:
                summary = json.loads(summary_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                summary = {}
        row = dict(config)
        row.update({
            "completed_runs": len(best_val),
            "mean_best_val_loss": mean(best_val) if best_val else None,
            "test_jaccard_diagnostic": scalar(summary, "jaccard"),
            "test_f1_sample_diagnostic": scalar(summary, "f1_sample"),
            "test_prauc_diagnostic": scalar(summary, "prauc"),
            "test_marginB20_diagnostic": scalar(summary, "marginB20"),
            "test_rankRate_diagnostic": scalar(summary, "rankRate"),
            "test_ddi_rate_diagnostic": scalar(summary, "ddi_rate"),
        })
        rows.append(row)

    rows.sort(key=lambda row: (
        row["mean_best_val_loss"] is None,
        row["mean_best_val_loss"] if row["mean_best_val_loss"] is not None else float("inf"),
    ))
    for rank, row in enumerate(rows, 1):
        row["validation_rank"] = rank

    json_path = root / "dynamic_router_search_summary.json"
    csv_path = root / "dynamic_router_search_summary.csv"
    md_path = root / "dynamic_router_search_summary.md"
    json_path.write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")

    fields = list(rows[0].keys()) if rows else []
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    def fmt(value):
        return "-" if value is None else f"{float(value):.6f}"

    lines = [
        "# Dynamic router search summary",
        "",
        "Configurations are ranked only by mean best validation loss. Test metrics are diagnostic and must not be used for hyperparameter selection.",
        "",
        "| Rank | ID | Runs | Val loss | Jaccard* | PRAUC* | MarginB20* | RankRate* |",
        "|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['validation_rank']} | {row['id']} | {row['completed_runs']} | "
            f"{fmt(row['mean_best_val_loss'])} | "
            f"{fmt(row['test_jaccard_diagnostic'])} | "
            f"{fmt(row['test_prauc_diagnostic'])} | "
            f"{fmt(row['test_marginB20_diagnostic'])} | "
            f"{fmt(row['test_rankRate_diagnostic'])} |"
        )
    lines.extend([
        "",
        "`*` Test-set diagnostic only. Re-run the top validation configurations with the fixed five seeds before drawing conclusions.",
        "",
    ])
    md_path.write_text("\n".join(lines), encoding="utf-8")
    print(md_path)


if __name__ == "__main__":
    main()

