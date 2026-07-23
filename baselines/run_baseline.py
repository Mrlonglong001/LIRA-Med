#!/usr/bin/env python3
"""Unified training and data-audit entrypoint for all vendored baselines."""

from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from common.datahub import build_data_report, normalize_dataset, project_root, resolve_data_root, write_json
from common.registry import SPECS, BaselineSpec, get_spec


BASELINE_ROOT = Path(__file__).resolve().parent
MANIFEST_ROOT = BASELINE_ROOT / "manifests"


def parse_value(value: str) -> Any:
    try:
        return json.loads(value)
    except json.JSONDecodeError:
        return value


def parse_overrides(values: list[str]) -> dict[str, Any]:
    overrides: dict[str, Any] = {}
    for item in values:
        if "=" not in item:
            raise ValueError(f"Invalid --set value {item!r}; expected KEY=VALUE")
        key, value = item.split("=", 1)
        key = key.strip().replace("-", "_")
        if not key:
            raise ValueError(f"Invalid empty key in --set {item!r}")
        overrides[key] = parse_value(value.strip())
    return overrides


def append_flag(command: list[str], flag: str, value: Any) -> None:
    command.extend([flag, str(value)])


def resolved_config(spec: BaselineSpec, args: argparse.Namespace) -> dict[str, Any]:
    config = dict(spec.defaults)
    for name in ("epochs", "lr", "batch_size", "dropout", "weight_decay"):
        value = getattr(args, name, None)
        if value is not None:
            config[name] = value
    overrides = parse_overrides(args.set)
    unknown = sorted(set(overrides) - set(config))
    if unknown:
        raise ValueError(
            f"Unknown setting(s) for {spec.id}: {', '.join(unknown)}. "
            f"Available: {', '.join(sorted(config))}"
        )
    config.update(overrides)
    config["seed"] = args.seed
    config["dataset"] = normalize_dataset(args.dataset)
    config["device"] = args.device
    config["config_id"] = args.config_id
    return config


def build_command(spec: BaselineSpec, config: dict[str, Any], entrypoint: Path) -> list[str]:
    command = [sys.executable, "-u", str(entrypoint)]
    model_name = f"{spec.display_name}_seed{config['seed']}_{config['config_id']}"

    if spec.id == "safedrug":
        for flag, key in (("--seeds", "seed"), ("--epochs", "epochs"), ("--dim", "dim"), ("--lr", "lr"), ("--target_ddi", "target_ddi"), ("--kp", "kp")):
            append_flag(command, flag, config[key])
    elif spec.id == "molerec":
        for flag, key in (("--seed", "seed"), ("--epochs", "epochs"), ("--dim", "dim"), ("--lr", "lr"), ("--dp", "dropout"), ("--target_ddi", "target_ddi"), ("--coef", "coef")):
            append_flag(command, flag, config[key])
        append_flag(command, "--model_name", model_name)
        append_flag(command, "--device", 0 if config["device"] >= 0 else -1)
    elif spec.id == "raremed":
        dataset_flag = "mimic-iii" if config["dataset"] == "MIMIC-III" else "mimic-iv"
        for flag, key in (
            ("--seed", "seed"), ("--early_stop", "early_stop"), ("--pretrain_epochs", "pretrain_epochs"),
            ("--batch_size", "batch_size"), ("--embed_dim", "embed_dim"), ("--encoder_layers", "encoder_layers"),
            ("--nhead", "nhead"), ("--adapter_dim", "adapter_dim"), ("--lr", "lr"), ("--dropout", "dropout"),
            ("--weight_decay", "weight_decay"), ("--weight_multi", "weight_multi"), ("--weight_ddi", "weight_ddi"),
        ):
            append_flag(command, flag, config[key])
        append_flag(command, "--cuda", 0 if config["device"] >= 0 else -1)
        append_flag(command, "--dataset", dataset_flag)
        append_flag(command, "--model_name", model_name)
        append_flag(command, "--note", f"Seed_{config['seed']}")
        if config["pretrain_nsp"]:
            command.append("--pretrain_nsp")
        if config["pretrain_mask"]:
            command.append("--pretrain_mask")
    elif spec.id in {"cognet", "vita"}:
        for flag, key in (("--seed", "seed"), ("--epochs", "epochs"), ("--lr", "lr"), ("--batch_size", "batch_size"), ("--emb_dim", "emb_dim"), ("--max_len", "max_len"), ("--beam_size", "beam_size")):
            append_flag(command, flag, config[key])
        if spec.id == "vita":
            append_flag(command, "--gumbel_tau", config["gumbel_tau"])
        append_flag(command, "--model_name", model_name)
    elif spec.id == "carmen":
        for flag, key in (
            ("--seed", "seed"), ("--epoch", "epochs"), ("--early_stop", "early_stop"), ("--lr", "lr"),
            ("--weight_decay", "weight_decay"), ("--dim", "dim"), ("--target_ddi", "target_ddi"),
            ("--kp", "kp"), ("--encoder", "encoder"), ("--num_layer", "num_layer"),
            ("--gnn_type", "gnn_type"), ("--dropout_ratio", "dropout"),
            ("--p_or_m", "p_or_m"), ("--JK", "JK"),
        ):
            append_flag(command, flag, config[key])
        if config["ddi_encoding"]:
            command.append("--ddi_encoding")
        append_flag(command, "--cuda", 0 if config["device"] >= 0 else -1)
        append_flag(command, "--MIMIC", 3 if config["dataset"] == "MIMIC-III" else 4)
        append_flag(command, "--model_name", model_name)
    elif spec.id == "medalign":
        pass
    else:
        raise AssertionError(spec.id)
    return command


def build_environment(spec: BaselineSpec, config: dict[str, Any], data_root: Path, run_dir: Path) -> dict[str, str]:
    environment = os.environ.copy()
    baseline_pythonpath = str(BASELINE_ROOT)
    inherited_pythonpath = environment.get("PYTHONPATH", "")
    if inherited_pythonpath:
        baseline_pythonpath += os.pathsep + inherited_pythonpath
    environment.update(
        {
            "PYTHONUNBUFFERED": "1",
            "PYTHONIOENCODING": "utf-8",
            "BASELINE_DATAHUB": str(data_root),
            "BASELINE_DATASET": config["dataset"],
            "BASELINE_COMMON_DATA": str(data_root / config["dataset"] / "common"),
            "BASELINE_RUN_DIR": str(run_dir),
            "BASELINE_OUTPUT_DIR": str(run_dir),
            "BASELINE_EPOCHS": str(config["epochs"]),
            "BASELINE_SEED": str(config["seed"]),
            "BASELINE_PRED_DIR": str(run_dir / "predictions"),
            "BASELINE_PRED_NPZ": str(
                run_dir / "predictions" / f"{spec.id}_seed{config['seed']}_predictions.npz"
            ),
            "PYTHONPATH": baseline_pythonpath,
        }
    )
    selected_view = data_root / config["dataset"] / spec.data_view
    environment[f"BASELINE_{spec.id.upper()}_DATA"] = str(selected_view)
    if spec.id == "molerec":
        environment["BASELINE_MOLEREC_DATA"] = str(selected_view)
    if spec.id == "medalign":
        environment.update(
            {
                "BASELINE_MEDALIGN_DATA": str(selected_view),
                "BASELINE_MODEL_NAME": f"{spec.display_name}_seed{config['seed']}_{config['config_id']}",
                "BASELINE_LOG_DIR": str(run_dir / "native"),
                "BASELINE_DIM": str(config["dim"]),
                "BASELINE_LR": str(config["lr"]),
                "BASELINE_BATCH_SIZE": str(config["batch_size"]),
                "BASELINE_WEIGHT_DECAY": str(config["weight_decay"]),
                "BASELINE_TARGET_DDI": str(config["target_ddi"]),
                "BASELINE_KP": str(config["kp"]),
                "BASELINE_HISTORY": str(config["history"]),
                "BASELINE_USE_CUDA": "1" if config["device"] >= 0 else "0",
                "BASELINE_GPU": "0" if config["device"] >= 0 else "-1",
            }
        )
    if spec.id == "raremed":
        environment["BASELINE_EPOCHS"] = str(config["epochs"])
    if config["device"] >= 0:
        environment["CUDA_VISIBLE_DEVICES"] = str(config["device"])
    else:
        environment["CUDA_VISIBLE_DEVICES"] = ""
    return environment


def prepare_run(spec: BaselineSpec, args: argparse.Namespace) -> tuple[Path, list[str], dict[str, str]]:
    config = resolved_config(spec, args)
    data_root = resolve_data_root(args.data_root)
    output_root = Path(args.output_root).expanduser().resolve() if args.output_root else project_root() / "outputs" / "baselines"
    run_dir = output_root / config["dataset"] / spec.id / config["config_id"] / f"seed_{config['seed']}"
    work_dir = run_dir / "work"
    work_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "predictions").mkdir(exist_ok=True)

    entrypoint = spec.entrypoint_path(BASELINE_ROOT).resolve()
    if not entrypoint.is_file():
        raise FileNotFoundError(f"Entrypoint not found: {entrypoint}")
    data_report = build_data_report(data_root, config["dataset"], spec.data_view)
    environment = build_environment(spec, config, data_root, run_dir)
    command = build_command(spec, config, entrypoint)

    manifest = MANIFEST_ROOT / spec.id / "baseline.json"
    if manifest.is_file():
        shutil.copy2(manifest, run_dir / "baseline.json")
    write_json(run_dir / "resolved_config.json", config)
    write_json(run_dir / "data_fingerprint.json", data_report)
    write_json(run_dir / "split_manifest.json", data_report["split_manifest"])
    write_json(
        run_dir / "environment.json",
        {
            "python": sys.version,
            "platform": platform.platform(),
            "executable": sys.executable,
            "cuda_visible_devices": environment.get("CUDA_VISIBLE_DEVICES", ""),
            "created_at": datetime.now(timezone.utc).isoformat(),
        },
    )
    write_json(run_dir / "command.json", {"cwd": str(work_dir), "argv": command})
    return run_dir, command, environment


def stream_process(command: list[str], cwd: Path, environment: dict[str, str], log_path: Path) -> int:
    print(f"[RUN] cwd={cwd}")
    print("[RUN] " + subprocess.list2cmdline(command))
    with log_path.open("a", encoding="utf-8", buffering=1) as log:
        process = subprocess.Popen(
            command,
            cwd=cwd,
            env=environment,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
        assert process.stdout is not None
        for line in process.stdout:
            print(line, end="", flush=True)
            log.write(line)
        return process.wait()


def train_one(model_id: str, args: argparse.Namespace) -> int:
    spec = get_spec(model_id)
    run_dir, command, environment = prepare_run(spec, args)
    print(f"[READY] {spec.display_name}: {run_dir}")
    if args.dry_run:
        print("[DRY-RUN] command and manifests generated; training was not started")
        return 0
    code = stream_process(command, run_dir / "work", environment, run_dir / "train.log")
    write_json(
        run_dir / "runtime.json",
        {"return_code": code, "finished_at": datetime.now(timezone.utc).isoformat()},
    )
    if code != 0:
        print(f"[FAILED] {spec.display_name} exited with code {code}", file=sys.stderr)
    else:
        print(f"[DONE] {spec.display_name}: {run_dir}")
    return code


def command_list() -> int:
    print("model\tdata_view\tepochs\tprediction_export")
    for spec in SPECS.values():
        print(f"{spec.id}\t{spec.data_view}\t{spec.defaults['epochs']}\t{spec.prediction_export}")
    return 0


def command_doctor(args: argparse.Namespace) -> int:
    data_root = resolve_data_root(args.data_root)
    dataset = normalize_dataset(args.dataset)
    base_report = build_data_report(data_root, dataset, "common")
    report = {
        "dataset": dataset,
        "data_root": str(data_root),
        "views": base_report["views"],
        "core_alignment_with_common": base_report["core_alignment_with_common"],
        "split_manifest": base_report["split_manifest"],
        "ehr_graph_audit": base_report["ehr_graph_audit"],
    }
    if args.output:
        write_json(Path(args.output), report)
        print(f"[SAVED] {Path(args.output).resolve()}")
    split = report["split_manifest"]["splits"]
    print(f"[DATA] {dataset} root={data_root}")
    for name in ("train", "test", "validation"):
        item = split[name]
        print(
            f"[SPLIT] {name}: patients={item['patients']} visits={item['visits']} "
            f"AvgGT={item['avg_ground_truth_medications']:.6f}"
        )
    for view, values in report["core_alignment_with_common"].items():
        print(f"[ALIGN] {view}: {values}")
    ehr = report["ehr_graph_audit"]
    print(
        f"[EHR-GRAPH] runtime=train-only train_edges={ehr['train_edges']} "
        f"stored_edges={ehr['stored_edges']} excluded_heldout_edges={ehr['held_out_only_edges_excluded']}"
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("list", help="List registered baselines")

    doctor = subparsers.add_parser("doctor", help="Validate data views and ordered split")
    doctor.add_argument("--dataset", default=os.environ.get("BASELINE_DATASET", "MIMIC-III"))
    doctor.add_argument("--data-root")
    doctor.add_argument("--output")

    train = subparsers.add_parser("train", help="Train one or all registered baselines")
    train.add_argument("--model", choices=[*SPECS, "all"], required=True)
    train.add_argument("--dataset", default=os.environ.get("BASELINE_DATASET", "MIMIC-III"))
    train.add_argument("--data-root")
    train.add_argument("--output-root")
    train.add_argument("--config-id", default="paper_default")
    train.add_argument("--seed", type=int, default=42)
    train.add_argument("--device", type=int, default=0, help="Physical GPU id; use -1 for CPU when supported")
    train.add_argument("--epochs", type=int)
    train.add_argument("--lr", type=float)
    train.add_argument("--batch-size", dest="batch_size", type=int)
    train.add_argument("--dropout", type=float)
    train.add_argument("--weight-decay", dest="weight_decay", type=float)
    train.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    train.add_argument("--dry-run", action="store_true")
    train.add_argument("--continue-on-error", action="store_true")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if args.command == "list":
        return command_list()
    if args.command == "doctor":
        return command_doctor(args)
    models = list(SPECS) if args.model == "all" else [args.model]
    final_code = 0
    for model_id in models:
        try:
            code = train_one(model_id, args)
        except Exception as exc:
            print(f"[ERROR] {model_id}: {exc}", file=sys.stderr)
            code = 1
        final_code = final_code or code
        if code and not args.continue_on_error:
            break
    return final_code


if __name__ == "__main__":
    raise SystemExit(main())
