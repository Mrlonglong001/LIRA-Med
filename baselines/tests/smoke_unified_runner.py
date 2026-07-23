#!/usr/bin/env python3
"""Dependency-light smoke test for the unified baseline orchestration layer."""

from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path


BASELINE_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = BASELINE_ROOT.parents[1]
RUNNER = BASELINE_ROOT / "run_baseline.py"
DATA_ROOT = PROJECT_ROOT / "data"


def run(*args: str) -> None:
    command = [sys.executable, "-B", str(RUNNER), *args]
    print("[SMOKE] " + subprocess.list2cmdline(command))
    subprocess.run(command, check=True)


def main() -> int:
    run("list")
    run("doctor", "--dataset", "MIMIC-III", "--data-root", str(DATA_ROOT))
    with tempfile.TemporaryDirectory(prefix="lira-baseline-smoke-") as output_root:
        run(
            "train",
            "--model",
            "all",
            "--dataset",
            "MIMIC-III",
            "--data-root",
            str(DATA_ROOT),
            "--output-root",
            output_root,
            "--seed",
            "42",
            "--dry-run",
            "--continue-on-error",
        )
    print("[SMOKE] unified baseline orchestration passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

