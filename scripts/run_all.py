"""Reproduce the full simulation, forecasting, and figure pipeline from processed data."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Reproduce forecaster training, simulation experiments, and figures."
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Run quick smoke pipeline (3 seeds, 1 simulated day).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=None,
        help="Worker processes for run_experiments.py (default: bounded CPU count).",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/experiments.yaml"),
        help="Experiment configuration YAML (default: configs/experiments.yaml).",
    )
    return parser.parse_args()


def _run_step(label: str, cmd: list[str], env: dict[str, str]) -> None:
    print(f"\n=== {label} ===")
    print("Running:", " ".join(cmd))
    subprocess.run(cmd, cwd=ROOT, env=env, check=True)


def main() -> None:
    args = parse_args()
    t0 = time.perf_counter()

    env = dict(os.environ)
    src_path = str(ROOT / "src")
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{src_path}{os.pathsep}{existing_pp}" if existing_pp else src_path

    alibaba_parquet = ROOT / "data" / "processed" / "alibaba_mem.parquet"

    # 1. Train LightGBM P90 forecaster if processed Alibaba data is present
    if alibaba_parquet.exists():
        _run_step(
            "Step 1/4: Train LightGBM P90 Forecaster on Alibaba Trace",
            [sys.executable, "scripts/train_forecaster.py"],
            env,
        )
    else:
        print(
            "\n=== Step 1/4: Skipping train_forecaster.py ==="
            f"\nProcessed trace not found at {alibaba_parquet}."
            "\nSee scripts/download_alibaba.md and run "
            "`python scripts/explore_alibaba.py --prepare` to include Alibaba traces."
            "\nContinuing with synthetic workloads and disjoint synthetic fallback model."
        )

    # 2. Verify forecaster inside simulator
    check_steps = "720" if args.quick else "1440"
    _run_step(
        "Step 2/4: Check Forecast Accuracy Inside Simulator",
        [sys.executable, "scripts/check_forecast_in_sim.py", "--steps", check_steps],
        env,
    )

    # 3. Run experiments (grid + packing)
    exp_cmd = [
        sys.executable,
        "scripts/run_experiments.py",
        "--config",
        str(args.config),
    ]
    if args.quick:
        exp_cmd.append("--quick")
    if args.workers is not None:
        exp_cmd.extend(["--workers", str(args.workers)])
    _run_step("Step 3/4: Run Memory Arbitration Experiments", exp_cmd, env)

    # 4. Generate all figures and results/RESULTS.md
    _run_step(
        "Step 4/4: Generate Figures and RESULTS.md",
        [sys.executable, "scripts/make_figures.py", "--config", str(args.config)],
        env,
    )

    elapsed = time.perf_counter() - t0
    print(f"\nAll pipeline steps completed in {elapsed:.1f}s.")


if __name__ == "__main__":
    main()
