"""Run the full (or --quick) experiment grid and summarize results."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from memsim.experiments import load_experiment_config, run_experiments


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run memory arbitration experiments across policies, workloads, and seeds."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/experiments.yaml"),
        help="Path to experiment YAML config (default: configs/experiments.yaml).",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Run quick check (fewer seeds and 1 simulated day).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=None,
        help="Number of worker processes (default: CPU count; 1 = sequential).",
    )
    parser.add_argument(
        "--no-packing",
        action="store_true",
        help="Skip the max-tenants-per-node packing benchmark.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    exp_cfg = load_experiment_config(args.config)

    experiments_df, summary_df, packing_df = run_experiments(
        exp_cfg,
        quick=args.quick,
        workers=args.workers,
        run_packing=not args.no_packing,
    )

    out_dir = Path(exp_cfg.output_dir)
    print(f"Completed {len(experiments_df)} simulation runs.")
    print(f"Saved raw runs to:      {out_dir / 'experiments.csv'}")
    print(f"Saved 95% CI summary to: {out_dir / 'summary.csv'}")

    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 220)

    key_cols = [
        "workload",
        "oversubscription",
        "policy",
        "n_seeds",
        "total_kills_mean",
        "total_kills_ci95",
        "gold_sla_violation_minutes_mean",
        "total_sla_violation_minutes_mean",
        "mean_utilization_mean",
        "jains_fairness_index_mean",
    ]
    available_cols = [c for c in key_cols if c in summary_df.columns]
    print("\n=== Summary (Mean & 95% CI) ===")
    print(summary_df[available_cols].to_string(index=False))

    if packing_df is not None:
        print(f"\nSaved packing capacity to: {out_dir / 'tenants_per_node.csv'}")
        print("\n=== Max Tenants Per Node at Fixed SLA Violation Threshold ===")
        print(packing_df.to_string(index=False))


if __name__ == "__main__":
    main()
