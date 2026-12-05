"""Run Static, Reactive, and Percentile baseline policies on steady and flash_crowd."""

from __future__ import annotations

import argparse

import pandas as pd

from memsim.metrics import compute_metrics
from memsim.node import run_simulation
from memsim.policies import PercentilePolicy, Policy, ReactiveThresholdPolicy, StaticPolicy
from memsim.workloads import generate_workload, scenario_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare baseline memory policies on steady and flash_crowd scenarios."
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument(
        "--steps",
        type=int,
        default=10080,
        help="Number of 1-minute steps (default: 10080 = 1 week).",
    )
    return parser.parse_args()


def _build_policies() -> list[Policy]:
    return [
        StaticPolicy(),
        ReactiveThresholdPolicy(),
        PercentilePolicy(),
    ]


def main() -> None:
    args = parse_args()
    rows: list[dict[str, float | int | str]] = []

    for scen_name in ("steady", "flash_crowd"):
        cfg = scenario_config(scen_name, num_steps=args.steps, seed=args.seed)
        demand = generate_workload(cfg)

        for policy in _build_policies():
            result = run_simulation(cfg, demand, policy)
            metrics = compute_metrics(result)
            rows.append({"scenario": scen_name, **metrics})

    table = pd.DataFrame(rows)
    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 200)
    pd.set_option("display.float_format", lambda x: f"{x:,.2f}" if abs(x) >= 10 else f"{x:.4f}")
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
