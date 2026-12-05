"""Plot 5 sample tenants from a synthetic workload scenario."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt

from memsim.workloads import SCENARIO_NAMES, scenario


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot 5 tenants from a synthetic workload scenario."
    )
    parser.add_argument(
        "--scenario",
        choices=SCENARIO_NAMES,
        default="flash_crowd",
        help="Workload scenario to plot (default: flash_crowd).",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument(
        "--steps",
        type=int,
        default=10080,
        help="Number of 1-minute steps to simulate (default: 10080 = 1 week).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output image path (default: data/workload_<scenario>.png).",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Display the plot interactively in a window.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    df = scenario(args.scenario, num_steps=args.steps, step_seconds=60, seed=args.seed)

    # Pick 5 representative tenants spanning gold, silver, and bronze tiers
    sample_indices = [0, 1, 4, 9, 12]
    selected_cols = [df.columns[i] for i in sample_indices if i < len(df.columns)]
    time_hours = df.index.to_numpy() / 60.0

    fig, axes = plt.subplots(
        len(selected_cols), 1, figsize=(12, 9), sharex=True, constrained_layout=True
    )
    if len(selected_cols) == 1:
        axes = [axes]

    for ax, col in zip(axes, selected_cols):
        ax.plot(time_hours, df[col], linewidth=0.9)
        ax.set_ylabel("MB")
        ax.set_title(f"Tenant: {col}")
        ax.grid(True, alpha=0.3)

    axes[-1].set_xlabel("Time (hours)")
    fig.suptitle(
        f"Workload Scenario: {args.scenario} (seed={args.seed}, {args.steps} steps)",
        fontsize=13,
    )

    output_path = args.output or Path("data") / f"workload_{args.scenario}.png"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    print(f"Saved workload plot to {output_path}")

    if args.show:
        plt.show()
    else:
        plt.close(fig)


if __name__ == "__main__":
    main()
