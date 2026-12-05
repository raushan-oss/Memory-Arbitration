"""Explore prepared Alibaba Cluster Trace 2018 memory data and plot sample containers."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import pandas as pd

from memsim.config import AlibabaDataConfig
from memsim.data.alibaba import load_alibaba_workload, prepare_alibaba_data


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Print statistics and plot sample containers from Alibaba trace."
    )
    parser.add_argument(
        "--prepare",
        action="store_true",
        help="Run chunked preprocessing from data/raw/ before exploring.",
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/processed/alibaba_mem.parquet"),
        help="Path to processed parquet file (default: data/processed/alibaba_mem.parquet).",
    )
    parser.add_argument(
        "--scale-mb",
        type=float,
        default=1.0,
        help="Scale factor from Alibaba relative units to MB (default: 1.0).",
    )
    parser.add_argument(
        "--num-containers",
        type=int,
        default=5,
        help="Number of sample containers to plot (default: 5).",
    )
    parser.add_argument(
        "--max-ffill-steps",
        type=int,
        default=AlibabaDataConfig.max_ffill_steps,
        help="Max interior gap steps to forward-fill (default: 5; relaxes if insufficient).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/processed/alibaba_preview.png"),
        help="Output plot path (default: data/processed/alibaba_preview.png).",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Display the plot interactively.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = AlibabaDataConfig(
        mem_scale_mb=args.scale_mb,
        max_ffill_steps=args.max_ffill_steps,
    )

    if args.prepare:
        prepare_alibaba_data(cfg, relax_gap_if_insufficient=True)

    if not args.input.exists():
        print(
            f"Processed file not found at {args.input}.\n"
            "Please download container_meta.csv and container_usage.csv per "
            "scripts/download_alibaba.md, then run:\n"
            "  python scripts/explore_alibaba.py --prepare",
            file=sys.stderr,
        )
        raise SystemExit(1)

    df = load_alibaba_workload(args.input, mem_scale_mb=args.scale_mb)
    duration_hours = (len(df) * cfg.step_seconds) / 3600.0
    agg = df.sum(axis=1)

    print("=== Alibaba Memory Trace Summary ===")
    print(f"File:          {args.input}")
    print(f"Shape:         {df.shape[0]} steps x {df.shape[1]} containers")
    print(f"Duration:      {duration_hours:.2f} hours (at {cfg.step_seconds}s/step)")
    print(f"Scale factor:  {args.scale_mb} (note: Alibaba values are normalized relative units)")
    print(
        f"Aggregate sum: min={agg.min():.2f}, mean={agg.mean():.2f}, "
        f"p95={agg.quantile(0.95):.2f}, max={agg.max():.2f}"
    )

    stats = pd.DataFrame(
        {
            "mean": df.mean(),
            "std": df.std(),
            "p95": df.quantile(0.95),
            "max": df.max(),
            "zero_frac": (df == 0.0).mean(),
        }
    )
    print("\nFirst 10 containers:")
    print(stats.head(10).to_string())

    sample_cols = list(df.columns[: min(args.num_containers, df.shape[1])])
    time_hours = df.index.to_numpy() * (cfg.step_seconds / 3600.0)

    fig, axes = plt.subplots(
        len(sample_cols), 1, figsize=(12, 9), sharex=True, constrained_layout=True
    )
    if len(sample_cols) == 1:
        axes = [axes]

    for ax, col in zip(axes, sample_cols):
        ax.plot(time_hours, df[col], linewidth=0.9)
        ax.set_ylabel("Units" if args.scale_mb == 1.0 else "MB")
        ax.set_title(f"Container: {col}")
        ax.grid(True, alpha=0.3)

    axes[-1].set_xlabel("Time (hours)")
    fig.suptitle(f"Alibaba Trace Sample ({len(sample_cols)} containers)", fontsize=13)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=150)
    print(f"\nSaved preview plot to {args.output}")

    if args.show:
        plt.show()
    else:
        plt.close(fig)


if __name__ == "__main__":
    main()
