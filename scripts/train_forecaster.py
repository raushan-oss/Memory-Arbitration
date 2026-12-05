"""Train the global LightGBM P90 quantile forecaster and evaluate against baselines."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import warnings

import matplotlib.pyplot as plt
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
import pandas as pd

from memsim.config import ForecastConfig
from memsim.data.alibaba import load_alibaba_workload, split_alibaba_train_val_test
from memsim.forecasting import (
    EWMAForecaster,
    LastValueForecaster,
    LGBMQuantileForecaster,
    SeasonalNaiveForecaster,
)
from memsim.metrics import compute_forecast_metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train LightGBM P90 forecaster on Alibaba trace and compare baselines."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/processed/alibaba_mem.parquet"),
        help="Path to prepared Alibaba parquet file.",
    )
    parser.add_argument(
        "--scale-mb",
        type=float,
        default=1.0,
        help="Scale factor from Alibaba relative units to MB (default: 1.0).",
    )
    parser.add_argument(
        "--horizon",
        type=int,
        default=5,
        help="Forecast peak horizon H in steps (default: 5).",
    )
    parser.add_argument(
        "--quantile",
        type=float,
        default=0.90,
        help="Target quantile (default: 0.90).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for container split and LightGBM.",
    )
    parser.add_argument(
        "--model-out",
        type=Path,
        default=Path("models/lgbm_p90.joblib"),
        help="Output path for trained LightGBM model.",
    )
    parser.add_argument(
        "--metrics-out",
        type=Path,
        default=Path("results/forecast_metrics.csv"),
        help="Output CSV path for forecast evaluation metrics.",
    )
    parser.add_argument(
        "--plot-out",
        type=Path,
        default=Path("results/forecast_actual_vs_pred.png"),
        help="Output PNG path for actual vs. forecast plot.",
    )
    parser.add_argument("--show", action="store_true", help="Display plot interactively.")
    return parser.parse_args()


def _future_peak_targets(series: pd.DataFrame, eval_rows: np.ndarray, horizon: int) -> pd.DataFrame:
    """Compute actual peak over ``[p + 1, p + horizon]`` for each ``p`` in ``eval_rows``."""
    target_steps = series.index.to_numpy(dtype=np.int64)[eval_rows] + 1
    out: dict[str, np.ndarray] = {}
    for col in series.columns:
        vals = series[col].to_numpy(dtype=np.float64)
        peaks = sliding_window_view(vals[1:], horizon).max(axis=1)
        out[str(col)] = peaks[eval_rows]
    return pd.DataFrame(out, index=pd.Index(target_steps, name="step"))


def _baseline_batch_predictions(
    name: str,
    series: pd.DataFrame,
    eval_rows: np.ndarray,
    horizon: int,
    cfg: ForecastConfig,
) -> pd.DataFrame:
    """Fast vectorized equivalents of baseline Forecaster.predict() at ``eval_rows``."""
    target_steps = series.index.to_numpy(dtype=np.int64)[eval_rows] + 1
    if name == "last_value":
        df_pred = series.iloc[eval_rows].copy()
    elif name == "ewma":
        df_pred = series.ewm(alpha=cfg.ewma_alpha, adjust=False).mean().iloc[eval_rows].copy()
    elif name == "seasonal_naive":
        period = cfg.seasonal_period_steps
        out: dict[str, np.ndarray] = {}
        for col in series.columns:
            vals = series[col].to_numpy(dtype=np.float64)
            col_pred = np.empty(len(eval_rows), dtype=np.float64)
            for i, p in enumerate(eval_rows):
                n = int(p) + 1
                if n < period:
                    col_pred[i] = vals[p]
                else:
                    start = n - period
                    end = min(n, start + horizon)
                    col_pred[i] = float(np.max(vals[start:end]))
            out[str(col)] = col_pred
        df_pred = pd.DataFrame(out, index=pd.Index(target_steps, name="step"))
    else:
        raise ValueError(f"Unknown baseline name: {name!r}")

    df_pred.index = pd.Index(target_steps, name="step")
    return df_pred.clip(lower=0.0)


def main() -> None:
    args = parse_args()
    if not args.input.exists():
        print(
            f"Prepared Alibaba trace not found at {args.input}.\n"
            "Follow scripts/download_alibaba.md and run:\n"
            "  python scripts/explore_alibaba.py --prepare",
            file=sys.stderr,
        )
        raise SystemExit(1)

    cfg = ForecastConfig(horizon=args.horizon, quantile=args.quantile, seed=args.seed)
    df = load_alibaba_workload(args.input, mem_scale_mb=args.scale_mb)
    num_steps, num_cols = df.shape
    if num_steps < 100 or num_cols < 2:
        raise ValueError(f"Insufficient trace dimensions {df.shape} for train/val/test split")

    # Split BOTH by container (70% seen / 30% unseen) and by time (70% / 15% / 15%)
    split = split_alibaba_train_val_test(df, seed=args.seed)
    seen_cols = split.seen_cols
    unseen_cols = split.unseen_cols
    t_train_end = split.train_end
    t_val_end = split.val_end

    train_df = df.iloc[:t_train_end][seen_cols]
    val_df = df.iloc[t_train_end:t_val_end][seen_cols]

    lgbm = LGBMQuantileForecaster.from_config(cfg)
    lgbm.fit(train_df, eval_series=val_df)
    lgbm.save(args.model_out)
    print(f"Saved LightGBM model to {args.model_out}")

    # Test evaluation rows: feature row p >= t_val_end - 1 so target [p+1..p+H] lies in test window
    eval_rows = np.arange(t_val_end - 1, num_steps - cfg.horizon, dtype=np.int64)

    forecasters = [
        LastValueForecaster(),
        EWMAForecaster.from_config(cfg),
        SeasonalNaiveForecaster.from_config(cfg),
        lgbm,
    ]

    splits: dict[str, list[str]] = {
        "seen_containers": seen_cols,
        "unseen_containers": unseen_cols,
    }

    metric_rows: list[dict[str, float | str]] = []
    lgbm_test_preds: dict[str, pd.DataFrame] = {}
    actual_targets: dict[str, pd.DataFrame] = {}

    for split_name, cols in splits.items():
        if not cols:
            continue
        sub_df = df[cols]
        y_true_df = _future_peak_targets(sub_df, eval_rows, cfg.horizon)
        actual_targets[split_name] = y_true_df
        y_true_flat = y_true_df.to_numpy(dtype=np.float64).ravel()

        for fc in forecasters:
            if isinstance(fc, LGBMQuantileForecaster):
                y_pred_df = fc.predict_series(sub_df, eval_rows)
                lgbm_test_preds[split_name] = y_pred_df
            else:
                y_pred_df = _baseline_batch_predictions(
                    fc.name, sub_df, eval_rows, cfg.horizon, cfg
                )
            y_pred_flat = y_pred_df.to_numpy(dtype=np.float64).ravel()
            m = compute_forecast_metrics(y_true_flat, y_pred_flat, quantile=cfg.quantile)
            metric_rows.append({"split": split_name, "forecaster": fc.name, **m})

            if isinstance(fc, LGBMQuantileForecaster):
                expected_rate = 1.0 - cfg.quantile
                observed_rate = m["under_prediction_rate"]
                print(
                    f"[{split_name}] {fc.name} under-prediction rate: "
                    f"{observed_rate:.2%} (target ~{expected_rate:.0%})"
                )
                if abs(observed_rate - expected_rate) > 0.05:
                    warnings.warn(
                        f"Under-prediction rate ({observed_rate:.2%}) on {split_name} "
                        f"is far from target {expected_rate:.0%}",
                        stacklevel=2,
                    )

    metrics_df = pd.DataFrame(metric_rows)
    args.metrics_out.parent.mkdir(parents=True, exist_ok=True)
    metrics_df.to_csv(args.metrics_out, index=False)
    print(f"\nSaved forecast metrics to {args.metrics_out}")
    print(metrics_df.to_string(index=False))

    # Plot actual vs. P90 forecast for 4 test containers (2 seen, 2 unseen when available)
    plot_pairs: list[tuple[str, str]] = []
    for c in seen_cols[:2]:
        plot_pairs.append(("seen_containers", c))
    for c in unseen_cols[:2]:
        plot_pairs.append(("unseen_containers", c))

    if plot_pairs:
        fig, axes = plt.subplots(
            len(plot_pairs), 1, figsize=(12, 9), sharex=True, constrained_layout=True
        )
        if len(plot_pairs) == 1:
            axes = [axes]

        for ax, (split_name, col) in zip(axes, plot_pairs):
            yt = actual_targets[split_name][col]
            yp = lgbm_test_preds[split_name][col]
            ax.plot(yt.index, yt.values, label="Actual future peak", linewidth=1.0)
            ax.plot(yp.index, yp.values, label=f"{lgbm.name} forecast", linewidth=1.0, alpha=0.85)
            ax.set_ylabel("Memory")
            ax.set_title(f"{col} ({split_name})")
            ax.legend(loc="upper right", fontsize=8)
            ax.grid(True, alpha=0.3)

        axes[-1].set_xlabel("Test step")
        fig.suptitle(f"Actual vs. {lgbm.name} Peak Forecast (H={cfg.horizon})", fontsize=13)
        args.plot_out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(args.plot_out, dpi=150)
        print(f"Saved actual vs. forecast plot to {args.plot_out}")
        if args.show:
            plt.show()
        else:
            plt.close(fig)


if __name__ == "__main__":
    main()
