"""Verify ForecastProvider inside the node simulator on synthetic and Alibaba workloads."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
import pandas as pd

from memsim.config import ForecastConfig, TenantSpec
from memsim.forecasting import (
    Forecaster,
    ForecastProvider,
    LastValueForecaster,
    LGBMQuantileForecaster,
)
from memsim.metrics import compute_forecast_metrics
from memsim.node import run_simulation
from memsim.policies.base import assert_no_future_history
from memsim.workloads import alibaba_workload_and_config, generate_workload, scenario_config


class ForecastLoggingPolicy:
    """Dummy policy that logs per-step forecasts while keeping generous limits."""

    def __init__(self, provider: ForecastProvider, name: str = "forecast_logger") -> None:
        self.name = name
        self.provider = provider
        self._limits: dict[str, float] = {}
        self.logged_forecasts: dict[int, dict[str, float]] = {}

    def reset(self, tenants: Sequence[TenantSpec], node_memory_mb: float) -> None:
        self.provider.reset()
        self.logged_forecasts = {}
        share = node_memory_mb / len(tenants) if tenants else 0.0
        self._limits = {t.id: share for t in tenants}

    def decide(
        self,
        step: int,
        history: pd.DataFrame,
        current_limits: dict[str, float],
    ) -> dict[str, float]:
        assert_no_future_history(step, history)
        preds = self.provider.predict(step, history)
        if step >= 1:
            self.logged_forecasts[step] = preds
        return dict(self._limits)


def _evaluate_logged_forecasts(
    usage_df: pd.DataFrame,
    logged: dict[int, dict[str, float]],
    horizon: int,
    quantile: float,
    warmup_steps: int = 60,
) -> dict[str, float]:
    """Compare logged forecasts at step ``s`` against actual peak over ``[s, s + H - 1]``."""
    num_steps = len(usage_df)
    valid_steps = sorted(
        s for s in logged if s >= warmup_steps and s + horizon <= num_steps
    )
    if not valid_steps:
        return {"mae": 0.0, "rmse": 0.0, "pinball_loss": 0.0, "under_prediction_rate": 0.0}

    cols = list(usage_df.columns)
    pred_mat = np.array(
        [[logged[s][col] for col in cols] for s in valid_steps], dtype=np.float64
    )
    true_mat = np.column_stack(
        [
            sliding_window_view(usage_df[col].to_numpy(dtype=np.float64), horizon).max(axis=1)[
                valid_steps
            ]
            for col in cols
        ]
    )
    return compute_forecast_metrics(true_mat.ravel(), pred_mat.ravel(), quantile=quantile)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Check ForecastProvider accuracy inside the node simulator."
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=Path("models/lgbm_p90.joblib"),
        help="Path to trained LightGBM model (trains a fallback synthetic model if absent).",
    )
    parser.add_argument(
        "--alibaba-parquet",
        type=Path,
        default=Path("data/processed/alibaba_mem.parquet"),
        help="Path to processed Alibaba parquet file.",
    )
    parser.add_argument("--steps", type=int, default=1440, help="Simulation steps.")
    parser.add_argument("--seed", type=int, default=42, help="Simulation seed.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    fcfg = ForecastConfig()

    if args.model.exists():
        lgbm: Forecaster = LGBMQuantileForecaster.load(args.model)
        print(f"Loaded trained LightGBM model from {args.model}")
    else:
        print(
            f"Model {args.model} not found; training fallback LightGBM on disjoint "
            "synthetic data (seed=999) for verification."
        )
        train_cfg = scenario_config("flash_crowd", num_steps=1440, num_tenants=10, seed=999)
        train_df = generate_workload(train_cfg)
        lgbm = LGBMQuantileForecaster(
            horizon=fcfg.horizon,
            quantile=fcfg.quantile,
            n_estimators=80,
            normalize=True,
            norm_window=fcfg.norm_window,
            seed=999,
        )
        lgbm.fit(train_df)

    forecasters: list[Forecaster] = [LastValueForecaster(), lgbm]
    rows: list[dict[str, float | str]] = []

    # 1. Synthetic workload check (large node memory so usage == demand)
    synth_cfg = scenario_config(
        "flash_crowd",
        num_steps=args.steps,
        node_memory_mb=100_000.0,
        seed=args.seed,
    )
    synth_demand = generate_workload(synth_cfg)
    for fc in forecasters:
        provider = ForecastProvider(fc, horizon=fcfg.horizon)
        policy = ForecastLoggingPolicy(provider)
        res = run_simulation(synth_cfg, synth_demand, policy)
        m = _evaluate_logged_forecasts(
            res.usage, policy.logged_forecasts, horizon=fcfg.horizon, quantile=fcfg.quantile
        )
        rows.append({"workload": "synthetic(flash_crowd)", "forecaster": fc.name, **m})

    # 2. Alibaba workload check (uses held-out TEST split only)
    if args.alibaba_parquet.exists():
        ali_cfg, ali_demand = alibaba_workload_and_config(
            parquet_path=args.alibaba_parquet,
            num_tenants=20,
            num_steps=args.steps,
            node_memory_mb=100_000.0,
            seed=args.seed,
        )
        for fc in forecasters:
            provider = ForecastProvider(fc, horizon=fcfg.horizon)
            policy = ForecastLoggingPolicy(provider)
            res = run_simulation(ali_cfg, ali_demand, policy)
            m = _evaluate_logged_forecasts(
                res.usage, policy.logged_forecasts, horizon=fcfg.horizon, quantile=fcfg.quantile
            )
            rows.append({"workload": "alibaba(test_split)", "forecaster": fc.name, **m})
    else:
        print(
            f"\nSkipping Alibaba check ({args.alibaba_parquet} not found; "
            "see scripts/download_alibaba.md)."
        )

    print("\n=== In-Simulation Forecast Accuracy ===")
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
