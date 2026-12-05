"""Smoke tests for memsim.plotting."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from memsim.config import SimConfig, TenantPattern, TenantSpec
from memsim.node import run_simulation
from memsim.plotting import (
    plot_example_workloads,
    plot_flash_crowd_timeline,
    plot_forecast_metrics,
    plot_forecast_vs_actual,
    plot_kills_vs_oversubscription,
    plot_scenario_policy_bars,
    plot_tenants_per_node,
)
from memsim.policies import StaticPolicy


def test_all_plotting_helpers_create_pngs(tmp_path: Path) -> None:
    idx = pd.RangeIndex(10, name="step")
    df = pd.DataFrame({"t0": [100.0] * 10, "t1": [200.0] * 10}, index=idx)

    p1 = plot_example_workloads(df, None, tmp_path / "f1.png", dpi=72)
    p2 = plot_forecast_vs_actual(df, df * 1.1, df * 0.9, tmp_path / "f2.png", dpi=72)

    fc_metrics = pd.DataFrame(
        [
            {"forecaster": "last_value", "mae": 10.0, "rmse": 12.0, "pinball_loss": 5.0, "under_prediction_rate": 0.5},
            {"forecaster": "lgbm_p90", "mae": 8.0, "rmse": 10.0, "pinball_loss": 2.0, "under_prediction_rate": 0.1},
        ]
    )
    p3 = plot_forecast_metrics(fc_metrics, tmp_path / "f3.png", dpi=72)

    summary_df = pd.DataFrame(
        [
            {
                "workload": "steady",
                "oversubscription": 0.8,
                "policy": pol,
                "total_kills_mean": 5.0,
                "total_kills_ci95": 1.0,
                "gold_sla_violation_minutes_mean": 2.0,
                "gold_sla_violation_minutes_ci95": 0.5,
                "silver_sla_violation_minutes_mean": 3.0,
                "silver_sla_violation_minutes_ci95": 0.5,
                "bronze_sla_violation_minutes_mean": 4.0,
                "bronze_sla_violation_minutes_ci95": 0.5,
                "mean_utilization_mean": 0.85,
                "mean_utilization_ci95": 0.02,
                "jains_fairness_index_mean": 0.95,
                "jains_fairness_index_ci95": 0.01,
            }
            for pol in ("static", "reactive")
        ]
    )
    p4 = plot_scenario_policy_bars(summary_df, "steady", tmp_path / "f4.png", dpi=72)
    p5 = plot_kills_vs_oversubscription(summary_df, tmp_path / "f5.png", dpi=72)

    packing_df = pd.DataFrame(
        [
            {"policy": "static", "scenario": "steady", "node_memory_mb": 1000.0, "threshold_min_per_tenant": 10.0, "max_tenants_per_node": 10},
            {"policy": "reactive", "scenario": "steady", "node_memory_mb": 1000.0, "threshold_min_per_tenant": 10.0, "max_tenants_per_node": 14},
        ]
    )
    p6 = plot_tenants_per_node(packing_df, tmp_path / "f6.png", dpi=72)

    pat = TenantPattern(daily_enabled=False, weekly_enabled=False, noise_enabled=False)
    tenants = [
        TenantSpec(id="g", tier="gold", base_mb=100.0, pattern=pat),
        TenantSpec(id="b", tier="bronze", base_mb=100.0, pattern=pat),
    ]
    cfg = SimConfig(num_steps=10, node_memory_mb=300.0, tenants=tenants)
    demand = pd.DataFrame({"g": [100.0] * 10, "b": [100.0] * 10}, index=idx)
    res = run_simulation(cfg, demand, StaticPolicy())
    p7 = plot_flash_crowd_timeline(res, res, "g", "b", tmp_path / "f7.png", dpi=72)

    for p in (p1, p2, p3, p4, p5, p6, p7):
        assert p.exists()
        assert p.stat().st_size > 0
