"""Tests for memsim.experiments."""

from __future__ import annotations

import math
from pathlib import Path

import pandas as pd
import pytest
from scipy import stats

from memsim.experiments import (
    ALL_POLICIES,
    ExperimentConfig,
    PackingConfig,
    build_policy,
    compute_max_tenants_per_node,
    load_experiment_config,
    run_experiments,
    summarize_experiments,
)
from memsim.forecasting import LGBMQuantileForecaster
from memsim.workloads import generate_workload, scenario_config


EXPERIMENTS_YAML = Path(__file__).resolve().parents[1] / "configs" / "experiments.yaml"


def test_load_experiments_yaml() -> None:
    cfg = load_experiment_config(EXPERIMENTS_YAML)
    assert cfg.policies == ALL_POLICIES
    assert cfg.oversubscription_levels == (1.0, 0.8, 0.6)
    assert cfg.num_seeds == 20
    assert cfg.quick_num_seeds == 3
    assert cfg.quick_num_steps == 1440


def test_summarize_experiments_mean_and_ci95() -> None:
    df = pd.DataFrame(
        [
            {"workload": "steady", "oversubscription": 0.8, "policy": "static", "seed": 1, "total_kills": 10.0},
            {"workload": "steady", "oversubscription": 0.8, "policy": "static", "seed": 2, "total_kills": 20.0},
            {"workload": "steady", "oversubscription": 0.8, "policy": "static", "seed": 3, "total_kills": 30.0},
        ]
    )
    summary = summarize_experiments(df)
    assert len(summary) == 1
    row = summary.iloc[0]
    assert row["n_seeds"] == 3
    assert row["total_kills_mean"] == pytest.approx(20.0)
    expected_ci = float(stats.t.ppf(0.975, df=2)) * (10.0 / math.sqrt(3.0))
    assert row["total_kills_ci95"] == pytest.approx(expected_ci)


def test_build_all_seven_policies() -> None:
    cfg = load_experiment_config(EXPERIMENTS_YAML)
    train_cfg = scenario_config("steady", num_steps=120, num_tenants=4, seed=99)
    lgbm = LGBMQuantileForecaster(
        horizon=5, quantile=0.9, n_estimators=10, min_child_samples=5, seed=99
    )
    lgbm.fit(generate_workload(train_cfg))

    for pol_name in ALL_POLICIES:
        pol = build_policy(pol_name, cfg, lgbm_forecaster=lgbm)
        assert pol.name == pol_name


def test_run_experiments_parallel_and_identical_workloads(tmp_path: Path) -> None:
    exp_cfg = ExperimentConfig(
        num_steps=80,
        quick_num_steps=80,
        num_tenants=6,
        num_seeds=2,
        quick_num_seeds=2,
        policies=("static", "reactive", "percentile", "arbiter+lastvalue"),
        workloads=("steady", "flash_crowd"),
        oversubscription_levels=(1.0, 0.8),
        output_dir=str(tmp_path / "out"),
    )

    exp_df, summary_df, _ = run_experiments(
        exp_cfg,
        quick=True,
        workers=2,
        run_packing=False,
    )

    # 2 workloads * 2 seeds * 2 oversubscription levels * 4 policies = 32 rows
    assert len(exp_df) == 32
    assert (tmp_path / "out" / "experiments.csv").exists()
    assert (tmp_path / "out" / "summary.csv").exists()

    # Every policy within the same (workload, seed, oversubscription) saw the exact same node_memory_mb
    for _, grp in exp_df.groupby(["workload", "seed", "oversubscription"]):
        assert grp["node_memory_mb"].nunique() == 1
        assert grp["sum_peak_demand_mb"].nunique() == 1

    # 2 workloads * 2 oversubscription * 4 policies = 16 summary? No: 2 * 2 * 4 = 16 groups
    assert len(summary_df) == 2 * 2 * 4
    assert (summary_df["n_seeds"] == 2).all()


def test_compute_max_tenants_per_node(tmp_path: Path) -> None:
    # Node memory = 1200 MB, base tenants ~230-800 MB each:
    # 2 tenants fit comfortably (zero violations), 6 tenants (~3000 MB demand) exceed 1200 MB!
    exp_cfg = ExperimentConfig(
        policies=("static", "reactive"),
        packing=PackingConfig(
            scenario="steady",
            node_memory_mb=1200.0,
            violation_threshold_minutes_per_tenant=5.0,
            min_tenants=2,
            max_tenants=6,
            step_tenants=2,
            num_steps=30,
            num_seeds=1,
        ),
        output_dir=str(tmp_path),
    )

    packing_df = compute_max_tenants_per_node(exp_cfg, quick=True, workers=1)
    assert set(packing_df["policy"]) == {"static", "reactive"}
    # At 6 tenants (~3000 MB demand on 1200 MB node), both policies must hit threshold
    for _, row in packing_df.iterrows():
        assert 0 <= int(row["max_tenants_per_node"]) < 6
