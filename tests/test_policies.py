"""Tests for memsim.policies (reactive and percentile)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from memsim.config import SimConfig, TenantPattern, TenantSpec
from memsim.node import run_simulation
from memsim.policies import PercentilePolicy, Policy, ReactiveThresholdPolicy


def _tenants(n: int = 2) -> list[TenantSpec]:
    pat = TenantPattern(daily_enabled=False, weekly_enabled=False, noise_enabled=False)
    tiers = ("gold", "silver", "bronze")
    return [
        TenantSpec(id=f"t{i}", tier=tiers[i % 3], base_mb=200.0, pattern=pat)  # type: ignore[arg-type]
        for i in range(n)
    ]


def test_reactive_policy_moves_limits_up_and_down() -> None:
    tenants = _tenants(2)
    policy = ReactiveThresholdPolicy(
        upper_threshold=0.90,
        lower_threshold=0.50,
        step_up=0.25,
        step_down=0.20,
        lower_steps=3,
        min_limit_mb=10.0,
    )
    assert isinstance(policy, Policy)
    policy.reset(tenants, node_memory_mb=10_000.0)

    current = {"t0": 100.0, "t1": 100.0}

    # Step 1: t0 usage = 95 (> 90) -> up 25% to 125.
    # t1 usage = 40 (< 50) -> streak=1 (<3), stays 100.
    h1 = pd.DataFrame({"t0": [95.0], "t1": [40.0]}, index=pd.RangeIndex(1))
    lim1 = policy.decide(1, h1, current)
    assert lim1["t0"] == pytest.approx(125.0)
    assert lim1["t1"] == pytest.approx(100.0)

    # Step 2: t0 usage = 80 (between 50% and 90% of 125) -> stays 125.
    # t1 usage = 40 -> streak=2 (<3), stays 100.
    h2 = pd.DataFrame({"t0": [95.0, 80.0], "t1": [40.0, 40.0]}, index=pd.RangeIndex(2))
    lim2 = policy.decide(2, h2, lim1)
    assert lim2["t0"] == pytest.approx(125.0)
    assert lim2["t1"] == pytest.approx(100.0)

    # Step 3: t1 usage = 40 -> streak=3 -> drops 20% to 80!
    h3 = pd.DataFrame(
        {"t0": [95.0, 80.0, 80.0], "t1": [40.0, 40.0, 40.0]},
        index=pd.RangeIndex(3),
    )
    lim3 = policy.decide(3, h3, lim2)
    assert lim3["t1"] == pytest.approx(80.0)


def test_reactive_policy_respects_node_memory_cap() -> None:
    tenants = _tenants(2)
    policy = ReactiveThresholdPolicy(upper_threshold=0.80, step_up=0.50)
    policy.reset(tenants, node_memory_mb=200.0)

    history = pd.DataFrame({"t0": [95.0], "t1": [95.0]}, index=pd.RangeIndex(1))
    # Both request 100 * 1.5 = 150 -> sum 300 > 200 -> scaled down proportionally to 100 each
    limits = policy.decide(1, history, {"t0": 100.0, "t1": 100.0})
    assert sum(limits.values()) == pytest.approx(200.0)
    assert limits["t0"] == pytest.approx(100.0)
    assert limits["t1"] == pytest.approx(100.0)


def test_percentile_policy_window_and_margin() -> None:
    tenants = _tenants(2)
    policy = PercentilePolicy(window=4, percentile=95.0, margin=0.10, min_limit_mb=10.0)
    assert isinstance(policy, Policy)
    policy.reset(tenants, node_memory_mb=10_000.0)

    # First step has an old spike (500) outside window=4; last 4 steps are [100, 100, 100, 200]
    history = pd.DataFrame(
        {
            "t0": [500.0, 100.0, 100.0, 100.0, 200.0],
            "t1": [50.0, 50.0, 50.0, 50.0, 50.0],
        },
        index=pd.RangeIndex(5),
    )
    limits = policy.decide(5, history, {"t0": 200.0, "t1": 100.0})

    expected_t0 = float(np.percentile([100.0, 100.0, 100.0, 200.0], 95.0)) * 1.10
    expected_t1 = 50.0 * 1.10
    assert limits["t0"] == pytest.approx(expected_t0)
    assert limits["t1"] == pytest.approx(expected_t1)


def test_percentile_policy_scales_to_node_memory() -> None:
    tenants = _tenants(2)
    policy = PercentilePolicy(window=3, percentile=95.0, margin=0.20)
    policy.reset(tenants, node_memory_mb=300.0)

    history = pd.DataFrame(
        {"t0": [200.0, 200.0], "t1": [100.0, 100.0]},
        index=pd.RangeIndex(2),
    )
    # Raw requested: t0=240, t1=120 -> sum=360 > 300 -> scaled by 300/360 = 5/6
    limits = policy.decide(2, history, {"t0": 150.0, "t1": 150.0})
    assert sum(limits.values()) == pytest.approx(300.0)
    assert limits["t0"] == pytest.approx(200.0)
    assert limits["t1"] == pytest.approx(100.0)


def test_policies_run_end_to_end_in_simulator() -> None:
    tenants = _tenants(2)
    # Initial equal limit = 500 MB each.
    # t0 starts at 200 (<250 -> drops to 450), then jumps to 800 (>0.85*450 -> rises).
    # t1 stays at 50 (<250 -> drops below initial 500).
    cfg = SimConfig(num_steps=20, node_memory_mb=1000.0, tenants=tenants)
    demand = pd.DataFrame(
        {
            "t0": [200.0] * 5 + [800.0] * 15,
            "t1": [50.0] * 20,
        },
        index=pd.RangeIndex(20, name="step"),
    )

    res_reactive = run_simulation(
        cfg,
        demand,
        ReactiveThresholdPolicy(upper_threshold=0.85, lower_threshold=0.50, lower_steps=3),
    )
    res_pct = run_simulation(cfg, demand, PercentilePolicy(window=5, margin=0.15))

    # Reactive raises t0 limit and lowers t1 limit over time
    assert res_reactive.limit.loc[19, "t0"] > res_reactive.limit.loc[5, "t0"]
    assert res_reactive.limit.loc[19, "t1"] < res_reactive.limit.loc[0, "t1"]

    # Percentile settles near 800 * 1.15 (capped to node memory) for t0 and 50 * 1.15 for t1
    assert res_pct.limit.loc[19, "t0"] == pytest.approx(800.0 * 1.15)
    assert res_pct.limit.loc[19, "t1"] == pytest.approx(50.0 * 1.15)
