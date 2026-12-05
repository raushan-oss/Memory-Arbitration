"""Tests for memsim.policies.ForecastArbiterPolicy."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from memsim.config import SimConfig, TenantPattern, TenantSpec, TierConfig
from memsim.forecasting import (
    EWMAForecaster,
    Forecaster,
    ForecastProvider,
    LastValueForecaster,
    LGBMQuantileForecaster,
    SeasonalNaiveForecaster,
)
from memsim.node import run_simulation
from memsim.policies import ForecastArbiterPolicy, Policy


def _make_tenants() -> list[TenantSpec]:
    pat = TenantPattern(daily_enabled=False, weekly_enabled=False, noise_enabled=False)
    return [
        TenantSpec(id="g1", tier="gold", base_mb=100.0, pattern=pat),
        TenantSpec(id="s1", tier="silver", base_mb=100.0, pattern=pat),
        TenantSpec(id="b1", tier="bronze", base_mb=100.0, pattern=pat),
    ]


def test_no_contention_gives_at_least_desired_and_shares_leftover_by_weight() -> None:
    tenants = _make_tenants()
    provider = ForecastProvider(LastValueForecaster(), horizon=5)
    policy = ForecastArbiterPolicy(
        provider,
        margin=0.10,
        safety_reserve_fraction=0.0,
        hysteresis_pct=0.0,
    )
    assert isinstance(policy, Policy)
    policy.reset(tenants, node_memory_mb=1000.0)

    # Last observed usage = [100, 100, 100] -> desired = [110, 110, 110], sum = 330 <= 1000.
    # Leftover = 670 shared by weights 4:2:1 (sum=7).
    history = pd.DataFrame({"g1": [100.0], "s1": [100.0], "b1": [100.0]}, index=pd.RangeIndex(1))
    limits = policy.decide(1, history, {"g1": 100.0, "s1": 100.0, "b1": 100.0})

    assert limits["g1"] == pytest.approx(110.0 + 670.0 * (4.0 / 7.0))
    assert limits["s1"] == pytest.approx(110.0 + 670.0 * (2.0 / 7.0))
    assert limits["b1"] == pytest.approx(110.0 + 670.0 * (1.0 / 7.0))
    assert all(limits[t.id] >= 110.0 for t in tenants)
    assert sum(limits.values()) <= 1000.0 + 1e-9

    log_df = policy.decision_dataframe()
    assert not log_df["contention"].any()


def test_contention_hand_checked_water_filling_and_gold_guarantee() -> None:
    pat = TenantPattern(daily_enabled=False, weekly_enabled=False, noise_enabled=False)
    tenants = [
        TenantSpec(id="g1", tier="gold", base_mb=100.0, pattern=pat),
        TenantSpec(id="b1", tier="bronze", base_mb=100.0, pattern=pat),
    ]
    tiers = {
        "gold": TierConfig(guaranteed_min_fraction=0.90, weight=4.0),
        "silver": TierConfig(guaranteed_min_fraction=0.60, weight=2.0),
        "bronze": TierConfig(guaranteed_min_fraction=0.30, weight=1.0),
    }
    provider = ForecastProvider(LastValueForecaster(), horizon=5)
    policy = ForecastArbiterPolicy(
        provider,
        tiers=tiers,
        margin=0.0,
        safety_reserve_fraction=0.0,
        hysteresis_pct=0.0,
        max_decrease_fraction=1.0,
        min_limit_mb=0.0,
    )
    policy.reset(tenants, node_memory_mb=145.0)

    # Forecasts: g1=100, b1=100 -> desired: g1=100, b1=100 (sum=200 > 145 -> contention!)
    # Guarantees: g1=90 (cap=10), b1=30 (cap=70). Sum=120 -> remaining=25.
    # Water-filling surplus (weights 4:1):
    #   Iteration 1: g1 wants min(10, 25 * 4/5 = 20) = 10 (saturated at desired 100!).
    #   Remaining 15 goes to b1 -> b1 gets 30 + 15 = 45.
    history = pd.DataFrame({"g1": [100.0], "b1": [100.0]}, index=pd.RangeIndex(1))
    limits = policy.decide(1, history, {"g1": 72.5, "b1": 72.5})

    assert limits["g1"] == pytest.approx(100.0)
    assert limits["b1"] == pytest.approx(45.0)
    assert sum(limits.values()) <= 145.0 + 1e-9

    log_df = policy.decision_dataframe().set_index("tenant_id")
    assert bool(log_df.loc["g1", "contention"]) is True
    assert bool(log_df.loc["g1", "early_throttle"]) is False
    assert bool(log_df.loc["b1", "early_throttle"]) is True


def test_extreme_contention_preserves_gold_guarantee_over_bronze() -> None:
    tenants = _make_tenants()
    provider = ForecastProvider(LastValueForecaster(), horizon=5)
    policy = ForecastArbiterPolicy(
        provider,
        margin=0.0,
        safety_reserve_fraction=0.0,
        hysteresis_pct=0.0,
        max_decrease_fraction=1.0,
        min_limit_mb=0.0,
    )
    # Node has only 110 MB while gold wants 100 (guarantee 90), silver wants 100 (guarantee 60),
    # bronze wants 100 (guarantee 30). Gold guarantee (90) must be satisfied first, silver gets 20, bronze 0!
    policy.reset(tenants, node_memory_mb=110.0)
    history = pd.DataFrame(
        {"g1": [100.0], "s1": [100.0], "b1": [100.0]}, index=pd.RangeIndex(1)
    )
    limits = policy.decide(1, history, {"g1": 36.6, "s1": 36.6, "b1": 36.6})

    assert limits["g1"] == pytest.approx(90.0)
    assert limits["s1"] == pytest.approx(20.0)
    assert limits["b1"] == pytest.approx(0.0)
    assert sum(limits.values()) <= 110.0 + 1e-9


def test_hysteresis_prevents_tiny_changes_and_gradual_decrease() -> None:
    pat = TenantPattern(daily_enabled=False, weekly_enabled=False, noise_enabled=False)
    tenants = [TenantSpec(id="t0", tier="gold", base_mb=500.0, pattern=pat)]
    provider = ForecastProvider(LastValueForecaster(), horizon=5)
    policy = ForecastArbiterPolicy(
        provider,
        margin=0.0,
        safety_reserve_fraction=0.0,
        hysteresis_pct=0.10,          # Ignore changes < 10%
        max_decrease_fraction=0.25,   # Drop at most 25% per step
    )
    policy.reset(tenants, node_memory_mb=1000.0)

    # At step 1, raw limit with no contention = budget = 1000.0.
    # Suppose current_limit is 950.0 -> |1000 - 950| / 950 = 5.26% < 10% -> stays 950.0!
    h1 = pd.DataFrame({"t0": [940.0]}, index=pd.RangeIndex(1))
    lim1 = policy.decide(1, h1, {"t0": 950.0})
    assert lim1["t0"] == pytest.approx(950.0)

    # Now verify gradual decrease with 2 tenants so budget isn't pushed up by leftover:
    tenants2 = [
        TenantSpec(id="a", tier="gold", base_mb=100.0, pattern=pat),
        TenantSpec(id="b", tier="silver", base_mb=900.0, pattern=pat),
    ]
    policy2 = ForecastArbiterPolicy(
        provider,
        margin=0.0,
        safety_reserve_fraction=0.0,
        hysteresis_pct=0.05,
        max_decrease_fraction=0.20,
    )
    policy2.reset(tenants2, node_memory_mb=1000.0)
    # Contention: a wants 100 (raw=100), b wants 1000 (raw=900).
    # a was at 500 -> can decrease at most 20% -> 500 * 0.80 = 400!
    # b was at 500 -> raw wants 900, capped by node_memory - 400 = 600.
    h2 = pd.DataFrame({"a": [100.0], "b": [1000.0]}, index=pd.RangeIndex(1))
    lim2 = policy2.decide(1, h2, {"a": 500.0, "b": 500.0})
    assert lim2["a"] == pytest.approx(400.0)
    assert sum(lim2.values()) <= 1000.0 + 1e-9


def test_arbiter_works_with_all_forecaster_types() -> None:
    rng = np.random.default_rng(11)
    pat = TenantPattern(daily_enabled=False, weekly_enabled=False, noise_enabled=False)
    tenants = [
        TenantSpec(id="g1", tier="gold", base_mb=400.0, pattern=pat),
        TenantSpec(id="s1", tier="silver", base_mb=300.0, pattern=pat),
        TenantSpec(id="b1", tier="bronze", base_mb=200.0, pattern=pat),
    ]
    cfg = SimConfig(num_steps=120, node_memory_mb=950.0, tenants=tenants)
    demand = pd.DataFrame(
        {
            "g1": 400.0 + rng.normal(0.0, 20.0, size=120),
            "s1": 300.0 + rng.normal(0.0, 20.0, size=120),
            "b1": 200.0 + rng.normal(0.0, 20.0, size=120),
        },
        index=pd.RangeIndex(120, name="step"),
    ).clip(lower=10.0)

    lgbm = LGBMQuantileForecaster(
        horizon=5, quantile=0.9, n_estimators=15, min_child_samples=5, seed=11
    )
    lgbm.fit(demand.iloc[:90])

    forecasters: list[Forecaster] = [
        LastValueForecaster(),
        EWMAForecaster(alpha=0.3),
        SeasonalNaiveForecaster(period_steps=24),
        lgbm,
    ]

    for fc in forecasters:
        provider = ForecastProvider(fc, horizon=5)
        policy = ForecastArbiterPolicy(provider, tiers=cfg.tiers, name=f"arbiter_{fc.name}")
        res = run_simulation(cfg, demand, policy)
        assert res.limit.shape == (120, 3)
        assert (res.limit.sum(axis=1) <= cfg.node_memory_mb + 1e-6).all()
        assert len(policy.decision_log) == 120 * 3
