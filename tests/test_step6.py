"""Tests for Step 6: Alibaba replay workload, ForecastProvider, and causality in sim."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from memsim.config import SimConfig, TenantPattern, TenantSpec
from memsim.data.alibaba import split_alibaba_train_val_test
from memsim.forecasting import ForecastProvider, LGBMQuantileForecaster
from memsim.node import run_simulation
from memsim.policies.base import assert_no_future_history
from memsim.workloads import alibaba_workload_and_config, load_workload


def _write_fake_alibaba_parquet(path: Path, steps: int = 200, cols: int = 20) -> pd.DataFrame:
    rng = np.random.default_rng(123)
    data = {
        f"c_{i:02d}": 100.0 + 10.0 * i + rng.uniform(0.0, 20.0, size=steps)
        for i in range(cols)
    }
    df = pd.DataFrame(data, index=pd.RangeIndex(steps, name="step"))
    df.to_parquet(path)
    return df


def test_alibaba_workload_uses_test_split_only_and_has_valid_shape(tmp_path: Path) -> None:
    parquet_path = tmp_path / "alibaba_mem.parquet"
    raw_df = _write_fake_alibaba_parquet(parquet_path, steps=200, cols=20)
    split = split_alibaba_train_val_test(raw_df, seed=42)

    cfg, workload_df = alibaba_workload_and_config(
        parquet_path=parquet_path,
        num_tenants=5,
        num_steps=20,
        mem_scale_mb=2.0,
        tier_ratios={"gold": 0.2, "silver": 0.4, "bronze": 0.4},
        seed=7,
        split_seed=42,
    )

    assert workload_df.shape == (20, 5)
    assert workload_df.index.name == "step"
    assert list(workload_df.index) == list(range(20))
    assert not workload_df.isna().any().any()
    assert (workload_df.to_numpy() >= 0.0).all()

    # Every selected tenant must come strictly from the unseen test container split
    assert set(workload_df.columns).issubset(set(split.unseen_cols))
    assert set(workload_df.columns).isdisjoint(set(split.seen_cols))

    # Values must match the test time slice [split.val_end : split.val_end + 20] scaled by 2.0
    expected = raw_df.iloc[split.val_end : split.val_end + 20][list(workload_df.columns)] * 2.0
    expected.index = pd.RangeIndex(20, name="step")
    pd.testing.assert_frame_equal(workload_df, expected)

    # Assigned SLA tiers match 20% gold (1), 40% silver (2), 40% bronze (2)
    tiers = [t.tier for t in cfg.tenants]
    assert tiers.count("gold") == 1
    assert tiers.count("silver") == 2
    assert tiers.count("bronze") == 2

    # Same seed reproduces identical workload and tiers
    cfg2, workload_df2 = load_workload(
        "alibaba",
        parquet_path=parquet_path,
        num_tenants=5,
        num_steps=20,
        mem_scale_mb=2.0,
        tier_ratios={"gold": 0.2, "silver": 0.4, "bronze": 0.4},
        seed=7,
        split_seed=42,
    )
    pd.testing.assert_frame_equal(workload_df, workload_df2)
    assert [t.tier for t in cfg.tenants] == [t.tier for t in cfg2.tenants]


class _CountingSpyForecaster:
    """Records every history slice passed by ForecastProvider inside simulation."""

    name = "counting_spy"

    def __init__(self) -> None:
        self.calls: list[tuple[int, int | None]] = []

    def fit(self, series: pd.DataFrame) -> None:
        return None

    def predict(self, history: pd.DataFrame, horizon: int) -> dict[str, float]:
        max_idx = None if history.empty else int(history.index.max())
        self.calls.append((len(history), max_idx))
        if history.empty:
            return {str(c): 0.0 for c in history.columns}
        last = history.iloc[-1]
        return {str(c): float(last[c]) for c in history.columns}


def test_forecast_provider_caches_and_never_sees_future_data() -> None:
    spy = _CountingSpyForecaster()
    provider = ForecastProvider(spy, horizon=5)

    h1 = pd.DataFrame({"t0": [10.0]}, index=pd.RangeIndex(1, name="step"))
    out1 = provider.predict(1, h1)
    out2 = provider.predict(1, h1)
    assert out1 == out2 == {"t0": 10.0}
    # Second call at step 1 must hit cache
    assert len(spy.calls) == 1

    # Passing future data (index >= step) must fail assertion
    bad_h = pd.DataFrame({"t0": [10.0, 999.0]}, index=pd.RangeIndex(2, name="step"))
    with pytest.raises(AssertionError, match="future"):
        provider.predict(1, bad_h)


class _LoggingTestPolicy:
    name = "logging_test"

    def __init__(self, provider: ForecastProvider) -> None:
        self.provider = provider
        self._limits: dict[str, float] = {}

    def reset(self, tenants: Sequence[TenantSpec], node_memory_mb: float) -> None:
        self.provider.reset()
        share = node_memory_mb / len(tenants)
        self._limits = {t.id: share for t in tenants}

    def decide(
        self,
        step: int,
        history: pd.DataFrame,
        current_limits: dict[str, float],
    ) -> dict[str, float]:
        assert_no_future_history(step, history)
        self.provider.predict(step, history)
        # Call a second time on same step to verify cache inside simulation
        self.provider.predict(step, history)
        return dict(self._limits)


def test_forecaster_inside_simulator_never_receives_future_data() -> None:
    pat = TenantPattern(daily_enabled=False, weekly_enabled=False, noise_enabled=False)
    tenants = [TenantSpec(id="t0", tier="gold", base_mb=100.0, pattern=pat)]
    cfg = SimConfig(num_steps=12, node_memory_mb=1000.0, tenants=tenants)
    # Put a giant spike in the future at step 8
    demand = pd.DataFrame(
        {"t0": [100.0] * 8 + [9999.0] * 4},
        index=pd.RangeIndex(12, name="step"),
    )

    spy = _CountingSpyForecaster()
    provider = ForecastProvider(spy, horizon=3)
    policy = _LoggingTestPolicy(provider)

    run_simulation(cfg, demand, policy)

    # Steps 1..11 call spy once per step (step 0 is handled as empty shortcut)
    assert spy.calls == [(s, s - 1) for s in range(1, 12)]


def test_lgbm_scale_invariance_with_normalization() -> None:
    rng = np.random.default_rng(7)
    t = np.arange(300, dtype=np.float64)
    base = 100.0 + 15.0 * np.sin(2.0 * np.pi * t / 60.0) + rng.normal(0.0, 3.0, size=300)
    train_df = pd.DataFrame({"c0": base}, index=pd.RangeIndex(300, name="step")).clip(lower=1.0)

    fc = LGBMQuantileForecaster(
        horizon=5, quantile=0.9, n_estimators=20, min_child_samples=5, normalize=True, seed=7
    )
    fc.fit(train_df)

    hist_1x = train_df.iloc[:200]
    hist_10x = hist_1x * 10.0

    pred_1x = fc.predict(hist_1x, horizon=5)["c0"]
    pred_10x = fc.predict(hist_10x, horizon=5)["c0"]
    assert pred_10x == pytest.approx(pred_1x * 10.0, rel=1e-5)
