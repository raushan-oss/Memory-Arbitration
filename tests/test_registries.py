"""Tests for policy, forecaster, and workload source registries."""

from __future__ import annotations

from pathlib import Path

import pytest

from memsim.forecasting import (
    FORECASTER_REGISTRY,
    Forecaster,
    create_forecaster,
)
from memsim.policies import POLICY_REGISTRY, Policy, create_policy
from memsim.workloads import WORKLOAD_SOURCE_REGISTRY, load_workload, scenario_config


def test_policy_registry_and_factory() -> None:
    assert {"static", "reactive", "percentile", "forecast_arbiter"}.issubset(
        POLICY_REGISTRY.keys()
    )
    for name in POLICY_REGISTRY:
        pol = create_policy(name)
        assert isinstance(pol, Policy)

    with pytest.raises(ValueError, match="Unknown policy"):
        create_policy("missing_policy")


def test_forecaster_registry_and_missing_model(tmp_path: Path) -> None:
    assert {"last_value", "ewma", "seasonal_naive", "lgbm_p90"}.issubset(
        FORECASTER_REGISTRY.keys()
    )
    for name in ("last_value", "ewma", "seasonal_naive"):
        fc = create_forecaster(name)
        assert isinstance(fc, Forecaster)

    with pytest.raises(FileNotFoundError, match="Trained LightGBM model not found"):
        create_forecaster("lgbm_p90", model_path=tmp_path / "nope.joblib")

    with pytest.raises(ValueError, match="Unknown forecaster"):
        create_forecaster("missing_fc")


def test_workload_source_registry_and_custom_tier_ratios() -> None:
    assert {"synthetic", "alibaba"}.issubset(WORKLOAD_SOURCE_REGISTRY.keys())

    cfg, df = load_workload(
        "synthetic",
        scenario_name="steady",
        num_steps=30,
        num_tenants=10,
        seed=42,
        tier_ratios={"gold": 0.5, "silver": 0.3, "bronze": 0.2},
    )
    assert df.shape == (30, 10)
    tiers = [t.tier for t in cfg.tenants]
    assert tiers.count("gold") == 5
    assert tiers.count("silver") == 3
    assert tiers.count("bronze") == 2

    cfg2 = scenario_config("steady", num_steps=20, num_tenants=5, seed=7)
    assert len(cfg2.tenants) == 5

    with pytest.raises(ValueError, match="Unknown workload source"):
        load_workload("invalid_source")
