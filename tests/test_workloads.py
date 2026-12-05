"""Tests for memsim.workloads."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from memsim.config import SimConfig, TenantPattern, TenantSpec, load_config
from memsim.workloads import (
    SCENARIO_NAMES,
    generate_workload,
    generate_workload_with_events,
    scenario,
    scenario_config,
)


DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "default.yaml"


def test_workload_reproducibility_same_seed() -> None:
    cfg = load_config(DEFAULT_CONFIG_PATH)
    df1 = generate_workload(cfg)
    df2 = generate_workload(cfg)

    pd.testing.assert_frame_equal(df1, df2)


def test_workload_different_seeds_differ() -> None:
    cfg = load_config(DEFAULT_CONFIG_PATH)
    df1 = generate_workload(cfg, seed=101)
    df2 = generate_workload(cfg, seed=202)

    assert not df1.equals(df2)


def test_workload_shape_and_non_negative() -> None:
    cfg = load_config(DEFAULT_CONFIG_PATH)
    df = generate_workload(cfg)

    assert df.shape == (cfg.num_steps, len(cfg.tenants))
    assert list(df.columns) == [t.id for t in cfg.tenants]
    assert df.index.name == "step"
    assert (df.to_numpy() >= 0.0).all()


def test_workload_never_negative_under_extreme_noise_and_drift() -> None:
    cfg = SimConfig(
        num_steps=500,
        seed=7,
        tenants=[
            TenantSpec(
                id="low-base",
                tier="bronze",
                base_mb=10.0,
                pattern=TenantPattern(
                    daily_enabled=True,
                    daily_amp_mb=50.0,
                    weekly_enabled=False,
                    drift_enabled=True,
                    drift_rate_mb_per_step=-0.2,
                    noise_enabled=True,
                    noise_std_mb=100.0,
                ),
            )
        ],
    )
    df = generate_workload(cfg)
    assert (df.to_numpy() >= 0.0).all()


def test_component_toggles() -> None:
    # All dynamic components off -> exact constant base_mb
    cfg_const = SimConfig(
        num_steps=100,
        tenants=[
            TenantSpec(
                id="const",
                tier="silver",
                base_mb=250.0,
                pattern=TenantPattern(
                    daily_enabled=False,
                    weekly_enabled=False,
                    cron_enabled=False,
                    flash_enabled=False,
                    leak_enabled=False,
                    drift_enabled=False,
                    noise_enabled=False,
                ),
            )
        ],
    )
    df_const = generate_workload(cfg_const)
    assert np.allclose(df_const["const"].to_numpy(), 250.0)

    # Leak only -> linear growth resetting every leak_restart_steps
    cfg_leak = SimConfig(
        num_steps=12,
        tenants=[
            TenantSpec(
                id="leaky",
                tier="bronze",
                base_mb=100.0,
                pattern=TenantPattern(
                    daily_enabled=False,
                    weekly_enabled=False,
                    noise_enabled=False,
                    leak_enabled=True,
                    leak_rate_mb_per_step=10.0,
                    leak_restart_steps=5,
                ),
            )
        ],
    )
    df_leak = generate_workload(cfg_leak)
    expected = [100.0, 110.0, 120.0, 130.0, 140.0, 100.0, 110.0, 120.0, 130.0, 140.0, 100.0, 110.0]
    assert np.allclose(df_leak["leaky"].to_numpy(), expected)


@pytest.mark.parametrize("name", SCENARIO_NAMES)
def test_all_scenarios_run(name: str) -> None:
    df = scenario(name, num_steps=720, num_tenants=10, seed=123)

    assert df.shape == (720, 10)
    assert (df.to_numpy() >= 0.0).all()
    assert not df.isna().any().any()


def test_unknown_scenario_raises() -> None:
    with pytest.raises(ValueError, match="Unknown scenario"):
        scenario("nonexistent_scenario")


def test_generate_workload_with_events_metadata() -> None:
    cfg_leak = scenario_config("leaking_tenant", num_steps=3000, num_tenants=6, seed=42)
    df1 = generate_workload(cfg_leak)
    df2, ev_leak = generate_workload_with_events(cfg_leak)
    pd.testing.assert_frame_equal(df1, df2)
    assert any(len(ev.leak_restarts) > 0 for ev in ev_leak.values())

    cfg_cron = scenario_config("correlated_spikes", num_steps=800, num_tenants=4, seed=42)
    _, ev_cron = generate_workload_with_events(cfg_cron)
    assert any(len(ev.cron_windows) > 0 for ev in ev_cron.values())

    cfg_flash = scenario_config("flash_crowd", num_steps=3000, num_tenants=6, seed=42)
    _, ev_flash = generate_workload_with_events(cfg_flash)
    assert any(len(ev.flash_windows) > 0 for ev in ev_flash.values())
