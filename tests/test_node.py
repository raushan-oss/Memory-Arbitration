"""Tests for memsim.node and memsim.policies.StaticPolicy."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from memsim.config import SimConfig, TenantPattern, TenantSpec, load_config
from memsim.node import SimResult, run_simulation
from memsim.policies import Policy, StaticPolicy
from memsim.workloads import generate_workload


DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "default.yaml"


def _make_tenants() -> list[TenantSpec]:
    pat = TenantPattern(
        daily_enabled=False,
        weekly_enabled=False,
        noise_enabled=False,
    )
    return [
        TenantSpec(id="gold-1", tier="gold", base_mb=500.0, pattern=pat),
        TenantSpec(id="silver-1", tier="silver", base_mb=400.0, pattern=pat),
        TenantSpec(id="bronze-1", tier="bronze", base_mb=300.0, pattern=pat),
    ]


def test_huge_memory_zero_kills_zero_throttling() -> None:
    tenants = _make_tenants()
    cfg = SimConfig(
        num_steps=20,
        node_memory_mb=100_000.0,
        tenants=tenants,
    )
    demand = generate_workload(cfg)
    policy = StaticPolicy()
    assert isinstance(policy, Policy)

    result = run_simulation(cfg, demand, policy)
    assert isinstance(result, SimResult)
    assert int(result.killed.to_numpy().sum()) == 0
    assert int(result.throttled.to_numpy().sum()) == 0
    assert np.allclose(result.unmet_mb.to_numpy(), 0.0)
    pd.testing.assert_frame_equal(result.usage, result.demand)


def test_tiny_memory_kills_lower_tiers_first() -> None:
    tenants = _make_tenants()
    # 3 tenants -> equal static limit = 100 MB each (hard limit = 120 MB).
    # Demand is 115 MB each -> usage = 115 MB each -> total = 345 MB > 300 MB.
    # Step 4 OOM must kill bronze-1 first so total drops <= 300 MB, leaving gold-1 and silver-1 alive.
    cfg = SimConfig(
        num_steps=5,
        node_memory_mb=300.0,
        hard_kill_factor=1.2,
        kill_after_steps=10,
        restart_fraction=0.1,
        tenants=tenants,
    )
    demand = pd.DataFrame(
        {
            "gold-1": [115.0] * 5,
            "silver-1": [115.0] * 5,
            "bronze-1": [115.0] * 5,
        },
        index=pd.RangeIndex(5, name="step"),
    )

    result = run_simulation(cfg, demand, StaticPolicy())

    assert result.killed["bronze-1"].all()
    assert not result.killed["silver-1"].any()
    assert not result.killed["gold-1"].any()
    assert (result.usage.sum(axis=1) <= cfg.node_memory_mb + 1e-9).all()


def test_within_tier_most_over_limit_killed_first() -> None:
    pat = TenantPattern(daily_enabled=False, weekly_enabled=False, noise_enabled=False)
    tenants = [
        TenantSpec(id="b-low", tier="bronze", base_mb=100.0, pattern=pat),
        TenantSpec(id="b-high", tier="bronze", base_mb=100.0, pattern=pat),
    ]
    # Equal static limit = 100 each (hard limit = 120).
    # b-low demands 105 (5 over), b-high demands 118 (18 over) -> sum = 223 > 200.
    cfg = SimConfig(
        num_steps=3,
        node_memory_mb=200.0,
        hard_kill_factor=1.2,
        kill_after_steps=10,
        restart_fraction=0.1,
        tenants=tenants,
    )
    demand = pd.DataFrame(
        {"b-low": [105.0] * 3, "b-high": [118.0] * 3},
        index=pd.RangeIndex(3, name="step"),
    )
    result = run_simulation(cfg, demand, StaticPolicy())

    assert result.killed["b-high"].all()
    assert not result.killed["b-low"].any()


def test_consecutive_hard_limit_kills() -> None:
    pat = TenantPattern(daily_enabled=False, weekly_enabled=False, noise_enabled=False)
    tenants = [TenantSpec(id="t1", tier="silver", base_mb=100.0, pattern=pat)]
    cfg = SimConfig(
        num_steps=6,
        node_memory_mb=1000.0,
        hard_kill_factor=1.2,
        kill_after_steps=3,
        restart_fraction=0.2,
        tenants=tenants,
    )
    # Limit is 100 (hard limit 120).
    # Steps 0..1: 150 (streak 1, 2 -> not killed)
    # Step 2: 110 (throttled, streak resets to 0)
    # Steps 3..5: 150 (streak 1, 2, 3 -> killed on step 5!)
    demand = pd.DataFrame(
        {"t1": [150.0, 150.0, 110.0, 150.0, 150.0, 150.0]},
        index=pd.RangeIndex(6, name="step"),
    )
    result = run_simulation(cfg, demand, StaticPolicy(fixed_limits={"t1": 100.0}))

    expected_killed = [False, False, False, False, False, True]
    assert list(result.killed["t1"]) == expected_killed
    # Throttled whenever demand > 100
    assert result.throttled["t1"].all()
    # On step 5, usage resets to restart_fraction * base_mb = 20.0
    assert result.usage.loc[5, "t1"] == 20.0


class _ShiftPolicy:
    """Test policy that shifts memory from tenant A to tenant B starting at step 2."""

    name = "shift"

    def reset(self, tenants: Sequence[TenantSpec], node_memory_mb: float) -> None:
        self._ids = [t.id for t in tenants]

    def decide(
        self,
        step: int,
        history: pd.DataFrame,
        current_limits: dict[str, float],
    ) -> dict[str, float]:
        if step < 2:
            return {"a": 600.0, "b": 400.0}
        return {"a": 200.0, "b": 800.0}


def test_reclaim_delay_actually_delays_freeing_memory() -> None:
    pat = TenantPattern(daily_enabled=False, weekly_enabled=False, noise_enabled=False)
    tenants = [
        TenantSpec(id="a", tier="bronze", base_mb=200.0, pattern=pat),
        TenantSpec(id="b", tier="gold", base_mb=400.0, pattern=pat),
    ]
    demand = pd.DataFrame(
        {"a": [100.0] * 7, "b": [100.0] * 7},
        index=pd.RangeIndex(7, name="step"),
    )

    cfg_no_delay = SimConfig(
        num_steps=7,
        node_memory_mb=1000.0,
        reclaim_delay_steps=0,
        tenants=tenants,
    )
    res_no_delay = run_simulation(cfg_no_delay, demand, _ShiftPolicy())
    # With 0 delay, B gets 800 immediately at step 2.
    assert res_no_delay.limit.loc[2, "b"] == 800.0

    cfg_delay = SimConfig(
        num_steps=7,
        node_memory_mb=1000.0,
        reclaim_delay_steps=3,
        tenants=tenants,
    )
    res_delay = run_simulation(cfg_delay, demand, _ShiftPolicy())
    # At step 2, A drops to 200, locking 400 MB for 3 steps (released at step 5).
    assert list(res_delay.limit["a"]) == [600.0, 600.0, 200.0, 200.0, 200.0, 200.0, 200.0]
    assert list(res_delay.limit["b"]) == [400.0, 400.0, 400.0, 400.0, 400.0, 800.0, 800.0]


class _SpyPolicy:
    """Records history shapes and indices seen at each step."""

    name = "spy"

    def __init__(self) -> None:
        self.seen_steps: list[int] = []
        self.seen_max_indices: list[int | None] = []
        self.seen_lengths: list[int] = []

    def reset(self, tenants: Sequence[TenantSpec], node_memory_mb: float) -> None:
        self._share = node_memory_mb / len(tenants)
        self._ids = [t.id for t in tenants]

    def decide(
        self,
        step: int,
        history: pd.DataFrame,
        current_limits: dict[str, float],
    ) -> dict[str, float]:
        self.seen_steps.append(step)
        self.seen_lengths.append(len(history))
        self.seen_max_indices.append(
            None if history.empty else int(history.index.max())
        )
        return {tid: self._share for tid in self._ids}


def test_policy_never_receives_future_data() -> None:
    tenants = _make_tenants()
    cfg = SimConfig(num_steps=15, node_memory_mb=5000.0, seed=7, tenants=tenants)
    demand = generate_workload(cfg)
    spy = _SpyPolicy()

    run_simulation(cfg, demand, spy)

    assert spy.seen_steps == list(range(15))
    assert spy.seen_lengths == list(range(15))
    assert spy.seen_max_indices == [None] + list(range(14))


def test_same_seed_gives_identical_sim_result() -> None:
    cfg = load_config(DEFAULT_CONFIG_PATH)
    # Use a shorter horizon for fast unit testing while keeping all 20 tenants
    short_cfg = SimConfig(
        num_steps=200,
        step_seconds=cfg.step_seconds,
        node_memory_mb=cfg.node_memory_mb,
        seed=cfg.seed,
        reclaim_delay_steps=cfg.reclaim_delay_steps,
        tiers=cfg.tiers,
        tenants=cfg.tenants,
        policy=cfg.policy,
    )
    demand1 = generate_workload(short_cfg)
    demand2 = generate_workload(short_cfg)

    res1 = run_simulation(short_cfg, demand1, StaticPolicy.from_config(short_cfg.policy))
    res2 = run_simulation(short_cfg, demand2, StaticPolicy.from_config(short_cfg.policy))

    pd.testing.assert_frame_equal(res1.demand, res2.demand)
    pd.testing.assert_frame_equal(res1.limit, res2.limit)
    pd.testing.assert_frame_equal(res1.usage, res2.usage)
    pd.testing.assert_frame_equal(res1.throttled, res2.throttled)
    pd.testing.assert_frame_equal(res1.killed, res2.killed)
    pd.testing.assert_frame_equal(res1.unmet_mb, res2.unmet_mb)
