"""Tenant workload generators and trace-replay memory demand streams."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from memsim.config import (
    VALID_TIERS,
    AlibabaDataConfig,
    SimConfig,
    TenantPattern,
    TenantSpec,
    TierName,
)
from memsim.data.alibaba import load_alibaba_workload, split_alibaba_train_val_test

SECONDS_PER_DAY = 86400.0
SECONDS_PER_WEEK = 604800.0

SCENARIO_NAMES: tuple[str, ...] = (
    "steady",
    "flash_crowd",
    "leaking_tenant",
    "correlated_spikes",
    "drift",
)


def _daily_component(
    steps: np.ndarray,
    step_seconds: int,
    pattern: TenantPattern,
    rng: np.random.Generator,
) -> np.ndarray:
    if not pattern.daily_enabled or pattern.daily_amp_mb == 0.0:
        return np.zeros_like(steps, dtype=np.float64)
    period_steps = SECONDS_PER_DAY / step_seconds
    phase = (
        2.0 * math.pi * (pattern.daily_phase_hours / 24.0)
        if pattern.daily_phase_hours is not None
        else float(rng.uniform(0.0, 2.0 * math.pi))
    )
    return pattern.daily_amp_mb * np.sin(2.0 * math.pi * steps / period_steps + phase)


def _weekly_component(
    steps: np.ndarray,
    step_seconds: int,
    pattern: TenantPattern,
    rng: np.random.Generator,
) -> np.ndarray:
    if not pattern.weekly_enabled or pattern.weekly_amp_mb == 0.0:
        return np.zeros_like(steps, dtype=np.float64)
    period_steps = SECONDS_PER_WEEK / step_seconds
    phase = (
        2.0 * math.pi * (pattern.weekly_phase_days / 7.0)
        if pattern.weekly_phase_days is not None
        else float(rng.uniform(0.0, 2.0 * math.pi))
    )
    return pattern.weekly_amp_mb * np.sin(2.0 * math.pi * steps / period_steps + phase)


@dataclass(frozen=True)
class TenantEvents:
    """Synthetic workload event metadata recorded during generation."""

    cron_windows: list[tuple[int, int]]
    flash_windows: list[tuple[int, int]]
    leak_restarts: list[int]


def _contiguous_true_windows(mask: np.ndarray) -> list[tuple[int, int]]:
    """Return inclusive-exclusive ``(start, end)`` windows where ``mask`` is True."""
    if not np.any(mask):
        return []
    padded = np.concatenate(([False], mask, [False]))
    diffs = np.diff(padded.astype(np.int8))
    starts = np.where(diffs == 1)[0]
    ends = np.where(diffs == -1)[0]
    return [(int(s), int(e)) for s, e in zip(starts, ends)]


def _cron_component(
    steps: np.ndarray,
    pattern: TenantPattern,
    rng: np.random.Generator,
) -> tuple[np.ndarray, list[tuple[int, int]]]:
    if not pattern.cron_enabled or pattern.cron_amp_mb == 0.0:
        return np.zeros_like(steps, dtype=np.float64), []
    offset = (
        pattern.cron_offset_steps % pattern.cron_interval_steps
        if pattern.cron_offset_steps is not None
        else int(rng.integers(0, pattern.cron_interval_steps))
    )
    phase_in_interval = (steps - offset) % pattern.cron_interval_steps
    active = phase_in_interval < pattern.cron_duration_steps
    return np.where(active, pattern.cron_amp_mb, 0.0), _contiguous_true_windows(active)


def _flash_component(
    num_steps: int,
    pattern: TenantPattern,
    rng: np.random.Generator,
) -> tuple[np.ndarray, list[tuple[int, int]]]:
    out = np.zeros(num_steps, dtype=np.float64)
    windows: list[tuple[int, int]] = []
    if (
        not pattern.flash_enabled
        or pattern.flash_amp_mb == 0.0
        or pattern.flash_prob_per_step <= 0.0
    ):
        return out, windows

    idx = 0
    while idx < num_steps:
        if rng.random() < pattern.flash_prob_per_step:
            duration = int(
                rng.integers(pattern.flash_min_steps, pattern.flash_max_steps + 1)
            )
            end = min(idx + duration, num_steps)
            burst_len = end - idx
            # Smooth half-sine envelope peaking at flash_amp_mb
            positions = np.arange(burst_len, dtype=np.float64) + 0.5
            out[idx:end] = pattern.flash_amp_mb * np.sin(
                math.pi * positions / float(duration)
            )
            windows.append((idx, end))
            idx = end
        else:
            idx += 1
    return out, windows


def _leak_component(
    steps: np.ndarray, pattern: TenantPattern
) -> tuple[np.ndarray, list[int]]:
    if not pattern.leak_enabled or pattern.leak_rate_mb_per_step == 0.0:
        return np.zeros_like(steps, dtype=np.float64), []
    since_restart = steps % pattern.leak_restart_steps
    restarts = [
        int(s)
        for s in range(pattern.leak_restart_steps, len(steps), pattern.leak_restart_steps)
    ]
    return since_restart.astype(np.float64) * pattern.leak_rate_mb_per_step, restarts


def _drift_component(steps: np.ndarray, pattern: TenantPattern) -> np.ndarray:
    if not pattern.drift_enabled or pattern.drift_rate_mb_per_step == 0.0:
        return np.zeros_like(steps, dtype=np.float64)
    return steps.astype(np.float64) * pattern.drift_rate_mb_per_step


def _noise_component(
    num_steps: int,
    pattern: TenantPattern,
    rng: np.random.Generator,
) -> np.ndarray:
    if not pattern.noise_enabled or pattern.noise_std_mb == 0.0:
        return np.zeros(num_steps, dtype=np.float64)
    return rng.normal(0.0, pattern.noise_std_mb, size=num_steps)


def _generate_tenant_series_with_events(
    tenant: TenantSpec,
    num_steps: int,
    step_seconds: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, TenantEvents]:
    steps = np.arange(num_steps, dtype=np.int64)
    pattern = tenant.pattern

    demand = np.full(num_steps, tenant.base_mb, dtype=np.float64)
    demand += _daily_component(steps, step_seconds, pattern, rng)
    demand += _weekly_component(steps, step_seconds, pattern, rng)
    cron_vals, cron_windows = _cron_component(steps, pattern, rng)
    demand += cron_vals
    flash_vals, flash_windows = _flash_component(num_steps, pattern, rng)
    demand += flash_vals
    leak_vals, leak_restarts = _leak_component(steps, pattern)
    demand += leak_vals
    demand += _drift_component(steps, pattern)
    demand += _noise_component(num_steps, pattern, rng)

    events = TenantEvents(
        cron_windows=cron_windows,
        flash_windows=flash_windows,
        leak_restarts=leak_restarts,
    )
    return np.maximum(0.0, demand), events


def generate_tenant_series(
    tenant: TenantSpec,
    num_steps: int,
    step_seconds: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Generate a non-negative memory demand series (MB) for one tenant."""
    demand, _ = _generate_tenant_series_with_events(tenant, num_steps, step_seconds, rng)
    return demand


def generate_workload_with_events(
    config: SimConfig,
    seed: int | None = None,
) -> tuple[pd.DataFrame, dict[str, TenantEvents]]:
    """Generate synthetic memory demand (MB) plus per-tenant event metadata."""
    effective_seed = config.seed if seed is None else seed
    master_rng = np.random.default_rng(effective_seed)

    data: dict[str, np.ndarray] = {}
    events_map: dict[str, TenantEvents] = {}
    for tenant in config.tenants:
        tenant_seed = int(master_rng.integers(0, 2**32 - 1))
        tenant_rng = np.random.default_rng(tenant_seed)
        series, ev = _generate_tenant_series_with_events(
            tenant=tenant,
            num_steps=config.num_steps,
            step_seconds=config.step_seconds,
            rng=tenant_rng,
        )
        data[tenant.id] = series
        events_map[tenant.id] = ev

    index = pd.RangeIndex(start=0, stop=config.num_steps, name="step")
    return pd.DataFrame(data, index=index), events_map


def generate_workload(config: SimConfig, seed: int | None = None) -> pd.DataFrame:
    """Generate synthetic memory demand (MB) for all tenants in ``config``.

    Returns a DataFrame indexed by ``step`` (0 .. num_steps - 1) with one column
    per tenant ID. All random draws derive from ``seed`` (or ``config.seed``).
    """
    df, _ = generate_workload_with_events(config, seed=seed)
    return df


def _tier_for_index(idx: int, total: int) -> TierName:
    gold_cutoff = max(1, round(0.2 * total))
    silver_cutoff = max(gold_cutoff + 1, round(0.6 * total))
    if idx < gold_cutoff:
        return "gold"
    if idx < silver_cutoff:
        return "silver"
    return "bronze"


def _base_mb_for_tier(tier: TierName, idx: int) -> float:
    if tier == "gold":
        return 800.0 + (idx % 4) * 50.0
    if tier == "silver":
        return 460.0 + (idx % 5) * 30.0
    return 230.0 + (idx % 5) * 20.0


def scenario_config(
    name: str,
    *,
    num_steps: int = 10080,
    step_seconds: int = 60,
    node_memory_mb: float = 12288.0,
    seed: int = 42,
    num_tenants: int = 20,
    tier_ratios: Mapping[TierName, float] | None = None,
) -> SimConfig:
    """Build a :class:`SimConfig` for one of the standard workload scenarios."""
    if name not in SCENARIO_NAMES:
        raise ValueError(
            f"Unknown scenario {name!r}; expected one of {SCENARIO_NAMES}"
        )
    if num_tenants < 1:
        raise ValueError(f"num_tenants must be >= 1, got {num_tenants}")

    assigned_tiers = (
        _assign_tiers(num_tenants, tier_ratios, np.random.default_rng(seed))
        if tier_ratios is not None
        else [_tier_for_index(idx, num_tenants) for idx in range(num_tenants)]
    )

    tenants: list[TenantSpec] = []
    for idx in range(num_tenants):
        tier = assigned_tiers[idx]
        base_mb = _base_mb_for_tier(tier, idx)
        scale = base_mb / 500.0

        pattern_kwargs: dict[str, object] = {
            "daily_enabled": True,
            "daily_amp_mb": round(80.0 * scale, 2),
            "weekly_enabled": True,
            "weekly_amp_mb": round(35.0 * scale, 2),
            "cron_enabled": False,
            "flash_enabled": False,
            "leak_enabled": False,
            "drift_enabled": False,
            "noise_enabled": True,
            "noise_std_mb": round(10.0 * scale, 2),
        }

        if name == "flash_crowd" and idx % 3 == 0:
            pattern_kwargs.update(
                {
                    "flash_enabled": True,
                    "flash_prob_per_step": 0.0012,
                    "flash_amp_mb": round(450.0 * scale, 2),
                    "flash_min_steps": 8,
                    "flash_max_steps": 45,
                }
            )
        elif name == "leaking_tenant" and idx % 4 == 1 % num_tenants:
            pattern_kwargs.update(
                {
                    "leak_enabled": True,
                    "leak_rate_mb_per_step": 0.35,
                    "leak_restart_steps": 1440,
                }
            )
        elif name == "correlated_spikes" and idx % 2 == 0:
            pattern_kwargs.update(
                {
                    "cron_enabled": True,
                    "cron_interval_steps": 360,
                    "cron_duration_steps": 5,
                    "cron_amp_mb": round(280.0 * scale, 2),
                    "cron_offset_steps": 60,
                }
            )
        elif name == "drift" and idx % 2 == 0:
            sign = -1.0 if idx % 6 == 4 else 1.0
            pattern_kwargs.update(
                {
                    "drift_enabled": True,
                    "drift_rate_mb_per_step": round(sign * 0.04 * scale, 5),
                }
            )

        tenants.append(
            TenantSpec(
                id=f"{tier}-{idx + 1:02d}",
                tier=tier,
                base_mb=base_mb,
                pattern=TenantPattern(**pattern_kwargs),  # type: ignore[arg-type]
            )
        )

    return SimConfig(
        num_steps=num_steps,
        step_seconds=step_seconds,
        node_memory_mb=node_memory_mb,
        seed=seed,
        tenants=tenants,
    )


def scenario(
    name: str,
    *,
    num_steps: int = 10080,
    step_seconds: int = 60,
    node_memory_mb: float = 12288.0,
    seed: int = 42,
    num_tenants: int = 20,
) -> pd.DataFrame:
    """Generate a ready-made synthetic workload DataFrame for a named scenario."""
    cfg = scenario_config(
        name,
        num_steps=num_steps,
        step_seconds=step_seconds,
        node_memory_mb=node_memory_mb,
        seed=seed,
        num_tenants=num_tenants,
    )
    return generate_workload(cfg)


def _assign_tiers(
    count: int,
    tier_ratios: Mapping[TierName, float],
    rng: np.random.Generator,
) -> list[TierName]:
    """Randomly assign ``count`` SLA tiers matching ``tier_ratios``."""
    weights = np.array([float(tier_ratios.get(t, 0.0)) for t in VALID_TIERS], dtype=np.float64)
    total = float(weights.sum())
    if total <= 0.0 or np.any(weights < 0.0):
        raise ValueError(f"tier_ratios must be non-negative with positive sum, got {tier_ratios}")

    probs = weights / total
    exact = probs * count
    counts = np.floor(exact).astype(int)
    remainder = count - int(counts.sum())
    if remainder > 0:
        order = np.argsort(-(exact - counts))
        for idx in order[:remainder]:
            counts[idx] += 1

    tiers: list[TierName] = []
    for tier, n in zip(VALID_TIERS, counts):
        tiers.extend([tier] * int(n))

    perm = rng.permutation(count)
    return [tiers[int(i)] for i in perm]


def alibaba_workload_and_config(
    *,
    parquet_path: str | Path | None = None,
    num_tenants: int = 20,
    num_steps: int | None = None,
    mem_scale_mb: float | None = None,
    tier_ratios: Mapping[TierName, float] | None = None,
    node_memory_mb: float | None = None,
    seed: int = 42,
    split_seed: int | None = None,
    alibaba_config: AlibabaDataConfig | None = None,
) -> tuple[SimConfig, pd.DataFrame]:
    """Build a replay workload and :class:`SimConfig` from the Alibaba TEST split.

    Only containers and timestamps belonging to the held-out test split of Step 5
    (unseen containers, last 15% of time) are ever exposed to the simulator.
    """
    if num_tenants < 1:
        raise ValueError(f"num_tenants must be >= 1, got {num_tenants}")

    ali_cfg = alibaba_config or AlibabaDataConfig()
    path = Path(parquet_path) if parquet_path is not None else (
        Path(ali_cfg.processed_dir) / "alibaba_mem.parquet"
    )
    scale_mb = float(ali_cfg.mem_scale_mb if mem_scale_mb is None else mem_scale_mb)
    eff_split_seed = ali_cfg.split_seed if split_seed is None else int(split_seed)
    ratios = dict(tier_ratios) if tier_ratios is not None else dict(ali_cfg.tier_ratios)

    raw_df = load_alibaba_workload(path, mem_scale_mb=scale_mb)
    split = split_alibaba_train_val_test(raw_df, seed=eff_split_seed)

    unseen = split.unseen_cols
    if num_tenants > len(unseen):
        raise ValueError(
            f"Requested {num_tenants} Alibaba test containers, but only {len(unseen)} "
            "unseen containers exist in the test split"
        )

    test_df = raw_df.iloc[split.val_end :][unseen]
    if num_steps is not None:
        if num_steps < 1:
            raise ValueError(f"num_steps must be >= 1, got {num_steps}")
        if num_steps > len(test_df):
            raise ValueError(
                f"Requested {num_steps} steps, but test split only has {len(test_df)} steps"
            )
        test_df = test_df.iloc[:num_steps]

    rng = np.random.default_rng(seed)
    chosen_idx = rng.choice(len(unseen), size=num_tenants, replace=False)
    chosen_cols = [unseen[int(i)] for i in chosen_idx]
    workload_df = test_df[chosen_cols].copy()
    workload_df = workload_df.clip(lower=0.0).astype(np.float64)
    workload_df.index = pd.RangeIndex(start=0, stop=len(workload_df), name="step")

    assigned_tiers = _assign_tiers(num_tenants, ratios, rng)
    tenants = [
        TenantSpec(
            id=cid,
            tier=tier,
            base_mb=max(1.0, float(workload_df[cid].median())),
        )
        for cid, tier in zip(chosen_cols, assigned_tiers)
    ]

    if node_memory_mb is None:
        eff_node_mem = max(100.0, 1.15 * float(workload_df.sum(axis=1).mean()))
    else:
        eff_node_mem = float(node_memory_mb)

    sim_cfg = SimConfig(
        num_steps=len(workload_df),
        step_seconds=ali_cfg.step_seconds,
        node_memory_mb=eff_node_mem,
        seed=seed,
        tenants=tenants,
        alibaba=ali_cfg,
    )
    return sim_cfg, workload_df


def alibaba_workload(**kwargs: object) -> pd.DataFrame:
    """Return an Alibaba test-split workload DataFrame (same format as synthetic)."""
    _, df = alibaba_workload_and_config(**kwargs)  # type: ignore[arg-type]
    return df


def _load_synthetic_source(
    *,
    scenario_name: str = "steady",
    config: SimConfig | None = None,
    **kwargs: object,
) -> tuple[SimConfig, pd.DataFrame]:
    cfg = config if config is not None else scenario_config(scenario_name, **kwargs)  # type: ignore[arg-type]
    return cfg, generate_workload(cfg)


WorkloadSourceFactory = Callable[..., tuple[SimConfig, pd.DataFrame]]

WORKLOAD_SOURCE_REGISTRY: dict[str, WorkloadSourceFactory] = {
    "synthetic": _load_synthetic_source,
    "alibaba": alibaba_workload_and_config,
}


def load_workload(
    source: str = "synthetic",
    **kwargs: object,
) -> tuple[SimConfig, pd.DataFrame]:
    """Unified workload loader dispatching via :data:`WORKLOAD_SOURCE_REGISTRY`."""
    if source not in WORKLOAD_SOURCE_REGISTRY:
        raise ValueError(
            f"Unknown workload source {source!r}; expected one of "
            f"{tuple(WORKLOAD_SOURCE_REGISTRY.keys())}"
        )
    return WORKLOAD_SOURCE_REGISTRY[source](**kwargs)
