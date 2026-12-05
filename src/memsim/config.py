"""Configuration loading, validation, and dataclasses for simulation runs."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import yaml

TierName = Literal["gold", "silver", "bronze"]
VALID_TIERS: tuple[TierName, ...] = ("gold", "silver", "bronze")


@dataclass(frozen=True)
class TierConfig:
    """SLA tier allocation guarantees and relative priority weight."""

    guaranteed_min_fraction: float
    weight: float

    def __post_init__(self) -> None:
        if not 0.0 <= self.guaranteed_min_fraction <= 1.0:
            raise ValueError(
                f"guaranteed_min_fraction must be in [0, 1], got {self.guaranteed_min_fraction}"
            )
        if self.weight <= 0.0:
            raise ValueError(f"weight must be > 0, got {self.weight}")


def default_tiers() -> dict[TierName, TierConfig]:
    """Return default SLA tier settings for gold, silver, and bronze."""
    return {
        "gold": TierConfig(guaranteed_min_fraction=0.90, weight=4.0),
        "silver": TierConfig(guaranteed_min_fraction=0.60, weight=2.0),
        "bronze": TierConfig(guaranteed_min_fraction=0.30, weight=1.0),
    }


@dataclass(frozen=True)
class TenantPattern:
    """Per-tenant workload pattern parameters and component toggles."""

    # Daily and weekly sinusoidal cycles
    daily_enabled: bool = True
    daily_amp_mb: float = 50.0
    daily_phase_hours: float | None = None

    weekly_enabled: bool = True
    weekly_amp_mb: float = 30.0
    weekly_phase_days: float | None = None

    # Periodic cron job spikes
    cron_enabled: bool = False
    cron_interval_steps: int = 60
    cron_duration_steps: int = 3
    cron_amp_mb: float = 150.0
    cron_offset_steps: int | None = None

    # Rare flash-crowd traffic bursts
    flash_enabled: bool = False
    flash_prob_per_step: float = 0.0005
    flash_amp_mb: float = 400.0
    flash_min_steps: int = 5
    flash_max_steps: int = 45

    # Slow linear memory leak with periodic process restart
    leak_enabled: bool = False
    leak_rate_mb_per_step: float = 0.25
    leak_restart_steps: int = 1440

    # Slow long-term base-level drift
    drift_enabled: bool = False
    drift_rate_mb_per_step: float = 0.02

    # High-frequency random noise
    noise_enabled: bool = True
    noise_std_mb: float = 10.0

    def __post_init__(self) -> None:
        if self.daily_amp_mb < 0.0:
            raise ValueError("daily_amp_mb must be >= 0")
        if self.weekly_amp_mb < 0.0:
            raise ValueError("weekly_amp_mb must be >= 0")
        if self.cron_interval_steps < 1:
            raise ValueError("cron_interval_steps must be >= 1")
        if self.cron_duration_steps < 1:
            raise ValueError("cron_duration_steps must be >= 1")
        if self.cron_amp_mb < 0.0:
            raise ValueError("cron_amp_mb must be >= 0")
        if not 0.0 <= self.flash_prob_per_step <= 1.0:
            raise ValueError("flash_prob_per_step must be in [0, 1]")
        if self.flash_amp_mb < 0.0:
            raise ValueError("flash_amp_mb must be >= 0")
        if self.flash_min_steps < 1 or self.flash_max_steps < self.flash_min_steps:
            raise ValueError("flash_min_steps must be >= 1 and <= flash_max_steps")
        if self.leak_rate_mb_per_step < 0.0:
            raise ValueError("leak_rate_mb_per_step must be >= 0")
        if self.leak_restart_steps < 1:
            raise ValueError("leak_restart_steps must be >= 1")
        if self.noise_std_mb < 0.0:
            raise ValueError("noise_std_mb must be >= 0")


@dataclass(frozen=True)
class TenantSpec:
    """Specification of a single simulated tenant."""

    id: str
    tier: TierName
    base_mb: float
    pattern: TenantPattern = field(default_factory=TenantPattern)

    def __post_init__(self) -> None:
        if not self.id:
            raise ValueError("Tenant id must be non-empty")
        if self.tier not in VALID_TIERS:
            raise ValueError(f"tier must be one of {VALID_TIERS}, got {self.tier!r}")
        if self.base_mb < 0.0:
            raise ValueError(f"base_mb must be >= 0, got {self.base_mb}")


@dataclass(frozen=True)
class PolicyConfig:
    """Configuration for a memory arbitration policy."""

    name: str = "static"
    params: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("Policy name must be non-empty")


@dataclass(frozen=True)
class AlibabaDataConfig:
    """Configuration for preparing Alibaba Cluster Trace 2018 memory traces.

    Alibaba memory fields (``mem_util_percent`` and ``mem_size``) are normalized,
    so ``mem_scale_mb`` maps relative units to simulated MB.
    """

    raw_dir: str = "data/raw"
    processed_dir: str = "data/processed"
    sample_count: int = 300
    small_sample_count: int = 20
    min_coverage: float = 0.90
    step_seconds: int = 60
    max_ffill_steps: int = 5
    mem_scale_mb: float = 1.0
    chunksize: int = 500_000
    seed: int = 42
    split_seed: int = 42
    tier_ratios: dict[TierName, float] = field(
        default_factory=lambda: {"gold": 0.2, "silver": 0.3, "bronze": 0.5}
    )

    def __post_init__(self) -> None:
        if self.sample_count < 1:
            raise ValueError(f"sample_count must be >= 1, got {self.sample_count}")
        if self.small_sample_count < 1:
            raise ValueError(
                f"small_sample_count must be >= 1, got {self.small_sample_count}"
            )
        if not 0.0 < self.min_coverage <= 1.0:
            raise ValueError(
                f"min_coverage must be in (0, 1], got {self.min_coverage}"
            )
        if self.step_seconds < 1:
            raise ValueError(f"step_seconds must be >= 1, got {self.step_seconds}")
        if self.max_ffill_steps < 0:
            raise ValueError(
                f"max_ffill_steps must be >= 0, got {self.max_ffill_steps}"
            )
        if self.mem_scale_mb <= 0.0:
            raise ValueError(f"mem_scale_mb must be > 0, got {self.mem_scale_mb}")
        if self.chunksize < 1:
            raise ValueError(f"chunksize must be >= 1, got {self.chunksize}")
        if any(k not in VALID_TIERS for k in self.tier_ratios):
            raise ValueError(f"tier_ratios keys must be in {VALID_TIERS}")
        total_ratio = sum(float(self.tier_ratios.get(t, 0.0)) for t in VALID_TIERS)
        if total_ratio <= 0.0 or any(float(v) < 0.0 for v in self.tier_ratios.values()):
            raise ValueError(f"tier_ratios must be non-negative and sum > 0, got {self.tier_ratios}")


@dataclass(frozen=True)
class ForecastConfig:
    """Configuration for memory demand forecasters."""

    horizon: int = 5
    quantile: float = 0.90
    ewma_alpha: float = 0.30
    seasonal_period_steps: int = 1440
    step_seconds: int = 60
    lags: tuple[int, ...] = (1, 2, 3, 5, 10, 30, 60)
    rolling_windows: tuple[int, ...] = (5, 15, 60)
    slope_window: int = 10
    n_estimators: int = 200
    learning_rate: float = 0.05
    num_leaves: int = 31
    min_child_samples: int = 20
    normalize: bool = True
    norm_window: int = 60
    seed: int = 42

    def __post_init__(self) -> None:
        if self.horizon < 1:
            raise ValueError(f"horizon must be >= 1, got {self.horizon}")
        if not 0.0 < self.quantile < 1.0:
            raise ValueError(f"quantile must be in (0, 1), got {self.quantile}")
        if not 0.0 < self.ewma_alpha <= 1.0:
            raise ValueError(f"ewma_alpha must be in (0, 1], got {self.ewma_alpha}")
        if self.seasonal_period_steps < 1:
            raise ValueError(
                f"seasonal_period_steps must be >= 1, got {self.seasonal_period_steps}"
            )
        if self.step_seconds < 1:
            raise ValueError(f"step_seconds must be >= 1, got {self.step_seconds}")
        if self.slope_window < 2:
            raise ValueError(f"slope_window must be >= 2, got {self.slope_window}")
        if self.norm_window < 1:
            raise ValueError(f"norm_window must be >= 1, got {self.norm_window}")


@dataclass(frozen=True)
class SimConfig:
    """Top-level configuration for a memory arbitration simulation run."""

    num_steps: int = 10080
    step_seconds: int = 60
    node_memory_mb: float = 16384.0
    seed: int = 42
    reclaim_delay_steps: int = 2
    hard_kill_factor: float = 1.2
    kill_after_steps: int = 3
    restart_fraction: float = 0.25
    tiers: dict[TierName, TierConfig] = field(default_factory=default_tiers)
    tenants: list[TenantSpec] = field(default_factory=list)
    policy: PolicyConfig = field(default_factory=PolicyConfig)
    alibaba: AlibabaDataConfig = field(default_factory=AlibabaDataConfig)
    forecast: ForecastConfig = field(default_factory=ForecastConfig)

    def __post_init__(self) -> None:
        if self.num_steps <= 0:
            raise ValueError(f"num_steps must be > 0, got {self.num_steps}")
        if self.step_seconds <= 0:
            raise ValueError(f"step_seconds must be > 0, got {self.step_seconds}")
        if self.node_memory_mb <= 0.0:
            raise ValueError(f"node_memory_mb must be > 0, got {self.node_memory_mb}")
        if self.reclaim_delay_steps < 0:
            raise ValueError(
                f"reclaim_delay_steps must be >= 0, got {self.reclaim_delay_steps}"
            )
        if self.hard_kill_factor < 1.0:
            raise ValueError(
                f"hard_kill_factor must be >= 1.0, got {self.hard_kill_factor}"
            )
        if self.kill_after_steps < 1:
            raise ValueError(
                f"kill_after_steps must be >= 1, got {self.kill_after_steps}"
            )
        if not 0.0 <= self.restart_fraction <= 1.0:
            raise ValueError(
                f"restart_fraction must be in [0, 1], got {self.restart_fraction}"
            )
        missing_tiers = [tier for tier in VALID_TIERS if tier not in self.tiers]
        if missing_tiers:
            raise ValueError(f"Missing tier configuration(s): {missing_tiers}")
        seen_ids: set[str] = set()
        for tenant in self.tenants:
            if tenant.id in seen_ids:
                raise ValueError(f"Duplicate tenant id: {tenant.id!r}")
            seen_ids.add(tenant.id)


def _parse_tiers(raw_tiers: dict[str, Any] | None) -> dict[TierName, TierConfig]:
    tiers = default_tiers()
    if not raw_tiers:
        return tiers
    for key, val in raw_tiers.items():
        if key not in VALID_TIERS:
            raise ValueError(f"Unknown tier {key!r}; expected one of {VALID_TIERS}")
        tier_key: TierName = key  # type: ignore[assignment]
        tiers[tier_key] = TierConfig(
            guaranteed_min_fraction=float(val["guaranteed_min_fraction"]),
            weight=float(val["weight"]),
        )
    return tiers


def _parse_tenant(raw: dict[str, Any]) -> TenantSpec:
    pattern_raw = dict(raw.get("pattern", {}) or {})
    pattern = TenantPattern(**pattern_raw)
    return TenantSpec(
        id=str(raw["id"]),
        tier=raw["tier"],
        base_mb=float(raw["base_mb"]),
        pattern=pattern,
    )


def _parse_policy(raw_policy: dict[str, Any] | None) -> PolicyConfig:
    if not raw_policy:
        return PolicyConfig()
    return PolicyConfig(
        name=str(raw_policy.get("name", "static")),
        params=dict(raw_policy.get("params", {}) or {}),
    )


def _parse_alibaba(raw_alibaba: dict[str, Any] | None) -> AlibabaDataConfig:
    if not raw_alibaba:
        return AlibabaDataConfig()
    parsed = dict(raw_alibaba)
    if "tier_ratios" in parsed and parsed["tier_ratios"] is not None:
        parsed["tier_ratios"] = {
            k: float(v) for k, v in dict(parsed["tier_ratios"]).items()
        }
    return AlibabaDataConfig(**parsed)


def _parse_forecast(raw_forecast: dict[str, Any] | None) -> ForecastConfig:
    if not raw_forecast:
        return ForecastConfig()
    parsed = dict(raw_forecast)
    if "lags" in parsed:
        parsed["lags"] = tuple(int(x) for x in parsed["lags"])
    if "rolling_windows" in parsed:
        parsed["rolling_windows"] = tuple(int(x) for x in parsed["rolling_windows"])
    return ForecastConfig(**parsed)


def config_from_dict(data: dict[str, Any]) -> SimConfig:
    """Build and validate a :class:`SimConfig` from a parsed YAML dictionary."""
    tenants_raw = data.get("tenants", []) or []
    tenants = [_parse_tenant(item) for item in tenants_raw]
    return SimConfig(
        num_steps=int(data.get("num_steps", 10080)),
        step_seconds=int(data.get("step_seconds", 60)),
        node_memory_mb=float(data.get("node_memory_mb", 16384.0)),
        seed=int(data.get("seed", 42)),
        reclaim_delay_steps=int(data.get("reclaim_delay_steps", 2)),
        hard_kill_factor=float(data.get("hard_kill_factor", 1.2)),
        kill_after_steps=int(data.get("kill_after_steps", 3)),
        restart_fraction=float(data.get("restart_fraction", 0.25)),
        tiers=_parse_tiers(data.get("tiers")),
        tenants=tenants,
        policy=_parse_policy(data.get("policy")),
        alibaba=_parse_alibaba(data.get("alibaba")),
        forecast=_parse_forecast(data.get("forecast")),
    )


def load_config(path: str | Path) -> SimConfig:
    """Load a :class:`SimConfig` from a YAML file."""
    cfg_path = Path(path)
    with cfg_path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"Expected YAML mapping at root of {cfg_path}")
    return config_from_dict(raw)
