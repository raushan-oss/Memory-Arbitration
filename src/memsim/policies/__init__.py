"""Memory arbitration policies subpackage and registry."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

from memsim.config import TierConfig, TierName
from memsim.forecasting.base import Forecaster
from memsim.forecasting.baselines import EWMAForecaster
from memsim.forecasting.provider import ForecastProvider
from memsim.policies.base import Policy
from memsim.policies.forecast_arbiter import ForecastArbiterPolicy
from memsim.policies.percentile import PercentilePolicy
from memsim.policies.reactive import ReactiveThresholdPolicy
from memsim.policies.static import StaticPolicy

PolicyFactory = Callable[..., Policy]


def _build_static(**kwargs: Any) -> StaticPolicy:
    return StaticPolicy(
        fixed_limits=kwargs.get("fixed_limits"),
        default_limit_mb=kwargs.get("default_limit_mb"),
        headroom_fraction=kwargs.get("headroom_fraction"),
        name=str(kwargs.get("name", "static")),
    )


def _build_reactive(**kwargs: Any) -> ReactiveThresholdPolicy:
    return ReactiveThresholdPolicy(
        upper_threshold=float(kwargs.get("upper_threshold", 0.90)),
        lower_threshold=float(kwargs.get("lower_threshold", 0.50)),
        step_up=float(kwargs.get("step_up", 0.20)),
        step_down=float(kwargs.get("step_down", 0.10)),
        lower_steps=int(kwargs.get("lower_steps", 5)),
        min_limit_mb=float(kwargs.get("min_limit_mb", 16.0)),
        name=str(kwargs.get("name", "reactive")),
    )


def _build_percentile(**kwargs: Any) -> PercentilePolicy:
    return PercentilePolicy(
        window=int(kwargs.get("window", 60)),
        percentile=float(kwargs.get("percentile", 95.0)),
        margin=float(kwargs.get("margin", 0.15)),
        min_limit_mb=float(kwargs.get("min_limit_mb", 16.0)),
        name=str(kwargs.get("name", "percentile")),
    )


def _build_forecast_arbiter(
    *,
    forecaster: Forecaster | None = None,
    tiers: Mapping[TierName, TierConfig] | None = None,
    horizon: int = 5,
    **kwargs: Any,
) -> ForecastArbiterPolicy:
    fc = forecaster if forecaster is not None else EWMAForecaster()
    provider = ForecastProvider(fc, horizon=horizon)
    return ForecastArbiterPolicy(
        provider,
        tiers=tiers,
        margin=float(kwargs.get("margin", 0.10)),
        safety_reserve_fraction=float(kwargs.get("safety_reserve_fraction", 0.03)),
        hysteresis_pct=float(kwargs.get("hysteresis_pct", 0.05)),
        max_decrease_fraction=float(kwargs.get("max_decrease_fraction", 0.25)),
        min_limit_mb=float(kwargs.get("min_limit_mb", 16.0)),
        log_decisions=bool(kwargs.get("log_decisions", True)),
        name=str(kwargs.get("name", f"arbiter+{fc.name}")),
    )


POLICY_REGISTRY: dict[str, PolicyFactory] = {
    "static": _build_static,
    "reactive": _build_reactive,
    "percentile": _build_percentile,
    "forecast_arbiter": _build_forecast_arbiter,
}


def create_policy(
    name: str,
    *,
    forecaster: Forecaster | None = None,
    tiers: Mapping[TierName, TierConfig] | None = None,
    horizon: int = 5,
    **params: Any,
) -> Policy:
    """Instantiate a policy by registry key."""
    if name not in POLICY_REGISTRY:
        raise ValueError(
            f"Unknown policy {name!r}; expected one of {tuple(POLICY_REGISTRY.keys())}"
        )
    if name == "forecast_arbiter":
        return POLICY_REGISTRY[name](
            forecaster=forecaster, tiers=tiers, horizon=horizon, **params
        )
    return POLICY_REGISTRY[name](**params)


__all__ = [
    "ForecastArbiterPolicy",
    "POLICY_REGISTRY",
    "PercentilePolicy",
    "Policy",
    "PolicyFactory",
    "ReactiveThresholdPolicy",
    "StaticPolicy",
    "create_policy",
]
