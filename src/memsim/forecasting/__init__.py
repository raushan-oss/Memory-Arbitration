"""Memory demand forecasters subpackage and registry."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

from memsim.forecasting.base import Forecaster
from memsim.forecasting.baselines import (
    EWMAForecaster,
    LastValueForecaster,
    SeasonalNaiveForecaster,
)
from memsim.forecasting.lgbm_quantile import LGBMQuantileForecaster
from memsim.forecasting.provider import ForecastProvider, evaluate_forecaster_series

ForecasterFactory = Callable[..., Forecaster]


def _build_last_value(**kwargs: Any) -> LastValueForecaster:
    return LastValueForecaster(name=str(kwargs.get("name", "last_value")))


def _build_ewma(**kwargs: Any) -> EWMAForecaster:
    return EWMAForecaster(
        alpha=float(kwargs.get("alpha", 0.30)),
        name=str(kwargs.get("name", "ewma")),
    )


def _build_seasonal_naive(**kwargs: Any) -> SeasonalNaiveForecaster:
    return SeasonalNaiveForecaster(
        period_steps=int(kwargs.get("period_steps", 1440)),
        name=str(kwargs.get("name", "seasonal_naive")),
    )


def _build_lgbm(**kwargs: Any) -> LGBMQuantileForecaster:
    model_path = Path(kwargs.get("model_path", "models/lgbm_p90.joblib"))
    if not model_path.exists():
        raise FileNotFoundError(
            f"Trained LightGBM model not found at {model_path}; "
            "run scripts/train_forecaster.py first."
        )
    return LGBMQuantileForecaster.load(model_path)


FORECASTER_REGISTRY: dict[str, ForecasterFactory] = {
    "last_value": _build_last_value,
    "ewma": _build_ewma,
    "seasonal_naive": _build_seasonal_naive,
    "lgbm_p90": _build_lgbm,
}


def create_forecaster(name: str, **params: Any) -> Forecaster:
    """Instantiate a forecaster by registry key."""
    if name not in FORECASTER_REGISTRY:
        raise ValueError(
            f"Unknown forecaster {name!r}; expected one of {tuple(FORECASTER_REGISTRY.keys())}"
        )
    return FORECASTER_REGISTRY[name](**params)


__all__ = [
    "EWMAForecaster",
    "FORECASTER_REGISTRY",
    "ForecastProvider",
    "Forecaster",
    "ForecasterFactory",
    "LGBMQuantileForecaster",
    "LastValueForecaster",
    "SeasonalNaiveForecaster",
    "create_forecaster",
    "evaluate_forecaster_series",
]
