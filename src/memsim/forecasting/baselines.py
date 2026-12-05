"""Simple baseline forecasters (last value, EWMA, seasonal naive)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from memsim.config import ForecastConfig


class LastValueForecaster:
    """Predicts peak memory as the most recent observed value per tenant."""

    def __init__(self, name: str = "last_value") -> None:
        self.name = name

    def fit(self, series: pd.DataFrame) -> None:
        return None

    def predict(self, history: pd.DataFrame, horizon: int) -> dict[str, float]:
        if history.empty:
            return {str(col): 0.0 for col in history.columns}
        last = history.iloc[-1]
        return {str(col): max(0.0, float(last[col])) for col in history.columns}


class EWMAForecaster:
    """Exponentially weighted moving average forecaster."""

    def __init__(self, alpha: float = 0.30, name: str = "ewma") -> None:
        if not 0.0 < alpha <= 1.0:
            raise ValueError(f"alpha must be in (0, 1], got {alpha}")
        self.alpha = float(alpha)
        self.name = name

    @classmethod
    def from_config(cls, config: ForecastConfig) -> EWMAForecaster:
        return cls(alpha=config.ewma_alpha)

    def fit(self, series: pd.DataFrame) -> None:
        return None

    def predict(self, history: pd.DataFrame, horizon: int) -> dict[str, float]:
        if history.empty:
            return {str(col): 0.0 for col in history.columns}
        # Only recent tail contributes significantly; truncating speeds up long runs.
        tail_len = max(50, int(np.ceil(10.0 / self.alpha)))
        tail = history.iloc[-tail_len:]
        ewm_last = tail.ewm(alpha=self.alpha, adjust=False).mean().iloc[-1]
        return {str(col): max(0.0, float(ewm_last[col])) for col in history.columns}


class SeasonalNaiveForecaster:
    """Predicts peak over the next ``horizon`` steps using one period ago.

    Falls back to the last observed value when fewer than ``period_steps``
    observations are available.
    """

    def __init__(
        self,
        period_steps: int = 1440,
        name: str = "seasonal_naive",
    ) -> None:
        if period_steps < 1:
            raise ValueError(f"period_steps must be >= 1, got {period_steps}")
        self.period_steps = int(period_steps)
        self.name = name

    @classmethod
    def from_config(cls, config: ForecastConfig) -> SeasonalNaiveForecaster:
        return cls(period_steps=config.seasonal_period_steps)

    def fit(self, series: pd.DataFrame) -> None:
        return None

    def predict(self, history: pd.DataFrame, horizon: int) -> dict[str, float]:
        if history.empty:
            return {str(col): 0.0 for col in history.columns}
        if horizon < 1:
            raise ValueError(f"horizon must be >= 1, got {horizon}")

        n = len(history)
        if n < self.period_steps:
            last = history.iloc[-1]
            return {str(col): max(0.0, float(last[col])) for col in history.columns}

        start = n - self.period_steps
        end = min(n, start + horizon)
        window_vals = history.iloc[start:end].max(axis=0)
        return {str(col): max(0.0, float(window_vals[col])) for col in history.columns}
