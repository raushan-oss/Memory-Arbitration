"""Forecaster interface for memory demand prediction."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

import pandas as pd


@runtime_checkable
class Forecaster(Protocol):
    """Protocol that all memory demand forecasters must implement."""

    name: str

    def fit(self, series: pd.DataFrame) -> None:
        """Fit forecaster parameters on historical demand (columns = tenants)."""
        ...

    def predict(self, history: pd.DataFrame, horizon: int) -> dict[str, float]:
        """Return forecast of PEAK memory per tenant over the next ``horizon`` steps.

        ``history`` contains only past observed values (steps < current step).
        """
        ...
