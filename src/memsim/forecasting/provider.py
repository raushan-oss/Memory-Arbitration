"""ForecastProvider wrapper with per-step caching and causality checks."""

from __future__ import annotations

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
import pandas as pd

from memsim.forecasting.base import Forecaster


class ForecastProvider:
    """Wraps any :class:`Forecaster` for simulation policies with per-step caching."""

    def __init__(
        self,
        forecaster: Forecaster,
        horizon: int = 5,
        *,
        normalize: bool = False,
        norm_window: int = 60,
    ) -> None:
        if horizon < 1:
            raise ValueError(f"horizon must be >= 1, got {horizon}")
        if norm_window < 1:
            raise ValueError(f"norm_window must be >= 1, got {norm_window}")

        self.forecaster = forecaster
        self.horizon = int(horizon)
        self.normalize = bool(normalize)
        self.norm_window = int(norm_window)
        self._cache: dict[int, dict[str, float]] = {}

    def reset(self) -> None:
        """Clear cached per-step forecasts before a new simulation run."""
        self._cache.clear()

    def predict(self, step: int, history: pd.DataFrame) -> dict[str, float]:
        """Return cached or newly computed peak forecast per tenant for ``step``."""
        assert len(history) == step and (
            step == 0 or int(history.index.max()) < step
        ), "ForecastProvider received future history"

        if step in self._cache:
            return dict(self._cache[step])

        if history.empty:
            result = {str(col): 0.0 for col in history.columns}
            self._cache[step] = result
            return dict(result)

        # Avoid double-normalizing if the underlying forecaster already normalizes.
        already_normalized = bool(getattr(self.forecaster, "normalize", False))
        if self.normalize and not already_normalized:
            tail = history.iloc[-self.norm_window :]
            means = tail.mean(axis=0)
            scales = {
                str(col): float(val) if float(val) > 1e-6 else 1.0
                for col, val in means.items()
            }
            norm_history = history.div(pd.Series(scales))
            raw_preds = self.forecaster.predict(norm_history, self.horizon)
            preds = {
                tid: max(0.0, float(val) * scales.get(tid, 1.0))
                for tid, val in raw_preds.items()
            }
        else:
            raw_preds = self.forecaster.predict(history, self.horizon)
            preds = {tid: max(0.0, float(val)) for tid, val in raw_preds.items()}

        self._cache[step] = preds
        return dict(preds)


def evaluate_forecaster_series(
    forecaster: Forecaster,
    series: pd.Series | pd.DataFrame,
    horizon: int,
    *,
    start_step: int = 1,
) -> tuple[pd.Series, pd.Series]:
    """Generate causal step-by-step forecasts and future-peak targets for one series.

    Returns ``(actual_peak, forecast)`` indexed by target step ``s`` where the
    target is ``max(series[s : s + horizon])`` and the forecast uses only steps
    strictly prior to ``s``.
    """
    if isinstance(series, pd.Series):
        col_name = str(series.name or "tenant")
        df = series.to_frame(name=col_name)
    else:
        if series.shape[1] != 1:
            raise ValueError(f"Expected single-column DataFrame, got shape {series.shape}")
        col_name = str(series.columns[0])
        df = series

    n = len(df)
    if n <= horizon + start_step:
        empty = pd.Series(dtype=np.float64)
        return empty, empty

    eval_rows = np.arange(max(0, start_step - 1), n - horizon, dtype=np.int64)
    target_steps = df.index.to_numpy(dtype=np.int64)[eval_rows] + 1
    vals = df[col_name].to_numpy(dtype=np.float64)
    actual_peaks = sliding_window_view(vals[1:], horizon).max(axis=1)[eval_rows]

    if hasattr(forecaster, "predict_series"):
        pred_df = forecaster.predict_series(df, eval_rows)  # type: ignore[attr-defined]
        preds = pred_df[col_name].to_numpy(dtype=np.float64)
    else:
        preds = np.array(
            [
                float(forecaster.predict(df.iloc[: int(p) + 1], horizon)[col_name])
                for p in eval_rows
            ],
            dtype=np.float64,
        )

    idx = pd.Index(target_steps, name="step")
    return (
        pd.Series(actual_peaks, index=idx, name="actual_peak"),
        pd.Series(preds, index=idx, name="forecast"),
    )
