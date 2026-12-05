"""Global LightGBM quantile regression forecaster for peak memory demand."""

from __future__ import annotations

import math
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
import pandas as pd

from memsim.config import ForecastConfig

SECONDS_PER_DAY = 86400.0


def _rolling_ols_slope(values: np.ndarray, window: int) -> np.ndarray:
    """Compute strictly backward-looking OLS slope over ``window`` steps."""
    n = len(values)
    slopes = np.zeros(n, dtype=np.float64)
    if n < 2 or window < 2:
        return slopes

    # Warmup prefix (< window)
    prefix_end = min(n, window - 1)
    for idx in range(1, prefix_end):
        seg = values[: idx + 1]
        k = len(seg)
        u = np.arange(k, dtype=np.float64) - 0.5 * (k - 1)
        denom = float(np.sum(u * u))
        slopes[idx] = float(np.sum(u * seg)) / denom if denom > 0.0 else 0.0

    if n >= window:
        u = np.arange(window, dtype=np.float64) - 0.5 * (window - 1)
        weights = u / float(np.sum(u * u))
        slopes[window - 1 :] = np.convolve(values, weights[::-1], mode="valid")

    return slopes


def build_series_features(
    values: np.ndarray,
    steps: np.ndarray,
    *,
    step_seconds: int = 60,
    lags: tuple[int, ...] = (1, 2, 3, 5, 10, 30, 60),
    rolling_windows: tuple[int, ...] = (5, 15, 60),
    slope_window: int = 10,
) -> pd.DataFrame:
    """Build strictly causal (past-only) features for one 1D memory series.

    Row ``p`` uses only ``values[0..p]`` and deterministic step index ``steps[p] + 1``
    (representing the next step to be forecasted).
    """
    n = len(values)
    s = pd.Series(values, dtype=np.float64)
    feat: dict[str, np.ndarray] = {}

    # Lag features: lag_1 = values[p], lag_k = values[p - (k - 1)]
    for lag in lags:
        col = np.full(n, np.nan, dtype=np.float64)
        shift = lag - 1
        if shift == 0:
            col[:] = values
        elif shift < n:
            col[shift:] = values[: n - shift]
        feat[f"lag_{lag}"] = col

    # Rolling statistics and difference from rolling mean
    for win in rolling_windows:
        roll = s.rolling(win, min_periods=1)
        r_mean = roll.mean().to_numpy(dtype=np.float64)
        r_std = roll.std(ddof=0).fillna(0.0).to_numpy(dtype=np.float64)
        r_max = roll.max().to_numpy(dtype=np.float64)
        feat[f"roll_mean_{win}"] = r_mean
        feat[f"roll_std_{win}"] = r_std
        feat[f"roll_max_{win}"] = r_max
        feat[f"diff_mean_{win}"] = values - r_mean

    # Recent linear slope over strictly past observations
    feat["recent_slope"] = _rolling_ols_slope(values, slope_window)

    # Deterministic cyclical time-of-day encoding for the step being predicted
    pred_steps = steps.astype(np.float64) + 1.0
    angles = 2.0 * math.pi * ((pred_steps * float(step_seconds)) % SECONDS_PER_DAY) / SECONDS_PER_DAY
    feat["tod_sin"] = np.sin(angles)
    feat["tod_cos"] = np.cos(angles)

    return pd.DataFrame(feat)


def build_latest_feature_row(
    values: np.ndarray,
    next_step: int,
    *,
    step_seconds: int = 60,
    lags: tuple[int, ...] = (1, 2, 3, 5, 10, 30, 60),
    rolling_windows: tuple[int, ...] = (5, 15, 60),
    slope_window: int = 10,
) -> dict[str, float]:
    """Build causal feature dictionary for the latest observation ``values[-1]``."""
    n = len(values)
    last_val = float(values[-1])
    row: dict[str, float] = {}

    for lag in lags:
        row[f"lag_{lag}"] = float(values[-lag]) if n >= lag else float("nan")

    for win in rolling_windows:
        seg = values[-win:]
        r_mean = float(np.mean(seg))
        r_std = float(np.std(seg, ddof=0))
        r_max = float(np.max(seg))
        row[f"roll_mean_{win}"] = r_mean
        row[f"roll_std_{win}"] = r_std
        row[f"roll_max_{win}"] = r_max
        row[f"diff_mean_{win}"] = last_val - r_mean

    seg_slope = values[-slope_window:]
    k = len(seg_slope)
    if k < 2:
        row["recent_slope"] = 0.0
    else:
        u = np.arange(k, dtype=np.float64) - 0.5 * (k - 1)
        denom = float(np.sum(u * u))
        row["recent_slope"] = float(np.sum(u * seg_slope)) / denom if denom > 0.0 else 0.0

    angle = (
        2.0
        * math.pi
        * ((float(next_step) * float(step_seconds)) % SECONDS_PER_DAY)
        / SECONDS_PER_DAY
    )
    row["tod_sin"] = math.sin(angle)
    row["tod_cos"] = math.cos(angle)
    return row


_TIME_FEATURE_COLS = frozenset({"tod_sin", "tod_cos"})


def _causal_scales(values: np.ndarray, norm_window: int) -> np.ndarray:
    """Compute strictly backward-looking recent mean scales (fallback 1.0 near zero)."""
    s = pd.Series(values, dtype=np.float64)
    means = s.rolling(norm_window, min_periods=1).mean().to_numpy(dtype=np.float64)
    return np.where(means > 1e-6, means, 1.0)


def _normalize_feature_frame(
    feats: pd.DataFrame,
    scales: np.ndarray,
) -> pd.DataFrame:
    """Divide value-based feature columns by ``scales``, leaving cyclical time untouched."""
    out = feats.copy()
    value_cols = [c for c in out.columns if c not in _TIME_FEATURE_COLS]
    out[value_cols] = out[value_cols].to_numpy(dtype=np.float64) / scales[:, None]
    return out


class LGBMQuantileForecaster:
    """Global LightGBM quantile regression model predicting peak memory over H steps."""

    def __init__(
        self,
        horizon: int = 5,
        quantile: float = 0.90,
        step_seconds: int = 60,
        lags: tuple[int, ...] = (1, 2, 3, 5, 10, 30, 60),
        rolling_windows: tuple[int, ...] = (5, 15, 60),
        slope_window: int = 10,
        n_estimators: int = 200,
        learning_rate: float = 0.05,
        num_leaves: int = 31,
        min_child_samples: int = 20,
        normalize: bool = True,
        norm_window: int = 60,
        seed: int = 42,
        name: str | None = None,
    ) -> None:
        if horizon < 1:
            raise ValueError(f"horizon must be >= 1, got {horizon}")
        if not 0.0 < quantile < 1.0:
            raise ValueError(f"quantile must be in (0, 1), got {quantile}")
        if norm_window < 1:
            raise ValueError(f"norm_window must be >= 1, got {norm_window}")

        self.horizon = int(horizon)
        self.quantile = float(quantile)
        self.step_seconds = int(step_seconds)
        self.lags = tuple(int(x) for x in lags)
        self.rolling_windows = tuple(int(x) for x in rolling_windows)
        self.slope_window = int(slope_window)
        self.n_estimators = int(n_estimators)
        self.learning_rate = float(learning_rate)
        self.num_leaves = int(num_leaves)
        self.min_child_samples = int(min_child_samples)
        self.normalize = bool(normalize)
        self.norm_window = int(norm_window)
        self.seed = int(seed)
        self.name = name or f"lgbm_p{int(round(self.quantile * 100))}"

        self.model: lgb.LGBMRegressor | None = None
        self.feature_names_: list[str] = []

    @classmethod
    def from_config(cls, config: ForecastConfig) -> LGBMQuantileForecaster:
        return cls(
            horizon=config.horizon,
            quantile=config.quantile,
            step_seconds=config.step_seconds,
            lags=config.lags,
            rolling_windows=config.rolling_windows,
            slope_window=config.slope_window,
            n_estimators=config.n_estimators,
            learning_rate=config.learning_rate,
            num_leaves=config.num_leaves,
            min_child_samples=config.min_child_samples,
            normalize=config.normalize,
            norm_window=config.norm_window,
            seed=config.seed,
        )

    def build_training_table(
        self,
        series: pd.DataFrame,
        horizon: int | None = None,
        drop_warmup: bool = True,
    ) -> tuple[pd.DataFrame, np.ndarray]:
        """Construct pooled global ``(X, y)`` across all columns in ``series``."""
        h = self.horizon if horizon is None else int(horizon)
        if len(series) <= h:
            raise ValueError(
                f"Need > horizon ({h}) rows to build targets, got {len(series)}"
            )

        steps = series.index.to_numpy(dtype=np.int64)
        warmup = (max(self.lags) - 1) if (drop_warmup and self.lags) else 0
        max_row = len(series) - h
        start_row = warmup if max_row > warmup else 0

        x_parts: list[pd.DataFrame] = []
        y_parts: list[np.ndarray] = []

        for col in series.columns:
            vals = series[col].to_numpy(dtype=np.float64)
            feats = build_series_features(
                vals,
                steps,
                step_seconds=self.step_seconds,
                lags=self.lags,
                rolling_windows=self.rolling_windows,
                slope_window=self.slope_window,
            )
            # Target at row p is max(vals[p + 1 : p + 1 + h]).
            future_peaks = sliding_window_view(vals[1:], h).max(axis=1)
            if self.normalize:
                scales = _causal_scales(vals, self.norm_window)
                feats = _normalize_feature_frame(feats, scales)
                future_peaks = future_peaks / scales[: len(future_peaks)]
            x_parts.append(feats.iloc[start_row:max_row])
            y_parts.append(future_peaks[start_row:max_row])

        X = pd.concat(x_parts, ignore_index=True)
        y = np.concatenate(y_parts)
        return X, y

    def fit(
        self,
        series: pd.DataFrame,
        eval_series: pd.DataFrame | None = None,
    ) -> None:
        """Train the global quantile LightGBM model on pooled tenant series."""
        X_train, y_train = self.build_training_table(series, horizon=self.horizon)
        self.feature_names_ = list(X_train.columns)

        self.model = lgb.LGBMRegressor(
            objective="quantile",
            alpha=self.quantile,
            n_estimators=self.n_estimators,
            learning_rate=self.learning_rate,
            num_leaves=self.num_leaves,
            min_child_samples=self.min_child_samples,
            random_state=self.seed,
            n_jobs=-1,
            verbose=-1,
        )

        if eval_series is not None and len(eval_series) > self.horizon:
            X_val, y_val = self.build_training_table(eval_series, horizon=self.horizon)
            self.model.fit(
                X_train,
                y_train,
                eval_X=X_val,
                eval_y=y_val,
                callbacks=[lgb.early_stopping(stopping_rounds=25, verbose=False)],
            )
        else:
            self.model.fit(X_train, y_train)

    def _latest_scales(self, history: pd.DataFrame) -> np.ndarray:
        if not self.normalize:
            return np.ones(len(history.columns), dtype=np.float64)
        tail = history.iloc[-self.norm_window :]
        means = tail.mean(axis=0).to_numpy(dtype=np.float64)
        return np.where(means > 1e-6, means, 1.0)

    def extract_latest_features(self, history: pd.DataFrame) -> pd.DataFrame:
        """Extract one feature row per column from the latest step of ``history``."""
        if history.empty:
            raise ValueError("Cannot extract features from empty history")

        max_hist = max(
            max(self.lags, default=1),
            max(self.rolling_windows, default=1),
            self.slope_window,
            self.norm_window if self.normalize else 1,
        )
        tail = history.iloc[-max_hist:]
        next_step = int(tail.index[-1]) + 1

        rows = [
            build_latest_feature_row(
                tail[col].to_numpy(dtype=np.float64),
                next_step=next_step,
                step_seconds=self.step_seconds,
                lags=self.lags,
                rolling_windows=self.rolling_windows,
                slope_window=self.slope_window,
            )
            for col in tail.columns
        ]
        df = pd.DataFrame(rows, index=tail.columns)
        if self.feature_names_:
            df = df[self.feature_names_]
        if self.normalize:
            scales = self._latest_scales(tail)
            df = _normalize_feature_frame(df, scales)
        return df

    def predict(self, history: pd.DataFrame, horizon: int) -> dict[str, float]:
        """Predict P90 peak memory over the next ``horizon`` steps for each tenant."""
        if history.empty:
            return {str(col): 0.0 for col in history.columns}
        if self.model is None:
            raise RuntimeError("LGBMQuantileForecaster must be fitted before calling predict")

        scales = self._latest_scales(history)
        features = self.extract_latest_features(history)
        arr = features.to_numpy(dtype=np.float64)
        raw_preds = (
            self.model.booster_.predict(arr)
            if hasattr(self.model, "booster_")
            else self.model.predict(features)
        )
        preds = np.asarray(raw_preds, dtype=np.float64) * scales
        return {
            str(col): max(0.0, float(pred))
            for col, pred in zip(history.columns, preds)
        }

    def predict_series(
        self,
        series: pd.DataFrame,
        eval_rows: np.ndarray,
    ) -> pd.DataFrame:
        """Batch-predict at feature rows ``eval_rows`` (causal; matches step-by-step)."""
        if self.model is None:
            raise RuntimeError("LGBMQuantileForecaster must be fitted before calling predict_series")
        steps = series.index.to_numpy(dtype=np.int64)
        eval_steps = steps[eval_rows] + 1

        preds_by_col: dict[str, np.ndarray] = {}
        for col in series.columns:
            vals = series[col].to_numpy(dtype=np.float64)
            feats = build_series_features(
                vals,
                steps,
                step_seconds=self.step_seconds,
                lags=self.lags,
                rolling_windows=self.rolling_windows,
                slope_window=self.slope_window,
            )
            if self.normalize:
                scales = _causal_scales(vals, self.norm_window)
                feats = _normalize_feature_frame(feats, scales)
                eval_scales = scales[eval_rows]
            else:
                eval_scales = np.ones(len(eval_rows), dtype=np.float64)

            sub = feats.iloc[eval_rows]
            if self.feature_names_:
                sub = sub[self.feature_names_]
            preds_by_col[str(col)] = np.maximum(0.0, self.model.predict(sub) * eval_scales)

        return pd.DataFrame(preds_by_col, index=pd.Index(eval_steps, name="step"))

    def save(self, path: str | Path) -> None:
        """Persist forecaster to disk with joblib."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, out_path)

    @classmethod
    def load(cls, path: str | Path) -> LGBMQuantileForecaster:
        """Load a persisted forecaster from disk with joblib."""
        loaded = joblib.load(Path(path))
        if not isinstance(loaded, cls):
            raise TypeError(f"Expected {cls.__name__}, got {type(loaded).__name__}")
        return loaded
