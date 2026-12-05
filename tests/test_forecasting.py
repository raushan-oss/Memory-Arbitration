"""Tests for memsim.forecasting and forecast metrics."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from memsim.forecasting import (
    EWMAForecaster,
    Forecaster,
    LastValueForecaster,
    LGBMQuantileForecaster,
    SeasonalNaiveForecaster,
    evaluate_forecaster_series,
)
from memsim.forecasting.lgbm_quantile import build_series_features
from memsim.metrics import compute_forecast_metrics, pinball_loss


def test_baselines_on_simple_series() -> None:
    history = pd.DataFrame(
        {
            "a": [10.0, 20.0, 30.0, 40.0, 50.0, 15.0],
            "b": [100.0, 100.0, 100.0, 100.0, 100.0, 100.0],
        },
        index=pd.RangeIndex(6, name="step"),
    )

    last_fc = LastValueForecaster()
    assert isinstance(last_fc, Forecaster)
    last_fc.fit(history)
    assert last_fc.predict(history, horizon=3) == {"a": pytest.approx(15.0), "b": pytest.approx(100.0)}

    ewma_fc = EWMAForecaster(alpha=0.5)
    assert isinstance(ewma_fc, Forecaster)
    ewma_fc.fit(history)
    # Manual EWMA(alpha=0.5, adjust=False) for a: 10 -> 15 -> 22.5 -> 31.25 -> 40.625 -> 27.8125
    assert ewma_fc.predict(history, horizon=3) == {
        "a": pytest.approx(27.8125),
        "b": pytest.approx(100.0),
    }

    # Enough history (len=6 >= period=4): window starting 4 steps back is indices [2, 3, 4] = [30, 40, 50]
    sn_fc = SeasonalNaiveForecaster(period_steps=4)
    assert isinstance(sn_fc, Forecaster)
    assert sn_fc.predict(history, horizon=3) == {"a": pytest.approx(50.0), "b": pytest.approx(100.0)}

    # Not enough history (len=6 < period=10): falls back to last value
    sn_short = SeasonalNaiveForecaster(period_steps=10)
    assert sn_short.predict(history, horizon=3) == {"a": pytest.approx(15.0), "b": pytest.approx(100.0)}


def test_no_feature_uses_future_values() -> None:
    rng = np.random.default_rng(0)
    base_vals = 200.0 + rng.normal(0.0, 5.0, size=100)
    steps = np.arange(100, dtype=np.int64)

    # Corrupt everything from index 80 onward with a giant spike
    spiked_vals = base_vals.copy()
    spiked_vals[80:] = 1_000_000.0

    feats_clean = build_series_features(base_vals, steps)
    feats_spiked = build_series_features(spiked_vals, steps)

    # Features up to row 79 (before the spike at index 80) must be bit-for-bit identical
    pd.testing.assert_frame_equal(feats_clean.iloc[:80], feats_spiked.iloc[:80])

    # Also verify online single-step feature extraction matches batch feature row (unnormalized)
    lgbm_raw = LGBMQuantileForecaster(horizon=5, quantile=0.9, n_estimators=10, normalize=False)
    hist_df = pd.DataFrame({"t0": base_vals[:80]}, index=pd.RangeIndex(80, name="step"))
    online_row = lgbm_raw.extract_latest_features(hist_df).iloc[0]
    batch_row = feats_clean.iloc[79][online_row.index]
    assert np.allclose(online_row.to_numpy(), batch_row.to_numpy(), equal_nan=True)

    # Verify normalized feature extraction is also strictly unaffected by future spikes
    lgbm_norm = LGBMQuantileForecaster(horizon=5, quantile=0.9, n_estimators=10, normalize=True)
    hist_spiked = pd.DataFrame({"t0": spiked_vals[:80]}, index=pd.RangeIndex(80, name="step"))
    pd.testing.assert_frame_equal(
        lgbm_norm.extract_latest_features(hist_df),
        lgbm_norm.extract_latest_features(hist_spiked),
    )


def test_lgbm_quantile_fit_predict_save_and_load(tmp_path: Path) -> None:
    rng = np.random.default_rng(42)
    t = np.arange(400, dtype=np.float64)
    df = pd.DataFrame(
        {
            "t1": 300.0 + 40.0 * np.sin(2.0 * np.pi * t / 60.0) + rng.normal(0.0, 10.0, size=400),
            "t2": 500.0 + 60.0 * np.cos(2.0 * np.pi * t / 60.0) + rng.normal(0.0, 15.0, size=400),
        },
        index=pd.RangeIndex(400, name="step"),
    ).clip(lower=0.0)

    fc = LGBMQuantileForecaster(
        horizon=5,
        quantile=0.9,
        n_estimators=30,
        min_child_samples=10,
        seed=42,
    )
    assert isinstance(fc, Forecaster)
    fc.fit(df.iloc[:300])

    history = df.iloc[:350]
    preds_before = fc.predict(history, horizon=5)
    assert set(preds_before.keys()) == {"t1", "t2"}
    assert all(val >= 0.0 for val in preds_before.values())

    # Batch predict_series must match step-by-step predict()
    batch = fc.predict_series(df, eval_rows=np.array([349]))
    assert batch.iloc[0]["t1"] == pytest.approx(preds_before["t1"])
    assert batch.iloc[0]["t2"] == pytest.approx(preds_before["t2"])

    # Save and load via joblib
    model_path = tmp_path / "lgbm_test.joblib"
    fc.save(model_path)
    assert model_path.exists()

    loaded = LGBMQuantileForecaster.load(model_path)
    preds_after = loaded.predict(history, horizon=5)
    assert preds_after["t1"] == pytest.approx(preds_before["t1"])
    assert preds_after["t2"] == pytest.approx(preds_before["t2"])


def test_forecast_metrics_hand_checked() -> None:
    y_true = np.array([10.0, 20.0])
    y_pred = np.array([12.0, 15.0])
    # err = [-2.0, 5.0]
    # MAE = (2 + 5)/2 = 3.5
    # RMSE = sqrt((4 + 25)/2) = sqrt(14.5)
    # Pinball(q=0.9): max(-1.8, 0.2)=0.2, max(4.5, -0.5)=4.5 -> mean = 2.35
    # under_prediction_rate (y_true > y_pred): 1/2 = 0.5
    assert pinball_loss(y_true, y_pred, quantile=0.9) == pytest.approx(2.35)
    m = compute_forecast_metrics(y_true, y_pred, quantile=0.9)
    assert m["mae"] == pytest.approx(3.5)
    assert m["rmse"] == pytest.approx(np.sqrt(14.5))
    assert m["pinball_loss"] == pytest.approx(2.35)
    assert m["under_prediction_rate"] == pytest.approx(0.5)


def test_evaluate_forecaster_series() -> None:
    s = pd.Series([10.0, 20.0, 50.0, 30.0, 40.0], index=pd.RangeIndex(5, name="step"), name="t0")
    actual_peak, pred = evaluate_forecaster_series(LastValueForecaster(), s, horizon=2, start_step=1)
    # Step 1: pred=10, peak(20,50)=50; Step 2: pred=20, peak(50,30)=50; Step 3: pred=50, peak(30,40)=40
    assert list(actual_peak.index) == [1, 2, 3]
    assert list(actual_peak.values) == pytest.approx([50.0, 50.0, 40.0])
    assert list(pred.values) == pytest.approx([10.0, 20.0, 50.0])
