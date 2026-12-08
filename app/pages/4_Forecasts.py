"""Forecasts Explorer page: per-tenant peak forecast, red under-prediction shading, metrics."""

from __future__ import annotations

from pathlib import Path
import sys

APP_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = APP_DIR.parent / "src"
for _p in (str(APP_DIR), str(SRC_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from theme import STATE_COLORS, render_page_header, style_plotly
from ui_helpers import (
    RESULTS_DIR,
    available_forecasters,
    evaluate_cached_forecaster,
    load_cached_csv,
    load_cached_workload,
    render_sidebar,
)

st.set_page_config(page_title="Forecasts", page_icon="🔮", layout="wide")
params = render_sidebar()

render_page_header(
    "Peak Memory Forecast Inspector",
    "Compare H-step peak forecasts against actual future peaks with red under-prediction shading and error metrics.",
    badge="P90 Forecasting",
)

cfg, demand_df = load_cached_workload(
    source=params.source,
    scenario_name=params.scenario,
    num_tenants=params.num_tenants,
    node_memory_pct=params.node_memory_pct,
    gold_pct=int(round(params.tier_ratios["gold"] * 100)),
    silver_pct=int(round(params.tier_ratios["silver"] * 100)),
    bronze_pct=int(round(params.tier_ratios["bronze"] * 100)),
    seed=params.seed,
    duration_hours=params.duration_hours,
)

if params.source == "alibaba":
    st.info(
        "Alibaba evaluation uses **only** held-out test-split containers and timestamps (Step 6). "
        "Values are normalized Alibaba units scaled to MB."
    )

fc_options, lgbm_ready = available_forecasters()
if not lgbm_ready:
    st.info(
        "`lgbm_p90` is hidden because `models/lgbm_p90.joblib` was not found. "
        "Train it with `python scripts/train_forecaster.py` after preparing Alibaba data."
    )

c1, c2, c3 = st.columns([1.5, 1.5, 1.0])
tenant_labels = {t.id: f"{t.id} ({t.tier})" for t in cfg.tenants}
selected_tenant = c1.selectbox(
    "Tenant / Container",
    options=list(demand_df.columns),
    format_func=lambda tid: tenant_labels.get(tid, tid),
    key="fc_tenant",
    help="Select the tenant or held-out Alibaba container to forecast.",
)
default_fc = params.forecaster_name if params.forecaster_name in fc_options else fc_options[0]
if (
    st.session_state.get("_sidebar_page_changed")
    or "fc_model" not in st.session_state
    or st.session_state["fc_model"] not in fc_options
):
    st.session_state["fc_model"] = default_fc
selected_fc = c2.selectbox(
    "Forecaster",
    options=fc_options,
    key="fc_model",
    help="Select a forecasting model from FORECASTER_REGISTRY.",
)
horizon = int(
    c3.number_input(
        "Horizon H (steps)",
        min_value=1,
        max_value=30,
        value=cfg.forecast.horizon,
        step=1,
        help="Lookahead window H (in 1-minute steps) over which peak demand is predicted.",
    )
)

actual_peak, pred_series, metrics = evaluate_cached_forecaster(
    series=demand_df[selected_tenant],
    forecaster_name=selected_fc,
    horizon=horizon,
    quantile=cfg.forecast.quantile,
)

k1, k2, k3, k4 = st.columns(4)
k1.metric("MAE (MB)", f"{metrics['mae']:.2f}")
k2.metric("RMSE (MB)", f"{metrics['rmse']:.2f}")
k3.metric(f"Pinball Loss (q={cfg.forecast.quantile:.2f})", f"{metrics['pinball_loss']:.2f}")
k4.metric("Under-Prediction Rate", f"{metrics['under_prediction_rate']:.2%}")

# Plot actual memory, future H-step peak, forecast, and red shading where actual > forecast
steps_eval = actual_peak.index.to_numpy()
hours_eval = steps_eval * (cfg.step_seconds / 3600.0)
raw_at_eval = demand_df[selected_tenant].loc[steps_eval].to_numpy(dtype=np.float64)
yt = actual_peak.to_numpy(dtype=np.float64)
yp = pred_series.to_numpy(dtype=np.float64)
upper_under = np.maximum(yt, yp)

fig = go.Figure()
fig.add_trace(
    go.Scatter(
        x=hours_eval,
        y=raw_at_eval,
        name="Current-step demand",
        line=dict(color="rgba(120, 120, 120, 0.45)", width=1.0),
    )
)
fig.add_trace(
    go.Scatter(
        x=hours_eval,
        y=yp,
        mode="lines",
        line=dict(width=0),
        showlegend=False,
        hoverinfo="skip",
    )
)
fig.add_trace(
    go.Scatter(
        x=hours_eval,
        y=upper_under,
        mode="lines",
        line=dict(width=0),
        fill="tonexty",
        fillcolor="rgba(214, 39, 40, 0.28)",
        name="Under-prediction (actual > forecast)",
    )
)
fig.add_trace(
    go.Scatter(
        x=hours_eval,
        y=yt,
        name=f"Actual peak (next {horizon} steps)",
        line=dict(color="#1f77b4", width=1.5),
    )
)
fig.add_trace(
    go.Scatter(
        x=hours_eval,
        y=yp,
        name=f"Forecast ({selected_fc})",
        line=dict(color=STATE_COLORS["throttled"], width=1.5, dash="dash"),
    )
)
fig.update_layout(
    title=f"Peak Forecast vs. Actual — {tenant_labels.get(selected_tenant, selected_tenant)} ({selected_fc}, H={horizon})",
    xaxis_title="Time (hours)",
    yaxis_title="Memory (MB)",
)
style_plotly(fig, height=460)
st.plotly_chart(fig, width="stretch")

st.subheader("All Forecasters Comparison (`results/forecast_metrics.csv`)")
saved_fc_df = load_cached_csv(str(RESULTS_DIR / "forecast_metrics.csv"))
if saved_fc_df is not None and not saved_fc_df.empty:
    st.dataframe(saved_fc_df, width="stretch", hide_index=True)
else:
    st.info(
        "`results/forecast_metrics.csv` not found yet. Run `python scripts/train_forecaster.py` "
        "after preparing Alibaba data to populate the global test-set comparison table."
    )
