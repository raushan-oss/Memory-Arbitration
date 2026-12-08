"""Animated Live Simulation Replay page using precomputed SimResult."""

from __future__ import annotations

from bisect import bisect_right
from pathlib import Path
import sys
import time

APP_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = APP_DIR.parent / "src"
for _p in (str(APP_DIR), str(SRC_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from memsim.metrics import compute_metrics_prefix, extract_event_log
from memsim.node import SimResult
from memsim.policies import POLICY_REGISTRY
from theme import STATE_COLORS, TIER_COLORS, render_page_header, style_plotly
from ui_helpers import (
    CACHE_HASH_FUNCS,
    available_forecasters,
    load_cached_workload,
    render_sidebar,
    run_cached_simulation_with_forecasts,
    sim_result_to_csv_bytes,
)

st.set_page_config(page_title="Live Simulation", page_icon="⚡", layout="wide")
params = render_sidebar()

render_page_header(
    "Live Simulation Replay",
    "Runs the selected arbitration policy via <code>src/memsim</code>, then replays the recorded <code>SimResult</code> step-by-step.",
    badge="Interactive Replay",
)

# Page-level policy & playback controls (synced bidirectionally with sidebar)
policy_keys = list(POLICY_REGISTRY.keys())
fc_keys, _ = available_forecasters()


def _on_live_policy_change() -> None:
    val = st.session_state.get("live_policy_select")
    if val is not None:
        st.session_state["sb_policy"] = val
        if "_persisted_sidebar" in st.session_state:
            st.session_state["_persisted_sidebar"]["policy_name"] = val


def _on_live_fc_change() -> None:
    val = st.session_state.get("live_fc_select")
    if val is not None:
        st.session_state["sb_forecaster"] = val
        if "_persisted_sidebar" in st.session_state:
            st.session_state["_persisted_sidebar"]["forecaster_name"] = val


page_changed = bool(st.session_state.get("_sidebar_page_changed", False))
if page_changed or "live_policy_select" not in st.session_state:
    st.session_state["live_policy_select"] = (
        params.policy_name if params.policy_name in policy_keys else policy_keys[0]
    )

ctrl1, ctrl2, ctrl3, ctrl4, ctrl5 = st.columns([1.6, 1.4, 0.9, 1.0, 1.5])
with ctrl1:
    selected_policy = st.selectbox(
        "Policy",
        options=policy_keys,
        key="live_policy_select",
        on_change=_on_live_policy_change,
        help="Select the memory arbitration policy to simulate and replay.",
    )
with ctrl2:
    selected_forecaster: str | None = None
    if selected_policy == "forecast_arbiter":
        default_fc = params.forecaster_name if params.forecaster_name in fc_keys else fc_keys[0]
        if (
            page_changed
            or "live_fc_select" not in st.session_state
            or st.session_state["live_fc_select"] not in fc_keys
        ):
            st.session_state["live_fc_select"] = default_fc
        selected_forecaster = st.selectbox(
            "Forecaster",
            options=fc_keys,
            key="live_fc_select",
            on_change=_on_live_fc_change,
            help="Select the forecaster used by ForecastArbiterPolicy.",
        )
    else:
        st.selectbox(
            "Forecaster",
            options=["(N/A)"],
            disabled=True,
            key="live_fc_disabled",
            help="Forecaster selection applies only when ForecastArbiterPolicy is active.",
        )
with ctrl3:
    st.markdown("<div style='height:28px'></div>", unsafe_allow_html=True)
    run_clicked = st.button(
        "Run",
        type="primary",
        width="stretch",
        help="Run the simulation from step 0 with the selected policy and workload.",
    )
with ctrl4:
    st.markdown("<div style='height:28px'></div>", unsafe_allow_html=True)
    if "live_playing" not in st.session_state:
        st.session_state["live_playing"] = False
    play_label = "⏸ Pause" if st.session_state["live_playing"] else "▶ Play"
    if st.button(
        play_label,
        width="stretch",
        help="Start or pause step-by-step playback of the recorded simulation.",
    ):
        st.session_state["live_playing"] = not st.session_state["live_playing"]
with ctrl5:
    speed = st.slider(
        "Speed (steps / sec)",
        min_value=1,
        max_value=60,
        value=10,
        step=1,
        key="live_speed",
        help="Playback speed in simulated steps per second (capped at ~10 FPS).",
    )

# Load workload & run full simulation once (cached via st.cache_data)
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

run_signature = (
    params.source,
    params.scenario,
    params.num_tenants,
    params.node_memory_pct,
    tuple(params.tier_ratios.items()),
    params.seed,
    params.duration_hours,
    selected_policy,
    selected_forecaster,
)

if run_clicked or st.session_state.get("live_last_sig") != run_signature:
    st.session_state["live_step"] = 0
    st.session_state["live_playing"] = False
    st.session_state["live_last_sig"] = run_signature

result, _full_metrics, forecasts_df = run_cached_simulation_with_forecasts(
    cfg=cfg,
    demand_df=demand_df,
    policy_name=selected_policy,
    forecaster_name=selected_forecaster,
)

num_steps = len(result.demand)
max_step = max(0, num_steps - 1)

if "live_step" not in st.session_state:
    st.session_state["live_step"] = 0
if st.session_state["live_step"] > max_step:
    st.session_state["live_step"] = max_step


def _on_slider_change() -> None:
    st.session_state["live_step"] = int(st.session_state["live_step_slider"])
    st.session_state["live_playing"] = False


slider_col, dl_col = st.columns([4.0, 1.2])
with slider_col:
    st.slider(
        "Time step",
        min_value=0,
        max_value=max_step,
        value=int(st.session_state["live_step"]),
        step=1,
        key="live_step_slider",
        on_change=_on_slider_change,
        help="Jump directly to any simulated 1-minute step in the recorded run.",
    )
with dl_col:
    st.markdown("<div style='height:20px'></div>", unsafe_allow_html=True)
    st.download_button(
        "Download results as CSV",
        data=sim_result_to_csv_bytes(result),
        file_name=f"live_sim_{result.policy_name}_seed{params.seed}.csv",
        mime="text/csv",
        width="stretch",
        help="Download per-step, per-tenant simulation records as a CSV file.",
    )


@st.cache_data(hash_funcs=CACHE_HASH_FUNCS)
def _prepare_replay_assets(res: SimResult) -> tuple[go.Figure, list[tuple[int, str]], list[int]]:
    """Prebuild downsampled stacked-area base figure and event index."""
    n = len(res.usage)
    stride = max(1, n // 360)
    sampled = res.usage.iloc[::stride]
    if sampled.index[-1] != res.usage.index[-1]:
        sampled = res.usage.iloc[list(range(0, n, stride)) + [n - 1]]

    x_steps = sampled.index.to_numpy()
    fig = go.Figure()
    for tenant in res.tenants:
        fig.add_trace(
            go.Scatter(
                x=x_steps,
                y=sampled[tenant.id],
                mode="lines",
                stackgroup="usage",
                name=f"{tenant.id} ({tenant.tier[0].upper()})",
                line=dict(width=0.5, color=TIER_COLORS[tenant.tier]),
            )
        )
    fig.add_hline(
        y=res.node_memory_mb,
        line_dash="dash",
        line_color="red",
        annotation_text=f"Capacity ({res.node_memory_mb:,.0f} MB)",
    )
    fig.update_layout(
        title="Stacked Tenant Memory Usage Over Time",
        xaxis_title="Step (minutes)",
        yaxis_title="Memory (MB)",
        margin=dict(l=30, r=20, t=45, b=35),
    )
    style_plotly(fig, height=360, show_legend=False)

    events = extract_event_log(res)
    event_steps = [s for s, _ in events]
    return fig, events, event_steps


base_stacked_fig, all_events, event_steps = _prepare_replay_assets(result)

# Five placeholders updated in-place during replay
scoreboard_ph = st.empty()
top_left, top_right = st.columns([1.0, 2.0])
gauge_ph = top_left.empty()
stacked_ph = top_right.empty()

bot_left, bot_right = st.columns([1.7, 1.3])
tenants_ph = bot_left.empty()
events_ph = bot_right.empty()

tenant_ids = [t.id for t in result.tenants]
tenant_labels = [f"[{t.tier.upper()}] {t.id}" for t in result.tenants]


def _render_frame(step: int) -> None:
    # 4. Live scoreboard tiles
    m = compute_metrics_prefix(result, step)
    with scoreboard_ph.container():
        s1, s2, s3, s4, s5, s6 = st.columns(6)
        s1.metric("Step", f"{step} / {max_step}")
        s2.metric("Kills So Far", f"{int(m['total_kills'])}")
        s3.metric("Throttled (min)", f"{m['throttled_minutes']:.0f}")
        s4.metric(
            "SLA Viol G/S/B (m)",
            f"{m['gold_sla_violation_minutes']:.0f} / "
            f"{m['silver_sla_violation_minutes']:.0f} / "
            f"{m['bronze_sla_violation_minutes']:.0f}",
        )
        s5.metric("Utilization", f"{m['current_utilization']:.1%}")
        s6.metric("Fairness (Jain)", f"{m['jains_fairness_index']:.4f}")

    # 1. Node memory gauge
    used_mb = float(result.usage.iloc[step].sum())
    cap_mb = float(result.node_memory_mb)
    util_pct = (100.0 * used_mb / cap_mb) if cap_mb > 0.0 else 0.0
    gauge_color = (
        STATE_COLORS["ok"]
        if util_pct < 75.0
        else (STATE_COLORS["throttled"] if util_pct < 95.0 else STATE_COLORS["killed"])
    )

    gauge_fig = go.Figure(
        go.Indicator(
            mode="gauge+number+delta",
            value=used_mb,
            delta={"reference": cap_mb, "valueformat": ".0f"},
            number={"suffix": " MB", "valueformat": ",.0f"},
            title={"text": f"Node Memory ({util_pct:.1f}% used)"},
            gauge={
                "axis": {"range": [0, max(cap_mb * 1.15, used_mb * 1.05, 1.0)]},
                "bar": {"color": gauge_color},
                "steps": [
                    {"range": [0, 0.75 * cap_mb], "color": "#eaf7ea"},
                    {"range": [0.75 * cap_mb, 0.95 * cap_mb], "color": "#fff4e0"},
                    {"range": [0.95 * cap_mb, max(cap_mb * 1.15, used_mb * 1.05)], "color": "#fdeaea"},
                ],
                "threshold": {"line": {"color": "red", "width": 3}, "value": cap_mb},
            },
        )
    )
    gauge_fig.update_layout(margin=dict(l=20, r=20, t=55, b=20))
    style_plotly(gauge_fig, height=360)
    gauge_ph.plotly_chart(gauge_fig, width="stretch", key=f"live_gauge_{step}")

    # 2. Stacked area chart with moving vertical "now" line
    stacked_fig = go.Figure(base_stacked_fig)
    stacked_fig.add_vline(
        x=step,
        line_width=2,
        line_color="#0F172A",
        annotation_text=f"now ({step})",
        annotation_position="top right",
    )
    stacked_ph.plotly_chart(stacked_fig, width="stretch", key=f"live_stacked_{step}")

    # 3. Tenant horizontal bar panel (demand vs limit, state color, tier badge, P90 marker)
    d_row = result.demand.iloc[step].to_numpy(dtype=np.float64)
    l_row = result.limit.iloc[step].to_numpy(dtype=np.float64)
    throt_row = result.throttled.iloc[step].to_numpy(dtype=bool)
    kill_row = result.killed.iloc[step].to_numpy(dtype=bool)

    colors = [
        STATE_COLORS["killed"] if k else (STATE_COLORS["throttled"] if t else STATE_COLORS["ok"])
        for t, k in zip(throt_row, kill_row)
    ]

    bar_fig = go.Figure()
    bar_fig.add_trace(
        go.Bar(
            y=tenant_labels,
            x=d_row,
            orientation="h",
            marker_color=colors,
            name="Demand (green=OK, amber=throttled, red=killed)",
            hovertemplate="%{y}<br>Demand: %{x:.1f} MB<extra></extra>",
        )
    )
    bar_fig.add_trace(
        go.Scatter(
            y=tenant_labels,
            x=l_row,
            mode="markers",
            name="Soft Limit",
            marker=dict(symbol="line-ns-open", size=14, color="#1f77b4", line=dict(width=3)),
            hovertemplate="%{y}<br>Limit: %{x:.1f} MB<extra></extra>",
        )
    )
    if forecasts_df is not None:
        fc_row = forecasts_df.iloc[step].to_numpy(dtype=np.float64)
        bar_fig.add_trace(
            go.Scatter(
                y=tenant_labels,
                x=fc_row,
                mode="markers",
                name="P90 Forecast",
                marker=dict(symbol="diamond", size=7, color="#6a0dad"),
                hovertemplate="%{y}<br>P90 Forecast: %{x:.1f} MB<extra></extra>",
            )
        )
    bar_fig.update_layout(
        title="Per-Tenant Demand vs. Soft Limit (Current Step)",
        xaxis_title="Memory (MB)",
        yaxis=dict(autorange="reversed"),
        margin=dict(l=10, r=10, t=55, b=35),
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="left", x=0),
    )
    style_plotly(bar_fig, height=max(420, 24 * len(tenant_ids)))
    tenants_ph.plotly_chart(bar_fig, width="stretch", key=f"live_tenants_{step}")

    # 5. Event log (newest first)
    cutoff = bisect_right(event_steps, step)
    recent_events = [msg for _, msg in all_events[max(0, cutoff - 25) : cutoff]]
    recent_events.reverse()
    with events_ph.container():
        st.markdown("**Event Log (newest first)**")
        if recent_events:
            st.code("\n".join(recent_events), language="text")
        else:
            st.info("No throttle or kill events up to this step.")


current_step = int(st.session_state["live_step"])
_render_frame(current_step)

# Smooth in-place playback loop capped at <= 10 FPS, skipping steps at high speed
if st.session_state["live_playing"] and current_step < max_step:
    step_inc = max(1, round(speed / 10))
    frame_delay = max(0.10, step_inc / float(speed))
    while st.session_state["live_playing"] and current_step < max_step:
        time.sleep(frame_delay)
        current_step = min(max_step, current_step + step_inc)
        st.session_state["live_step"] = current_step
        _render_frame(current_step)

    if current_step >= max_step:
        st.session_state["live_playing"] = False
        st.rerun()
