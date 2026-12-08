"""Workloads Explorer page: synthetic scenarios with event markers and Alibaba trace."""

from __future__ import annotations

from pathlib import Path
import sys

APP_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = APP_DIR.parent / "src"
for _p in (str(APP_DIR), str(SRC_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from memsim.workloads import SCENARIO_NAMES
from theme import render_page_header, style_plotly
from ui_helpers import (
    load_cached_alibaba_test_containers,
    load_cached_synthetic_with_events,
    render_sidebar,
)

st.set_page_config(page_title="Workloads", page_icon="📈", layout="wide")
params = render_sidebar()

render_page_header(
    "Workload Patterns Explorer",
    "Inspect synthetic failure modes (cron bursts, flash crowds, memory leaks) and held-out Alibaba Cluster Trace containers.",
    badge="Workloads & Traces",
)

tab_synth, tab_ali = st.tabs(["Synthetic Scenarios", "Alibaba Cluster Trace (Test Split)"])

with tab_synth:
    scen_list = list(SCENARIO_NAMES)
    if st.session_state.get("_sidebar_page_changed") or "wk_synth_scen" not in st.session_state:
        st.session_state["wk_synth_scen"] = (
            params.scenario if params.scenario in scen_list else scen_list[0]
        )
    scen = st.selectbox(
        "Synthetic scenario",
        options=scen_list,
        key="wk_synth_scen",
        help="Choose a synthetic workload pattern to inspect.",
    )

    cfg, df_synth, events_map = load_cached_synthetic_with_events(
        scenario_name=scen,
        num_tenants=params.num_tenants,
        gold_pct=int(round(params.tier_ratios["gold"] * 100)),
        silver_pct=int(round(params.tier_ratios["silver"] * 100)),
        bronze_pct=int(round(params.tier_ratios["bronze"] * 100)),
        seed=params.seed,
        duration_hours=params.duration_hours,
    )

    all_tids = list(df_synth.columns)
    default_tids = all_tids[: min(4, len(all_tids))]
    selected_tids = st.multiselect(
        "Select tenants to plot",
        options=all_tids,
        default=default_tids,
        key="wk_synth_tenants",
        help="Pick one or more synthetic tenants whose memory demand curves are shown.",
    )

    show_events = st.checkbox(
        "Mark synthetic events (cron, flash, leak restarts)",
        value=True,
        help="Overlay shaded intervals and markers for cron spikes, flash crowds, and leak restarts.",
    )

    if not selected_tids:
        st.warning("Select at least one tenant.")
    else:
        hours = df_synth.index.to_numpy() * (cfg.step_seconds / 3600.0)
        step_to_hr = cfg.step_seconds / 3600.0
        fig = go.Figure()

        for tid in selected_tids:
            fig.add_trace(
                go.Scatter(
                    x=hours,
                    y=df_synth[tid],
                    mode="lines",
                    name=tid,
                    line=dict(width=1.4),
                )
            )

        if show_events:
            seen_cron = False
            seen_flash = False
            seen_leak = False
            for tid in selected_tids:
                ev = events_map[tid]
                for s, e in ev.cron_windows:
                    fig.add_vrect(
                        x0=s * step_to_hr,
                        x1=e * step_to_hr,
                        fillcolor="rgba(128, 0, 128, 0.14)",
                        line_width=0,
                    )
                    if not seen_cron:
                        fig.add_trace(
                            go.Scatter(
                                x=[s * step_to_hr],
                                y=[float(df_synth[tid].iloc[s])],
                                mode="markers",
                                name="Cron spike",
                                marker=dict(color="purple", symbol="triangle-up", size=8),
                            )
                        )
                        seen_cron = True
                for s, e in ev.flash_windows:
                    fig.add_vrect(
                        x0=s * step_to_hr,
                        x1=e * step_to_hr,
                        fillcolor="rgba(255, 140, 0, 0.18)",
                        line_width=0,
                    )
                    if not seen_flash:
                        mid = min(len(df_synth) - 1, (s + e) // 2)
                        fig.add_trace(
                            go.Scatter(
                                x=[mid * step_to_hr],
                                y=[float(df_synth[tid].iloc[mid])],
                                mode="markers",
                                name="Flash crowd",
                                marker=dict(color="darkorange", symbol="star", size=10),
                            )
                        )
                        seen_flash = True
                for r_step in ev.leak_restarts:
                    if r_step < len(df_synth):
                        fig.add_vline(
                            x=r_step * step_to_hr,
                            line_dash="dot",
                            line_color="teal",
                            line_width=1.2,
                        )
                        if not seen_leak:
                            fig.add_trace(
                                go.Scatter(
                                    x=[r_step * step_to_hr],
                                    y=[float(df_synth[tid].iloc[r_step])],
                                    mode="markers",
                                    name="Leak restart",
                                    marker=dict(color="teal", symbol="x", size=9),
                                )
                            )
                            seen_leak = True

        fig.update_layout(
            title=f"Synthetic Scenario: {scen} (seed={params.seed})",
            xaxis_title="Time (hours)",
            yaxis_title="Memory Demand (MB)",
        )
        style_plotly(fig, height=460)
        st.plotly_chart(fig, width="stretch")

        ev_summary = pd.DataFrame(
            [
                {
                    "Tenant": tid,
                    "Cron Spikes": len(events_map[tid].cron_windows),
                    "Flash Crowds": len(events_map[tid].flash_windows),
                    "Leak Restarts": len(events_map[tid].leak_restarts),
                    "Mean (MB)": float(df_synth[tid].mean()),
                    "Peak (MB)": float(df_synth[tid].max()),
                }
                for tid in selected_tids
            ]
        )
        st.dataframe(ev_summary, width="stretch", hide_index=True)

with tab_ali:
    ali_loaded = load_cached_alibaba_test_containers(
        num_tenants=params.num_tenants,
        seed=params.seed,
        duration_hours=params.duration_hours,
    )
    if ali_loaded is None:
        st.info(
            "Processed Alibaba trace not found at `data/processed/alibaba_mem.parquet`. "
            "Follow `scripts/download_alibaba.md` and run `python scripts/explore_alibaba.py --prepare` "
            "to inspect real Alibaba containers here."
        )
    else:
        ali_cfg, ali_df = ali_loaded
        st.info(
            "Alibaba `mem_util_percent` and `mem_size` are normalized relative units (`[0, 100]`), "
            f"scaled to simulated MB here by `mem_scale_mb={ali_cfg.alibaba.mem_scale_mb}`. "
            "Only held-out **test-split** containers and timestamps (Step 6) are shown."
        )
        ali_cols = list(ali_df.columns)
        picked = st.multiselect(
            "Select Alibaba test containers",
            options=ali_cols,
            default=ali_cols[: min(5, len(ali_cols))],
            key="wk_ali_containers",
            help="Pick held-out test-split Alibaba containers to plot.",
        )
        if not picked:
            st.warning("Select at least one Alibaba container.")
        else:
            hours_a = ali_df.index.to_numpy() * (ali_cfg.step_seconds / 3600.0)
            fig_a = go.Figure()
            for cid in picked:
                fig_a.add_trace(
                    go.Scatter(x=hours_a, y=ali_df[cid], mode="lines", name=cid, line=dict(width=1.3))
                )
            fig_a.update_layout(
                title="Alibaba Held-Out Test Containers",
                xaxis_title="Time (hours)",
                yaxis_title="Scaled Memory (MB)",
            )
            style_plotly(fig_a, height=440)
            st.plotly_chart(fig_a, width="stretch")
