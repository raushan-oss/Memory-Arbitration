"""Policy Race page: compare multiple policies on the identical workload and seed."""

from __future__ import annotations

import math
from pathlib import Path
import sys

APP_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = APP_DIR.parent / "src"
for _p in (str(APP_DIR), str(SRC_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from memsim.node import SimResult
from memsim.policies import POLICY_REGISTRY
from theme import STATE_COLORS, TIER_COLORS, policy_color, policy_color_map, render_page_header, style_plotly
from ui_helpers import (
    available_forecasters,
    load_cached_workload,
    render_sidebar,
    run_cached_simulation,
)

st.set_page_config(page_title="Policy Race", page_icon="🏁", layout="wide")
params = render_sidebar()

render_page_header(
    "Policy Race: Side-by-Side Comparison",
    "Every selected policy executes on the identical generated workload, node RAM capacity, and random seed.",
    badge="Benchmark Race",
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

fc_options, _ = available_forecasters()

run_configs: list[tuple[str, str | None, str]] = []
for pol_name in POLICY_REGISTRY.keys():
    if pol_name == "forecast_arbiter":
        for fc_name in fc_options:
            run_configs.append((pol_name, fc_name, f"arbiter+{fc_name}"))
    else:
        run_configs.append((pol_name, None, pol_name))

all_labels = [label for _, _, label in run_configs]
selected_labels = st.multiselect(
    "Policies to race",
    options=all_labels,
    default=all_labels,
    key="race_policies",
    help="Select two or more policies to compare on the exact same workload and seed.",
)

if not selected_labels:
    st.warning("Select at least one policy to run.")
    st.stop()

results_by_label: dict[str, SimResult] = {}
metric_rows: list[dict[str, float | int | str]] = []

for pol_name, fc_name, label in run_configs:
    if label not in selected_labels:
        continue
    res, m = run_cached_simulation(
        cfg=cfg,
        demand_df=demand_df,
        policy_name=pol_name,
        forecaster_name=fc_name,
    )
    results_by_label[label] = res
    metric_rows.append({**m, "policy": label})

comp_df = pd.DataFrame(metric_rows)

# 1. Results table with best value highlighted per column
st.subheader("1. Results Table (Best Value Highlighted per Column)")
table_cols = [
    "policy",
    "total_kills",
    "throttled_minutes",
    "gold_sla_violation_minutes",
    "silver_sla_violation_minutes",
    "bronze_sla_violation_minutes",
    "mean_utilization",
    "over_allocation_waste_mb_minutes",
    "jains_fairness_index",
]
table_df = comp_df[table_cols].copy()

min_best_cols = [
    "total_kills",
    "throttled_minutes",
    "gold_sla_violation_minutes",
    "silver_sla_violation_minutes",
    "bronze_sla_violation_minutes",
    "over_allocation_waste_mb_minutes",
]
max_best_cols = ["mean_utilization", "jains_fairness_index"]

styled = (
    table_df.style.highlight_min(
        subset=min_best_cols,
        props="background-color: #0F766E; color: #ffffff; font-weight: 700;",
    )
    .highlight_max(
        subset=max_best_cols,
        props="background-color: #0F766E; color: #ffffff; font-weight: 700;",
    )
    .format(
        {
            "total_kills": "{:,.0f}",
            "throttled_minutes": "{:,.1f}",
            "gold_sla_violation_minutes": "{:,.1f}",
            "silver_sla_violation_minutes": "{:,.1f}",
            "bronze_sla_violation_minutes": "{:,.1f}",
            "mean_utilization": "{:.3f}",
            "over_allocation_waste_mb_minutes": "{:,.0f}",
            "jains_fairness_index": "{:.4f}",
        }
    )
)
st.dataframe(styled, width="stretch", hide_index=True)

st.download_button(
    "Download results as CSV",
    data=table_df.to_csv(index=False).encode("utf-8"),
    file_name=f"policy_race_{params.scenario}_seed{params.seed}.csv",
    mime="text/csv",
    help="Download this Policy Race comparison metrics table as a CSV file.",
)

# Auto-generated best-policy takeaways strictly from computed numbers
st.markdown("**Best Policy per Metric (computed from this run):**")
metric_takeaways = [
    ("total_kills", "min", "Fewest kill events", "{:.0f}"),
    ("throttled_minutes", "min", "Lowest throttled minutes", "{:.1f} min"),
    ("gold_sla_violation_minutes", "min", "Lowest Gold SLA violations", "{:.1f} min"),
    ("silver_sla_violation_minutes", "min", "Lowest Silver SLA violations", "{:.1f} min"),
    ("bronze_sla_violation_minutes", "min", "Lowest Bronze SLA violations", "{:.1f} min"),
    ("mean_utilization", "max", "Highest mean utilization", "{:.3f}"),
    ("over_allocation_waste_mb_minutes", "min", "Lowest over-allocation waste", "{:,.0f} MB-min"),
    ("jains_fairness_index", "max", "Highest Jain's fairness", "{:.4f}"),
]
bullets: list[str] = []
for col, direction, label_text, fmt in metric_takeaways:
    vals = table_df[col].to_numpy(dtype=np.float64)
    best_val = float(np.min(vals) if direction == "min" else np.max(vals))
    winners = table_df.loc[np.isclose(vals, best_val), "policy"].tolist()
    winner_str = ", ".join(f"`{w}`" for w in winners)
    bullets.append(f"- **{label_text}:** {winner_str} ({fmt.format(best_val)}).")
st.markdown("\n".join(bullets))

# 2. Grouped bar charts of main metrics
st.subheader("2. Main Metrics Comparison")
c1, c2 = st.columns(2)
with c1:
    tier_melted = table_df.melt(
        id_vars="policy",
        value_vars=[
            "gold_sla_violation_minutes",
            "silver_sla_violation_minutes",
            "bronze_sla_violation_minutes",
        ],
        var_name="Tier",
        value_name="SLA Violation Minutes",
    )
    tier_melted["Tier"] = tier_melted["Tier"].str.replace(
        "_sla_violation_minutes", "", regex=False
    )
    fig_sla = px.bar(
        tier_melted,
        x="policy",
        y="SLA Violation Minutes",
        color="Tier",
        barmode="group",
        title="SLA-Violation Minutes by Tier",
        color_discrete_map=TIER_COLORS,
    )
    style_plotly(fig_sla)
    st.plotly_chart(fig_sla, width="stretch")

with c2:
    main_melted = table_df.melt(
        id_vars="policy",
        value_vars=["total_kills", "throttled_minutes"],
        var_name="Metric",
        value_name="Value",
    )
    fig_kt = px.bar(
        main_melted,
        x="policy",
        y="Value",
        color="Metric",
        barmode="group",
        title="Kill Events vs. Throttled Minutes",
    )
    style_plotly(fig_kt)
    st.plotly_chart(fig_kt, width="stretch")

c3, c4 = st.columns(2)
with c3:
    eff_melted = table_df.melt(
        id_vars="policy",
        value_vars=["mean_utilization", "jains_fairness_index"],
        var_name="Metric",
        value_name="Score [0, 1]",
    )
    fig_uf = px.bar(
        eff_melted,
        x="policy",
        y="Score [0, 1]",
        color="Metric",
        barmode="group",
        range_y=[0.0, 1.05],
        title="Utilization vs. Jain's Fairness Index",
    )
    style_plotly(fig_uf)
    st.plotly_chart(fig_uf, width="stretch")

with c4:
    fig_waste = px.bar(
        table_df,
        x="policy",
        y="over_allocation_waste_mb_minutes",
        color="policy",
        color_discrete_map=policy_color_map(list(table_df["policy"])),
        title="Over-Allocation Waste (MB-minutes)",
    )
    style_plotly(fig_waste, show_legend=False)
    st.plotly_chart(fig_waste, width="stretch")

# 3. Side-by-side small timelines of node usage vs capacity with kill markers
st.subheader("3. Node Usage vs. Capacity Timelines (Red Dots = Kill Events)")
labels_list = list(results_by_label.keys())
ncols = min(3, len(labels_list))
nrows = math.ceil(len(labels_list) / ncols)

tl_fig = make_subplots(
    rows=nrows,
    cols=ncols,
    shared_xaxes=True,
    shared_yaxes=True,
    subplot_titles=labels_list,
    vertical_spacing=0.12,
    horizontal_spacing=0.06,
)

for idx, label in enumerate(labels_list):
    row_i = idx // ncols + 1
    col_i = idx % ncols + 1
    res = results_by_label[label]
    hours = res.usage.index.to_numpy() * (cfg.step_seconds / 3600.0)
    total_used = res.usage.sum(axis=1).to_numpy(dtype=np.float64)
    kill_steps = res.killed.any(axis=1).to_numpy(dtype=bool)

    tl_fig.add_trace(
        go.Scatter(
            x=hours,
            y=total_used,
            mode="lines",
            name=f"{label} usage",
            line=dict(color=policy_color(label), width=1.3),
            showlegend=False,
        ),
        row=row_i,
        col=col_i,
    )
    tl_fig.add_hline(
        y=res.node_memory_mb,
        line_dash="dash",
        line_color="gray",
        row=row_i,
        col=col_i,
    )
    if np.any(kill_steps):
        tl_fig.add_trace(
            go.Scatter(
                x=hours[kill_steps],
                y=total_used[kill_steps],
                mode="markers",
                name="Kill event",
                marker=dict(color=STATE_COLORS["killed"], size=5),
                showlegend=(idx == 0),
            ),
            row=row_i,
            col=col_i,
        )

tl_fig.update_xaxes(title_text="Time (hours)", row=nrows)
tl_fig.update_yaxes(title_text="MB", col=1)
tl_fig.update_layout(
    margin=dict(l=30, r=20, t=45, b=40),
)
style_plotly(tl_fig, height=max(320, 260 * nrows))
st.plotly_chart(tl_fig, width="stretch")

# 4. Zoom into a tenant: demand + each policy's limit over time
st.subheader("4. Zoom Into a Tenant: Demand vs. Each Policy's Limit")
tenant_labels = {t.id: f"{t.id} ({t.tier})" for t in cfg.tenants}
zoom_tid = st.selectbox(
    "Select tenant to inspect",
    options=[t.id for t in cfg.tenants],
    format_func=lambda tid: tenant_labels[tid],
    key="race_zoom_tenant",
    help="Overlay this tenant's memory demand and every policy's assigned soft limit.",
)

zoom_fig = go.Figure()
hours_full = demand_df.index.to_numpy() * (cfg.step_seconds / 3600.0)
zoom_fig.add_trace(
    go.Scatter(
        x=hours_full,
        y=demand_df[zoom_tid],
        name="Demand (MB)",
        line=dict(color="#0F172A", width=2.2),
    )
)
for label, res in results_by_label.items():
    zoom_fig.add_trace(
        go.Scatter(
            x=hours_full,
            y=res.limit[zoom_tid],
            name=f"{label} limit",
            line=dict(color=policy_color(label), width=1.5, dash="dash"),
        )
    )

zoom_fig.update_layout(
    title=f"Tenant {tenant_labels[zoom_tid]} — Demand vs. Assigned Limits Across Policies",
    xaxis_title="Time (hours)",
    yaxis_title="Memory (MB)",
)
style_plotly(zoom_fig, height=440)
st.plotly_chart(zoom_fig, width="stretch")
