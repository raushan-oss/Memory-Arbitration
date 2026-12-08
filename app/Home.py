"""Streamlit Home page for the Multi-Tenant Memory Arbitration Simulator."""

from __future__ import annotations

from pathlib import Path
import sys

APP_DIR = Path(__file__).resolve().parent
SRC_DIR = APP_DIR.parent / "src"
for _p in (str(APP_DIR), str(SRC_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import plotly.express as px
import streamlit as st

from theme import render_page_header, style_plotly
from ui_helpers import load_cached_workload, render_sidebar

st.set_page_config(
    page_title="Forecast-Guided Memory Arbitration",
    page_icon="🧠",
    layout="wide",
)

params = render_sidebar()

render_page_header(
    "Forecast-Guided Memory Arbitration",
    (
        "A single shared hosting node allocates fixed RAM across <b>gold</b>, <b>silver</b>, and <b>bronze</b> "
        "SLA tiers at 1-minute steps. Exceeding a soft limit throttles the tenant while sustained overload triggers "
        "process kills. <b>Forecast Arbiter</b> combines P90 peak forecasts, tier guarantees, and weighted max-min "
        "water-filling to protect high-tier SLAs under contention."
    ),
    badge="Multi-Tenant Simulation Workbench · Up to 48h / 30 Tenants",
)

st.subheader("Simulation Pipeline")
st.markdown(
    """
<div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:12px;margin:8px 0 22px 0;">
  <div style="padding:14px 16px;border-radius:10px;background:#FFFFFF;border:1px solid #E2E8F0;border-top:3px solid #0F766E;box-shadow:0 1px 2px rgba(15,23,42,0.04);">
    <div style="font-size:11px;font-weight:700;color:#0F766E;text-transform:uppercase;letter-spacing:0.04em;">Step 1</div>
    <div style="font-weight:700;color:#0F172A;margin:2px 0;">Workload</div>
    <div style="font-size:12px;color:#64748B;">Synthetic &amp; Alibaba traces</div>
  </div>
  <div style="padding:14px 16px;border-radius:10px;background:#FFFFFF;border:1px solid #E2E8F0;border-top:3px solid #2563EB;box-shadow:0 1px 2px rgba(15,23,42,0.04);">
    <div style="font-size:11px;font-weight:700;color:#2563EB;text-transform:uppercase;letter-spacing:0.04em;">Step 2</div>
    <div style="font-weight:700;color:#0F172A;margin:2px 0;">Host Node</div>
    <div style="font-size:12px;color:#64748B;">Reclaim delay &amp; OOM kills</div>
  </div>
  <div style="padding:14px 16px;border-radius:10px;background:#FFFFFF;border:1px solid #E2E8F0;border-top:3px solid #0D9488;box-shadow:0 1px 2px rgba(15,23,42,0.04);">
    <div style="font-size:11px;font-weight:700;color:#0D9488;text-transform:uppercase;letter-spacing:0.04em;">Step 3</div>
    <div style="font-weight:700;color:#0F172A;margin:2px 0;">Forecaster</div>
    <div style="font-size:12px;color:#64748B;">P90 peak &amp; baselines</div>
  </div>
  <div style="padding:14px 16px;border-radius:10px;background:#FFFFFF;border:1px solid #E2E8F0;border-top:3px solid #D97706;box-shadow:0 1px 2px rgba(15,23,42,0.04);">
    <div style="font-size:11px;font-weight:700;color:#D97706;text-transform:uppercase;letter-spacing:0.04em;">Step 4</div>
    <div style="font-weight:700;color:#0F172A;margin:2px 0;">Policy</div>
    <div style="font-size:12px;color:#64748B;">Soft limits &amp; hysteresis</div>
  </div>
  <div style="padding:14px 16px;border-radius:10px;background:#FFFFFF;border:1px solid #E2E8F0;border-top:3px solid #7C3AED;box-shadow:0 1px 2px rgba(15,23,42,0.04);">
    <div style="font-size:11px;font-weight:700;color:#7C3AED;text-transform:uppercase;letter-spacing:0.04em;">Step 5</div>
    <div style="font-weight:700;color:#0F172A;margin:2px 0;">Metrics</div>
    <div style="font-size:12px;color:#64748B;">Kills, SLA &amp; fairness</div>
  </div>
</div>
""",
    unsafe_allow_html=True,
)

st.subheader("Explore Workbench Pages")
pages_info = [
    ("pages/1_Live_Simulation.py", "Live Simulation", "⚡", "Animated step-by-step replay with gauge, stacked usage, and event log."),
    ("pages/2_Policy_Race.py", "Policy Race", "🏁", "Compare policies side-by-side on the identical workload and seed."),
    ("pages/3_Workloads.py", "Workloads", "📈", "Inspect synthetic patterns (cron, flash, leaks) and Alibaba containers."),
    ("pages/4_Forecasts.py", "Forecasts", "🔮", "Inspect peak forecasts, under-prediction shading, and metrics."),
    ("pages/5_Results.py", "Results", "📁", "Explore precomputed multi-seed CSVs, 95% CIs, and packing density."),
]
cols = st.columns(5)
for col, (target, label, icon, desc) in zip(cols, pages_info):
    with col:
        with st.container(border=True):
            st.page_link(target, label=label, icon=icon, width="stretch")
            st.caption(desc)

st.divider()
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

st.subheader("Configured Workload Preview")
m1, m2, m3, m4 = st.columns(4)
m1.metric("Node RAM Capacity", f"{cfg.node_memory_mb:,.0f} MB", f"{params.node_memory_pct}% of peak sum")
m2.metric("Co-Located Tenants", f"{params.num_tenants}", f"Source: {params.source}")
m3.metric(
    "SLA Mix (G / S / B)",
    f"{int(round(params.tier_ratios['gold']*100))}% / {int(round(params.tier_ratios['silver']*100))}% / {int(round(params.tier_ratios['bronze']*100))}%",
)
m4.metric("Simulated Window", f"{params.duration_hours} hours", f"{len(demand_df):,} steps (seed={params.seed})")

preview_cols = list(demand_df.columns[:5])
preview_df = demand_df[preview_cols].copy()
preview_df["Time (hours)"] = preview_df.index.to_numpy() * (cfg.step_seconds / 3600.0)
melted = preview_df.melt(id_vars="Time (hours)", var_name="Tenant", value_name="Demand (MB)")
fig = px.line(
    melted,
    x="Time (hours)",
    y="Demand (MB)",
    color="Tenant",
    title=f"First 5 Tenants — {params.source} ({params.scenario})",
)
style_plotly(fig, height=380)
with st.container(border=True):
    st.plotly_chart(fig, width="stretch")

btn_col1, btn_col2, _ = st.columns([1.4, 1.4, 2.2])
with btn_col1:
    if st.button("▶ Start Live Simulation", type="primary", width="stretch"):
        st.switch_page("pages/1_Live_Simulation.py")
with btn_col2:
    if st.button("🏁 Compare All Policies (Policy Race)", width="stretch"):
        st.switch_page("pages/2_Policy_Race.py")
