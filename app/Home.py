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

from ui_helpers import load_cached_workload, render_sidebar

st.set_page_config(
    page_title="Forecast-Guided Memory Arbitration",
    page_icon="🧠",
    layout="wide",
)

params = render_sidebar()

st.title("Forecast-Guided Memory Arbitration for Multi-Tenant Shared Hosting")

st.markdown(
    """
A single shared hosting server ("node") has fixed RAM shared by tenants in **gold**, **silver**, and **bronze** SLA tiers.
At each 1-minute step, a policy assigns soft memory limits; exceeding a soft limit throttles the tenant, while sustained overload or node OOM triggers process kills.
The proposed **Forecast Arbiter** uses a per-tenant $P_{90}$ peak memory forecast with tier guarantees and weighted max-min water-filling to protect high-tier SLAs under contention.
This interactive app runs short simulations (up to 48 hours / 30 tenants) and displays precomputed results from the full multi-seed benchmark.
"""
)

st.subheader("Simulation Pipeline")
st.markdown(
    """
<div style="display:flex;align-items:center;gap:10px;flex-wrap:wrap;margin:10px 0 20px 0;">
  <div style="padding:12px 18px;border-radius:8px;background:#1e3a5f;color:#fff;font-weight:600;">1. Workload<br><span style="font-weight:400;font-size:12px;">Synthetic / Alibaba</span></div>
  <span style="font-size:22px;font-weight:bold;">→</span>
  <div style="padding:12px 18px;border-radius:8px;background:#264b77;color:#fff;font-weight:600;">2. Node<br><span style="font-weight:400;font-size:12px;">Reclaim delay &amp; OOM</span></div>
  <span style="font-size:22px;font-weight:bold;">→</span>
  <div style="padding:12px 18px;border-radius:8px;background:#2e6b62;color:#fff;font-weight:600;">3. Forecaster<br><span style="font-weight:400;font-size:12px;">P90 peak / baselines</span></div>
  <span style="font-size:22px;font-weight:bold;">→</span>
  <div style="padding:12px 18px;border-radius:8px;background:#7c5221;color:#fff;font-weight:600;">4. Policy<br><span style="font-weight:400;font-size:12px;">Limits &amp; hysteresis</span></div>
  <span style="font-size:22px;font-weight:bold;">→</span>
  <div style="padding:12px 18px;border-radius:8px;background:#5c2d5c;color:#fff;font-weight:600;">5. Metrics<br><span style="font-weight:400;font-size:12px;">Kills, SLA, fairness</span></div>
</div>
""",
    unsafe_allow_html=True,
)

st.subheader("Pages")
col1, col2, col3, col4, col5 = st.columns(5)
with col1:
    st.page_link("pages/1_Live_Simulation.py", label="Live Simulation", icon="⚡")
    st.caption("Animated step-by-step replay with gauge, stacked usage, and event log.")
with col2:
    st.page_link("pages/2_Policy_Race.py", label="Policy Race", icon="🏁")
    st.caption("Compare policies side-by-side on the identical workload and seed.")
with col3:
    st.page_link("pages/3_Workloads.py", label="Workloads", icon="📈")
    st.caption("Inspect synthetic patterns (cron, flash, leaks) and Alibaba containers.")
with col4:
    st.page_link("pages/4_Forecasts.py", label="Forecasts", icon="🔮")
    st.caption("Inspect peak forecasts, under-prediction shading, and metrics.")
with col5:
    st.page_link("pages/5_Results.py", label="Results", icon="📁")
    st.caption("Explore precomputed multi-seed CSVs, 95% CIs, and packing density.")

st.divider()
st.subheader("Configured Workload Preview (First 5 Tenants)")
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

preview_cols = list(demand_df.columns[:5])
preview_df = demand_df[preview_cols].copy()
preview_df["Time (hours)"] = preview_df.index.to_numpy() * (cfg.step_seconds / 3600.0)
melted = preview_df.melt(id_vars="Time (hours)", var_name="Tenant", value_name="Demand (MB)")
fig = px.line(
    melted,
    x="Time (hours)",
    y="Demand (MB)",
    color="Tenant",
    title=f"Workload: {params.source} ({params.scenario}) | Node RAM: {cfg.node_memory_mb:,.0f} MB ({params.node_memory_pct}% of peak sum)",
)
st.plotly_chart(fig, width="stretch")

btn_col1, btn_col2, _ = st.columns([1.4, 1.4, 2.2])
with btn_col1:
    if st.button("▶ Start Live Simulation", type="primary", width="stretch"):
        st.switch_page("pages/1_Live_Simulation.py")
with btn_col2:
    if st.button("🏁 Compare All Policies (Policy Race)", width="stretch"):
        st.switch_page("pages/2_Policy_Race.py")
