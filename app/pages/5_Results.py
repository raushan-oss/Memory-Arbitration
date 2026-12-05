"""Results page: explore precomputed Step 8 CSV summaries and RESULTS.md."""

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

from theme import policy_color
from ui_helpers import RESULTS_DIR, load_cached_csv, render_sidebar

st.set_page_config(page_title="Results", page_icon="📁", layout="wide")
render_sidebar()

st.title("Precomputed Experiment Results")
st.caption(
    "Reads saved outputs from `results/summary.csv`, `results/experiments.csv`, "
    "`results/tenants_per_node.csv`, and `results/RESULTS.md`."
)

summary_df = load_cached_csv(str(RESULTS_DIR / "summary.csv"))
experiments_df = load_cached_csv(str(RESULTS_DIR / "experiments.csv"))
packing_df = load_cached_csv(str(RESULTS_DIR / "tenants_per_node.csv"))
results_md_path = RESULTS_DIR / "RESULTS.md"

if summary_df is None or summary_df.empty:
    st.warning("Precomputed experiment results were not found (`results/summary.csv` is missing).")
    st.info(
        "Generate experiment results from the project root with:\n\n"
        "```powershell\n"
        "python scripts/run_experiments.py --quick   # 3 seeds, 1 day\n"
        "python scripts/run_experiments.py           # full 20 seeds, 1 week\n"
        "```"
    )
    st.stop()

# Discover available summary metrics (<metric>_mean / <metric>_ci95 pairs)
metric_options = [
    col[: -len("_mean")]
    for col in summary_df.columns
    if col.endswith("_mean")
    and f"{col[:-len('_mean')]}_ci95" in summary_df.columns
    and col not in ("node_memory_mb_mean", "sum_peak_demand_mb_mean")
]
metric_labels = {
    "total_kills": "Total Kills",
    "gold_kills": "Gold Kills",
    "silver_kills": "Silver Kills",
    "bronze_kills": "Bronze Kills",
    "gold_sla_violation_minutes": "Gold SLA-Violation Minutes",
    "silver_sla_violation_minutes": "Silver SLA-Violation Minutes",
    "bronze_sla_violation_minutes": "Bronze SLA-Violation Minutes",
    "total_sla_violation_minutes": "Total SLA-Violation Minutes",
    "throttled_minutes": "Throttled Minutes",
    "total_unmet_mb_minutes": "Total Unmet Demand (MB-min)",
    "mean_utilization": "Mean Node Memory Utilization",
    "over_allocation_waste_mb_minutes": "Over-Allocation Waste (MB-min)",
    "jains_fairness_index": "Jain's Fairness Index",
}

scenarios = sorted(summary_df["workload"].unique())
oversubs = sorted(summary_df["oversubscription"].unique(), reverse=True)

f1, f2, f3 = st.columns(3)
selected_scen = f1.selectbox(
    "Scenario",
    options=scenarios,
    key="res_scenario",
    help="Filter experiment results by workload scenario.",
)
selected_oversub = f2.selectbox(
    "Oversubscription level",
    options=oversubs,
    index=oversubs.index(0.8) if 0.8 in oversubs else 0,
    format_func=lambda x: f"{int(round(x * 100))}% of peak sum",
    key="res_oversub",
    help="Node RAM expressed as a percentage of the sum of tenant peak demands.",
)
selected_metric = f3.selectbox(
    "Metric",
    options=metric_options,
    index=metric_options.index("total_kills") if "total_kills" in metric_options else 0,
    format_func=lambda m: metric_labels.get(m, m),
    key="res_metric",
    help="Select the evaluation metric to plot with 95% confidence intervals.",
)

sub = summary_df[
    (summary_df["workload"] == selected_scen)
    & (np.isclose(summary_df["oversubscription"], selected_oversub))
].sort_values("policy")

metric_title = metric_labels.get(selected_metric, selected_metric)
mean_col = f"{selected_metric}_mean"
ci_col = f"{selected_metric}_ci95"

col_bar, col_line = st.columns(2)

# 1. Bar chart with 95% CI error bars per policy
with col_bar:
    bar_colors = [policy_color(p) for p in sub["policy"]]
    fig_bar = go.Figure(
        data=[
            go.Bar(
                x=sub["policy"],
                y=sub[mean_col],
                error_y=dict(type="data", array=sub[ci_col], visible=True),
                marker_color=bar_colors,
            )
        ]
    )
    fig_bar.update_layout(
        title=f"{metric_title} (mean ± 95% CI) — {selected_scen} @ {int(round(selected_oversub * 100))}%",
        xaxis_title="Policy",
        yaxis_title=metric_title,
        height=400,
    )
    st.plotly_chart(fig_bar, width="stretch")

# 2. Line chart: metric vs oversubscription level, one line per policy
with col_line:
    sub_scen = summary_df[summary_df["workload"] == selected_scen].copy()
    fig_line = go.Figure()
    for pol in sorted(sub_scen["policy"].unique()):
        pol_df = sub_scen[sub_scen["policy"] == pol].sort_values(
            "oversubscription", ascending=False
        )
        fig_line.add_trace(
            go.Scatter(
                x=pol_df["oversubscription"] * 100.0,
                y=pol_df[mean_col],
                error_y=dict(type="data", array=pol_df[ci_col], visible=True),
                mode="lines+markers",
                name=pol,
                line=dict(color=policy_color(pol), width=2.0),
                marker=dict(color=policy_color(pol), size=7),
            )
        )
    fig_line.update_xaxes(autorange="reversed", title_text="Node Memory (% of Peak Sum)")
    fig_line.update_yaxes(title_text=metric_title)
    fig_line.update_layout(
        title=f"{metric_title} vs. Oversubscription — {selected_scen}",
        height=400,
    )
    st.plotly_chart(fig_line, width="stretch")

# 3. Tenants per node at the fixed violation level
if packing_df is not None and not packing_df.empty:
    st.subheader("Tenants per Node at Fixed SLA-Violation Threshold")
    pack_colors = [policy_color(p) for p in packing_df["policy"]]
    fig_pack = go.Figure(
        data=[
            go.Bar(
                x=packing_df["policy"],
                y=packing_df["max_tenants_per_node"],
                marker_color=pack_colors,
                text=packing_df["max_tenants_per_node"],
                textposition="outside",
            )
        ]
    )
    scen_p = packing_df["scenario"].iloc[0] if "scenario" in packing_df.columns else "workload"
    thresh_p = (
        float(packing_df["threshold_min_per_tenant"].iloc[0])
        if "threshold_min_per_tenant" in packing_df.columns
        else 15.0
    )
    fig_pack.update_layout(
        title=f"Max Tenants per Node (<= {thresh_p:.1f} SLA-Violation Min/Tenant, {scen_p})",
        xaxis_title="Policy",
        yaxis_title="Max Tenants",
        yaxis=dict(range=[0, max(1.0, float(packing_df["max_tenants_per_node"].max()) * 1.18)]),
        height=380,
    )
    st.plotly_chart(fig_pack, width="stretch")

# Per-seed raw runs table from experiments.csv
if experiments_df is not None and not experiments_df.empty:
    raw_sub = experiments_df[
        (experiments_df["workload"] == selected_scen)
        & (np.isclose(experiments_df["oversubscription"], selected_oversub))
    ]
    with st.expander("Inspect Per-Seed Raw Runs (`results/experiments.csv`)"):
        st.dataframe(raw_sub, width="stretch", hide_index=True)

# 4. Show text of results/RESULTS.md
st.subheader("Written Summary (`results/RESULTS.md`)")
if results_md_path.exists():
    st.markdown(results_md_path.read_text(encoding="utf-8"))
else:
    st.info("`results/RESULTS.md` not found yet. Run `python scripts/make_figures.py` to generate it.")
