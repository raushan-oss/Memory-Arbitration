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
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from memsim.policies import POLICY_REGISTRY
from theme import policy_color, render_page_header, style_plotly
from ui_helpers import (
    RESULTS_DIR,
    available_forecasters,
    load_cached_csv,
    load_cached_workload,
    render_sidebar,
    run_cached_simulation,
)

st.set_page_config(page_title="Results", page_icon="📁", layout="wide")
params = render_sidebar()

render_page_header(
    "Simulation Results",
    "Explore Kills & SLA summary tables for precomputed multi-seed benchmarks (<code>results/summary.csv</code>) or your active sidebar run.",
    badge="Benchmark Results & 95% CIs",
)

_POLICY_LABELS: dict[str, tuple[int, str]] = {
    "static": (0, "static"),
    "reactive": (1, "reactive"),
    "percentile": (2, "percentile"),
    "arbiter+lastvalue": (3, "arbiter + last_value"),
    "arbiter+last_value": (3, "arbiter + last_value"),
    "arbiter+ewma": (4, "arbiter + ewma"),
    "arbiter+seasonal": (5, "arbiter + seasonal_naive"),
    "arbiter+seasonal_naive": (5, "arbiter + seasonal_naive"),
    "arbiter+lgbm": (6, "arbiter + lgbm_p90"),
    "arbiter+lgbm_p90": (6, "arbiter + lgbm_p90"),
}


def _render_policy_summary_table(
    df: pd.DataFrame,
    *,
    kills_col: str,
    gold_col: str,
    silver_col: str,
    bronze_col: str,
    caption: str | None = None,
) -> None:
    """Render a clean Policy | Kills | Gold SLA | Silver SLA | Bronze SLA table."""
    work = df[["policy", kills_col, gold_col, silver_col, bronze_col]].copy()
    work["_order"] = work["policy"].map(lambda p: _POLICY_LABELS.get(str(p), (99, str(p)))[0])
    work["Policy"] = work["policy"].map(lambda p: _POLICY_LABELS.get(str(p), (99, str(p)))[1])
    work = work.sort_values(["_order", "Policy"]).drop(columns=["_order", "policy"])

    display = pd.DataFrame(
        {
            "Policy": work["Policy"].to_numpy(),
            "Kills": np.round(work[kills_col].to_numpy(dtype=float)).astype(int),
            "Gold SLA": np.round(work[gold_col].to_numpy(dtype=float)).astype(int),
            "Silver SLA": np.round(work[silver_col].to_numpy(dtype=float)).astype(int),
            "Bronze SLA": np.round(work[bronze_col].to_numpy(dtype=float)).astype(int),
        }
    )

    num_cols = ["Kills", "Gold SLA", "Silver SLA", "Bronze SLA"]
    styled = display.style.highlight_min(
        subset=num_cols,
        props="background-color: #0F766E; color: #ffffff; font-weight: 700;",
    ).format({c: "{:,d}" for c in num_cols})

    if caption:
        st.caption(caption)
    st.dataframe(styled, width="stretch", hide_index=True)

summary_df = load_cached_csv(str(RESULTS_DIR / "summary.csv"))
experiments_df = load_cached_csv(str(RESULTS_DIR / "experiments.csv"))
packing_df = load_cached_csv(str(RESULTS_DIR / "tenants_per_node.csv"))
results_md_path = RESULTS_DIR / "RESULTS.md"

tab_pre, tab_live = st.tabs(
    ["Precomputed Benchmarks (`results/`)", "Current Sidebar Simulation"]
)

with tab_pre:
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

    st.subheader(
        f"Policy Comparison Table — {selected_scen} @ {int(round(selected_oversub * 100))}% Node RAM"
    )
    _render_policy_summary_table(
        sub,
        kills_col="total_kills_mean",
        gold_col="gold_sla_violation_minutes_mean",
        silver_col="silver_sla_violation_minutes_mean",
        bronze_col="bronze_sla_violation_minutes_mean",
        caption="Mean across seeds (SLA columns show violation minutes; best/lowest highlighted).",
    )

    with st.expander("View Summary Tables for Every Scenario & Oversubscription"):
        for scen in scenarios:
            st.markdown(f"### Scenario: `{scen}`")
            ov_cols = st.columns(len(oversubs))
            for col_ui, ov in zip(ov_cols, oversubs):
                with col_ui:
                    st.markdown(f"**{int(round(ov * 100))}% Node RAM**")
                    ov_sub = summary_df[
                        (summary_df["workload"] == scen)
                        & (np.isclose(summary_df["oversubscription"], ov))
                    ]
                    _render_policy_summary_table(
                        ov_sub,
                        kills_col="total_kills_mean",
                        gold_col="gold_sla_violation_minutes_mean",
                        silver_col="silver_sla_violation_minutes_mean",
                        bronze_col="bronze_sla_violation_minutes_mean",
                    )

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
        )
        style_plotly(fig_bar, height=400)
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
        )
        style_plotly(fig_line, height=400)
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
        )
        style_plotly(fig_pack, height=380)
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

with tab_live:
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
    st.subheader(
        f"Live Comparison — {params.source} ({params.scenario}), "
        f"{params.num_tenants} tenants, {params.node_memory_pct}% RAM ({cfg.node_memory_mb:,.0f} MB), "
        f"seed={params.seed}, {params.duration_hours}h"
    )

    fc_options, _ = available_forecasters()
    live_rows: list[dict[str, float | int | str]] = []
    for pol_name in POLICY_REGISTRY.keys():
        if pol_name == "forecast_arbiter":
            for fc_name in fc_options:
                _, m = run_cached_simulation(
                    cfg=cfg,
                    demand_df=demand_df,
                    policy_name=pol_name,
                    forecaster_name=fc_name,
                )
                live_rows.append({**m, "policy": f"arbiter+{fc_name}"})
        else:
            _, m = run_cached_simulation(
                cfg=cfg,
                demand_df=demand_df,
                policy_name=pol_name,
                forecaster_name=None,
            )
            live_rows.append({**m, "policy": pol_name})

    live_df = pd.DataFrame(live_rows)
    _render_policy_summary_table(
        live_df,
        kills_col="total_kills",
        gold_col="gold_sla_violation_minutes",
        silver_col="silver_sla_violation_minutes",
        bronze_col="bronze_sla_violation_minutes",
        caption="Computed live from your current left-sidebar controls (best/lowest per column highlighted).",
    )
