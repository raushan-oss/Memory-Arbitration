"""Visualization utilities for simulation results and forecast comparisons."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from memsim.node import SimResult


def _save_fig(fig: plt.Figure, output_path: str | Path, dpi: int = 300) -> Path:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_example_workloads(
    synth_df: pd.DataFrame,
    alibaba_df: pd.DataFrame | None,
    output_path: str | Path,
    *,
    step_seconds: int = 60,
    num_series: int = 5,
    dpi: int = 300,
) -> Path:
    """Figure 1: 5 synthetic tenants (2 days) and 5 Alibaba containers."""
    synth_cols = list(synth_df.columns[: min(num_series, synth_df.shape[1])])
    synth_hours = synth_df.index.to_numpy(dtype=np.float64) * (step_seconds / 3600.0)

    fig, axes = plt.subplots(
        1, 2, figsize=(14, 5), constrained_layout=True
    )

    ax_s = axes[0]
    for col in synth_cols:
        ax_s.plot(synth_hours, synth_df[col], linewidth=0.9, label=col)
    ax_s.set_title("Synthetic Workload (5 Tenants, 2 Days)")
    ax_s.set_xlabel("Time (hours)")
    ax_s.set_ylabel("Memory Demand (MB)")
    ax_s.legend(loc="upper right", fontsize=8)
    ax_s.grid(True, alpha=0.3)

    ax_a = axes[1]
    if alibaba_df is not None and not alibaba_df.empty:
        ali_cols = list(alibaba_df.columns[: min(num_series, alibaba_df.shape[1])])
        ali_hours = alibaba_df.index.to_numpy(dtype=np.float64) * (step_seconds / 3600.0)
        for col in ali_cols:
            ax_a.plot(ali_hours, alibaba_df[col], linewidth=0.9, label=col)
        ax_a.set_title("Alibaba Cluster Trace 2018 (5 Containers)")
        ax_a.set_xlabel("Time (hours)")
        ax_a.set_ylabel("Memory Demand (MB)")
        ax_a.legend(loc="upper right", fontsize=8)
        ax_a.grid(True, alpha=0.3)
    else:
        ax_a.text(
            0.5,
            0.5,
            "Alibaba trace not found locally.\n"
            "Follow scripts/download_alibaba.md\n"
            "and run scripts/explore_alibaba.py --prepare",
            ha="center",
            va="center",
            fontsize=10,
            transform=ax_a.transAxes,
        )
        ax_a.set_title("Alibaba Cluster Trace 2018 (Not Downloaded)")
        ax_a.set_xlabel("Time (hours)")
        ax_a.set_ylabel("Memory Demand (MB)")
        ax_a.grid(True, alpha=0.2)

    fig.suptitle("Example Multi-Tenant Memory Demand Workloads", fontsize=13)
    return _save_fig(fig, output_path, dpi=dpi)


def plot_forecast_vs_actual(
    actual_df: pd.DataFrame,
    p90_df: pd.DataFrame,
    baseline_df: pd.DataFrame | None,
    output_path: str | Path,
    *,
    containers: Sequence[str] | None = None,
    step_seconds: int = 60,
    dpi: int = 300,
) -> Path:
    """Figure 2: Actual future peak vs. LightGBM P90 forecast with shaded P90 band."""
    cols = list(containers) if containers is not None else list(actual_df.columns[:4])
    if not cols:
        raise ValueError("No containers provided for forecast vs actual plot")

    hours = actual_df.index.to_numpy(dtype=np.float64) * (step_seconds / 3600.0)
    fig, axes = plt.subplots(
        len(cols), 1, figsize=(12, 2.8 * len(cols)), sharex=True, constrained_layout=True
    )
    if len(cols) == 1:
        axes = [axes]

    for ax, col in zip(axes, cols):
        y_true = actual_df[col].to_numpy(dtype=np.float64)
        y_p90 = p90_df[col].to_numpy(dtype=np.float64)
        if baseline_df is not None and col in baseline_df.columns:
            y_base = baseline_df[col].to_numpy(dtype=np.float64)
            lower_band = np.minimum(y_base, y_p90)
            ax.fill_between(
                hours,
                lower_band,
                y_p90,
                alpha=0.22,
                color="tab:orange",
                label="P90 headroom band (EWMA to P90)",
            )
        else:
            ax.fill_between(
                hours,
                0.0,
                y_p90,
                alpha=0.15,
                color="tab:orange",
                label="Below P90 bound",
            )

        ax.plot(hours, y_true, label="Actual 5-step peak", linewidth=1.0, color="tab:blue")
        ax.plot(
            hours,
            y_p90,
            label="LightGBM P90 forecast",
            linewidth=1.0,
            linestyle="--",
            color="tab:orange",
        )
        ax.set_ylabel("Memory (MB)")
        ax.set_title(f"Tenant / Container: {col}")
        ax.legend(loc="upper right", fontsize=8)
        ax.grid(True, alpha=0.3)

    axes[-1].set_xlabel("Time (hours)")
    fig.suptitle("Actual Future Peak Memory vs. P90 Quantile Forecast", fontsize=13)
    return _save_fig(fig, output_path, dpi=dpi)


def plot_forecast_metrics(
    metrics_df: pd.DataFrame,
    output_path: str | Path,
    *,
    title_suffix: str = "",
    dpi: int = 300,
) -> Path:
    """Figure 3: Bar chart of MAE, pinball loss, and under-prediction rate per forecaster."""
    plot_df = metrics_df.copy()
    if "split" in plot_df.columns and plot_df["split"].nunique() > 1:
        # Average or display grouped; prefer unseen_containers if available or group by forecaster
        plot_df = plot_df.groupby("forecaster", as_index=False)[
            ["mae", "rmse", "pinball_loss", "under_prediction_rate"]
        ].mean()

    forecasters = list(plot_df["forecaster"])
    x = np.arange(len(forecasters))

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5), constrained_layout=True)
    specs = [
        ("mae", "MAE (MB / Units)", "Mean Absolute Error"),
        ("pinball_loss", "Pinball Loss (q=0.90)", "Pinball Loss at P90"),
        ("under_prediction_rate", "Fraction (actual > forecast)", "Under-Prediction Rate"),
    ]

    for ax, (col, ylabel, subtitle) in zip(axes, specs):
        vals = plot_df[col].to_numpy(dtype=np.float64)
        bars = ax.bar(x, vals, color="steelblue", alpha=0.88)
        ax.set_xticks(x)
        ax.set_xticklabels(forecasters, rotation=20, ha="right")
        ax.set_ylabel(ylabel)
        ax.set_title(subtitle)
        ax.grid(True, axis="y", alpha=0.3)
        for bar, v in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                bar.get_height(),
                f"{v:.2f}",
                ha="center",
                va="bottom",
                fontsize=8,
            )
        if col == "under_prediction_rate":
            ax.axhline(0.10, color="crimson", linestyle="--", linewidth=1.2, label="P90 target (0.10)")
            ax.set_ylim(0.0, max(1.05, float(np.max(vals)) * 1.15))
            ax.legend(loc="upper right", fontsize=8)

    fig.suptitle(f"Forecaster Accuracy Comparison{title_suffix}", fontsize=13)
    return _save_fig(fig, output_path, dpi=dpi)


def plot_scenario_policy_bars(
    summary_df: pd.DataFrame,
    scenario_name: str,
    output_path: str | Path,
    *,
    oversubscription: float = 0.8,
    dpi: int = 300,
) -> Path:
    """Figure 4: Kills, SLA violation min (by tier), utilization, fairness with 95% CI."""
    sub = summary_df[
        (summary_df["workload"] == scenario_name)
        & (np.isclose(summary_df["oversubscription"], oversubscription))
    ].copy()
    if sub.empty:
        raise ValueError(
            f"No rows in summary_df for workload={scenario_name!r}, "
            f"oversubscription={oversubscription}"
        )

    sub = sub.sort_values("policy")
    policies = list(sub["policy"])
    x = np.arange(len(policies))

    fig, axes = plt.subplots(2, 2, figsize=(14, 9), constrained_layout=True)

    # Panel 1: Total Kills
    ax = axes[0, 0]
    ax.bar(
        x,
        sub["total_kills_mean"],
        yerr=sub["total_kills_ci95"],
        capsize=4,
        color="indianred",
        alpha=0.88,
    )
    ax.set_title("Total Kill Events (mean ± 95% CI)")
    ax.set_ylabel("Kills (count)")
    ax.set_xticks(x)
    ax.set_xticklabels(policies, rotation=25, ha="right")
    ax.grid(True, axis="y", alpha=0.3)

    # Panel 2: SLA-Violation Minutes by Tier
    ax = axes[0, 1]
    width = 0.25
    tier_specs = [
        ("gold", "gold_sla_violation_minutes", "Gold", "#d4af37"),
        ("silver", "silver_sla_violation_minutes", "Silver", "#7f8c8d"),
        ("bronze", "bronze_sla_violation_minutes", "Bronze", "#cd7f32"),
    ]
    for offset, (_, col_prefix, label, color) in zip((-width, 0.0, width), tier_specs):
        ax.bar(
            x + offset,
            sub[f"{col_prefix}_mean"],
            yerr=sub[f"{col_prefix}_ci95"],
            width=width,
            capsize=3,
            label=label,
            color=color,
            alpha=0.9,
        )
    ax.set_title("SLA-Violation Minutes by Tier (mean ± 95% CI)")
    ax.set_ylabel("Violation Time (tenant-minutes)")
    ax.set_xticks(x)
    ax.set_xticklabels(policies, rotation=25, ha="right")
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(True, axis="y", alpha=0.3)

    # Panel 3: Mean Memory Utilization
    ax = axes[1, 0]
    ax.bar(
        x,
        sub["mean_utilization_mean"],
        yerr=sub["mean_utilization_ci95"],
        capsize=4,
        color="seagreen",
        alpha=0.88,
    )
    ax.set_title("Mean Node Memory Utilization (mean ± 95% CI)")
    ax.set_ylabel("Utilization (used / node RAM)")
    ax.set_ylim(0.0, 1.05)
    ax.set_xticks(x)
    ax.set_xticklabels(policies, rotation=25, ha="right")
    ax.grid(True, axis="y", alpha=0.3)

    # Panel 4: Jain's Fairness Index
    ax = axes[1, 1]
    ax.bar(
        x,
        sub["jains_fairness_index_mean"],
        yerr=sub["jains_fairness_index_ci95"],
        capsize=4,
        color="steelblue",
        alpha=0.88,
    )
    ax.set_title("Jain's Fairness Index (mean ± 95% CI)")
    ax.set_ylabel("Fairness Index [0, 1]")
    ax.set_ylim(0.0, 1.05)
    ax.set_xticks(x)
    ax.set_xticklabels(policies, rotation=25, ha="right")
    ax.grid(True, axis="y", alpha=0.3)

    fig.suptitle(
        f"Policy Comparison — Scenario: {scenario_name} "
        f"(Oversubscription = {int(round(oversubscription * 100))}% of peak sum)",
        fontsize=13,
    )
    return _save_fig(fig, output_path, dpi=dpi)


def plot_kills_vs_oversubscription(
    summary_df: pd.DataFrame,
    output_path: str | Path,
    *,
    dpi: int = 300,
) -> Path:
    """Figure 5: Line chart of total kills vs. oversubscription level per scenario."""
    workloads = sorted(summary_df["workload"].unique())
    policies = sorted(summary_df["policy"].unique())
    ncols = min(3, len(workloads))
    nrows = int(np.ceil(len(workloads) / ncols))

    fig, axes = plt.subplots(
        nrows, ncols, figsize=(5.2 * ncols, 4.2 * nrows), constrained_layout=True
    )
    axes_flat = np.atleast_1d(axes).ravel()

    for ax, workload in zip(axes_flat, workloads):
        sub_w = summary_df[summary_df["workload"] == workload]
        for pol in policies:
            sub_p = sub_w[sub_w["policy"] == pol].sort_values("oversubscription")
            if sub_p.empty:
                continue
            x_pct = sub_p["oversubscription"].to_numpy(dtype=np.float64) * 100.0
            ax.errorbar(
                x_pct,
                sub_p["total_kills_mean"],
                yerr=sub_p["total_kills_ci95"],
                marker="o",
                capsize=3,
                linewidth=1.4,
                label=pol,
            )
        ax.set_title(f"Scenario: {workload}")
        ax.set_xlabel("Node Memory (% of Sum of Tenant Peaks)")
        ax.set_ylabel("Total Kills (mean ± 95% CI)")
        ax.invert_xaxis()  # 100% -> 80% -> 60% (increasing contention left-to-right)
        ax.grid(True, alpha=0.3)

    for ax in axes_flat[len(workloads) :]:
        ax.axis("off")

    handles, labels = axes_flat[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="outside lower center",
        ncol=min(4, len(policies)),
        fontsize=9,
    )
    fig.suptitle("Kill Events vs. Oversubscription Level Across Policies", fontsize=13)
    return _save_fig(fig, output_path, dpi=dpi)


def plot_tenants_per_node(
    packing_df: pd.DataFrame,
    output_path: str | Path,
    *,
    dpi: int = 300,
) -> Path:
    """Figure 6: Maximum tenants per node at fixed SLA-violation threshold per policy."""
    policies = list(packing_df["policy"])
    vals = packing_df["max_tenants_per_node"].to_numpy(dtype=np.float64)
    x = np.arange(len(policies))

    fig, ax = plt.subplots(figsize=(9, 5), constrained_layout=True)
    bars = ax.bar(x, vals, color="teal", alpha=0.88)
    ax.set_xticks(x)
    ax.set_xticklabels(policies, rotation=20, ha="right")
    ax.set_ylabel("Max Tenants per Node")
    ax.set_ylim(0.0, max(1.0, float(np.max(vals)) * 1.18))
    ax.grid(True, axis="y", alpha=0.3)

    for bar, v in zip(bars, vals):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height(),
            f"{int(v)}",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    scen = packing_df["scenario"].iloc[0] if "scenario" in packing_df.columns else "workload"
    thresh = (
        packing_df["threshold_min_per_tenant"].iloc[0]
        if "threshold_min_per_tenant" in packing_df.columns
        else 15.0
    )
    node_mb = (
        packing_df["node_memory_mb"].iloc[0]
        if "node_memory_mb" in packing_df.columns
        else 12288.0
    )
    ax.set_title(
        f"Max Tenants per {int(node_mb)} MB Node "
        f"(<= {thresh:.1f} SLA Violation Min/Tenant, {scen})"
    )
    return _save_fig(fig, output_path, dpi=dpi)


def plot_flash_crowd_timeline(
    static_result: SimResult,
    arbiter_result: SimResult,
    gold_tenant: str,
    bronze_tenant: str,
    output_path: str | Path,
    *,
    dpi: int = 300,
) -> Path:
    """Figure 7: Flash-crowd timeline for one Gold and one Bronze tenant (Static vs Arbiter)."""
    hours = static_result.demand.index.to_numpy(dtype=np.float64) * (
        static_result.step_seconds / 3600.0
    )

    fig, axes = plt.subplots(
        2, 2, figsize=(14, 8), sharex=True, constrained_layout=True
    )

    panels = [
        (axes[0, 0], static_result, gold_tenant, f"Gold ({gold_tenant}) — Static Policy"),
        (axes[0, 1], arbiter_result, gold_tenant, f"Gold ({gold_tenant}) — Forecast Arbiter"),
        (axes[1, 0], static_result, bronze_tenant, f"Bronze ({bronze_tenant}) — Static Policy"),
        (axes[1, 1], arbiter_result, bronze_tenant, f"Bronze ({bronze_tenant}) — Forecast Arbiter"),
    ]

    for ax, res, tid, title in panels:
        demand = res.demand[tid].to_numpy(dtype=np.float64)
        limit = res.limit[tid].to_numpy(dtype=np.float64)
        throttled = res.throttled[tid].to_numpy(dtype=bool)
        killed = res.killed[tid].to_numpy(dtype=bool)

        ax.plot(hours, demand, label="Demand (MB)", color="tab:blue", linewidth=1.0)
        ax.plot(
            hours,
            limit,
            label="Soft Limit (MB)",
            color="tab:orange",
            linestyle="--",
            linewidth=1.1,
        )
        y_max = max(float(np.max(demand)), float(np.max(limit)), 1.0) * 1.1
        ax.fill_between(
            hours,
            0.0,
            y_max,
            where=throttled,
            color="red",
            alpha=0.14,
            label="Throttled steps",
        )
        if np.any(killed):
            ax.scatter(
                hours[killed],
                demand[killed],
                color="darkred",
                marker="x",
                s=22,
                zorder=5,
                label="Kill event",
            )
        ax.set_title(title)
        ax.set_ylabel("Memory (MB)")
        ax.set_ylim(0.0, y_max)
        ax.legend(loc="upper right", fontsize=8)
        ax.grid(True, alpha=0.3)

    axes[1, 0].set_xlabel("Time (hours)")
    axes[1, 1].set_xlabel("Time (hours)")
    fig.suptitle(
        "Flash-Crowd Timeline: Static Policy vs. Forecast-Guided Arbiter",
        fontsize=13,
    )
    return _save_fig(fig, output_path, dpi=dpi)
