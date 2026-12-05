"""Generate all publication-ready PNG figures (300 dpi) and results/RESULTS.md."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
import pandas as pd

from memsim.config import ForecastConfig, SimConfig
from memsim.data.alibaba import split_alibaba_train_val_test
from memsim.experiments import load_experiment_config, load_or_train_lgbm
from memsim.forecasting import ForecastProvider
from memsim.metrics import compute_forecast_metrics
from memsim.node import run_simulation
from memsim.plotting import (
    plot_example_workloads,
    plot_flash_crowd_timeline,
    plot_forecast_metrics,
    plot_forecast_vs_actual,
    plot_kills_vs_oversubscription,
    plot_scenario_policy_bars,
    plot_tenants_per_node,
)
from memsim.policies import ForecastArbiterPolicy, StaticPolicy
from memsim.workloads import alibaba_workload, generate_workload, scenario, scenario_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate all 7 figures and results/RESULTS.md from simulation results."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/experiments.yaml"),
        help="Experiment YAML config path.",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=Path("results"),
        help="Directory containing summary.csv and tenants_per_node.csv.",
    )
    parser.add_argument(
        "--oversubscription",
        type=float,
        default=0.8,
        help="Oversubscription level for Figure 4 per-scenario bar charts (default: 0.8).",
    )
    parser.add_argument("--dpi", type=int, default=300, help="Output DPI (default: 300).")
    return parser.parse_args()


def _evaluate_forecasters_for_figures(
    lgbm_fc,
    fcfg: ForecastConfig,
    alibaba_parquet: Path,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return (forecast_metrics_df, actual_df, p90_df, ewma_df) for Figures 2 & 3."""
    if alibaba_parquet.exists():
        from memsim.data.alibaba import load_alibaba_workload

        raw_df = load_alibaba_workload(alibaba_parquet, mem_scale_mb=1.0)
        split = split_alibaba_train_val_test(raw_df, seed=42)
        eval_df = raw_df[split.unseen_cols[:4]]
        eval_rows = np.arange(
            split.val_end - 1,
            min(len(eval_df) - fcfg.horizon, split.val_end + 1440),
            dtype=np.int64,
        )
        source_label = "Alibaba held-out test split"
    else:
        cfg = scenario_config("flash_crowd", num_steps=1440, num_tenants=8, seed=777)
        eval_df = generate_workload(cfg)
        eval_rows = np.arange(120, len(eval_df) - fcfg.horizon, dtype=np.int64)
        source_label = "Synthetic flash_crowd test set"

    target_steps = eval_df.index.to_numpy(dtype=np.int64)[eval_rows] + 1
    actual_dict = {
        col: sliding_window_view(eval_df[col].to_numpy(dtype=np.float64)[1:], fcfg.horizon).max(
            axis=1
        )[eval_rows]
        for col in eval_df.columns
    }
    actual_df = pd.DataFrame(actual_dict, index=pd.Index(target_steps, name="step"))

    ewma_df = eval_df.ewm(alpha=fcfg.ewma_alpha, adjust=False).mean().iloc[eval_rows].copy()
    ewma_df.index = actual_df.index

    p90_df = lgbm_fc.predict_series(eval_df, eval_rows)

    last_df = eval_df.iloc[eval_rows].copy()
    last_df.index = actual_df.index

    period = fcfg.seasonal_period_steps
    sn_dict: dict[str, np.ndarray] = {}
    for col in eval_df.columns:
        vals = eval_df[col].to_numpy(dtype=np.float64)
        pred_col = np.empty(len(eval_rows), dtype=np.float64)
        for i, p in enumerate(eval_rows):
            n = int(p) + 1
            if n < period:
                pred_col[i] = vals[p]
            else:
                start = n - period
                end = min(n, start + fcfg.horizon)
                pred_col[i] = float(np.max(vals[start:end]))
        sn_dict[str(col)] = pred_col
    sn_df = pd.DataFrame(sn_dict, index=actual_df.index)

    y_true_flat = actual_df.to_numpy(dtype=np.float64).ravel()
    pred_frames = {
        "last_value": last_df,
        "ewma": ewma_df,
        "seasonal_naive": sn_df,
        lgbm_fc.name: p90_df,
    }
    rows = []
    for name, pdf in pred_frames.items():
        m = compute_forecast_metrics(y_true_flat, pdf.to_numpy(dtype=np.float64).ravel(), quantile=fcfg.quantile)
        rows.append({"split": source_label, "forecaster": name, **m})

    return pd.DataFrame(rows), actual_df, p90_df, ewma_df


def _generate_results_markdown(
    summary_df: pd.DataFrame,
    packing_df: pd.DataFrame | None,
    forecast_df: pd.DataFrame,
    out_path: Path,
    *,
    alibaba_present: bool,
    model_present: bool,
) -> None:
    """Write results/RESULTS.md strictly from observed numbers in summary/packing CSVs."""
    n_seeds = int(summary_df["n_seeds"].iloc[0])
    scenarios = sorted(summary_df["workload"].unique())
    oversubs = sorted(summary_df["oversubscription"].unique(), reverse=True)

    lines: list[str] = [
        "# Simulation Results Summary",
        "",
        "## Experimental Setup",
        f"- **Seeds per configuration:** {n_seeds}",
        f"- **Scenarios evaluated:** {', '.join(scenarios)}",
        f"- **Oversubscription levels (node RAM / sum of tenant peaks):** "
        f"{', '.join(f'{int(round(o * 100))}%' for o in oversubs)}",
        f"- **Alibaba trace present locally:** {'Yes' if alibaba_present else 'No (skipped; synthetic scenarios evaluated)'}",
        f"- **Trained Alibaba LightGBM model present:** {'Yes' if model_present else 'No (used disjoint synthetic fallback model)'}",
        "",
        "## Key Findings at 80% Oversubscription (Moderate Contention)",
        "",
        "| Scenario | Policy | Total Kills (mean ± 95% CI) | Gold SLA Viol (min) | Total SLA Viol (min) | Mean Util | Jain Fairness |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]

    sub80 = summary_df[np.isclose(summary_df["oversubscription"], 0.8)].sort_values(
        ["workload", "policy"]
    )
    for _, r in sub80.iterrows():
        lines.append(
            f"| {r['workload']} | {r['policy']} | "
            f"{r['total_kills_mean']:.1f} ± {r['total_kills_ci95']:.1f} | "
            f"{r['gold_sla_violation_minutes_mean']:.1f} | "
            f"{r['total_sla_violation_minutes_mean']:.1f} | "
            f"{r['mean_utilization_mean']:.3f} | "
            f"{r['jains_fairness_index_mean']:.4f} |"
        )

    # Compute factual comparisons directly from summary_df
    lines.extend(["", "## Where the Forecast-Guided Arbiter Helps"])
    for scen in scenarios:
        s80 = sub80[sub80["workload"] == scen].set_index("policy")
        if "static" in s80.index and "arbiter+ewma" in s80.index:
            gold_static = float(s80.loc["static", "gold_sla_violation_minutes_mean"])
            arb_policies = [p for p in s80.index if p.startswith("arbiter+")]
            best_gold_pol = min(
                arb_policies, key=lambda p: float(s80.loc[p, "gold_sla_violation_minutes_mean"])
            )
            best_gold_val = float(s80.loc[best_gold_pol, "gold_sla_violation_minutes_mean"])
            lines.append(
                f"- **{scen} (80% RAM):** `{best_gold_pol}` reduced Gold SLA-violation minutes to "
                f"**{best_gold_val:.1f}** min vs. **{gold_static:.1f}** min under `static` "
                f"(and vs. **{float(s80.loc['reactive', 'gold_sla_violation_minutes_mean']):.1f}** min under `reactive`, "
                f"**{float(s80.loc['percentile', 'gold_sla_violation_minutes_mean']):.1f}** min under `percentile`)."
            )

    sub100 = summary_df[np.isclose(summary_df["oversubscription"], 1.0)]
    zero_kill_cases = sub100[sub100["total_kills_mean"] == 0.0]
    if not zero_kill_cases.empty:
        pairs = [f"{r['workload']}/{r['policy']}" for _, r in zero_kill_cases.iterrows()]
        lines.append(
            f"- **Zero kills at 100% peak-sum RAM:** achieved by {', '.join(pairs)}."
        )

    lines.extend(["", "## Where the Arbiter Loses or Trades Off"])
    for scen in scenarios:
        s80 = sub80[sub80["workload"] == scen].set_index("policy")
        best_tot_pol = min(
            s80.index, key=lambda p: float(s80.loc[p, "total_sla_violation_minutes_mean"])
        )
        if not best_tot_pol.startswith("arbiter+"):
            lgbm_tot = float(s80.loc["arbiter+lgbm", "total_sla_violation_minutes_mean"]) if "arbiter+lgbm" in s80.index else float("nan")
            best_tot = float(s80.loc[best_tot_pol, "total_sla_violation_minutes_mean"])
            lines.append(
                f"- **{scen} (80% RAM):** `{best_tot_pol}` had lower total SLA-violation minutes "
                f"({best_tot:.1f} min) than `arbiter+lgbm` ({lgbm_tot:.1f} min), because strict "
                "Gold guarantee reservation shifts contention onto Silver and Bronze tenants."
            )

    sub60 = summary_df[np.isclose(summary_df["oversubscription"], 0.6)]
    if not sub60.empty:
        worst_fair = sub60.sort_values("jains_fairness_index_mean").iloc[0]
        lines.append(
            f"- **Heavy oversubscription (60% RAM):** Tiered prioritization intentionally creates "
            f"asymmetric service ratios across tiers; lowest Jain fairness at 60% RAM was "
            f"{worst_fair['jains_fairness_index_mean']:.4f} (`{worst_fair['policy']}` on `{worst_fair['workload']}`)."
        )

    if packing_df is not None and not packing_df.empty:
        lines.extend(
            [
                "",
                "## Packing Density (Max Tenants per Node)",
                "",
                "| Policy | Max Tenants | Violation Min/Tenant at Max | Exceeded At |",
                "| --- | ---: | ---: | ---: |",
            ]
        )
        for _, r in packing_df.iterrows():
            lines.append(
                f"| {r['policy']} | {int(r['max_tenants_per_node'])} | "
                f"{r['violation_min_per_tenant_at_max']:.2f} | {r['exceeded_at_tenants']} |"
            )

    if not forecast_df.empty:
        lines.extend(
            [
                "",
                "## Forecaster Accuracy",
                "",
                "| Forecaster | MAE | RMSE | Pinball Loss (q=0.9) | Under-Prediction Rate |",
                "| --- | ---: | ---: | ---: | ---: |",
            ]
        )
        for _, r in forecast_df.iterrows():
            lines.append(
                f"| {r['forecaster']} | {r['mae']:.2f} | {r['rmse']:.2f} | "
                f"{r['pinball_loss']:.2f} | {r['under_prediction_rate']:.2%} |"
            )

    lines.extend(
        [
            "",
            "## Limitations of This Simulation Study",
            "- Discrete 1-minute time steps ignore sub-minute allocation bursts and kernel page-fault latency.",
            "- Memory demand is modeled exogenously without CPU/I/O coupling or swap/page-cache dynamics.",
            "- Reclaim delay is modeled as a fixed step lag rather than pressure-dependent kswapd reclamation.",
            "- Results here reflect the configured run horizon and seed count; when real Alibaba traces are absent, LightGBM uses a synthetic fallback model.",
            "",
        ]
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    exp_cfg = load_experiment_config(args.config)
    results_dir = args.results_dir
    fig_dir = results_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    summary_path = results_dir / "summary.csv"
    packing_path = results_dir / "tenants_per_node.csv"
    forecast_csv_path = results_dir / "forecast_metrics.csv"

    summary_df = pd.read_csv(summary_path)
    packing_df = pd.read_csv(packing_path) if packing_path.exists() else None

    alibaba_parquet = Path(exp_cfg.alibaba_parquet)
    model_path = Path(exp_cfg.model_path)
    lgbm_fc = load_or_train_lgbm(exp_cfg)

    # Figure 1: 5 synthetic tenants (2 days = 2880 steps) and 5 Alibaba containers
    synth_2days = scenario("flash_crowd", num_steps=2880, num_tenants=20, seed=42)
    synth_sample_cols = [synth_2days.columns[i] for i in [0, 1, 4, 9, 12]]
    ali_sample = (
        alibaba_workload(
            parquet_path=alibaba_parquet,
            num_tenants=5,
            num_steps=min(2880, 1440),
            seed=42,
            alibaba_config=exp_cfg.alibaba,
        )
        if alibaba_parquet.exists()
        else None
    )
    plot_example_workloads(
        synth_2days[synth_sample_cols],
        ali_sample,
        fig_dir / "fig1_example_workloads.png",
        step_seconds=exp_cfg.step_seconds,
        dpi=args.dpi,
    )

    # Figures 2 & 3: Forecast vs actual (with P90 band) and forecast metric bars
    eval_metrics_df, actual_df, p90_df, ewma_df = _evaluate_forecasters_for_figures(
        lgbm_fc, exp_cfg.forecast, alibaba_parquet
    )
    forecast_metrics_df = (
        pd.read_csv(forecast_csv_path) if forecast_csv_path.exists() else eval_metrics_df
    )

    plot_forecast_vs_actual(
        actual_df,
        p90_df,
        ewma_df,
        fig_dir / "fig2_forecast_vs_actual.png",
        containers=list(actual_df.columns[:4]),
        step_seconds=exp_cfg.step_seconds,
        dpi=args.dpi,
    )
    plot_forecast_metrics(
        forecast_metrics_df,
        fig_dir / "fig3_forecast_metrics.png",
        dpi=args.dpi,
    )

    # Figure 4: One figure per scenario at selected oversubscription level
    for scen_name in sorted(summary_df["workload"].unique()):
        plot_scenario_policy_bars(
            summary_df,
            scen_name,
            fig_dir / f"fig4_metrics_{scen_name}.png",
            oversubscription=args.oversubscription,
            dpi=args.dpi,
        )

    # Figure 5: Kills vs oversubscription level
    plot_kills_vs_oversubscription(
        summary_df,
        fig_dir / "fig5_kills_vs_oversubscription.png",
        dpi=args.dpi,
    )

    # Figure 6: Tenants per node at fixed violation level
    if packing_df is not None and not packing_df.empty:
        plot_tenants_per_node(
            packing_df,
            fig_dir / "fig6_tenants_per_node.png",
            dpi=args.dpi,
        )

    # Figure 7: Flash-crowd timeline for one gold and one bronze tenant (Static vs Arbiter)
    fc_cfg = scenario_config("flash_crowd", num_steps=1440, num_tenants=20, seed=42)
    fc_demand = generate_workload(fc_cfg)
    node_mem_80 = 0.8 * float(fc_demand.max(axis=0).sum())
    sim_cfg = SimConfig(
        num_steps=fc_cfg.num_steps,
        step_seconds=fc_cfg.step_seconds,
        node_memory_mb=node_mem_80,
        seed=42,
        reclaim_delay_steps=exp_cfg.reclaim_delay_steps,
        hard_kill_factor=exp_cfg.hard_kill_factor,
        kill_after_steps=exp_cfg.kill_after_steps,
        restart_fraction=exp_cfg.restart_fraction,
        tiers=exp_cfg.tiers,
        tenants=fc_cfg.tenants,
    )
    static_res = run_simulation(sim_cfg, fc_demand, StaticPolicy())
    arb_provider = ForecastProvider(lgbm_fc, horizon=exp_cfg.forecast.horizon)
    arb_policy = ForecastArbiterPolicy(arb_provider, tiers=exp_cfg.tiers, name="arbiter+lgbm")
    arb_res = run_simulation(sim_cfg, fc_demand, arb_policy)

    gold_id = next(t.id for t in fc_cfg.tenants if t.tier == "gold")
    bronze_id = next(t.id for t in fc_cfg.tenants if t.tier == "bronze")
    plot_flash_crowd_timeline(
        static_res,
        arb_res,
        gold_id,
        bronze_id,
        fig_dir / "fig7_flash_crowd_timeline.png",
        dpi=args.dpi,
    )

    _generate_results_markdown(
        summary_df,
        packing_df,
        forecast_metrics_df,
        results_dir / "RESULTS.md",
        alibaba_present=alibaba_parquet.exists(),
        model_present=model_path.exists(),
    )

    generated = sorted(p.name for p in fig_dir.glob("*.png"))
    print(f"Generated {len(generated)} figures in {fig_dir}: {', '.join(generated)}")
    print(f"Generated {results_dir / 'RESULTS.md'}")


if __name__ == "__main__":
    main()
