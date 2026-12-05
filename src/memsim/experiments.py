"""Experiment runners and benchmark suites across policies, seeds, and capacities."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, field
import math
import os
from pathlib import Path
from typing import Any
import warnings

import numpy as np
import pandas as pd
import yaml

from memsim.config import (
    AlibabaDataConfig,
    ForecastConfig,
    SimConfig,
    TierConfig,
    TierName,
    _parse_alibaba,
    _parse_forecast,
    _parse_tiers,
    default_tiers,
)
from memsim.forecasting import (
    EWMAForecaster,
    Forecaster,
    ForecastProvider,
    LastValueForecaster,
    LGBMQuantileForecaster,
    SeasonalNaiveForecaster,
)
from memsim.metrics import compute_metrics
from memsim.node import run_simulation
from memsim.policies import (
    ForecastArbiterPolicy,
    PercentilePolicy,
    Policy,
    ReactiveThresholdPolicy,
    StaticPolicy,
)
from memsim.workloads import (
    alibaba_workload_and_config,
    generate_workload,
    scenario_config,
)

ALL_POLICIES: tuple[str, ...] = (
    "static",
    "reactive",
    "percentile",
    "arbiter+lastvalue",
    "arbiter+ewma",
    "arbiter+seasonal",
    "arbiter+lgbm",
)


@dataclass(frozen=True)
class PackingConfig:
    """Settings for the max-tenants-per-node packing benchmark."""

    scenario: str = "flash_crowd"
    node_memory_mb: float = 12288.0
    violation_threshold_minutes_per_tenant: float = 15.0
    min_tenants: int = 6
    max_tenants: int = 36
    step_tenants: int = 2
    num_steps: int = 1440
    num_seeds: int = 3


@dataclass(frozen=True)
class ExperimentConfig:
    """Configuration for the multi-policy, multi-workload experiment grid."""

    num_steps: int = 10080
    step_seconds: int = 60
    num_tenants: int = 20
    num_seeds: int = 20
    base_seed: int = 42
    reclaim_delay_steps: int = 2
    hard_kill_factor: float = 1.2
    kill_after_steps: int = 3
    restart_fraction: float = 0.25
    quick_num_steps: int = 1440
    quick_num_seeds: int = 3

    policies: tuple[str, ...] = ALL_POLICIES
    workloads: tuple[str, ...] = (
        "steady",
        "flash_crowd",
        "leaking_tenant",
        "correlated_spikes",
        "drift",
        "alibaba",
    )
    oversubscription_levels: tuple[float, ...] = (1.0, 0.8, 0.6)

    model_path: str = "models/lgbm_p90.joblib"
    alibaba_parquet: str = "data/processed/alibaba_mem.parquet"
    output_dir: str = "results"

    tiers: dict[TierName, TierConfig] = field(default_factory=default_tiers)
    policy_params: dict[str, dict[str, Any]] = field(default_factory=dict)
    forecast: ForecastConfig = field(default_factory=ForecastConfig)
    alibaba: AlibabaDataConfig = field(default_factory=AlibabaDataConfig)
    packing: PackingConfig = field(default_factory=PackingConfig)

    def seeds_for(self, *, quick: bool = False) -> list[int]:
        count = self.quick_num_seeds if quick else self.num_seeds
        return [self.base_seed + i for i in range(count)]

    def steps_for(self, *, quick: bool = False) -> int:
        return self.quick_num_steps if quick else self.num_steps


def load_experiment_config(path: str | Path) -> ExperimentConfig:
    """Load an :class:`ExperimentConfig` from a YAML file."""
    cfg_path = Path(path)
    with cfg_path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"Expected YAML mapping in {cfg_path}")

    packing_raw = dict(raw.get("packing", {}) or {})
    packing = PackingConfig(**packing_raw)

    policy_params = {
        str(k): dict(v or {}) for k, v in dict(raw.get("policy_params", {}) or {}).items()
    }

    return ExperimentConfig(
        num_steps=int(raw.get("num_steps", 10080)),
        step_seconds=int(raw.get("step_seconds", 60)),
        num_tenants=int(raw.get("num_tenants", 20)),
        num_seeds=int(raw.get("num_seeds", 20)),
        base_seed=int(raw.get("base_seed", 42)),
        reclaim_delay_steps=int(raw.get("reclaim_delay_steps", 2)),
        hard_kill_factor=float(raw.get("hard_kill_factor", 1.2)),
        kill_after_steps=int(raw.get("kill_after_steps", 3)),
        restart_fraction=float(raw.get("restart_fraction", 0.25)),
        quick_num_steps=int(raw.get("quick_num_steps", 1440)),
        quick_num_seeds=int(raw.get("quick_num_seeds", 3)),
        policies=tuple(str(p) for p in raw.get("policies", ALL_POLICIES)),
        workloads=tuple(str(w) for w in raw.get("workloads", ExperimentConfig.workloads)),
        oversubscription_levels=tuple(
            float(x) for x in raw.get("oversubscription_levels", (1.0, 0.8, 0.6))
        ),
        model_path=str(raw.get("model_path", "models/lgbm_p90.joblib")),
        alibaba_parquet=str(raw.get("alibaba_parquet", "data/processed/alibaba_mem.parquet")),
        output_dir=str(raw.get("output_dir", "results")),
        tiers=_parse_tiers(raw.get("tiers")),
        policy_params=policy_params,
        forecast=_parse_forecast(raw.get("forecast")),
        alibaba=_parse_alibaba(raw.get("alibaba")),
        packing=packing,
    )


def load_or_train_lgbm(exp_cfg: ExperimentConfig) -> LGBMQuantileForecaster:
    """Load the trained LightGBM model or train a disjoint synthetic fallback."""
    model_path = Path(exp_cfg.model_path)
    if model_path.exists():
        fc = LGBMQuantileForecaster.load(model_path)
    else:
        warnings.warn(
            f"Trained LightGBM model not found at {model_path}; training fallback "
            "LGBMQuantileForecaster on disjoint synthetic data (seed=9999).",
            stacklevel=2,
        )
        train_cfg = scenario_config(
            "flash_crowd",
            num_steps=1440,
            step_seconds=exp_cfg.step_seconds,
            num_tenants=10,
            seed=9999,
        )
        train_df = generate_workload(train_cfg)
        fc = LGBMQuantileForecaster(
            horizon=exp_cfg.forecast.horizon,
            quantile=exp_cfg.forecast.quantile,
            step_seconds=exp_cfg.forecast.step_seconds,
            n_estimators=80,
            normalize=exp_cfg.forecast.normalize,
            norm_window=exp_cfg.forecast.norm_window,
            seed=9999,
        )
        fc.fit(train_df)

    # Avoid thread oversubscription when running inside ProcessPoolExecutor workers.
    if fc.model is not None:
        fc.model.set_params(n_jobs=1)
    return fc


def build_policy(
    policy_name: str,
    exp_cfg: ExperimentConfig,
    lgbm_forecaster: LGBMQuantileForecaster | None = None,
) -> Policy:
    """Instantiate a simulation policy by its experiment grid name."""
    params = exp_cfg.policy_params
    fcfg = exp_cfg.forecast

    if policy_name == "static":
        sp = params.get("static", {})
        return StaticPolicy(
            fixed_limits=sp.get("fixed_limits"),
            default_limit_mb=sp.get("default_limit_mb"),
            headroom_fraction=sp.get("headroom_fraction"),
            name="static",
        )
    if policy_name == "reactive":
        rp = params.get("reactive", {})
        return ReactiveThresholdPolicy(
            upper_threshold=float(rp.get("upper_threshold", 0.90)),
            lower_threshold=float(rp.get("lower_threshold", 0.50)),
            step_up=float(rp.get("step_up", 0.20)),
            step_down=float(rp.get("step_down", 0.10)),
            lower_steps=int(rp.get("lower_steps", 5)),
            min_limit_mb=float(rp.get("min_limit_mb", 16.0)),
            name="reactive",
        )
    if policy_name == "percentile":
        pp = params.get("percentile", {})
        return PercentilePolicy(
            window=int(pp.get("window", 60)),
            percentile=float(pp.get("percentile", 95.0)),
            margin=float(pp.get("margin", 0.15)),
            min_limit_mb=float(pp.get("min_limit_mb", 16.0)),
            name="percentile",
        )

    forecaster_map: dict[str, Forecaster] = {
        "arbiter+lastvalue": LastValueForecaster(),
        "arbiter+ewma": EWMAForecaster.from_config(fcfg),
        "arbiter+seasonal": SeasonalNaiveForecaster.from_config(fcfg),
    }
    if policy_name == "arbiter+lgbm":
        if lgbm_forecaster is None:
            raise ValueError("lgbm_forecaster is required for policy 'arbiter+lgbm'")
        forecaster: Forecaster = lgbm_forecaster
    elif policy_name in forecaster_map:
        forecaster = forecaster_map[policy_name]
    else:
        raise ValueError(f"Unknown policy name {policy_name!r}")

    ap = params.get("arbiter", {})
    provider = ForecastProvider(
        forecaster,
        horizon=fcfg.horizon,
        normalize=False,
        norm_window=fcfg.norm_window,
    )
    return ForecastArbiterPolicy(
        provider,
        tiers=exp_cfg.tiers,
        margin=float(ap.get("margin", 0.10)),
        safety_reserve_fraction=float(ap.get("safety_reserve_fraction", 0.03)),
        hysteresis_pct=float(ap.get("hysteresis_pct", 0.05)),
        max_decrease_fraction=float(ap.get("max_decrease_fraction", 0.25)),
        min_limit_mb=float(ap.get("min_limit_mb", 16.0)),
        log_decisions=False,
        name=policy_name,
    )


def _generate_workload_for_task(
    workload_name: str,
    seed: int,
    num_steps: int,
    exp_cfg: ExperimentConfig,
) -> tuple[SimConfig, pd.DataFrame]:
    if workload_name == "alibaba":
        base_cfg, demand = alibaba_workload_and_config(
            parquet_path=exp_cfg.alibaba_parquet,
            num_tenants=exp_cfg.num_tenants,
            num_steps=num_steps,
            seed=seed,
            alibaba_config=exp_cfg.alibaba,
        )
    else:
        base_cfg = scenario_config(
            workload_name,
            num_steps=num_steps,
            step_seconds=exp_cfg.step_seconds,
            seed=seed,
            num_tenants=exp_cfg.num_tenants,
        )
        demand = generate_workload(base_cfg)

    sim_cfg = SimConfig(
        num_steps=len(demand),
        step_seconds=exp_cfg.step_seconds,
        node_memory_mb=base_cfg.node_memory_mb,
        seed=seed,
        reclaim_delay_steps=exp_cfg.reclaim_delay_steps,
        hard_kill_factor=exp_cfg.hard_kill_factor,
        kill_after_steps=exp_cfg.kill_after_steps,
        restart_fraction=exp_cfg.restart_fraction,
        tiers=exp_cfg.tiers,
        tenants=base_cfg.tenants,
        alibaba=exp_cfg.alibaba,
        forecast=exp_cfg.forecast,
    )
    return sim_cfg, demand


def _run_grid_task(
    task: tuple[str, int, int, ExperimentConfig, LGBMQuantileForecaster | None],
) -> list[dict[str, float | int | str]]:
    """Worker function: run all oversubscription levels and policies for one (workload, seed)."""
    workload_name, seed, num_steps, exp_cfg, lgbm_fc = task
    base_cfg, demand = _generate_workload_for_task(
        workload_name, seed, num_steps, exp_cfg
    )
    sum_peak_demand = float(demand.max(axis=0).sum())

    rows: list[dict[str, float | int | str]] = []
    for oversub in exp_cfg.oversubscription_levels:
        node_mem = max(1.0, float(oversub) * sum_peak_demand)
        cfg = SimConfig(
            num_steps=base_cfg.num_steps,
            step_seconds=base_cfg.step_seconds,
            node_memory_mb=node_mem,
            seed=seed,
            reclaim_delay_steps=base_cfg.reclaim_delay_steps,
            hard_kill_factor=base_cfg.hard_kill_factor,
            kill_after_steps=base_cfg.kill_after_steps,
            restart_fraction=base_cfg.restart_fraction,
            tiers=base_cfg.tiers,
            tenants=base_cfg.tenants,
            alibaba=base_cfg.alibaba,
            forecast=base_cfg.forecast,
        )
        for policy_name in exp_cfg.policies:
            policy = build_policy(policy_name, exp_cfg, lgbm_forecaster=lgbm_fc)
            result = run_simulation(cfg, demand, policy)
            m = compute_metrics(result)
            rows.append(
                {
                    "workload": workload_name,
                    "oversubscription": float(oversub),
                    "seed": seed,
                    "node_memory_mb": node_mem,
                    "sum_peak_demand_mb": sum_peak_demand,
                    **m,
                }
            )
    return rows


def summarize_experiments(experiments_df: pd.DataFrame) -> pd.DataFrame:
    """Compute mean and 95% CI across seeds per (workload, oversubscription, policy)."""
    if experiments_df.empty:
        return pd.DataFrame()

    group_cols = ["workload", "oversubscription", "policy"]
    excluded = set(group_cols) | {"seed"}
    metric_cols = [
        col
        for col in experiments_df.columns
        if col not in excluded and pd.api.types.is_numeric_dtype(experiments_df[col])
    ]

    from scipy import stats

    summary_rows: list[dict[str, Any]] = []
    for key, group in experiments_df.groupby(group_cols, sort=True):
        workload, oversub, policy = key  # type: ignore[misc]
        n = len(group)
        row: dict[str, Any] = {
            "workload": workload,
            "oversubscription": oversub,
            "policy": policy,
            "n_seeds": n,
        }
        t_crit = float(stats.t.ppf(0.975, df=n - 1)) if n > 1 else 0.0
        for col in metric_cols:
            vals = group[col].to_numpy(dtype=np.float64)
            mean_val = float(np.mean(vals))
            if n > 1:
                std_val = float(np.std(vals, ddof=1))
                ci95 = t_crit * (std_val / math.sqrt(n))
            else:
                ci95 = 0.0
            row[f"{col}_mean"] = mean_val
            row[f"{col}_ci95"] = ci95
        summary_rows.append(row)

    return pd.DataFrame(summary_rows)


def _run_packing_point(
    task: tuple[int, int, str, int, float, ExperimentConfig, LGBMQuantileForecaster | None],
) -> list[dict[str, float | int | str]]:
    n_tenants, seed, scen_name, num_steps, node_memory_mb, exp_cfg, lgbm_fc = task
    base_cfg = scenario_config(
        scen_name,
        num_steps=num_steps,
        step_seconds=exp_cfg.step_seconds,
        node_memory_mb=node_memory_mb,
        seed=seed,
        num_tenants=n_tenants,
    )
    cfg = SimConfig(
        num_steps=base_cfg.num_steps,
        step_seconds=base_cfg.step_seconds,
        node_memory_mb=node_memory_mb,
        seed=seed,
        reclaim_delay_steps=exp_cfg.reclaim_delay_steps,
        hard_kill_factor=exp_cfg.hard_kill_factor,
        kill_after_steps=exp_cfg.kill_after_steps,
        restart_fraction=exp_cfg.restart_fraction,
        tiers=exp_cfg.tiers,
        tenants=base_cfg.tenants,
        alibaba=exp_cfg.alibaba,
        forecast=exp_cfg.forecast,
    )
    demand = generate_workload(cfg)

    rows: list[dict[str, float | int | str]] = []
    for policy_name in exp_cfg.policies:
        policy = build_policy(policy_name, exp_cfg, lgbm_forecaster=lgbm_fc)
        res = run_simulation(cfg, demand, policy)
        m = compute_metrics(res)
        viol_per_tenant = float(m["total_sla_violation_minutes"]) / float(n_tenants)
        rows.append(
            {
                "policy": policy_name,
                "num_tenants": n_tenants,
                "seed": seed,
                "sla_violation_minutes_per_tenant": viol_per_tenant,
            }
        )
    return rows


def _resolve_workers(workers: int | None) -> int:
    if workers is not None:
        return max(1, int(workers))
    # Cap default spawned workers on Windows to avoid heavy DLL virtual-memory spikes.
    return max(1, min(4, os.cpu_count() or 1))


def compute_max_tenants_per_node(
    exp_cfg: ExperimentConfig,
    *,
    lgbm_forecaster: LGBMQuantileForecaster | None = None,
    quick: bool = False,
    workers: int | None = 1,
) -> pd.DataFrame:
    """Increase tenant count until SLA-violation minutes per tenant exceed threshold."""
    p = exp_cfg.packing
    num_steps = min(p.num_steps, exp_cfg.quick_num_steps) if quick else p.num_steps
    num_seeds = min(p.num_seeds, exp_cfg.quick_num_seeds) if quick else p.num_seeds
    seeds = [exp_cfg.base_seed + i for i in range(num_seeds)]

    lgbm_fc = lgbm_forecaster
    if "arbiter+lgbm" in exp_cfg.policies and lgbm_fc is None:
        lgbm_fc = load_or_train_lgbm(exp_cfg)

    tenant_counts = list(range(p.min_tenants, p.max_tenants + 1, p.step_tenants))
    active_policies = set(exp_cfg.policies)
    max_tenants: dict[str, int] = {pol: 0 for pol in exp_cfg.policies}
    violation_at_max: dict[str, float] = {pol: float("nan") for pol in exp_cfg.policies}
    exceeded_at: dict[str, int | None] = {pol: None for pol in exp_cfg.policies}

    for n_tenants in tenant_counts:
        if not active_policies:
            break

        # Build reduced config containing only still-active policies
        step_cfg = ExperimentConfig(
            **{
                **exp_cfg.__dict__,
                "policies": tuple(sorted(active_policies)),
            }
        )
        tasks = [
            (
                n_tenants,
                seed,
                p.scenario,
                num_steps,
                p.node_memory_mb,
                step_cfg,
                lgbm_fc,
            )
            for seed in seeds
        ]

        all_rows: list[dict[str, float | int | str]] = []
        eff_workers = _resolve_workers(workers)
        if eff_workers == 1 or len(tasks) <= 1:
            for t in tasks:
                all_rows.extend(_run_packing_point(t))
        else:
            with ProcessPoolExecutor(max_workers=eff_workers) as pool:
                for chunk in pool.map(_run_packing_point, tasks):
                    all_rows.extend(chunk)

        step_df = pd.DataFrame(all_rows)
        mean_by_policy = step_df.groupby("policy")["sla_violation_minutes_per_tenant"].mean()

        for pol in list(active_policies):
            mean_viol = float(mean_by_policy[pol])
            if mean_viol <= p.violation_threshold_minutes_per_tenant:
                max_tenants[pol] = n_tenants
                violation_at_max[pol] = mean_viol
            else:
                exceeded_at[pol] = n_tenants
                active_policies.remove(pol)

    return pd.DataFrame(
        [
            {
                "policy": pol,
                "scenario": p.scenario,
                "node_memory_mb": p.node_memory_mb,
                "threshold_min_per_tenant": p.violation_threshold_minutes_per_tenant,
                "max_tenants_per_node": max_tenants[pol],
                "violation_min_per_tenant_at_max": violation_at_max[pol],
                "exceeded_at_tenants": exceeded_at[pol],
            }
            for pol in exp_cfg.policies
        ]
    )


def run_experiments(
    exp_cfg: ExperimentConfig,
    *,
    quick: bool = False,
    workers: int | None = None,
    output_dir: str | Path | None = None,
    run_packing: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame | None]:
    """Execute the full experiment grid in parallel, summarize CIs, and save CSVs."""
    out_dir = Path(output_dir) if output_dir is not None else Path(exp_cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    exp_csv = out_dir / "experiments.csv"
    summary_csv = out_dir / "summary.csv"
    packing_csv = out_dir / "tenants_per_node.csv"

    if exp_csv.exists():
        exp_csv.unlink()

    workloads: list[str] = []
    for w in exp_cfg.workloads:
        if w == "alibaba" and not Path(exp_cfg.alibaba_parquet).exists():
            warnings.warn(
                f"Skipping 'alibaba' workload ({exp_cfg.alibaba_parquet} not found; "
                "see scripts/download_alibaba.md).",
                stacklevel=2,
            )
            continue
        workloads.append(w)

    if not workloads:
        raise RuntimeError("No runnable workloads found in ExperimentConfig")

    lgbm_fc = (
        load_or_train_lgbm(exp_cfg) if "arbiter+lgbm" in exp_cfg.policies else None
    )

    seeds = exp_cfg.seeds_for(quick=quick)
    num_steps = exp_cfg.steps_for(quick=quick)
    tasks = [
        (workload, seed, num_steps, exp_cfg, lgbm_fc)
        for workload in workloads
        for seed in seeds
    ]

    all_rows: list[dict[str, float | int | str]] = []
    wrote_header = False

    def _record_chunk(rows: list[dict[str, float | int | str]]) -> None:
        nonlocal wrote_header
        if not rows:
            return
        all_rows.extend(rows)
        chunk_df = pd.DataFrame(rows)
        chunk_df.to_csv(exp_csv, mode="a", header=not wrote_header, index=False)
        wrote_header = True

    eff_workers = _resolve_workers(workers)
    if eff_workers == 1 or len(tasks) <= 1:
        for task in tasks:
            _record_chunk(_run_grid_task(task))
    else:
        with ProcessPoolExecutor(max_workers=eff_workers) as pool:
            futures = [pool.submit(_run_grid_task, task) for task in tasks]
            for fut in as_completed(futures):
                _record_chunk(fut.result())

    experiments_df = pd.DataFrame(all_rows)
    summary_df = summarize_experiments(experiments_df)
    summary_df.to_csv(summary_csv, index=False)

    packing_df: pd.DataFrame | None = None
    if run_packing:
        packing_df = compute_max_tenants_per_node(
            exp_cfg, lgbm_forecaster=lgbm_fc, quick=quick, workers=workers
        )
        packing_df.to_csv(packing_csv, index=False)

    return experiments_df, summary_df, packing_df
