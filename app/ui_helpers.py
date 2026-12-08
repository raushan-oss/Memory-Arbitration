"""Shared Streamlit helpers, caching wrappers, and sidebar controls (no sim logic)."""

from __future__ import annotations

from dataclasses import dataclass
import inspect
from pathlib import Path
import sys
from typing import Any

import pandas as pd
from pandas.util import hash_pandas_object
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from memsim.config import SimConfig, TierName  # noqa: E402
from theme import inject_app_css  # noqa: E402
from memsim.forecasting import (  # noqa: E402
    FORECASTER_REGISTRY,
    LGBMQuantileForecaster,
    create_forecaster,
    evaluate_forecaster_series,
)
from memsim.metrics import compute_forecast_metrics, compute_metrics  # noqa: E402
from memsim.node import SimResult, run_simulation  # noqa: E402
from memsim.policies import POLICY_REGISTRY, create_policy  # noqa: E402
from memsim.workloads import (  # noqa: E402
    SCENARIO_NAMES,
    WORKLOAD_SOURCE_REGISTRY,
    TenantEvents,
    alibaba_workload_and_config,
    generate_workload_with_events,
    scenario_config,
)

ALIBABA_PARQUET_PATH = ROOT / "data" / "processed" / "alibaba_mem.parquet"
LGBM_MODEL_PATH = ROOT / "models" / "lgbm_p90.joblib"
RESULTS_DIR = ROOT / "results"


@dataclass(frozen=True)
class SidebarParams:
    """User-selected configuration from the shared sidebar."""

    source: str
    scenario: str
    num_tenants: int
    node_memory_pct: int
    tier_ratios: dict[TierName, float]
    seed: int
    duration_hours: int
    policy_name: str
    forecaster_name: str | None


@st.cache_resource
def load_cached_lgbm(model_path: str) -> LGBMQuantileForecaster | None:
    """Load trained LightGBM model once across sessions (returns None if missing)."""
    path = Path(model_path)
    if not path.exists():
        return None
    model = LGBMQuantileForecaster.load(path)
    if model.model is not None:
        model.model.set_params(n_jobs=1)
    return model


@st.cache_data
def load_cached_workload(
    source: str,
    scenario_name: str,
    num_tenants: int,
    node_memory_pct: int,
    gold_pct: int,
    silver_pct: int,
    bronze_pct: int,
    seed: int,
    duration_hours: int,
) -> tuple[SimConfig, pd.DataFrame]:
    """Generate or load a short simulation workload and scale node memory."""
    num_steps = duration_hours * 60
    ratios: dict[TierName, float] = {
        "gold": gold_pct / 100.0,
        "silver": silver_pct / 100.0,
        "bronze": bronze_pct / 100.0,
    }

    factory = WORKLOAD_SOURCE_REGISTRY[source]
    if source == "synthetic":
        base_cfg, demand_df = factory(
            scenario_name=scenario_name,
            num_steps=num_steps,
            num_tenants=num_tenants,
            seed=seed,
            tier_ratios=ratios,
        )
    else:
        base_cfg, demand_df = factory(
            parquet_path=ALIBABA_PARQUET_PATH,
            num_tenants=num_tenants,
            num_steps=num_steps,
            tier_ratios=ratios,
            seed=seed,
        )

    sum_peak = float(demand_df.max(axis=0).sum())
    node_mem_mb = max(100.0, (node_memory_pct / 100.0) * sum_peak)
    cfg = SimConfig(
        num_steps=base_cfg.num_steps,
        step_seconds=base_cfg.step_seconds,
        node_memory_mb=node_mem_mb,
        seed=base_cfg.seed,
        reclaim_delay_steps=base_cfg.reclaim_delay_steps,
        hard_kill_factor=base_cfg.hard_kill_factor,
        kill_after_steps=base_cfg.kill_after_steps,
        restart_fraction=base_cfg.restart_fraction,
        tiers=base_cfg.tiers,
        tenants=base_cfg.tenants,
        alibaba=base_cfg.alibaba,
        forecast=base_cfg.forecast,
    )
    return cfg, demand_df


def _hash_dataframe(df: pd.DataFrame) -> bytes:
    """Stable byte digest for DataFrames across pandas 2.x and 3.x."""
    cols = "|".join(map(str, df.columns)).encode("utf-8")
    return cols + b":" + hash_pandas_object(df, index=True).to_numpy().tobytes()


def _hash_series(series: pd.Series) -> bytes:
    """Stable byte digest for Series across pandas 2.x and 3.x."""
    name = str(series.name).encode("utf-8")
    return name + b":" + hash_pandas_object(series, index=True).to_numpy().tobytes()


def _hash_sim_result(res: SimResult) -> bytes:
    """Stable byte digest for SimResult instances cached for CSV export."""
    return (
        res.policy_name.encode("utf-8")
        + _hash_dataframe(res.demand)
        + _hash_dataframe(res.usage)
        + _hash_dataframe(res.killed)
    )


CACHE_HASH_FUNCS: dict[Any, Any] = {
    pd.DataFrame: _hash_dataframe,
    pd.Series: _hash_series,
    SimResult: _hash_sim_result,
}


@st.cache_data(hash_funcs=CACHE_HASH_FUNCS)
def run_cached_simulation(
    cfg: SimConfig,
    demand_df: pd.DataFrame,
    policy_name: str,
    forecaster_name: str | None,
) -> tuple[SimResult, dict[str, Any]]:
    """Run one short simulation and return (SimResult, metrics_dict)."""
    result, metrics, _ = run_cached_simulation_with_forecasts(
        cfg=cfg,
        demand_df=demand_df,
        policy_name=policy_name,
        forecaster_name=forecaster_name,
    )
    return result, metrics


@st.cache_data(hash_funcs=CACHE_HASH_FUNCS)
def run_cached_simulation_with_forecasts(
    cfg: SimConfig,
    demand_df: pd.DataFrame,
    policy_name: str,
    forecaster_name: str | None,
) -> tuple[SimResult, dict[str, Any], pd.DataFrame | None]:
    """Run one short simulation and return ``(SimResult, metrics, forecast_df)``."""
    forecaster = None
    if policy_name == "forecast_arbiter":
        chosen_fc = forecaster_name or "ewma"
        if chosen_fc == "lgbm_p90":
            forecaster = load_cached_lgbm(str(LGBM_MODEL_PATH))
            if forecaster is None:
                raise FileNotFoundError(
                    f"Model file not found at {LGBM_MODEL_PATH}"
                )
        else:
            forecaster = create_forecaster(chosen_fc)

    policy = create_policy(
        policy_name,
        forecaster=forecaster,
        tiers=cfg.tiers,
        horizon=cfg.forecast.horizon,
    )
    result = run_simulation(cfg, demand_df, policy)
    metrics = compute_metrics(result)

    forecast_df: pd.DataFrame | None = None
    if hasattr(policy, "decision_dataframe"):
        dec_df = policy.decision_dataframe()
        if not dec_df.empty and "forecast_mb" in dec_df.columns:
            forecast_df = dec_df.pivot(
                index="step", columns="tenant_id", values="forecast_mb"
            ).reindex(index=result.demand.index, columns=result.demand.columns)

    return result, metrics, forecast_df


@st.cache_data
def load_cached_csv(path_str: str) -> pd.DataFrame | None:
    """Read a precomputed CSV file if it exists."""
    path = Path(path_str)
    if not path.exists():
        return None
    return pd.read_csv(path)


@st.cache_data
def load_cached_synthetic_with_events(
    scenario_name: str,
    num_tenants: int,
    gold_pct: int,
    silver_pct: int,
    bronze_pct: int,
    seed: int,
    duration_hours: int,
) -> tuple[SimConfig, pd.DataFrame, dict[str, TenantEvents]]:
    """Generate a synthetic workload along with cron/flash/leak event metadata."""
    ratios: dict[TierName, float] = {
        "gold": gold_pct / 100.0,
        "silver": silver_pct / 100.0,
        "bronze": bronze_pct / 100.0,
    }
    cfg = scenario_config(
        scenario_name,
        num_steps=duration_hours * 60,
        num_tenants=num_tenants,
        seed=seed,
        tier_ratios=ratios,
    )
    df, events = generate_workload_with_events(cfg)
    return cfg, df, events


@st.cache_data
def load_cached_alibaba_test_containers(
    num_tenants: int,
    seed: int,
    duration_hours: int,
) -> tuple[SimConfig, pd.DataFrame] | None:
    """Load test-split Alibaba containers scaled to MB (returns None if missing)."""
    if not ALIBABA_PARQUET_PATH.exists():
        return None
    return alibaba_workload_and_config(
        parquet_path=ALIBABA_PARQUET_PATH,
        num_tenants=num_tenants,
        num_steps=duration_hours * 60,
        seed=seed,
    )


@st.cache_data(hash_funcs=CACHE_HASH_FUNCS)
def evaluate_cached_forecaster(
    series: pd.Series,
    forecaster_name: str,
    horizon: int,
    quantile: float,
) -> tuple[pd.Series, pd.Series, dict[str, float]]:
    """Evaluate a registry forecaster on one tenant series (cached)."""
    if forecaster_name == "lgbm_p90":
        fc = load_cached_lgbm(str(LGBM_MODEL_PATH))
        if fc is None:
            raise FileNotFoundError(f"Model file not found at {LGBM_MODEL_PATH}")
    else:
        fc = create_forecaster(forecaster_name)

    actual_peak, pred = evaluate_forecaster_series(fc, series, horizon=horizon)
    metrics = compute_forecast_metrics(
        actual_peak.to_numpy(dtype=float),
        pred.to_numpy(dtype=float),
        quantile=quantile,
    )
    return actual_peak, pred, metrics


@st.cache_data(hash_funcs=CACHE_HASH_FUNCS)
def sim_result_to_csv_bytes(res: SimResult) -> bytes:
    """Serialize a :class:`SimResult` into a tidy per-step, per-tenant CSV."""
    tier_map = {t.id: t.tier for t in res.tenants}
    frames = []
    for tid in res.demand.columns:
        frames.append(
            pd.DataFrame(
                {
                    "step": res.demand.index.to_numpy(),
                    "tenant_id": tid,
                    "tier": tier_map.get(tid, ""),
                    "demand_mb": res.demand[tid].to_numpy(),
                    "limit_mb": res.limit[tid].to_numpy(),
                    "usage_mb": res.usage[tid].to_numpy(),
                    "throttled": res.throttled[tid].to_numpy(),
                    "killed": res.killed[tid].to_numpy(),
                    "unmet_mb": res.unmet_mb[tid].to_numpy(),
                }
            )
        )
    return pd.concat(frames, ignore_index=True).to_csv(index=False).encode("utf-8")


def available_forecasters() -> tuple[list[str], bool]:
    """Return available forecaster registry keys and whether LightGBM model exists."""
    lgbm_ready = load_cached_lgbm(str(LGBM_MODEL_PATH)) is not None
    keys = [
        k for k in FORECASTER_REGISTRY.keys() if (k != "lgbm_p90" or lgbm_ready)
    ]
    return keys, lgbm_ready


_SIDEBAR_DEFAULTS: dict[str, Any] = {
    "source": "synthetic",
    "scenario": "flash_crowd",
    "num_tenants": 20,
    "node_memory_pct": 80,
    "gold_pct": 20,
    "silver_pct": 30,
    "seed": 42,
    "duration_hours": 24,
    "policy_name": "forecast_arbiter",
    "forecaster_name": "ewma",
}


def _current_page_id() -> str:
    """Return a stable identifier for the currently executing Streamlit page."""
    try:
        from streamlit.runtime.scriptrunner_utils.script_run_context import (
            get_script_run_ctx,
        )

        ctx = get_script_run_ctx()
        if ctx is not None and getattr(ctx, "active_script_hash", None):
            return str(ctx.active_script_hash)
    except Exception:
        pass
    for frame in inspect.stack():
        fname = frame.filename
        if fname != __file__ and ("Home.py" in fname or "pages" in fname):
            return Path(fname).name
    return "default"


def _sidebar_store() -> dict[str, Any]:
    """Return persistent non-widget sidebar state preserved across multipage navigation."""
    if "_persisted_sidebar" not in st.session_state:
        st.session_state["_persisted_sidebar"] = dict(_SIDEBAR_DEFAULTS)
    return st.session_state["_persisted_sidebar"]


def _sync_widget_from_store(
    widget_key: str,
    store_key: str,
    valid_options: list[Any] | None = None,
    *,
    force_restore: bool = False,
) -> None:
    store = _sidebar_store()
    if force_restore or widget_key not in st.session_state:
        val = store.get(store_key, _SIDEBAR_DEFAULTS[store_key])
        if valid_options is not None and val not in valid_options:
            val = valid_options[0]
        st.session_state[widget_key] = val
    elif valid_options is not None and st.session_state[widget_key] not in valid_options:
        st.session_state[widget_key] = valid_options[0]


def _on_sb_scenario_change() -> None:
    val = st.session_state.get("sb_scenario")
    if val is not None:
        _sidebar_store()["scenario"] = val
        if "wk_synth_scen" in st.session_state:
            st.session_state["wk_synth_scen"] = val


def _on_sb_policy_change() -> None:
    val = st.session_state.get("sb_policy")
    if val is not None:
        _sidebar_store()["policy_name"] = val
        if "live_policy_select" in st.session_state:
            st.session_state["live_policy_select"] = val


def _on_sb_forecaster_change() -> None:
    val = st.session_state.get("sb_forecaster")
    if val is not None:
        _sidebar_store()["forecaster_name"] = val
        if "live_fc_select" in st.session_state:
            st.session_state["live_fc_select"] = val
        if "fc_model" in st.session_state:
            st.session_state["fc_model"] = val


def render_sidebar() -> SidebarParams:
    """Render shared simulation controls in the Streamlit sidebar."""
    inject_app_css()
    st.sidebar.markdown("### 🧠 MemSim Controls")
    st.sidebar.caption("Shared workload, node, and policy configuration across all pages.")
    store = _sidebar_store()
    page_id = _current_page_id()
    page_changed = st.session_state.get("_active_sidebar_page") != page_id
    st.session_state["_active_sidebar_page"] = page_id
    st.session_state["_sidebar_page_changed"] = page_changed

    alibaba_ready = ALIBABA_PARQUET_PATH.exists()
    available_sources = [
        src for src in WORKLOAD_SOURCE_REGISTRY.keys() if (src != "alibaba" or alibaba_ready)
    ]
    if not alibaba_ready:
        st.sidebar.info(
            "Alibaba replay hidden (`data/processed/alibaba_mem.parquet` not found). "
            "See `scripts/download_alibaba.md`."
        )

    _sync_widget_from_store("sb_source", "source", available_sources, force_restore=page_changed)
    source = st.sidebar.selectbox(
        "Workload source",
        options=available_sources,
        key="sb_source",
        help="Choose between synthetic scenarios and held-out Alibaba Cluster Trace replay.",
    )
    store["source"] = source

    if source == "synthetic":
        scen_options = list(SCENARIO_NAMES)
        _sync_widget_from_store("sb_scenario", "scenario", scen_options, force_restore=page_changed)
        scenario_name = st.sidebar.selectbox(
            "Scenario",
            options=scen_options,
            key="sb_scenario",
            on_change=_on_sb_scenario_change,
            help="Select the synthetic memory demand pattern to generate.",
        )
        store["scenario"] = scenario_name
    else:
        scenario_name = "alibaba"

    _sync_widget_from_store("sb_num_tenants", "num_tenants", force_restore=page_changed)
    num_tenants = st.sidebar.slider(
        "Number of tenants",
        min_value=5,
        max_value=30,
        step=1,
        key="sb_num_tenants",
        help="Number of co-located tenants sharing the host node.",
    )
    store["num_tenants"] = num_tenants

    _sync_widget_from_store("sb_node_pct", "node_memory_pct", force_restore=page_changed)
    node_memory_pct = st.sidebar.slider(
        "Node memory (% of peak demand sum)",
        min_value=60,
        max_value=120,
        step=5,
        key="sb_node_pct",
        help="Host RAM capacity as a percentage of the sum of all tenants' peak demands.",
    )
    store["node_memory_pct"] = node_memory_pct

    st.sidebar.markdown("**Tier Mix (%)**")
    _sync_widget_from_store("sb_gold", "gold_pct", force_restore=page_changed)
    gold_pct = st.sidebar.slider(
        "Gold %",
        min_value=0,
        max_value=80,
        step=5,
        key="sb_gold",
        help="Percentage of tenants assigned to the highest-priority Gold SLA tier.",
    )
    store["gold_pct"] = gold_pct

    max_silver = max(0, 100 - gold_pct)
    if page_changed or "sb_silver" not in st.session_state:
        st.session_state["sb_silver"] = min(int(store.get("silver_pct", 30)), max_silver)
    else:
        st.session_state["sb_silver"] = min(int(st.session_state["sb_silver"]), max_silver)
    silver_pct = st.sidebar.slider(
        "Silver %",
        min_value=0,
        max_value=max_silver,
        step=5,
        key="sb_silver",
        help="Percentage of tenants assigned to the medium-priority Silver SLA tier.",
    )
    store["silver_pct"] = silver_pct

    bronze_pct = max(0, 100 - gold_pct - silver_pct)
    if gold_pct + silver_pct + bronze_pct == 0:
        bronze_pct = 100
    st.sidebar.caption(f"Bronze: {bronze_pct}%")

    _sync_widget_from_store("sb_seed", "seed", force_restore=page_changed)
    seed = int(
        st.sidebar.number_input(
            "Random seed",
            min_value=0,
            max_value=99999,
            step=1,
            key="sb_seed",
            help="Deterministic seed controlling workload noise and random tier assignment.",
        )
    )
    store["seed"] = seed

    max_hours = 24 if source == "alibaba" else 48
    if page_changed or "sb_hours" not in st.session_state:
        st.session_state["sb_hours"] = min(int(store.get("duration_hours", 24)), max_hours)
    else:
        st.session_state["sb_hours"] = min(int(st.session_state["sb_hours"]), max_hours)
    duration_hours = st.sidebar.slider(
        "Simulated duration (hours)",
        min_value=6,
        max_value=max_hours,
        step=6,
        key="sb_hours",
        help="Length of the interactive simulation run in simulated hours (1-minute steps).",
    )
    store["duration_hours"] = duration_hours
    if source == "alibaba":
        st.sidebar.caption("Alibaba test split supports up to 24h (1,728 steps).")

    st.sidebar.divider()
    policy_options = list(POLICY_REGISTRY.keys())
    _sync_widget_from_store("sb_policy", "policy_name", policy_options, force_restore=page_changed)
    policy_name = st.sidebar.selectbox(
        "Policy",
        options=policy_options,
        key="sb_policy",
        on_change=_on_sb_policy_change,
        help="Default memory arbitration policy selected from POLICY_REGISTRY.",
    )
    store["policy_name"] = policy_name

    fc_options, lgbm_ready = available_forecasters()
    if not lgbm_ready:
        st.sidebar.info(
            "`lgbm_p90` hidden (`models/lgbm_p90.joblib` not found). "
            "Run `scripts/train_forecaster.py` after preparing Alibaba data."
        )

    forecaster_name: str | None = None
    if policy_name == "forecast_arbiter":
        _sync_widget_from_store("sb_forecaster", "forecaster_name", fc_options, force_restore=page_changed)
        forecaster_name = st.sidebar.selectbox(
            "Forecaster",
            options=fc_options,
            key="sb_forecaster",
            on_change=_on_sb_forecaster_change,
            help="Peak memory forecaster driving the Forecast Arbiter policy.",
        )
        store["forecaster_name"] = forecaster_name

    return SidebarParams(
        source=source,
        scenario=scenario_name,
        num_tenants=num_tenants,
        node_memory_pct=node_memory_pct,
        tier_ratios={
            "gold": gold_pct / 100.0,
            "silver": silver_pct / 100.0,
            "bronze": bronze_pct / 100.0,
        },
        seed=seed,
        duration_hours=duration_hours,
        policy_name=policy_name,
        forecaster_name=forecaster_name,
    )
