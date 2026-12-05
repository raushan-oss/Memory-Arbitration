"""System, SLA, fairness (Jain's index), and forecasting evaluation metrics."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from memsim.config import VALID_TIERS, TierName
from memsim.node import SimResult


def jains_index(values: Sequence[float] | np.ndarray) -> float:
    """Compute Jain's fairness index in [1/n, 1] for a non-negative vector."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return 1.0
    denom = float(arr.size) * float(np.sum(arr * arr))
    if denom <= 0.0:
        return 1.0
    numer = float(np.sum(arr)) ** 2
    return numer / denom


def compute_metrics(result: SimResult) -> dict[str, float | int | str]:
    """Compute a flat summary dictionary of simulation metrics from ``SimResult``."""
    step_minutes = float(result.step_seconds) / 60.0

    killed_arr = result.killed.to_numpy(dtype=bool)
    throttled_arr = result.throttled.to_numpy(dtype=bool)
    unmet_arr = result.unmet_mb.to_numpy(dtype=np.float64)
    limit_arr = result.limit.to_numpy(dtype=np.float64)
    usage_arr = result.usage.to_numpy(dtype=np.float64)
    demand_arr = result.demand.to_numpy(dtype=np.float64)

    total_kills = int(killed_arr.sum())
    throttled_minutes = float(throttled_arr.sum()) * step_minutes
    total_unmet_mb_minutes = float(unmet_arr.sum()) * step_minutes

    if result.node_memory_mb > 0.0 and len(result.usage) > 0:
        mean_utilization = float((usage_arr.sum(axis=1) / result.node_memory_mb).mean())
    else:
        mean_utilization = 0.0

    over_alloc = np.maximum(0.0, limit_arr - usage_arr)
    over_allocation_waste_mb_minutes = float(over_alloc.sum()) * step_minutes

    # Group tenant column indices by SLA tier
    tier_indices: dict[TierName, list[int]] = {tier: [] for tier in VALID_TIERS}
    for idx, tenant in enumerate(result.tenants):
        tier_indices[tenant.tier].append(idx)

    metrics: dict[str, float | int | str] = {
        "policy": result.policy_name,
        "total_kills": total_kills,
    }

    total_sla_violation_minutes = 0.0
    for tier in VALID_TIERS:
        cols = tier_indices[tier]
        if cols:
            tier_kills = int(killed_arr[:, cols].sum())
            tier_viol = throttled_arr[:, cols] | killed_arr[:, cols]
            tier_viol_min = float(tier_viol.sum()) * step_minutes
        else:
            tier_kills = 0
            tier_viol_min = 0.0
        metrics[f"{tier}_kills"] = tier_kills
        metrics[f"{tier}_sla_violation_minutes"] = tier_viol_min
        total_sla_violation_minutes += tier_viol_min

    # Per-tenant satisfaction ratio: total usage / total demand
    total_demand_per_tenant = demand_arr.sum(axis=0)
    total_usage_per_tenant = usage_arr.sum(axis=0)
    ratios = np.where(
        total_demand_per_tenant > 0.0,
        total_usage_per_tenant / np.where(total_demand_per_tenant > 0.0, total_demand_per_tenant, 1.0),
        1.0,
    )

    metrics.update(
        {
            "total_sla_violation_minutes": total_sla_violation_minutes,
            "throttled_minutes": throttled_minutes,
            "total_unmet_mb_minutes": total_unmet_mb_minutes,
            "mean_utilization": mean_utilization,
            "over_allocation_waste_mb_minutes": over_allocation_waste_mb_minutes,
            "jains_fairness_index": jains_index(ratios),
        }
    )
    return metrics


def summarize_results(results: Sequence[SimResult]) -> pd.DataFrame:
    """Convert a sequence of :class:`SimResult` objects into a summary table."""
    return pd.DataFrame([compute_metrics(res) for res in results])


def compute_metrics_prefix(result: SimResult, end_step: int) -> dict[str, float | int | str]:
    """Compute cumulative metrics from step 0 through ``end_step`` (inclusive)."""
    if len(result.demand) == 0:
        return {**compute_metrics(result), "current_utilization": 0.0}

    end_idx = max(0, min(int(end_step), len(result.demand) - 1))
    sliced = SimResult(
        policy_name=result.policy_name,
        node_memory_mb=result.node_memory_mb,
        tenants=result.tenants,
        demand=result.demand.iloc[: end_idx + 1],
        limit=result.limit.iloc[: end_idx + 1],
        usage=result.usage.iloc[: end_idx + 1],
        throttled=result.throttled.iloc[: end_idx + 1],
        killed=result.killed.iloc[: end_idx + 1],
        unmet_mb=result.unmet_mb.iloc[: end_idx + 1],
        step_seconds=result.step_seconds,
    )
    metrics = compute_metrics(sliced)
    cur_used = float(result.usage.iloc[end_idx].sum())
    metrics["current_utilization"] = (
        cur_used / result.node_memory_mb if result.node_memory_mb > 0.0 else 0.0
    )
    return metrics


def extract_event_log(result: SimResult) -> list[tuple[int, str]]:
    """Extract chronological ``(step, message)`` throttle and kill events from ``SimResult``."""
    killed_arr = result.killed.to_numpy(dtype=bool)
    throttled_arr = result.throttled.to_numpy(dtype=bool)
    demand_arr = result.demand.to_numpy(dtype=np.float64)
    limit_arr = result.limit.to_numpy(dtype=np.float64)
    tier_by_idx = [t.tier for t in result.tenants]
    tid_by_idx = [t.id for t in result.tenants]

    events: list[tuple[int, str]] = []
    kill_rows, kill_cols = np.where(killed_arr)
    for r, c in zip(kill_rows.tolist(), kill_cols.tolist()):
        d = demand_arr[r, c]
        lim = limit_arr[r, c]
        reason = "hard limit exceeded" if d > lim * 1.2 else "node out of memory"
        events.append(
            (r, f"step {r}: {tid_by_idx[c]} ({tier_by_idx[c]}) KILLED, {reason}")
        )

    throt_rows, throt_cols = np.where(throttled_arr & ~killed_arr)
    for r, c in zip(throt_rows.tolist(), throt_cols.tolist()):
        events.append((r, f"step {r}: {tid_by_idx[c]} ({tier_by_idx[c]}) throttled"))

    events.sort(key=lambda item: item[0])
    return events


def pinball_loss(
    y_true: Sequence[float] | np.ndarray,
    y_pred: Sequence[float] | np.ndarray,
    quantile: float = 0.9,
) -> float:
    """Compute mean pinball (quantile) loss at ``quantile`` in (0, 1)."""
    if not 0.0 < quantile < 1.0:
        raise ValueError(f"quantile must be in (0, 1), got {quantile}")
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    if yt.size == 0:
        return 0.0
    err = yt - yp
    loss = np.maximum(quantile * err, (quantile - 1.0) * err)
    return float(np.mean(loss))


def compute_forecast_metrics(
    y_true: Sequence[float] | np.ndarray,
    y_pred: Sequence[float] | np.ndarray,
    quantile: float = 0.9,
) -> dict[str, float]:
    """Compute MAE, RMSE, pinball loss, and under-prediction rate."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    if yt.shape != yp.shape:
        raise ValueError(f"Shape mismatch: y_true {yt.shape} vs y_pred {yp.shape}")
    if yt.size == 0:
        return {
            "mae": 0.0,
            "rmse": 0.0,
            "pinball_loss": 0.0,
            "under_prediction_rate": 0.0,
        }
    err = yt - yp
    return {
        "mae": float(np.mean(np.abs(err))),
        "rmse": float(np.sqrt(np.mean(err * err))),
        "pinball_loss": pinball_loss(yt, yp, quantile=quantile),
        "under_prediction_rate": float(np.mean(yt > yp)),
    }
