"""Time-stepped shared hosting node simulation, throttling, and OOM kill mechanics."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from memsim.config import SimConfig, TenantSpec, TierName
from memsim.policies.base import Policy, distribute_budget as _distribute_budget

# Lower value = killed earlier during node-wide memory exhaustion.
_TIER_KILL_PRIORITY: dict[TierName, int] = {
    "bronze": 0,
    "silver": 1,
    "gold": 2,
}


@dataclass
class SimResult:
    """Per-step, per-tenant records produced by a node simulation run."""

    policy_name: str
    node_memory_mb: float
    tenants: list[TenantSpec]
    demand: pd.DataFrame
    limit: pd.DataFrame
    usage: pd.DataFrame
    throttled: pd.DataFrame
    killed: pd.DataFrame
    unmet_mb: pd.DataFrame
    step_seconds: int = 60


def _restart_usage(
    current_usage: float,
    soft_limit: float,
    tenant: TenantSpec,
    restart_fraction: float,
) -> float:
    """Compute a small post-kill restart usage strictly below ``current_usage``."""
    target = min(soft_limit, max(0.0, restart_fraction * tenant.base_mb))
    if target < current_usage - 1e-9:
        return target
    return 0.0


def run_simulation(
    config: SimConfig,
    demand: pd.DataFrame,
    policy: Policy,
    tenants: Sequence[TenantSpec] | None = None,
) -> SimResult:
    """Run a discrete-time memory arbitration simulation on a single node."""
    tenant_list = list(tenants) if tenants is not None else list(config.tenants)
    if not tenant_list:
        raise ValueError("Simulation requires at least one tenant")

    tenant_ids = [t.id for t in tenant_list]
    if len(set(tenant_ids)) != len(tenant_ids):
        raise ValueError("Duplicate tenant ids provided")

    if len(demand) < config.num_steps:
        raise ValueError(
            f"demand has {len(demand)} rows, expected at least {config.num_steps}"
        )
    missing_cols = [tid for tid in tenant_ids if tid not in demand.columns]
    if missing_cols:
        raise ValueError(f"demand is missing tenant column(s): {missing_cols}")

    num_steps = config.num_steps
    num_tenants = len(tenant_list)
    demand_arr = demand[tenant_ids].iloc[:num_steps].to_numpy(dtype=np.float64, copy=True)
    if np.any(demand_arr < 0.0):
        raise ValueError("demand must not contain negative values")

    tier_weights = [config.tiers[t.tier].weight for t in tenant_list]

    limit_arr = np.zeros((num_steps, num_tenants), dtype=np.float64)
    usage_arr = np.zeros((num_steps, num_tenants), dtype=np.float64)
    throttled_arr = np.zeros((num_steps, num_tenants), dtype=bool)
    killed_arr = np.zeros((num_steps, num_tenants), dtype=bool)
    unmet_arr = np.zeros((num_steps, num_tenants), dtype=np.float64)

    step_index = pd.RangeIndex(start=0, stop=num_steps, name="step")

    policy.reset(tenant_list, config.node_memory_mb)

    current_limits: dict[str, float] = {
        tid: config.node_memory_mb / num_tenants for tid in tenant_ids
    }
    pending_reclaims: dict[int, float] = {}
    over_hard_streak = [0] * num_tenants

    for step in range(num_steps):
        # Expose strictly past observed usage (steps < current step) to the policy.
        past_usage_view = usage_arr[:step]
        past_usage_view.flags.writeable = False
        history = pd.DataFrame(
            past_usage_view,
            index=step_index[:step],
            columns=tenant_ids,
            copy=False,
        )
        assert len(history) == step and (
            step == 0 or int(history.index.max()) < step
        ), "Policy history must contain only steps strictly less than current step"

        raw_limits = policy.decide(step, history, dict(current_limits))
        requested: dict[str, float] = {}
        for tid in tenant_ids:
            if tid not in raw_limits:
                raise KeyError(f"Policy did not return a limit for tenant {tid!r}")
            requested[tid] = max(0.0, float(raw_limits[tid]))

        # Step 2: Apply reclaim delay on decreases and free-memory cap on increases.
        pending_reclaims.pop(step, None)

        if step == 0:
            wants0 = [requested[tid] for tid in tenant_ids]
            granted0 = _distribute_budget(tier_weights, wants0, config.node_memory_mb)
            new_limits = dict(zip(tenant_ids, granted0))
        else:
            new_limits = {}
            for tid in tenant_ids:
                prev_lim = current_limits[tid]
                req_lim = requested[tid]
                if req_lim < prev_lim:
                    freed = prev_lim - req_lim
                    new_limits[tid] = req_lim
                    if config.reclaim_delay_steps > 0:
                        release_step = step + config.reclaim_delay_steps
                        pending_reclaims[release_step] = (
                            pending_reclaims.get(release_step, 0.0) + freed
                        )
                else:
                    new_limits[tid] = prev_lim

            committed = sum(new_limits.values()) + sum(pending_reclaims.values())
            free_memory = max(0.0, config.node_memory_mb - committed)
            wants = [max(0.0, requested[tid] - new_limits[tid]) for tid in tenant_ids]
            granted = _distribute_budget(tier_weights, wants, free_memory)
            for tid, add_mb in zip(tenant_ids, granted):
                new_limits[tid] += add_mb

        current_limits = new_limits

        # Step 3: Compute usage, throttling, and consecutive hard-limit kills.
        step_limits = np.array([current_limits[tid] for tid in tenant_ids], dtype=np.float64)
        step_usage = np.zeros(num_tenants, dtype=np.float64)
        step_throttled = np.zeros(num_tenants, dtype=bool)
        step_killed = np.zeros(num_tenants, dtype=bool)
        step_unmet = np.zeros(num_tenants, dtype=np.float64)

        for idx, tenant in enumerate(tenant_list):
            d = float(demand_arr[step, idx])
            soft_lim = float(step_limits[idx])
            hard_lim = soft_lim * config.hard_kill_factor
            u = min(d, hard_lim)
            is_throttled = d > soft_lim
            unmet = (d - soft_lim) if is_throttled else 0.0

            if d > hard_lim:
                over_hard_streak[idx] += 1
            else:
                over_hard_streak[idx] = 0

            if over_hard_streak[idx] >= config.kill_after_steps:
                step_killed[idx] = True
                over_hard_streak[idx] = 0
                u = _restart_usage(u, soft_lim, tenant, config.restart_fraction)
                unmet = max(unmet, max(0.0, d - u))

            step_usage[idx] = u
            step_throttled[idx] = is_throttled
            step_unmet[idx] = unmet

        # Step 4: Node OOM enforcement (lowest tier first, then most over limit).
        total_usage = float(step_usage.sum())
        while total_usage > config.node_memory_mb + 1e-9:
            candidates = [
                idx
                for idx in range(num_tenants)
                if not step_killed[idx] and step_usage[idx] > 0.0
            ]
            if not candidates:
                break

            victim = max(
                candidates,
                key=lambda i: (
                    -_TIER_KILL_PRIORITY[tenant_list[i].tier],
                    step_usage[i] - step_limits[i],
                    -i,
                ),
            )
            old_u = float(step_usage[victim])
            new_u = _restart_usage(
                old_u,
                float(step_limits[victim]),
                tenant_list[victim],
                config.restart_fraction,
            )
            step_usage[victim] = new_u
            step_killed[victim] = True
            over_hard_streak[victim] = 0
            d_victim = float(demand_arr[step, victim])
            step_unmet[victim] = max(step_unmet[victim], max(0.0, d_victim - new_u))
            total_usage -= old_u - new_u

        # Step 5: Record per-step, per-tenant state.
        limit_arr[step] = step_limits
        usage_arr[step] = step_usage
        throttled_arr[step] = step_throttled
        killed_arr[step] = step_killed
        unmet_arr[step] = step_unmet

    return SimResult(
        policy_name=policy.name,
        node_memory_mb=config.node_memory_mb,
        tenants=tenant_list,
        demand=pd.DataFrame(demand_arr, index=step_index, columns=tenant_ids),
        limit=pd.DataFrame(limit_arr, index=step_index, columns=tenant_ids),
        usage=pd.DataFrame(usage_arr, index=step_index, columns=tenant_ids),
        throttled=pd.DataFrame(throttled_arr, index=step_index, columns=tenant_ids),
        killed=pd.DataFrame(killed_arr, index=step_index, columns=tenant_ids),
        unmet_mb=pd.DataFrame(unmet_arr, index=step_index, columns=tenant_ids),
        step_seconds=config.step_seconds,
    )
