"""Forecast-guided, SLA-tier-aware memory arbitration policy."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import pandas as pd

from memsim.config import (
    PolicyConfig,
    TenantSpec,
    TierConfig,
    TierName,
    default_tiers,
)
from memsim.forecasting.provider import ForecastProvider
from memsim.policies.base import (
    assert_no_future_history,
    cap_to_node_memory,
    distribute_budget as _distribute_budget,
)

# Priority order for tier guarantees under contention (gold > silver > bronze).
_GUARANTEE_ORDER: tuple[TierName, ...] = ("gold", "silver", "bronze")


class ForecastArbiterPolicy:
    """SLA-tier-aware memory arbiter driven by per-tenant peak forecasts.

    At each step:
    1. Fetches per-tenant peak forecast ``f_i`` from ``ForecastProvider``.
    2. Computes desired soft limit ``d_i = f_i * (1 + margin)``.
    3. If ``sum(d_i) <= budget`` (node memory minus safety reserve), grants every
       tenant ``d_i`` and shares remaining memory proportionally by tier weight.
    4. Under contention (``sum(d_i) > budget``), allocates tier guaranteed minima
       in ``gold > silver > bronze`` order (capped at ``d_i``), then shares
       remaining memory up to ``d_i`` via weighted max-min water-filling, and
       marks tenants with ``f_i > final_share`` as early-throttled.
    5. Applies hysteresis deadband and max per-step decrease rate to prevent
       flapping and respect reclaim delay.
    6. Logs per-step, per-tenant arbitration details for post-run analysis.
    """

    def __init__(
        self,
        provider: ForecastProvider,
        *,
        tiers: Mapping[TierName, TierConfig] | None = None,
        margin: float = 0.10,
        safety_reserve_fraction: float = 0.03,
        hysteresis_pct: float = 0.05,
        max_decrease_fraction: float = 0.25,
        min_limit_mb: float = 16.0,
        log_decisions: bool = True,
        name: str = "forecast_arbiter",
    ) -> None:
        if margin < 0.0:
            raise ValueError(f"margin must be >= 0, got {margin}")
        if not 0.0 <= safety_reserve_fraction < 1.0:
            raise ValueError(
                f"safety_reserve_fraction must be in [0, 1), got {safety_reserve_fraction}"
            )
        if hysteresis_pct < 0.0:
            raise ValueError(f"hysteresis_pct must be >= 0, got {hysteresis_pct}")
        if not 0.0 < max_decrease_fraction <= 1.0:
            raise ValueError(
                f"max_decrease_fraction must be in (0, 1], got {max_decrease_fraction}"
            )
        if min_limit_mb < 0.0:
            raise ValueError(f"min_limit_mb must be >= 0, got {min_limit_mb}")

        self.name = name
        self.provider = provider
        self.tiers: dict[TierName, TierConfig] = (
            dict(tiers) if tiers is not None else default_tiers()
        )
        self.margin = float(margin)
        self.safety_reserve_fraction = float(safety_reserve_fraction)
        self.hysteresis_pct = float(hysteresis_pct)
        self.max_decrease_fraction = float(max_decrease_fraction)
        self.min_limit_mb = float(min_limit_mb)
        self.log_decisions = bool(log_decisions)

        self._node_memory_mb = 0.0
        self._tenants: list[TenantSpec] = []
        self._tenant_ids: list[str] = []
        self.decision_log: list[dict[str, Any]] = []

    @classmethod
    def from_config(
        cls,
        config: PolicyConfig,
        provider: ForecastProvider,
        tiers: Mapping[TierName, TierConfig] | None = None,
    ) -> ForecastArbiterPolicy:
        """Construct a :class:`ForecastArbiterPolicy` from :class:`PolicyConfig`."""
        params = config.params
        return cls(
            provider=provider,
            tiers=tiers,
            margin=float(params.get("margin", 0.10)),
            safety_reserve_fraction=float(params.get("safety_reserve_fraction", 0.03)),
            hysteresis_pct=float(params.get("hysteresis_pct", 0.05)),
            max_decrease_fraction=float(params.get("max_decrease_fraction", 0.25)),
            min_limit_mb=float(params.get("min_limit_mb", 16.0)),
            log_decisions=bool(params.get("log_decisions", True)),
            name=config.name,
        )

    def reset(self, tenants: Sequence[TenantSpec], node_memory_mb: float) -> None:
        self.provider.reset()
        self._tenants = list(tenants)
        self._tenant_ids = [t.id for t in self._tenants]
        self._node_memory_mb = float(node_memory_mb)
        self.decision_log = []

    def _allocate_tier_guarantees(
        self,
        desired: dict[str, float],
        budget: float,
    ) -> dict[str, float]:
        """Allocate tier guaranteed minima in gold > silver > bronze order."""
        guaranteed: dict[str, float] = {tid: 0.0 for tid in self._tenant_ids}
        remaining = float(budget)

        for tier in _GUARANTEE_ORDER:
            tier_tenants = [t for t in self._tenants if t.tier == tier]
            if not tier_tenants or remaining <= 0.0:
                continue

            frac = self.tiers[tier].guaranteed_min_fraction
            wants = [min(desired[t.id], desired[t.id] * frac) for t in tier_tenants]
            weights = [1.0] * len(tier_tenants)
            granted = _distribute_budget(weights, wants, remaining)
            for t, g in zip(tier_tenants, granted):
                guaranteed[t.id] = g
                remaining -= g

        return guaranteed

    def _apply_hysteresis_and_smoothing(
        self,
        step: int,
        raw_limits: dict[str, float],
        current_limits: dict[str, float],
    ) -> dict[str, float]:
        """Dampen tiny changes and limit per-step decreases while respecting node RAM."""
        if step == 0:
            return cap_to_node_memory(raw_limits, self._node_memory_mb)

        smoothed: dict[str, float] = {}
        for tid in self._tenant_ids:
            prev = max(0.0, float(current_limits.get(tid, 0.0)))
            target = max(0.0, float(raw_limits[tid]))

            # Lower limits gradually to respect reclaim delay and avoid abrupt drops.
            if target < prev and self.max_decrease_fraction < 1.0:
                floor_lim = prev * (1.0 - self.max_decrease_fraction)
                target = max(target, floor_lim)

            # Skip small changes within the hysteresis deadband.
            if prev > 0.0 and abs(target - prev) / prev < self.hysteresis_pct:
                target = prev

            smoothed[tid] = target

        # If smoothing kept total limits above node RAM, scale back increases first.
        total = sum(smoothed.values())
        if total > self._node_memory_mb:
            fixed_sum = sum(
                min(smoothed[tid], max(0.0, float(current_limits.get(tid, 0.0))))
                for tid in self._tenant_ids
            )
            available_for_up = max(0.0, self._node_memory_mb - fixed_sum)
            wants_up = [
                max(0.0, smoothed[tid] - max(0.0, float(current_limits.get(tid, 0.0))))
                for tid in self._tenant_ids
            ]
            weights = [self.tiers[t.tier].weight for t in self._tenants]
            granted_up = _distribute_budget(weights, wants_up, available_for_up)
            for t, add_mb in zip(self._tenants, granted_up):
                prev = max(0.0, float(current_limits.get(t.id, 0.0)))
                base_val = min(smoothed[t.id], prev)
                smoothed[t.id] = base_val + add_mb

            smoothed = cap_to_node_memory(smoothed, self._node_memory_mb)

        return smoothed

    def decide(
        self,
        step: int,
        history: pd.DataFrame,
        current_limits: dict[str, float],
    ) -> dict[str, float]:
        assert_no_future_history(step, history)

        if not self._tenants:
            return {}

        n = len(self._tenants)
        budget = max(0.0, self._node_memory_mb * (1.0 - self.safety_reserve_fraction))
        eff_min = min(self.min_limit_mb, budget / n) if n > 0 else 0.0

        # 1. Obtain per-tenant peak forecast (cold-start from static base_mb at step 0).
        if history.empty:
            forecasts = {t.id: max(eff_min, float(t.base_mb)) for t in self._tenants}
        else:
            raw_fc = self.provider.predict(step, history)
            forecasts = {
                t.id: max(0.0, float(raw_fc.get(t.id, t.base_mb)))
                for t in self._tenants
            }

        # 2. Desired soft limit = forecast * (1 + margin), floored at eff_min.
        desired = {
            tid: max(eff_min, forecasts[tid] * (1.0 + self.margin))
            for tid in self._tenant_ids
        }
        guaranteed = self._allocate_tier_guarantees(desired, budget)

        weights = [self.tiers[t.tier].weight for t in self._tenants]
        total_desired = sum(desired.values())

        # 3 vs 4. No contention vs contention arbitration.
        if total_desired <= budget:
            contention = False
            leftover = budget - total_desired
            total_weight = sum(weights)
            raw_limits = {
                t.id: desired[t.id]
                + (leftover * (w / total_weight) if total_weight > 0.0 else 0.0)
                for t, w in zip(self._tenants, weights)
            }
        else:
            contention = True
            rem = max(0.0, budget - sum(guaranteed.values()))
            caps = [max(0.0, desired[tid] - guaranteed[tid]) for tid in self._tenant_ids]
            surplus = _distribute_budget(weights, caps, rem)
            raw_limits = {
                tid: guaranteed[tid] + add_mb
                for tid, add_mb in zip(self._tenant_ids, surplus)
            }

        # 5. Apply hysteresis and gradual decrease.
        final_limits = self._apply_hysteresis_and_smoothing(
            step, raw_limits, current_limits
        )

        # 6. Log arbitration decision for analysis.
        if self.log_decisions:
            for t in self._tenants:
                tid = t.id
                final_lim = final_limits[tid]
                early_throttle = contention and (forecasts[tid] > final_lim)
                self.decision_log.append(
                    {
                        "step": step,
                        "tenant_id": tid,
                        "tier": t.tier,
                        "forecast_mb": forecasts[tid],
                        "desired_mb": desired[tid],
                        "guaranteed_mb": guaranteed[tid],
                        "final_limit_mb": final_lim,
                        "contention": contention,
                        "early_throttle": early_throttle,
                    }
                )

        return final_limits

    def decision_dataframe(self) -> pd.DataFrame:
        """Return the logged arbitration decisions as a DataFrame."""
        return pd.DataFrame(self.decision_log)
