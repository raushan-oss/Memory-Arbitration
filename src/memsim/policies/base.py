"""Policy interface and shared helpers for memory arbitration policies."""

from __future__ import annotations

from typing import Protocol, Sequence, runtime_checkable

import pandas as pd

from memsim.config import TenantSpec


@runtime_checkable
class Policy(Protocol):
    """Protocol that all memory arbitration policies must implement."""

    name: str

    def reset(self, tenants: Sequence[TenantSpec], node_memory_mb: float) -> None:
        """Initialize policy state before a simulation run."""
        ...

    def decide(
        self,
        step: int,
        history: pd.DataFrame,
        current_limits: dict[str, float],
    ) -> dict[str, float]:
        """Return target soft memory limits (MB) per tenant for ``step``.

        ``history`` contains only past observed usage for steps strictly less
        than ``step``.
        """
        ...


def assert_no_future_history(step: int, history: pd.DataFrame) -> None:
    """Verify ``history`` exposes only steps strictly prior to ``step``."""
    assert len(history) == step and (
        step == 0 or int(history.index.max()) < step
    ), "Policy received future history"


def cap_to_node_memory(
    limits: dict[str, float],
    node_memory_mb: float,
) -> dict[str, float]:
    """Scale limits down proportionally if their sum exceeds ``node_memory_mb``."""
    cleaned = {tid: max(0.0, float(val)) for tid, val in limits.items()}
    total = sum(cleaned.values())
    if total <= node_memory_mb or total <= 0.0:
        return cleaned
    scale = node_memory_mb / total
    return {tid: val * scale for tid, val in cleaned.items()}


def distribute_budget(
    weights: list[float],
    wants: list[float],
    budget: float,
) -> list[float]:
    """Allocate up to ``budget`` among ``wants`` using weighted water-filling."""
    n = len(wants)
    granted = [0.0] * n
    if budget <= 0.0 or n == 0:
        return granted

    total_want = sum(wants)
    if total_want <= 0.0:
        return granted
    if total_want <= budget:
        return [float(w) for w in wants]

    remaining_budget = float(budget)
    active = [i for i, w in enumerate(wants) if w > 0.0]

    while active and remaining_budget > 1e-12:
        total_weight = sum(weights[i] for i in active)
        if total_weight <= 0.0:
            break

        next_active: list[int] = []
        spent = 0.0
        for i in active:
            cap = wants[i] - granted[i]
            share = remaining_budget * (weights[i] / total_weight)
            if share >= cap - 1e-12:
                granted[i] = wants[i]
                spent += cap
            else:
                granted[i] += share
                spent += share
                next_active.append(i)

        if spent <= 1e-12:
            break
        remaining_budget -= spent
        active = next_active

    return granted
