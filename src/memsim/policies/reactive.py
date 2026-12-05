"""Reactive threshold-based memory arbitration policy."""

from __future__ import annotations

from collections.abc import Sequence

import pandas as pd

from memsim.config import PolicyConfig, TenantSpec
from memsim.policies.base import assert_no_future_history, cap_to_node_memory


class ReactiveThresholdPolicy:
    """Adjusts each tenant's soft limit up or down based on threshold crossings."""

    def __init__(
        self,
        upper_threshold: float = 0.90,
        lower_threshold: float = 0.50,
        step_up: float = 0.20,
        step_down: float = 0.10,
        lower_steps: int = 5,
        min_limit_mb: float = 16.0,
        name: str = "reactive",
    ) -> None:
        if not 0.0 < lower_threshold < upper_threshold:
            raise ValueError(
                "Require 0 < lower_threshold < upper_threshold, "
                f"got {lower_threshold} and {upper_threshold}"
            )
        if step_up < 0.0:
            raise ValueError(f"step_up must be >= 0, got {step_up}")
        if not 0.0 <= step_down < 1.0:
            raise ValueError(f"step_down must be in [0, 1), got {step_down}")
        if lower_steps < 1:
            raise ValueError(f"lower_steps must be >= 1, got {lower_steps}")
        if min_limit_mb < 0.0:
            raise ValueError(f"min_limit_mb must be >= 0, got {min_limit_mb}")

        self.name = name
        self.upper_threshold = upper_threshold
        self.lower_threshold = lower_threshold
        self.step_up = step_up
        self.step_down = step_down
        self.lower_steps = lower_steps
        self.min_limit_mb = min_limit_mb
        self._node_memory_mb = 0.0
        self._tenant_ids: list[str] = []
        self._low_streak: dict[str, int] = {}

    @classmethod
    def from_config(cls, config: PolicyConfig) -> ReactiveThresholdPolicy:
        """Construct a :class:`ReactiveThresholdPolicy` from :class:`PolicyConfig`."""
        params = config.params
        return cls(
            upper_threshold=float(params.get("upper_threshold", 0.90)),
            lower_threshold=float(params.get("lower_threshold", 0.50)),
            step_up=float(params.get("step_up", 0.20)),
            step_down=float(params.get("step_down", 0.10)),
            lower_steps=int(params.get("lower_steps", 5)),
            min_limit_mb=float(params.get("min_limit_mb", 16.0)),
            name=config.name,
        )

    def reset(self, tenants: Sequence[TenantSpec], node_memory_mb: float) -> None:
        self._node_memory_mb = float(node_memory_mb)
        self._tenant_ids = [t.id for t in tenants]
        self._low_streak = {tid: 0 for tid in self._tenant_ids}

    def decide(
        self,
        step: int,
        history: pd.DataFrame,
        current_limits: dict[str, float],
    ) -> dict[str, float]:
        assert_no_future_history(step, history)

        if history.empty:
            return cap_to_node_memory(current_limits, self._node_memory_mb)

        if list(history.columns) == self._tenant_ids:
            last_row = history.to_numpy(dtype=float, copy=False)[-1]
        else:
            last_row = history[self._tenant_ids].to_numpy(dtype=float, copy=False)[-1]

        requested: dict[str, float] = {}

        for idx, tid in enumerate(self._tenant_ids):
            cur = max(0.0, float(current_limits.get(tid, 0.0)))
            usage = float(last_row[idx])

            if cur <= 0.0:
                new_lim = (
                    max(self.min_limit_mb, usage * (1.0 + self.step_up))
                    if usage > 0.0
                    else self.min_limit_mb
                )
                self._low_streak[tid] = 0
            elif usage > self.upper_threshold * cur:
                new_lim = max(self.min_limit_mb, cur * (1.0 + self.step_up))
                self._low_streak[tid] = 0
            elif usage < self.lower_threshold * cur:
                self._low_streak[tid] += 1
                if self._low_streak[tid] >= self.lower_steps:
                    new_lim = max(self.min_limit_mb, cur * (1.0 - self.step_down))
                    self._low_streak[tid] = 0
                else:
                    new_lim = cur
            else:
                new_lim = cur
                self._low_streak[tid] = 0

            requested[tid] = new_lim

        return cap_to_node_memory(requested, self._node_memory_mb)
