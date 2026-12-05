"""Rolling-percentile memory arbitration policy."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from memsim.config import PolicyConfig, TenantSpec
from memsim.policies.base import assert_no_future_history, cap_to_node_memory


class PercentilePolicy:
    """Sets each tenant's soft limit to a rolling usage percentile plus margin."""

    def __init__(
        self,
        window: int = 60,
        percentile: float = 95.0,
        margin: float = 0.15,
        min_limit_mb: float = 16.0,
        name: str = "percentile",
    ) -> None:
        if window < 1:
            raise ValueError(f"window must be >= 1, got {window}")
        if not 0.0 < percentile <= 100.0:
            raise ValueError(f"percentile must be in (0, 100], got {percentile}")
        if margin < 0.0:
            raise ValueError(f"margin must be >= 0, got {margin}")
        if min_limit_mb < 0.0:
            raise ValueError(f"min_limit_mb must be >= 0, got {min_limit_mb}")

        self.name = name
        self.window = window
        self.percentile = percentile
        self.margin = margin
        self.min_limit_mb = min_limit_mb
        self._node_memory_mb = 0.0
        self._tenant_ids: list[str] = []

    @classmethod
    def from_config(cls, config: PolicyConfig) -> PercentilePolicy:
        """Construct a :class:`PercentilePolicy` from :class:`PolicyConfig`."""
        params = config.params
        return cls(
            window=int(params.get("window", 60)),
            percentile=float(params.get("percentile", 95.0)),
            margin=float(params.get("margin", 0.15)),
            min_limit_mb=float(params.get("min_limit_mb", 16.0)),
            name=config.name,
        )

    def reset(self, tenants: Sequence[TenantSpec], node_memory_mb: float) -> None:
        self._node_memory_mb = float(node_memory_mb)
        self._tenant_ids = [t.id for t in tenants]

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
            recent = history.to_numpy(dtype=np.float64, copy=False)[-self.window :]
        else:
            recent = history[self._tenant_ids].to_numpy(dtype=np.float64, copy=False)[-self.window :]
        pct_values = np.percentile(recent, self.percentile, axis=0)
        requested = {
            tid: max(self.min_limit_mb, float(val) * (1.0 + self.margin))
            for tid, val in zip(self._tenant_ids, pct_values)
        }
        return cap_to_node_memory(requested, self._node_memory_mb)
