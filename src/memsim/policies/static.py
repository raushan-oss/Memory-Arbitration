"""Static memory limit policy."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import pandas as pd

from memsim.config import PolicyConfig, TenantSpec
from memsim.policies.base import assert_no_future_history


class StaticPolicy:
    """Assigns a fixed soft memory limit to each tenant for the entire run."""

    def __init__(
        self,
        fixed_limits: Mapping[str, float] | None = None,
        default_limit_mb: float | None = None,
        headroom_fraction: float | None = None,
        name: str = "static",
    ) -> None:
        self.name = name
        self._fixed_limits = dict(fixed_limits) if fixed_limits is not None else None
        self._default_limit_mb = default_limit_mb
        self._headroom_fraction = headroom_fraction
        self._limits: dict[str, float] = {}

    @classmethod
    def from_config(cls, config: PolicyConfig) -> StaticPolicy:
        """Construct a :class:`StaticPolicy` from a :class:`PolicyConfig`."""
        params = config.params
        return cls(
            fixed_limits=params.get("fixed_limits"),
            default_limit_mb=params.get("default_limit_mb"),
            headroom_fraction=params.get("headroom_fraction"),
            name=config.name,
        )

    def reset(self, tenants: Sequence[TenantSpec], node_memory_mb: float) -> None:
        if not tenants:
            self._limits = {}
            return
        equal_share = node_memory_mb / len(tenants)
        limits: dict[str, float] = {}
        for tenant in tenants:
            if self._fixed_limits is not None and tenant.id in self._fixed_limits:
                limit = float(self._fixed_limits[tenant.id])
            elif self._default_limit_mb is not None:
                limit = float(self._default_limit_mb)
            elif self._headroom_fraction is not None:
                limit = float(tenant.base_mb) * (1.0 + float(self._headroom_fraction))
            else:
                limit = equal_share
            limits[tenant.id] = max(0.0, limit)
        self._limits = limits

    def decide(
        self,
        step: int,
        history: pd.DataFrame,
        current_limits: dict[str, float],
    ) -> dict[str, float]:
        assert_no_future_history(step, history)
        return dict(self._limits)
