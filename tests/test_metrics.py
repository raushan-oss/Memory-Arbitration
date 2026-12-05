"""Tests for memsim.metrics."""

from __future__ import annotations

import pandas as pd
import pytest

from memsim.config import TenantSpec
from memsim.metrics import (
    compute_metrics,
    compute_metrics_prefix,
    extract_event_log,
    jains_index,
)
from memsim.node import SimResult


def test_jains_index_known_values() -> None:
    assert jains_index([1.0, 1.0, 1.0]) == pytest.approx(1.0)
    assert jains_index([1.0, 0.0]) == pytest.approx(0.5)
    assert jains_index([]) == pytest.approx(1.0)
    assert jains_index([0.0, 0.0]) == pytest.approx(1.0)


def test_compute_metrics_hand_checked_sim_result() -> None:
    tenants = [
        TenantSpec(id="g1", tier="gold", base_mb=100.0),
        TenantSpec(id="s1", tier="silver", base_mb=100.0),
        TenantSpec(id="b1", tier="bronze", base_mb=100.0),
    ]
    idx = pd.RangeIndex(2, name="step")

    # 2 steps, 120 seconds per step -> step_minutes = 2.0
    # Node memory = 300 MB.
    # Step 0:
    #   g1: demand=80,  limit=100, usage=80,  throttled=False, killed=False, unmet=0   (waste=20)
    #   s1: demand=110, limit=100, usage=110, throttled=True,  killed=False, unmet=10  (waste=0)
    #   b1: demand=150, limit=100, usage=20,  throttled=True,  killed=True,  unmet=130 (waste=80)
    # Step 1:
    #   g1: demand=120, limit=100, usage=100, throttled=True,  killed=False, unmet=20  (waste=0)
    #   s1: demand=90,  limit=100, usage=90,  throttled=False, killed=False, unmet=0   (waste=10)
    #   b1: demand=50,  limit=100, usage=50,  throttled=False, killed=False, unmet=0   (waste=50)
    result = SimResult(
        policy_name="hand_test",
        node_memory_mb=300.0,
        step_seconds=120,
        tenants=tenants,
        demand=pd.DataFrame(
            {"g1": [80.0, 120.0], "s1": [110.0, 90.0], "b1": [150.0, 50.0]}, index=idx
        ),
        limit=pd.DataFrame(
            {"g1": [100.0, 100.0], "s1": [100.0, 100.0], "b1": [100.0, 100.0]}, index=idx
        ),
        usage=pd.DataFrame(
            {"g1": [80.0, 100.0], "s1": [110.0, 90.0], "b1": [20.0, 50.0]}, index=idx
        ),
        throttled=pd.DataFrame(
            {"g1": [False, True], "s1": [True, False], "b1": [True, False]}, index=idx
        ),
        killed=pd.DataFrame(
            {"g1": [False, False], "s1": [False, False], "b1": [True, False]}, index=idx
        ),
        unmet_mb=pd.DataFrame(
            {"g1": [0.0, 20.0], "s1": [10.0, 0.0], "b1": [130.0, 0.0]}, index=idx
        ),
    )

    m = compute_metrics(result)

    assert m["policy"] == "hand_test"
    assert m["total_kills"] == 1
    assert m["gold_kills"] == 0
    assert m["silver_kills"] == 0
    assert m["bronze_kills"] == 1

    # 1 violated step per tier * 2.0 minutes/step = 2.0 minutes each
    assert m["gold_sla_violation_minutes"] == pytest.approx(2.0)
    assert m["silver_sla_violation_minutes"] == pytest.approx(2.0)
    assert m["bronze_sla_violation_minutes"] == pytest.approx(2.0)
    assert m["total_sla_violation_minutes"] == pytest.approx(6.0)

    # 3 throttled tenant-steps * 2.0 min = 6.0 minutes
    assert m["throttled_minutes"] == pytest.approx(6.0)
    # unmet = (10 + 130 + 20) = 160 MB * 2.0 min = 320 MB-minutes
    assert m["total_unmet_mb_minutes"] == pytest.approx(320.0)

    # Step 0 total usage = 210 / 300 = 0.70; Step 1 total usage = 240 / 300 = 0.80 -> mean = 0.75
    assert m["mean_utilization"] == pytest.approx(0.75)

    # Over-allocation waste = (20 + 0 + 80 + 0 + 10 + 50) = 160 MB * 2.0 min = 320 MB-minutes
    assert m["over_allocation_waste_mb_minutes"] == pytest.approx(320.0)

    # Ratios: g1 = 180/200 = 0.90, s1 = 200/200 = 1.00, b1 = 70/200 = 0.35
    expected_jain = ((0.90 + 1.00 + 0.35) ** 2) / (3.0 * (0.90**2 + 1.00**2 + 0.35**2))
    assert m["jains_fairness_index"] == pytest.approx(expected_jain)

    # Prefix at step 0 only: total_kills=1, current_utilization = 210/300 = 0.70
    m0 = compute_metrics_prefix(result, end_step=0)
    assert m0["total_kills"] == 1
    assert m0["current_utilization"] == pytest.approx(0.70)

    events = extract_event_log(result)
    assert events[0][0] == 0
    assert "b1 (bronze) KILLED" in events[0][1]
    assert any("s1 (silver) throttled" in msg for _, msg in events)
