"""Tests for memsim.config."""

from __future__ import annotations

from pathlib import Path

import pytest

from memsim.config import (
    PolicyConfig,
    SimConfig,
    TenantPattern,
    TenantSpec,
    TierConfig,
    config_from_dict,
    load_config,
)


DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "default.yaml"


def test_load_default_yaml() -> None:
    cfg = load_config(DEFAULT_CONFIG_PATH)

    assert isinstance(cfg, SimConfig)
    assert cfg.num_steps == 10080
    assert cfg.step_seconds == 60
    assert cfg.node_memory_mb == 12288.0
    assert len(cfg.tenants) == 20
    assert set(cfg.tiers.keys()) == {"gold", "silver", "bronze"}
    assert cfg.tiers["gold"].guaranteed_min_fraction > cfg.tiers["bronze"].guaranteed_min_fraction
    assert cfg.tiers["gold"].weight > cfg.tiers["silver"].weight > cfg.tiers["bronze"].weight
    assert isinstance(cfg.policy, PolicyConfig)
    assert cfg.policy.name == "static"


def test_load_custom_yaml(tmp_path: Path) -> None:
    yaml_path = tmp_path / "custom.yaml"
    yaml_path.write_text(
        """
num_steps: 120
step_seconds: 60
node_memory_mb: 2048
seed: 99
reclaim_delay_steps: 3
policy:
  name: reactive
  params:
    high_watermark: 0.85
tenants:
  - id: t1
    tier: gold
    base_mb: 500
    pattern:
      daily_enabled: false
      cron_enabled: true
      cron_interval_steps: 30
      cron_amp_mb: 100
""",
        encoding="utf-8",
    )

    cfg = load_config(yaml_path)
    assert cfg.num_steps == 120
    assert cfg.node_memory_mb == 2048.0
    assert cfg.seed == 99
    assert cfg.reclaim_delay_steps == 3
    assert cfg.policy.name == "reactive"
    assert cfg.policy.params == {"high_watermark": 0.85}
    assert len(cfg.tenants) == 1
    assert cfg.tenants[0].pattern.daily_enabled is False
    assert cfg.tenants[0].pattern.cron_enabled is True
    assert cfg.tenants[0].pattern.cron_interval_steps == 30


def test_validation_errors() -> None:
    with pytest.raises(ValueError, match="num_steps"):
        SimConfig(num_steps=0)

    with pytest.raises(ValueError, match="tier"):
        TenantSpec(id="bad", tier="platinum", base_mb=100.0)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="Duplicate tenant id"):
        SimConfig(
            tenants=[
                TenantSpec(id="dup", tier="gold", base_mb=100.0),
                TenantSpec(id="dup", tier="silver", base_mb=200.0),
            ]
        )

    with pytest.raises(ValueError, match="guaranteed_min_fraction"):
        TierConfig(guaranteed_min_fraction=1.5, weight=1.0)

    with pytest.raises(ValueError, match="flash_min_steps"):
        TenantPattern(flash_min_steps=20, flash_max_steps=10)

    with pytest.raises(ValueError, match="Unknown tier"):
        config_from_dict({"tiers": {"diamond": {"guaranteed_min_fraction": 0.5, "weight": 2.0}}})
