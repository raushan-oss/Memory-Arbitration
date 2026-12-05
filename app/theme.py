"""Consistent color palette and lookup helpers across all Streamlit pages."""

from __future__ import annotations

POLICY_COLORS: dict[str, str] = {
    "static": "#636e72",
    "reactive": "#e67e22",
    "percentile": "#1f77b4",
    "forecast_arbiter": "#2ecc71",
    "arbiter+lastvalue": "#8e44ad",
    "arbiter+last_value": "#8e44ad",
    "arbiter+ewma": "#00a896",
    "arbiter+seasonal": "#3498db",
    "arbiter+seasonal_naive": "#3498db",
    "arbiter+lgbm": "#16a085",
    "arbiter+lgbm_p90": "#16a085",
}

TIER_COLORS: dict[str, str] = {
    "gold": "#d4af37",
    "silver": "#7f8c8d",
    "bronze": "#cd7f32",
}

STATE_COLORS: dict[str, str] = {
    "ok": "#2ca02c",
    "throttled": "#ff9f1c",
    "killed": "#d62728",
}

_FALLBACK_PALETTE: tuple[str, ...] = (
    "#2c3e50",
    "#d35400",
    "#27ae60",
    "#2980b9",
    "#8e44ad",
)


def policy_color(name: str) -> str:
    """Return a consistent hex color for a policy name."""
    if name in POLICY_COLORS:
        return POLICY_COLORS[name]
    idx = sum(ord(ch) for ch in name) % len(_FALLBACK_PALETTE)
    return _FALLBACK_PALETTE[idx]


def policy_color_map(names: list[str]) -> dict[str, str]:
    """Build a ``policy -> hex color`` mapping for Plotly charts."""
    return {name: policy_color(name) for name in names}
