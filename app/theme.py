"""Consistent color palette, Plotly styling, and shared CSS helpers across Streamlit pages."""

from __future__ import annotations

from typing import Any

import streamlit as st

POLICY_COLORS: dict[str, str] = {
    "static": "#64748B",
    "reactive": "#D97706",
    "percentile": "#2563EB",
    "forecast_arbiter": "#0F766E",
    "arbiter+lastvalue": "#7C3AED",
    "arbiter+last_value": "#7C3AED",
    "arbiter+ewma": "#0D9488",
    "arbiter+seasonal": "#0284C7",
    "arbiter+seasonal_naive": "#0284C7",
    "arbiter+lgbm": "#059669",
    "arbiter+lgbm_p90": "#059669",
}

TIER_COLORS: dict[str, str] = {
    "gold": "#D97706",
    "silver": "#64748B",
    "bronze": "#B45309",
}

STATE_COLORS: dict[str, str] = {
    "ok": "#16A34A",
    "throttled": "#D97706",
    "killed": "#DC2626",
}

_FALLBACK_PALETTE: tuple[str, ...] = (
    "#1E293B",
    "#D97706",
    "#059669",
    "#2563EB",
    "#7C3AED",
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


def inject_app_css() -> None:
    """Inject consistent daylight systems-dashboard CSS across all pages."""
    st.markdown(
        """
        <style>
          .block-container {
            padding-top: 1.75rem;
            padding-bottom: 2.5rem;
            max-width: 1360px;
          }
          h1, h2, h3 {
            letter-spacing: -0.02em;
            color: #0F172A;
          }
          [data-testid="stSidebar"] {
            border-right: 1px solid #E2E8F0;
            background-color: #F1F5F9;
          }
          [data-testid="stMetric"] {
            background-color: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 10px;
            padding: 14px 16px;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
          }
          [data-testid="stMetricLabel"] {
            font-size: 0.78rem;
            font-weight: 600;
            color: #475569;
          }
          [data-testid="stMetricValue"] {
            font-size: 1.45rem;
            font-weight: 700;
            color: #0F172A;
            font-variant-numeric: tabular-nums;
          }
          [data-testid="stDataFrame"] {
            border: 1px solid #E2E8F0;
            border-radius: 10px;
            overflow: hidden;
          }
          [data-baseweb="tab-list"] {
            gap: 6px;
            border-bottom: 1px solid #E2E8F0;
            padding-bottom: 4px;
          }
          [data-baseweb="tab"] {
            border-radius: 8px 8px 0 0;
            font-weight: 600;
            padding: 8px 16px;
          }
          .stButton > button, .stDownloadButton > button {
            border-radius: 8px;
            font-weight: 600;
            transition: transform 0.12s ease, box-shadow 0.12s ease;
          }
          .stButton > button:hover, .stDownloadButton > button:hover {
            transform: translateY(-1px);
          }
          .memsim-hero {
            background: linear-gradient(135deg, #FFFFFF 0%, #F0FDFA 100%);
            border: 1px solid #CCFBF1;
            border-left: 4px solid #0F766E;
            border-radius: 12px;
            padding: 20px 24px;
            margin-bottom: 1.25rem;
            box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
          }
          .memsim-hero h1 {
            margin: 0 0 8px 0;
            font-size: 1.85rem;
            line-height: 1.2;
          }
          .memsim-hero p {
            margin: 0;
            color: #334155;
            font-size: 0.96rem;
            line-height: 1.55;
          }
          .memsim-badge {
            display: inline-block;
            font-size: 0.74rem;
            font-weight: 600;
            color: #0F766E;
            background: #CCFBF1;
            padding: 2px 10px;
            border-radius: 999px;
            margin-bottom: 8px;
          }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_page_header(title: str, subtitle: str, badge: str | None = None) -> None:
    """Render a consistent header banner at the top of a Streamlit page."""
    badge_html = f'<div class="memsim-badge">{badge}</div>' if badge else ""
    st.markdown(
        f"""
        <div class="memsim-hero">
          {badge_html}
          <h1>{title}</h1>
          <p>{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def style_plotly(fig: Any, *, height: int | None = None, show_legend: bool | None = None) -> Any:
    """Apply clean daylight publication styling to a Plotly figure."""
    layout_kwargs: dict[str, Any] = {
        "template": "plotly_white",
        "paper_bgcolor": "#FFFFFF",
        "plot_bgcolor": "#FFFFFF",
        "font": {"family": "Inter, -apple-system, BlinkMacSystemFont, sans-serif", "color": "#0F172A", "size": 12},
        "title": {"font": {"size": 15, "color": "#0F172A"}},
        "xaxis": {"gridcolor": "#F1F5F9", "linecolor": "#CBD5E1", "zeroline": False},
        "yaxis": {"gridcolor": "#F1F5F9", "linecolor": "#CBD5E1", "zeroline": False},
        "hoverlabel": {"bgcolor": "#0F172A", "font": {"color": "#FFFFFF", "size": 12}},
    }
    if height is not None:
        layout_kwargs["height"] = height
    if show_legend is not None:
        layout_kwargs["showlegend"] = show_legend
    fig.update_layout(**layout_kwargs)
    return fig
