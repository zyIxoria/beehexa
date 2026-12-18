"""Formatting utilities consistent with standardized Task 04-08 reporting rules."""

from __future__ import annotations

import pandas as pd


def format_vnd(value: float | int | None) -> str:
    """Format an exact VND currency value with comma separators."""
    if value is None or pd.isna(value):
        return "N/A"
    return f"{float(value):,.0f} VND"


def format_millions_vnd(value: float | int | None, decimals: int = 2) -> str:
    """Format a VND value in millions (M VND) with standardized 2 decimal places."""
    if value is None or pd.isna(value):
        return "N/A"
    return f"{float(value) / 1e6:,.{decimals}f}M VND"


def format_pct(value: float | int | None, decimals: int = 2) -> str:
    """Format percentage values with standardized 2 decimal places."""
    if value is None or pd.isna(value):
        return "N/A"
    return f"{float(value):,.{decimals}f}%"
