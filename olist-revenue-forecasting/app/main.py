"""Main entrypoint for the NovaCommerce V2 Revenue Forecasting Streamlit application."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.config import APP_TITLE, APP_UPDATED_DATE, APP_VERSION

PAGES = {
    "1. Overview Dashboard": PROJECT_ROOT / "app" / "pages" / "01_overview.py",
    "2. Revenue Forecast": PROJECT_ROOT / "app" / "pages" / "02_forecast.py",
    "3. Model Evaluation": PROJECT_ROOT / "app" / "pages" / "03_evaluation.py",
    "4. Error Analysis": PROJECT_ROOT / "app" / "pages" / "04_error_analysis.py",
    "5. About & Methodology": PROJECT_ROOT / "app" / "pages" / "05_about.py",
}


def _load_page_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(f"app_page_{name[:1]}", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load page module at {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main() -> None:
    st.set_page_config(
        page_title=APP_TITLE,
        page_icon="📈",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    st.sidebar.title("NovaCommerce V2")
    st.sidebar.caption("E-Commerce Revenue Forecasting (14-Day Horizon)")
    selected_label = st.sidebar.radio("Điều hướng trang", list(PAGES.keys()))
    st.sidebar.divider()
    st.sidebar.markdown(
        f"**Dataset:** NovaCommerce V2 (Synthetic)\n\n"
        f"**Target:** `daily_delivered_revenue`\n\n"
        f"**App Version:** `{APP_VERSION}` ({APP_UPDATED_DATE})"
    )

    page_mod = _load_page_module(selected_label, PAGES[selected_label])
    page_mod.render()


if __name__ == "__main__":
    main()
