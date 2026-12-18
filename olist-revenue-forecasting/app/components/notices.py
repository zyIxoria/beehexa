"""Business target and synthetic data transparency banners."""

from __future__ import annotations

import streamlit as st

from app.config import RETROSPECTIVE_NOTICE_VI, SYNTHETIC_DISCLOSURE_VI


def render_retrospective_warning() -> None:
    """Display mandatory business caveat explaining the retrospective target definition."""
    st.info(RETROSPECTIVE_NOTICE_VI)


def render_synthetic_disclaimer() -> None:
    """Display mandatory disclosure clarifying synthetic data origin (not Beehexa internal data)."""
    st.caption(SYNTHETIC_DISCLOSURE_VI)
