"""Shared pytest fixtures for Botivate Stock Helper offline test suite."""

from __future__ import annotations

import sys
from collections.abc import Iterator

import pytest


@pytest.fixture(autouse=True)
def _clear_streamlit_cache() -> Iterator[None]:
    """Clear Streamlit resource cache before and after tests when Streamlit is loaded."""
    st = sys.modules.get("streamlit")
    if st is not None:
        st.cache_resource.clear()
    yield
    st = sys.modules.get("streamlit")
    if st is not None:
        st.cache_resource.clear()
