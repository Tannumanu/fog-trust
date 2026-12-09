"""Smoke tests ensuring all Streamlit application pages parse and compile cleanly."""

from __future__ import annotations

import py_compile
from pathlib import Path


def test_streamlit_pages_compile_without_syntax_errors() -> None:
    app_files = [Path("app/streamlit_app.py"), *sorted(Path("app/pages").glob("*.py"))]
    assert len(app_files) == 7
    for fpath in app_files:
        py_compile.compile(str(fpath), doraise=True)
