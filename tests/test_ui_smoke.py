"""Integration smoke tests covering the auth gate and all 14 Streamlit pages."""

from __future__ import annotations

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

APP_PATH = str(Path(__file__).resolve().parent.parent / "app.py")

PAGE_LABELS = [
    "📊 Dashboard",
    "🌐 Market Explorer",
    "🔍 Stock Analysis",
    "🛠️ Portfolio Builder",
    "⚖️ Portfolio Optimisation",
    "🛡️ Risk Analytics",
    "🧠 AI Portfolio Insights",
    "🌊 Market Regime Analysis",
    "💥 Stress Testing",
    "⏮️ Historical Backtesting",
    "💰 SIP and Wealth Simulator",
    "🔄 Portfolio Rebalancing",
    "💾 Saved Portfolios",
    "📄 Reports and Settings",
]


def test_auth_gate_blocks_unauthenticated_and_rejects_bad_login():
    at = AppTest.from_file(APP_PATH, default_timeout=45)
    at.run()
    assert not at.exception
    # Sidebar nav should NOT render before login
    assert len(at.sidebar.radio) == 0
    # Submit empty/invalid login
    at.text_input(key="auth_li_user").set_value("nobody_here")
    at.text_input(key="auth_li_pass").set_value("wrongpass")
    at.button[0].click().run()
    assert not at.exception
    assert len(at.error) >= 1
    assert not at.session_state["is_authenticated"]


@pytest.mark.parametrize("page_label", PAGE_LABELS)
def test_authenticated_page_renders_cleanly(page_label: str):
    at = AppTest.from_file(APP_PATH, default_timeout=45)
    # Simulate authenticated session
    at.session_state["is_authenticated"] = True
    at.session_state["auth_username"] = "pytest_user"
    at.session_state["auth_full_name"] = "Pytest Student"
    at.session_state["user_key"] = "pytest_user"
    at.run()
    assert not at.exception, f"Initial load exception: {[e.value for e in at.exception]}"
    if page_label != "📊 Dashboard":
        at.sidebar.radio[0].set_value(page_label).run()
    assert not at.exception, f"Page '{page_label}' threw exception: {[e.value for e in at.exception]}"
