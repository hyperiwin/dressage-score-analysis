"""Dressage Score Stability Explorer — Streamlit multipage entry point."""
import streamlit as st

st.set_page_config(
    page_title="Dressage Score Explorer",
    page_icon="🐎",
    layout="wide",
)

page = st.navigation([
    st.Page("pages/analysis.py", title="Per-Test Analysis", icon=":material/analytics:", default=True),
    st.Page("pages/thresholds_by_test.py", title="Training Requirements by Test", icon=":material/insights:"),
    st.Page("pages/model.py", title="Model & Parameters", icon=":material/function:"),
    st.Page("pages/brilliance.py", title="Brilliance Factor by Test", icon=":material/bar_chart:"),
], position="sidebar")

page.run()
