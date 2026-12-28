"""Dressage Score Stability Explorer — Streamlit multipage entry point."""
import streamlit as st

st.set_page_config(
    page_title="Dressage Score Stability Explorer",
    page_icon="🐎",
    layout="wide",
)

page = st.navigation([
    st.Page("pages/analysis.py", title="Analysis", icon=":material/analytics:", default=True),
    st.Page("pages/model.py", title="Model & parameters", icon=":material/function:"),
    st.Page("pages/brilliance.py", title="Brilliance by test", icon=":material/bar_chart:"),
    st.Page("pages/thresholds_by_test.py", title="Training by test", icon=":material/insights:"),
], position="sidebar")

page.run()
