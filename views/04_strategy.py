"""Page « 04 — Trading Strategy » : le contexte (snapshot, mode) est préparé par app.py avant pg.run()."""
import streamlit as st

from src.app import pages as P

info, demo = st.session_state["info"], st.session_state["demo"]
P.trading_strategy(info)
