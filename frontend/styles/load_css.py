import streamlit as st
from pathlib import Path

def load_global_css():
    css_path = Path(__file__).parent / "theme.css"
    with open(css_path) as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)
