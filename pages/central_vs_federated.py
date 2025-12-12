import streamlit as st
from frontend.auth import require_login, login_sidebar

require_login()
login_sidebar()

st.title("Central vs Federated")
st.write("Comparison charts will live here.")
