import streamlit as st
from frontend.auth import require_login, login_sidebar

require_login()
login_sidebar()

st.title("Dashboard")
st.write("Global metrics and graphs will live here.")
