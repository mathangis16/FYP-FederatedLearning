import streamlit as st
from frontend.auth import require_login, login_sidebar

require_login()
login_sidebar()

st.title("Home")
st.write("Upload & Predict will live here next.")
