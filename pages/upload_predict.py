import streamlit as st
from frontend.auth import require_login, login_sidebar

require_login()
login_sidebar()

st.title("Upload & Predict")
st.write("We’ll implement file upload + inference here next.")
