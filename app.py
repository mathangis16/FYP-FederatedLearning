import streamlit as st
from frontend.auth import SME_OPTIONS, is_logged_in, login

st.set_page_config(
    page_title="Federated Sales Forecasting",
    page_icon="📈",
    layout="wide",
)

def show_login():

    st.markdown(
        """
        <style>
        /* Hide sidebar on login page */
        [data-testid="stSidebar"] { display: none; }
        header, footer, #MainMenu { visibility: hidden; }

        /* Background */
        .stApp {
            background-color: #EAF0FA;
        }

        /* Main container */
        .block-container {
            max-width: 900px;
            padding-top: 5vh;
        }

        /* Header typography */
        .login-title {
            font-size: 45px;
            font-weight: 800;
            color: #0F172A;
            text-align: center;
            margin-bottom: 14px;
        }

        .login-subtitle {
            font-size: 25px;
            color: #475569;
            text-align: center;
            margin-bottom: 12px;
        }

        .login-value {
            font-size: 20px;
            font-weight: 600;
            color: #0F172A;
            text-align: center;
            margin-bottom: 28px;
        }

        /* REAL login card: style the Streamlit form wrapper */
        [data-testid="stForm"] {
            background: #FFFFFF;
            border-radius: 16px;
            padding: 26px 28px;
            box-shadow: 0 8px 24px rgba(15, 23, 42, 0.08);
            border: 1px solid rgba(15, 23, 42, 0.06);
        }

        .card-title {
            font-size: 28px;
            font-weight: 750;
            text-align: center;
            margin: 0 0 18px 0;
            color: #0F172A;
        }

        /* Make button look centered and clean */
        .stButton button {
            width: 220px;
            height: 48px;
            border-radius: 10px;
            font-size: 16px;
            font-weight: 600;
        }
        </style>
        """,
        unsafe_allow_html=True
    )

    # -------- HEADER --------
    st.markdown("<div class='login-title'>Federated Sales Forecasting</div>", unsafe_allow_html=True)
    st.markdown(
        "<div class='login-subtitle'>Privacy-preserving forecasting system using a federated learning global model.</div>",
        unsafe_allow_html=True
    )
    st.markdown(
        "<div class='login-value'>Forecast sales accurately without sharing raw SME data!</div>",
        unsafe_allow_html=True
    )

    # -------- LOGIN CARD (REAL) --------
    with st.form("login_form", clear_on_submit=False):
        st.markdown("<div class='card-title'>Sign in</div>", unsafe_allow_html=True)

        # Center the dropdown by putting it in the middle column
        c1, c2, c3 = st.columns([1, 2, 1])
        with c2:
            sme_id = st.selectbox(
                "Organization / SME",
                SME_OPTIONS,
                label_visibility="collapsed"
            )

        # Center the button similarly
        b1, b2, b3 = st.columns([2, 3, 2])
        with b2:
            submitted = st.form_submit_button(
                "Continue",
                use_container_width=True
            )

        if submitted:
            login(sme_id)
            st.rerun()

    # Reduce space between card and the 3 columns below
    st.markdown("<div style='height: 14px;'></div>", unsafe_allow_html=True)

    # -------- SUPPORTING INFO ROW --------
    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("### How it works")
        st.markdown(
            """
            - Global federated model  
            - Local SME data only  
            - Instant inference  
            """
        )

    with col2:
        st.markdown("### Who is it for?")
        st.markdown(
            """
            - SMEs  
            - Sensitive sales data  
            - Privacy-critical settings  
            """
        )

    with col3:
        st.markdown("### System status")
        st.markdown(
            """
            🟢 Model loaded  
            🟢 Inference ready  
            """
        )

    st.markdown("<br>", unsafe_allow_html=True)
    st.caption("Federated inference • No raw data leaves the SME")

# ---- App entry ----
if not is_logged_in():
    show_login()
else:
    # Send logged-in users straight to Home page
    st.switch_page("pages/home.py")
    
'''
def show_landing():
    # Minimal spacing for the main app pages
    st.markdown(
        """
        <style>
        .block-container { padding-top: 2rem; }
        </style>
        """,
        unsafe_allow_html=True
    )

    st.title("Welcome!")
    st.write(f"You are signed in as **{st.session_state.get('sme_id')}**.")

    st.markdown("### Next actions")
    c1, c2, c3 = st.columns(3)

    with c1:
        st.markdown("**Upload & Predict**")
        st.write("Upload a CSV and generate forecasts.")
        st.page_link("pages/home.py", label="Go to Home", use_container_width=True)

    with c2:
        st.markdown("**Dashboard**")
        st.write("View global performance metrics and trends.")
        st.page_link("pages/dashboard.py", label="Open Dashboard", use_container_width=True)

    with c3:
        st.markdown("**Central vs Federated**")
        st.write("Compare centralized baseline against federated model.")
        st.page_link("pages/central_vs_federated.py", label="Compare Models", use_container_width=True)


if not is_logged_in():
    show_login()
else:
    show_landing()
'''