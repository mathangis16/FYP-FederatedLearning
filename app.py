import streamlit as st
from frontend.auth import SME_OPTIONS, is_logged_in, login

st.set_page_config(
    page_title="Federated Sales Forecasting",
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
            max-width: 980px;
            padding-top: 3.2vh;
            padding-bottom: 1vh;
        }
        
        h3{
            margin-top: 0.4rem !important;
            margin-bottom: 0.5rem !important;
            font-size: 26px !important;
            line-height: 1.1 !important;
            white-space: nowrap;       /* prevents "Privacy & Security" wrapping */
        }
        
        ul{
            margin-top: 0.2rem !important;
            margin-bottom: 0.2rem !important;
        }
        li{
            margin-bottom: 0.25rem !important;
            line-height: 1.35 !important;
        }

        /* Reduce spacing between elements inside form */
        [data-testid="stForm"]{
            padding: 22px 26px !important;   /* slightly smaller */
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
            background: #2563EB !important;
        }
        
        </style>
        """,
        unsafe_allow_html=True
    )

    #header
    st.markdown("<div class='login-title'>Federated Sales Forecasting</div>", unsafe_allow_html=True)
    st.markdown(
        "<div class='login-subtitle'>Privacy-preserving forecasting for SMEs - no raw data leaves your device!</div>",
        unsafe_allow_html=True
    )
    st.markdown(
        "<div class='login-value'>Upload data • Predict • Compare with local model</div>",
        unsafe_allow_html=True
    )

    #login card
    with st.form("login_form", clear_on_submit=False):
        st.markdown("<div class='card-title'>Sign in</div>", unsafe_allow_html=True)

        #center dropdown by putting it in middle column
        c1, c2, c3= st.columns([1, 2, 1])
        with c2:
            sme_id= st.selectbox(
                "Organization / SME",
                SME_OPTIONS,
                label_visibility="collapsed"
            )

        #center button similarly
        b1, b2, b3= st.columns([2, 3, 2])
        with b2:
            submitted= st.form_submit_button(
                "Continue",
                use_container_width=True
            )

        if submitted:
            login(sme_id)
            st.rerun()

    #reduce space between card and 3 columns below
    st.markdown("<div style='height: 14px;'></div>", unsafe_allow_html=True)

    #supporting info row
    col1, col2, col3= st.columns(3, gap="large")

    with col1:
        st.markdown("### Privacy & Security")
        st.markdown(
            """
            - On-device preprocessing (no raw rows stored)  
            - Only aggregated updates (FedAvg simulation) 
            - Isolated SME workspaces 
            """
        )
    with col2:
        st.markdown("### Data Requirements")
        st.markdown(
            """
            - Upload: CSV (daily sales)  
            - Minimum 6–8 weeks history recommended
            - Missing dates handled automatically  
            """
        )
    with col3:
        st.markdown("### System status")
        st.markdown(
            """
            🟢 Model loaded  
            🟢 Inference service ready  
            🟢 Metrics + insights enabled 
            """
        )

    st.markdown("<br>", unsafe_allow_html=True)
    st.caption("Federated inference • No raw data leaves the SME")

#app entry
if not is_logged_in():
    show_login()
else:
    #send logged-in users straight to Home page
    st.switch_page("pages/home.py")
