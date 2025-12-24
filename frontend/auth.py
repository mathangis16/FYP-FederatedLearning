import streamlit as st

SME_OPTIONS= ["SME_1", "SME_2", "SME_3", "SME_4"]

def is_logged_in() -> bool:
    return "sme_id" in st.session_state and st.session_state["sme_id"] in SME_OPTIONS

def login(sme_id: str):
    st.session_state["sme_id"]= sme_id
    st.session_state["logged_in"]= True

def logout():
    for k in ["sme_id", "logged_in"]:
        if k in st.session_state:
            del st.session_state[k]

    # Redirect to landing/login page
    st.switch_page("app.py")

def require_login():
    """
    Call at the top of every page.
    If not logged in, show a message and stop rendering the page.
    """
    if not is_logged_in():
        st.warning("Please log in to continue!")
        st.stop()

def login_sidebar(show_session: bool = True, show_logout: bool = True):
    """
    Sidebar status + logout.
    You can hide the session block if you're already showing logout elsewhere.
    """
    with st.sidebar:
        st.page_link("pages/home.py", label="🏠 Home")
        st.page_link("pages/upload_predict.py", label="📤 Upload & Predict")
        st.page_link("pages/dashboard.py", label="📊 Dashboard")
        st.page_link("pages/central_vs_federated.py", label="⚖️ Model Comparison")
        
        # Optional: show who is logged in
        sme_id = st.session_state.get("sme_id", "-")
        st.caption(f"Signed in as **{sme_id}**")

    '''
    with st.sidebar:
        st.markdown(
            """
            <div class="sidebar-brand">
                <div class="sidebar-title">Federated Forecasting</div>
                <div class="sidebar-subtitle">SME Sales Platform</div>
            </div>
            """,
            unsafe_allow_html=True
        )
    '''
    '''
    with st.sidebar:
        
        if show_session:
            st.markdown("### Session")
            st.write(f"**SME:** {st.session_state.get('sme_id', '-')}")
            st.markdown("---")

        if show_logout:
            if st.button("Log out"):
                logout()
    '''
    