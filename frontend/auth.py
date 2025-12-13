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
    st.rerun()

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
        if show_session:
            st.markdown("### Session")
            st.write(f"**SME:** {st.session_state.get('sme_id', '-')}")
            st.markdown("---")

        if show_logout:
            if st.button("Log out"):
                logout()

