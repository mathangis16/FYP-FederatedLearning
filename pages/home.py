import streamlit as st
import pandas as pd
from pathlib import Path
from datetime import datetime

from frontend.auth import require_login, login_sidebar, logout

require_login()
login_sidebar(show_session=True, show_logout=False)  # if you only want top-right logout, set show_logout=False

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT 
DATA_DIR = ROOT / "data"
RUN_LOG = RESULTS_DIR / "app_runs.csv"

MODEL_PATH = RESULTS_DIR / "federated_global_model_sme1.pt"
FEATURES_PATH = DATA_DIR / "sme" / "feature_columns.csv"

def apply_theme():
    css_path = ROOT / "frontend" / "styles" / "theme.css"
    if css_path.exists():
        st.markdown(f"<style>{css_path.read_text()}</style>", unsafe_allow_html=True)

def file_status(path: Path):
    if path.exists():
        ts = datetime.fromtimestamp(path.stat().st_mtime).strftime("%Y-%m-%d %H:%M")
        return True, ts
    return False, "-"

def load_run_log():
    if RUN_LOG.exists():
        df = pd.read_csv(RUN_LOG).tail(10).iloc[::-1]
        return df
    return pd.DataFrame(columns=["timestamp", "sme_id", "filename", "rows", "status", "output"])

apply_theme()

sme_id = st.session_state.get("sme_id", "Unknown")
#scaler_path = ROOT / f"scaler_{sme_id.lower()}.pkl"
scalar_sme= sme_id[-1]
scaler_path = ROOT / f"scaler_sme{scalar_sme}.pkl"

model_ok, model_ts = file_status(MODEL_PATH)
feat_ok, feat_ts = file_status(FEATURES_PATH)
sc_ok, sc_ts = file_status(scaler_path)

# ---------- Header row (Welcome + Logout) ----------
left, right = st.columns([4, 1])
with left:
    st.markdown(f"## Welcome back! **{sme_id}**")
    st.markdown(
        "<div class='subtitle-tight'>Upload your sales data to generate forecasts using the federated global model!</div>",
        unsafe_allow_html=True
    )

with right:
    st.markdown("<div class='logout-wrap'>", unsafe_allow_html=True)
    if st.button("Logout", use_container_width=True):
        logout()
    st.markdown("</div>", unsafe_allow_html=True)

st.divider()

# ---------- Status strip ----------
st.markdown(
    f"""
    <span class="pill">Model: <b>{"Loaded ✅" if model_ok else "Missing ❌"}</b> · {model_ts}</span>
    <span class="pill">Features: <b>{"Loaded ✅" if feat_ok else "Missing ❌"}</b> · {feat_ts}</span>
    <span class="pill">Scaler ({sme_id}): <b>{"Loaded ✅" if sc_ok else "Missing ❌"}</b> · {sc_ts}</span>
    """,
    unsafe_allow_html=True
)

st.markdown("<div style='height: 8px;'></div>", unsafe_allow_html=True)

# ---------- Action cards ----------
c1, c2, c3 = st.columns(3)

with c1:
    with st.container(border=True):
        st.subheader("Upload & Predict")
        st.write("Upload a CSV and generate forecasts using the federated global model.")
        if st.button("Upload", use_container_width=True):
            st.switch_page("pages/upload_predict.py")

with c2:
    with st.container(border=True):
        st.subheader("Dashboard")
        st.write("View global performance metrics, trends, and recent model runs.")
        if st.button("Open Dashboard", use_container_width=True):
            st.switch_page("pages/dashboard.py")

with c3:
    with st.container(border=True):
        st.subheader("Model Comparison")
        st.write("Compare centralized baseline against federated predictions & metrics.")
        if st.button("Compare Models", use_container_width=True):
            st.switch_page("pages/central_vs_federated.py")

st.markdown("<div style='height: 12px;'></div>", unsafe_allow_html=True)

# ---------- Bottom section ----------
r1, r2 = st.columns([1.2, 1.8])

with r1:
    with st.container(border=True):
        st.subheader("Upload requirements")
        st.markdown(
            """
            **File type:** CSV  
            **Recommended columns:** `Date`, `Store`, plus the same feature schema used during training  
            **Tip:** Use the SME template you already generated (`sme_*.csv`) to avoid schema mismatch.
            """
        )
        sample_path = DATA_DIR / "sme_non-iid" / "sme_1.csv"
        if sample_path.exists():
            st.download_button(
                "Download sample template",
                data=sample_path.read_bytes(),
                file_name="sample_sme_template.csv",
                mime="text/csv",
                use_container_width=True
            )
        else:
            st.info("Sample template not found yet (expected: data/sme_non-iid/sme_1.csv).")

with r2:
    with st.container(border=True):
        st.subheader("Recent activity")
        st.caption("Latest prediction runs recorded by the app.")
        df_runs = load_run_log()
        if df_runs.empty:
            st.info("No runs yet. Go to **Upload & Predict** to generate your first forecast.")
        else:
            st.dataframe(df_runs, use_container_width=True, hide_index=True)

st.caption("Federated inference • No raw data leaves the SME")
