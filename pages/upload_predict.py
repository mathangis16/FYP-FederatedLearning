import streamlit as st
import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime
import torch
import torch.nn as nn
import joblib
from frontend.auth import require_login, logout, login_sidebar 
from frontend.app_utils import log_run

#page setup
st.set_page_config(page_title="Upload & Predict", layout="wide")
require_login()
login_sidebar(show_session=True, show_logout=False)

#paths
ROOT= Path(__file__).resolve().parents[1]
RESULTS_DIR= ROOT / "results"
DATA_DIR= ROOT / "data"
RUN_LOG = ROOT / "app_runs.csv"

FEATURES_CANDIDATES= [
    DATA_DIR / "sme" / "feature_columns.csv",
    DATA_DIR / "sme_non-iid" / "feature_columns.csv",
]

def apply_theme():
    css_path= ROOT / "frontend" / "styles" / "theme.css"
    if css_path.exists():
        st.markdown(f"<style>{css_path.read_text()}</style>", unsafe_allow_html=True)
apply_theme()

#model (same as training)
class MLPRegressor(nn.Module):
    def __init__(self, input_dim: int):
        super().__init__()
        self.layers= nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )

    def forward(self, x):
        return self.layers(x)

@st.cache_data(show_spinner=False)
def load_feature_columns() -> tuple[list[str], Path | None]:
    for p in FEATURES_CANDIDATES:
        if p.exists():
            df= pd.read_csv(p)
            if "col" in df.columns:
                cols= df["col"].astype(str).tolist()
            else:
                cols= df.iloc[:, 0].astype(str).tolist()
            return cols, p
    return [], None

def build_X_like_training(df: pd.DataFrame, feature_cols: list[str]) -> pd.DataFrame:
    #match training: drop Date/Sales/sales_up if present
    drop_cols= [c for c in ["Date", "Sales", "sales_up"] if c in df.columns]
    features= df.drop(columns=drop_cols, errors="ignore")

    #training: pd.get_dummies(drop_first=True)
    X= pd.get_dummies(features, drop_first=True)

    #training: reindex(columns=all_cols, fill_value=0)
    X= X.reindex(columns=feature_cols, fill_value=0)
    X= X.fillna(0)
    return X

@st.cache_resource(show_spinner=False)
def load_torch_model(model_path: str, input_dim: int) -> nn.Module:
    model= MLPRegressor(input_dim=input_dim)
    state= torch.load(model_path, map_location="cpu")
    model.load_state_dict(state, strict=True)
    model.eval()
    return model

def predict_with_pytorch(X_scaled: np.ndarray, model_path: Path, input_dim: int) -> np.ndarray:
    model= load_torch_model(str(model_path), input_dim=input_dim)
    X_tensor= torch.tensor(X_scaled, dtype=torch.float32)
    with torch.no_grad():
        preds= model(X_tensor).numpy().flatten()
    return preds

def nice_file_info(path: Path) -> str:
    ts= datetime.fromtimestamp(path.stat().st_mtime).strftime("%Y-%m-%d %H:%M")
    return f"{path.name} · {ts}"

#styling 
st.markdown(
    """
    <style>
      .block-container { max-width: 1200px; padding-top: 1.2rem; }
      .subtitle-tight { margin-top: -6px; margin-bottom: 10px; color: #475569; }
      .topbar-btn button { height: 42px !important; border-radius: 12px !important; font-weight: 700 !important; }
    </style>
    """,
    unsafe_allow_html=True
)

#header row
raw_sme_id = st.session_state.get("sme_id", "Unknown")
sme_id = str(raw_sme_id).strip().lower().replace(" ", "").replace("_", "")
left, right= st.columns([4, 1])
with left:
    st.markdown("## Upload & Predict")
    st.markdown(
        "<div class='subtitle-tight'>Upload a CSV and generate sales forecasts using the federated global model or personalised federated model </div>",
        unsafe_allow_html=True,
    )
with right:
    st.markdown("<div class='topbar-btn'>", unsafe_allow_html=True)
    if st.button("Logout", use_container_width=True):
        logout()
    st.markdown("</div>", unsafe_allow_html=True)

st.divider()

#resolve global artifacts (shared across SMEs)
GLOBAL_MODEL_PATH= ROOT / "models" / "federated_best.pt"
SCALER_PATH= ROOT / "data" / "sme" / "scaler_global.pkl"

#personalized model folder (your saved best checkpoints)
PERSONALIZED_DIR= ROOT / "models" / "personalized_best"

#model selector
model_mode= st.radio(
    "Model mode",
    ["Global Federated (FedAvg)", "Personalized Federated (this SME)"],
    horizontal=True,
)

with st.expander("Global vs Personalized - What's the difference?"):
    st.markdown("""
**Global Federated (FedAvg)**  
Uses the global model trained across SMEs via federated averaging. Recommended for most users.

**Personalized Federated (this SME)**  
Starts from the global model and is fine-tuned on this SME’s local data. Useful when your SME has distinct sales patterns.
""")

#default: global
MODEL_PATH= GLOBAL_MODEL_PATH

#if personalized is selected, try to load SME-specific checkpoint
if model_mode == "Personalized Federated (this SME)":
    # expects files like: sme1_personalized_best.pt, sme2_personalized_best.pt, ...
    personal_path= PERSONALIZED_DIR / f"{sme_id}_personalized_best.pt"

    if personal_path.exists():
        MODEL_PATH= personal_path
    else:
        st.warning(
            f"Personalized checkpoint not found for {sme_id}. "
            f"Expected: {personal_path}. Falling back to global model."
        )
        MODEL_PATH= GLOBAL_MODEL_PATH

feature_cols, feature_cols_path = load_feature_columns()

#status row
c1, c2, c3= st.columns(3)

with c1:
    st.markdown("<div class='status-title'> Model selected:</div>", unsafe_allow_html=True)
    if MODEL_PATH.exists():
        st.markdown(
            f"<div class='status-value'>✅ {nice_file_info(MODEL_PATH)}</div>",
            unsafe_allow_html=True
        )
    else:
        st.markdown(
            f"<div class='status-value'>Missing: {MODEL_PATH}</div>",
            unsafe_allow_html=True
        )

with c2:
    st.markdown("<div class='status-title'>Global Scaler:</div>", unsafe_allow_html=True)
    if SCALER_PATH.exists():
        st.markdown(
            f"<div class='status-value'>✅ {nice_file_info(SCALER_PATH)}</div>",
            unsafe_allow_html=True
        )
    else:
        st.markdown(
            f"<div class='status-value'>Missing: {SCALER_PATH}</div>",
            unsafe_allow_html=True
        )

with c3:
    st.markdown("<div class='status-title'>Feature schema:</div>", unsafe_allow_html=True)
    if feature_cols_path:
        st.markdown(
            f"<div class='status-value'>✅ {feature_cols_path}</div>",
            unsafe_allow_html=True
        )
        st.markdown(
            f"<div class='status-caption'>{len(feature_cols)} features</div>",
            unsafe_allow_html=True
        )
    else:
        st.markdown(
            "<div class='status-value'>feature_columns.csv not found</div>",
            unsafe_allow_html=True
        )
        st.markdown(
            "<div class='status-caption'>Expected one of: "
            + " | ".join(str(p) for p in FEATURES_CANDIDATES)
            + "</div>",
            unsafe_allow_html=True
        )

st.markdown("<div style='height: 8px;'></div>", unsafe_allow_html=True)

#upload box
with st.container(border=True):
    st.subheader("Upload Sales Data")

    up= st.file_uploader(
        "Upload CSV: ",
        type=["csv"],
        accept_multiple_files=False,
        help="Your CSV should contain the same columns used during training (Date optional for plotting).",
    )

    show_preview= st.checkbox("Show data preview", value=True)

#predict
if up is None:
    st.info("Upload a CSV to begin!")
    st.stop()

#read CSV
try:
    df= pd.read_csv(up)
except Exception as e:
    st.error(f"Could not read CSV: {e}")
    st.stop()

#preview
if show_preview:
    st.write("Preview:")
    st.dataframe(df.head(20), use_container_width=True)

#validate artifacts
missing= []
if not MODEL_PATH.exists():
    missing.append(f"Model not found: {MODEL_PATH}")
if not SCALER_PATH.exists():
    missing.append(f"Global Scaler not found: {SCALER_PATH}")
if not feature_cols:
    missing.append("Feature schema (feature_columns.csv) not found or empty.")

if missing:
    st.error("Cannot run prediction because required artifacts are missing:")
    for m in missing:
        st.write(f"- {m}")
    st.stop()

#run prediction in a card
with st.container(border=True):
    st.subheader("Generate forecasts")

    run= st.button("Run prediction!", type="primary", use_container_width=True)

    if not run:
        st.caption("Click **Run prediction** to generate forecasts.")
        st.stop()

    with st.spinner("Preparing features and running model..."):
        #build X like training
        X= build_X_like_training(df, feature_cols)

        #load scaler and transform
        try:
            scaler= joblib.load(SCALER_PATH)
        except Exception as e:
            log_run(RUN_LOG, sme_id=sme_id, filename=up.name, rows=len(df), status="failed",
                    output=f"scaler_load: {str(e)[:120]}")
            st.error(f"Failed to load scaler: {e}")
            st.stop()
        
        #sanity check: feature mismatch
        if hasattr(scaler, "mean_") and X.shape[1] != scaler.mean_.shape[0]:
            log_run(RUN_LOG, sme_id=sme_id, filename=up.name, rows=len(df), status="failed",
                    output=f"feature_mismatch: X={X.shape[1]} scaler={scaler.mean_.shape[0]}")
            st.error(
                f"Feature mismatch detected:\n"
                f"- Input data has {X.shape[1]} features\n"
                f"- Scaler expects {scaler.mean_.shape[0]} features\n\n"
                "This usually means feature_columns.csv or preprocessing is inconsistent "
                "with training."
            )
            st.stop()

        #scale features
        try:
            X_scaled= scaler.transform(X)
        except Exception as e:
            log_run(RUN_LOG, sme_id=sme_id, filename=up.name, rows=len(df), status="failed",
                    output=f"scaler_transform: {str(e)[:120]}")
            st.error(
                "Scaler transform failed (likely schema mismatch). "
                f"Error: {e}"
            )
            st.stop()

        #predict
        preds= predict_with_pytorch(X_scaled, MODEL_PATH, input_dim=X.shape[1])

    st.success("Done! Forecasts generated.")
    
    log_run(
        RUN_LOG,
        sme_id=sme_id,
        filename=up.name,
        rows=len(df),
        status="success",
        output="forecast_generated"
    )

    #attach predictions to output
    out= df.copy()
    out["PredictedSales_FL"]= preds
    out["ModelUsed"]= "Personalized" if model_mode == "Personalized Federated (this SME)" and MODEL_PATH != GLOBAL_MODEL_PATH else "Global"
    
    #save latest run for dashboard
    RESULTS_DIR= ROOT / "results"
    RESULTS_DIR.mkdir(exist_ok=True)

    latest_path= RESULTS_DIR / f"latest_predictions_{sme_id}.csv"
    out.to_csv(latest_path, index=False)

    #also save a slim file
    slim_path= RESULTS_DIR / f"latest_predictions_slim_{sme_id}.csv"
    cols= [c for c in ["Date", "Store", "Sales", "PredictedSales_FL", "ModelUsed"] if c in out.columns]
    out[cols].to_csv(slim_path, index=False)

    #display + download
    st.write("Results:")
    st.dataframe(out.head(50), use_container_width=True)

    csv_bytes= out.to_csv(index=False).encode("utf-8")
    st.download_button(
        "Download your predictions CSV",
        data=csv_bytes,
        file_name=f"{sme_id}_predictions.csv",
        mime="text/csv",
        use_container_width=True,
    )
    st.markdown("<div style='height: 8px;'></div>", unsafe_allow_html=True)
    
    c1, c2= st.columns(2)
    with c1:
        st.page_link("pages/dashboard.py", label="Go to Dashboard", use_container_width=True)
    with c2:
        st.page_link("pages/home.py", label="Back to Home", use_container_width=True)

#footer
st.caption("Federated inference • No raw data leaves the SME")
