import streamlit as st
import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from frontend.auth import require_login, logout, login_sidebar

#page setup + auth
st.set_page_config(page_title="Local vs Federated", layout="wide")
require_login()
try:
    login_sidebar(show_session=True, show_logout=False)
except TypeError:
    login_sidebar()

ROOT= Path(__file__).resolve().parents[1]
RESULTS_DIR= ROOT / "results"
DATA_DIR= ROOT / "data"

#theme
def apply_theme():
    css_path= ROOT / "frontend" / "styles" / "theme.css"
    if css_path.exists():
        st.markdown(f"<style>{css_path.read_text()}</style>", unsafe_allow_html=True)

apply_theme()

#helpers
def nice_file_info(path: Path) -> str:
    ts= datetime.fromtimestamp(path.stat().st_mtime).strftime("%Y-%m-%d %H:%M")
    return f"{path.name} · {ts}"

def compute_metrics(y: np.ndarray, yhat: np.ndarray) -> dict:
    mask= np.isfinite(y) & np.isfinite(yhat)
    y= y[mask]
    yhat= yhat[mask]
    if len(y) == 0:
        return {"mae": np.nan, "rmse": np.nan, "r2": np.nan, "n": 0}

    err= y - yhat
    mae= float(np.mean(np.abs(err)))
    rmse= float(np.sqrt(np.mean(err ** 2)))

    ss_res= float(np.sum((y - yhat) ** 2))
    ss_tot= float(np.sum((y - np.mean(y)) ** 2))
    r2= float(1 - ss_res / ss_tot) if ss_tot != 0 else float("nan")
    return {"mae": mae, "rmse": rmse, "r2": r2, "n": int(len(y))}

def kpi_card(col, label: str, value: str):
    with col:
        with st.container(border=True):
            st.caption(label)
            st.markdown(f"<div style='font-size:32px;font-weight:800'>{value}</div>", unsafe_allow_html=True)

def to_datetime_series(s):
    return pd.to_datetime(s, errors="coerce")

#local baseline model (MLP)
class LocalMLPRegressor(nn.Module):
    def __init__(self, input_dim: int):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )

    def forward(self, x):
        return self.layers(x)

def time_split(X: np.ndarray, y: np.ndarray, test_ratio: float = 0.2):
    n= len(X)
    split= int((1 - test_ratio) * n)
    return X[:split], X[split:], y[:split], y[split:]

def standardize_train_only(X_train: np.ndarray, X_test: np.ndarray):
    #simple manual scaler to avoid importing sklearn here
    mu= X_train.mean(axis=0)
    sigma= X_train.std(axis=0)
    sigma[sigma == 0] = 1.0
    X_train_s= (X_train - mu) / sigma
    X_test_s= (X_test - mu) / sigma
    return X_train_s, X_test_s

def train_local_mlp(X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray,
                    epochs: int= 10, lr: float= 1e-3, batch_size: int= 32):
    device= torch.device("cpu")

    X_train_t= torch.tensor(X_train, dtype=torch.float32)
    y_train_t= torch.tensor(y_train.reshape(-1, 1), dtype=torch.float32)
    X_test_t= torch.tensor(X_test, dtype=torch.float32)

    model= LocalMLPRegressor(input_dim=X_train.shape[1]).to(device)
    opt= optim.Adam(model.parameters(), lr=lr)
    loss_fn= nn.MSELoss()

    loader= DataLoader(TensorDataset(X_train_t, y_train_t), batch_size=batch_size, shuffle=True)

    model.train()
    for _ in range(epochs):
        for xb, yb in loader:
            pred= model(xb)
            loss= loss_fn(pred, yb)
            opt.zero_grad()
            loss.backward()
            opt.step()

    model.eval()
    with torch.no_grad():
        preds = model(X_test_t).cpu().numpy().flatten()
    return preds

#header
sme_id = st.session_state.get("sme_id", "Unknown")

left, right = st.columns([5, 1])
with left:
    st.markdown("## Local vs Federated (on uploaded data)")
    st.markdown(
        "<div class='subtitle-tight'>This page trains a local baseline model on the uploaded file and compares it to the deployed Federated model predictions on the same test window.</div>",
        unsafe_allow_html=True,
    )
with right:
    st.markdown("<div class='topbar-btn'>", unsafe_allow_html=True)
    if st.button("Logout", use_container_width=True):
        logout()
    st.markdown("</div>", unsafe_allow_html=True)

st.divider()

#load latest uploaded predictions file
latest_path= RESULTS_DIR / f"latest_predictions_{sme_id}.csv"

with st.container(border=True):
    st.subheader("Input file used for comparison")
    if latest_path.exists():
        st.write(f"✅ {nice_file_info(latest_path)}")
    else:
        st.error(
            f"No latest predictions file found for {sme_id}.\n\n"
            f"Expected: {latest_path}\n\n"
            "Go to **Upload & Predict** first so the app generates latest_predictions_*.csv."
        )
        st.stop()

df = pd.read_csv(latest_path)

#validate required columns
required_for_eval= {"PredictedSales_FL", "Sales"}  #sales needed to compute metrics
missing= [c for c in required_for_eval if c not in df.columns]

if missing:
    st.warning(
        "This uploaded file cannot be evaluated because it is missing:\n"
        + "\n".join([f"- {m}" for m in missing])
        + "\n\nIf this is a FUTURE forecast file (no Sales), that's OK! but then comparison metrics are not possible."
    )
    st.stop()

#handle Date
if "Date" in df.columns:
    df["Date"] = to_datetime_series(df["Date"])

#build features for local training
#we must NOT use PredictedSales_FL and Sales as features
drop_cols= [c for c in ["Sales", "PredictedSales_FL"] if c in df.columns]
if "Date" in df.columns:
    drop_cols.append("Date")  #we don't feed raw Date unless date features is engineered in training

X_df= df.drop(columns=drop_cols, errors="ignore").copy()

#convert non-numeric columns using one-hot (local baseline needs numeric)
X_df= pd.get_dummies(X_df, drop_first=True)
X_df= X_df.fillna(0)

#target + FL preds
y_all= pd.to_numeric(df["Sales"], errors="coerce").to_numpy(dtype=float)
yhat_fl_all= pd.to_numeric(df["PredictedSales_FL"], errors="coerce").to_numpy(dtype=float)

#drop rows where target/preds missing
valid_mask= np.isfinite(y_all) & np.isfinite(yhat_fl_all)
X_all= X_df.to_numpy(dtype=float)
X_all= X_all[valid_mask]
y_all= y_all[valid_mask]
yhat_fl_all= yhat_fl_all[valid_mask]

if len(y_all) < 50:
    st.warning("Not enough valid rows after cleaning to train a local model reliably (need ~50+)!")
    st.stop()

#time split 
X_train, X_test, y_train, y_test= time_split(X_all, y_all, test_ratio=0.2)

#standardize using train only (local baseline)
X_train_s, X_test_s= standardize_train_only(X_train, X_test)

#train local baseline
with st.container(border=True):
    st.subheader("Local baseline settings")

    c1, c2, c3= st.columns(3)
    with c1:
        epochs= st.slider("Local epochs", min_value=1, max_value=50, value=10, step=1)
    with c2:
        lr= st.selectbox("Local learning rate", [1e-4, 5e-4, 1e-3, 5e-3, 1e-2], index=2)
    with c3:
        batch= st.selectbox("Batch size", [16, 32, 64, 128], index=1)

    run= st.button("Train local model + compare", type="primary", use_container_width=True)

if not run:
    st.stop()

with st.spinner("Training local model..."):
    yhat_local_test= train_local_mlp(X_train_s, y_train, X_test_s, epochs=epochs, lr=lr, batch_size=batch)

#get aligned test part for FL preds
n_train= len(y_train)
yhat_fl_test= yhat_fl_all[n_train:]  #same time split index
y_test= y_test  #already correct

#metrics
m_local= compute_metrics(y_test, yhat_local_test)
m_fl= compute_metrics(y_test, yhat_fl_test)

#KPI row
st.markdown("### Comparison on TEST window (last 20% of uploaded rows)")
k1, k2, k3, k4 = st.columns(4)
kpi_card(k1, "Test rows", f"{m_fl['n']:,}")
kpi_card(k2, "Federated MAE", f"{m_fl['mae']:.2f}")
kpi_card(k3, "Local MAE", f"{m_local['mae']:.2f}")
gap= ((m_fl["mae"] - m_local["mae"]) / m_local["mae"]) * 100 if np.isfinite(m_local["mae"]) and m_local["mae"] != 0 else np.nan
kpi_card(k4, "MAE gap (FL vs Local)", f"{gap:.1f}%" if np.isfinite(gap) else "—")

k5, k6, k7, k8 = st.columns(4)
kpi_card(k5, "Federated RMSE", f"{m_fl['rmse']:.2f}")
kpi_card(k6, "Local RMSE", f"{m_local['rmse']:.2f}")
kpi_card(k7, "Federated R²", f"{m_fl['r2']:.3f}")
kpi_card(k8, "Local R²", f"{m_local['r2']:.3f}")

st.markdown("<div style='height: 10px;'></div>", unsafe_allow_html=True)

#build comparison dataframe for plots
#create synthetic time index for plotting if Date missing
if "Date" in df.columns and df["Date"].notna().any():
    date_series= df.loc[valid_mask, "Date"].reset_index(drop=True)
else:
    date_series= pd.Series(range(len(y_all)), name="Index")

cmp= pd.DataFrame({
    "t": date_series,
    "Sales": y_all,
    "Predicted_FL": yhat_fl_all,
})

#add local only for test window
cmp["Predicted_Local"]= np.nan
cmp.loc[n_train:, "Predicted_Local"]= yhat_local_test

#tabs
tab1, tab2, tab3 = st.tabs(["Time series", "Error distribution", "Data"])

with tab1:
    with st.container(border=True):
        st.subheader("Actual vs predictions (test window highlighted)")

        show_ma= st.checkbox("Smooth (7-point moving average)", value=True)

        plot_df= cmp.copy()
        plot_df= plot_df.dropna(subset=["Sales", "Predicted_FL"])
        plot_df= plot_df.sort_values("t")

        #mark train/test split
        split_t= plot_df["t"].iloc[n_train] if n_train < len(plot_df) else plot_df["t"].iloc[-1]

        #rolling average
        if show_ma:
            for col in ["Sales", "Predicted_FL", "Predicted_Local"]:
                if col in plot_df.columns:
                    plot_df[col]= pd.to_numeric(plot_df[col], errors="coerce").rolling(7, min_periods=1).mean()

        fig, ax = plt.subplots()
        ax.plot(plot_df["t"], plot_df["Sales"], label="Actual")
        ax.plot(plot_df["t"], plot_df["Predicted_FL"], label="Federated")
        ax.plot(plot_df["t"], plot_df["Predicted_Local"], label="Local (test only)")
        ax.axvline(split_t, linestyle="--")
        ax.set_xlabel("Date" if "Date" in df.columns else "Row index")
        ax.set_ylabel("Sales")
        ax.legend()
        st.pyplot(fig, clear_figure=True)

with tab2:
    with st.container(border=True):
        st.subheader("Absolute error distribution (test window)")

        err_fl= np.abs(y_test - yhat_fl_test)
        err_local= np.abs(y_test - yhat_local_test)

        fig, ax= plt.subplots()
        ax.hist(err_fl[np.isfinite(err_fl)], bins=40, alpha=0.6, label="Federated")
        ax.hist(err_local[np.isfinite(err_local)], bins=40, alpha=0.6, label="Local")
        ax.set_xlabel("|Error|")
        ax.set_ylabel("Count")
        ax.legend()
        st.pyplot(fig, clear_figure=True)

with tab3:
    with st.container(border=True):
        st.subheader("Export comparison table")

        export_df= cmp.copy()
        export_df= export_df.rename(columns={"t": "DateOrIndex"})
        csv_bytes= export_df.to_csv(index=False).encode("utf-8")

        st.download_button(
            "Download Local vs FL comparison CSV",
            data=csv_bytes,
            file_name=f"compare_local_vs_fl_{sme_id}.csv",
            mime="text/csv",
            use_container_width=True,
        )

        st.caption("Preview:")
        st.dataframe(export_df.tail(50), use_container_width=True, hide_index=True)

st.caption("Comparison uses the same uploaded data • Local baseline is trained only on the first 80% (time split).")
