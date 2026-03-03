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
import joblib
from frontend.auth import require_login, logout, login_sidebar

#page setup + auth
st.set_page_config(page_title="Local vs Global vs Personalized", layout="wide")
require_login()
try:
    login_sidebar(show_session=True, show_logout=False)
except TypeError:
    login_sidebar()

ROOT= Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"

#global artifacts (must match inference)
FEATURE_COLS_PATH= ROOT / "data" / "sme" / "feature_columns.csv"
SCALER_PATH= ROOT / "data" / "sme" / "scaler_global.pkl"

#model paths
GLOBAL_MODEL_PATH= ROOT / "models" / "federated_best.pt"
PERSONALIZED_DIR= ROOT / "models" / "personalized_best"  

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

def time_split(X: np.ndarray, y: np.ndarray, test_ratio: float = 0.2):
    n= len(X)
    split= int((1 - test_ratio) * n)
    return X[:split], X[split:], y[:split], y[split:]

def set_seed(seed: int = 0):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

#plot helpers (3-model version)
def make_daily_3(df: pd.DataFrame,
                 date_col="Date",
                 actual_col="Sales",
                 global_col="Pred_Global",
                 pers_col="Pred_Personalized",
                 local_col="Pred_Local") -> pd.DataFrame:
    out= df.copy()
    out[date_col]= pd.to_datetime(out[date_col], errors="coerce")
    out= out.dropna(subset=[date_col]).sort_values(date_col)

    for c in [actual_col, global_col, pers_col, local_col]:
        if c in out.columns:
            out[c]= pd.to_numeric(out[c], errors="coerce")

    agg= {actual_col: "sum", global_col: "sum", pers_col: "sum", local_col: "sum"}

    daily= out.groupby(out[date_col].dt.date).agg(agg).reset_index()
    first_col= daily.columns[0]
    daily= daily.rename(columns={first_col: "Date"})
    daily["Date"]= pd.to_datetime(daily["Date"])
    daily= daily.sort_values("Date")
    return daily

def plot_compare_timeseries_3(daily: pd.DataFrame,
                              split_date: pd.Timestamp,
                              smooth=True,
                              ma_window=7,
                              show_full=False,
                              max_points=1200):
    d= daily.copy().sort_values("Date")
    if not show_full:
        d= d[d["Date"] >= split_date].copy()

    plot_df= d.set_index("Date")[["Sales", "Pred_Global", "Pred_Personalized", "Pred_Local"]].copy()

    if smooth:
        plot_df= plot_df.rolling(ma_window, min_periods=1).mean()

    if len(plot_df) > max_points:
        step= int(np.ceil(len(plot_df) / max_points))
        plot_df= plot_df.iloc[::step]

    fig, ax= plt.subplots()
    ax.plot(plot_df.index, plot_df["Sales"], label="Actual")
    ax.plot(plot_df.index, plot_df["Pred_Global"], label="Global (FedAvg)")
    ax.plot(plot_df.index, plot_df["Pred_Personalized"], label="Personalized")
    ax.plot(plot_df.index, plot_df["Pred_Local"], label="Local")

    if show_full:
        ax.axvline(split_date, linestyle="--")

    ax.set_xlabel("Date")
    ax.set_ylabel("Sales (daily total)")
    title= "Actual vs Global vs Personalized vs Local"
    title+= " (MA7)" if smooth else " (raw daily)"
    title+= " — FULL" if show_full else " — TEST window"
    ax.set_title(title)
    ax.legend()
    return fig

def scatter_3(y_true, y_g, y_p, y_l, title="Actual vs Predicted (Test window)"):
    mask= np.isfinite(y_true) & np.isfinite(y_g) & np.isfinite(y_p) & np.isfinite(y_l)
    y= y_true[mask]
    g= y_g[mask]
    p= y_p[mask]
    l= y_l[mask]
    if len(y) == 0:
        fig, ax= plt.subplots()
        ax.set_title("No valid points for scatter")
        return fig

    lo= float(np.min([y.min(), g.min(), p.min(), l.min()]))
    hi= float(np.max([y.max(), g.max(), p.max(), l.max()]))

    fig, ax= plt.subplots()
    ax.scatter(y, g, s=10, alpha=0.25, label="Global")
    ax.scatter(y, p, s=10, alpha=0.25, label="Personalized")
    ax.scatter(y, l, s=10, alpha=0.25, label="Local")
    ax.plot([lo, hi], [lo, hi], linestyle="--", label="Perfect (y=x)")
    ax.set_xlabel("Actual Sales")
    ax.set_ylabel("Predicted Sales")
    ax.set_title(title)
    ax.legend()
    return fig

def abs_error_hist_3(y_true, y_g, y_p, y_l, bins=50, clip_q=0.98):
    mask= np.isfinite(y_true) & np.isfinite(y_g) & np.isfinite(y_p) & np.isfinite(y_l)
    y= y_true[mask]
    g= y_g[mask]
    p= y_p[mask]
    l= y_l[mask]
    if len(y) == 0:
        fig, ax= plt.subplots()
        ax.set_title("No valid points for histogram")
        return fig

    err_g= np.abs(y - g)
    err_p= np.abs(y - p)
    err_l= np.abs(y - l)

    all_err= np.concatenate([err_g, err_p, err_l])
    xmax= float(np.quantile(all_err, clip_q)) if len(all_err) else 1.0

    fig, ax= plt.subplots()
    ax.hist(err_g, bins=bins, alpha=0.55, label="Global", range=(0, xmax))
    ax.hist(err_p, bins=bins, alpha=0.55, label="Personalized", range=(0, xmax))
    ax.hist(err_l, bins=bins, alpha=0.55, label="Local", range=(0, xmax))
    ax.set_title(f"|Error| distribution (Test) — zoom to {int(clip_q*100)}th percentile")
    ax.set_xlabel("|Error|")
    ax.set_ylabel("Count")
    ax.legend()
    return fig

#model inference for global/personalized
class InferenceMLP(nn.Module):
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

@st.cache_resource(show_spinner=False)
def load_model_state(model_path: str, input_dim: int) -> nn.Module:
    m= InferenceMLP(input_dim=input_dim)
    state= torch.load(model_path, map_location="cpu")
    m.load_state_dict(state, strict=True)
    m.eval()
    return m

def predict_model(X_scaled: np.ndarray, model_path: Path) -> np.ndarray:
    model= load_model_state(str(model_path), input_dim=X_scaled.shape[1])
    X_t= torch.tensor(X_scaled, dtype=torch.float32)
    with torch.no_grad():
        return model(X_t).numpy().flatten()

#local baseline model (MLP)
class LocalMLPRegressor(nn.Module):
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

def train_local_mlp(X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray,
                    epochs: int = 10, lr: float = 1e-3, batch_size: int = 32):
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
        preds= model(X_test_t).cpu().numpy().flatten()
    return preds

#header
raw_sme_id= st.session_state.get("sme_id", "Unknown")
sme_id= str(raw_sme_id).strip().lower().replace(" ", "").replace("_", "")  # SME_1 -> sme1

left, right= st.columns([5, 1])
with left:
    st.markdown("## Local vs Global vs Personalized (on uploaded data)")
    st.markdown(
        "<div class='subtitle-tight'>This page compares 3 deployed inference modes on the SAME test window: Global FedAvg vs Personalized (this SME) vs a Local baseline trained on the file.</div>",
        unsafe_allow_html=True,
    )
with right:
    st.markdown("<div class='topbar-btn'>", unsafe_allow_html=True)
    if st.button("Logout", use_container_width=True):
        logout()
    st.markdown("</div>", unsafe_allow_html=True)

st.divider()

#load latest uploaded predictions file (for ground truth + features)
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
required_for_eval= {"Sales"}
missing= [c for c in required_for_eval if c not in df.columns]
if missing:
    st.warning(
        "This file cannot be evaluated because it is missing Sales.\n"
        "If this is a future forecast file (no Sales), that's OK, but comparison metrics are not possible."
    )
    st.stop()

#ensure artifacts exist
with st.container(border=True):
    st.subheader("Artifacts status")
    c1, c2, c3= st.columns(3)
    with c1:
        st.write("Feature schema:", "✅" if FEATURE_COLS_PATH.exists() else "❌")
        if FEATURE_COLS_PATH.exists(): st.caption(str(FEATURE_COLS_PATH))
    with c2:
        st.write("Global scaler:", "✅" if SCALER_PATH.exists() else "❌")
        if SCALER_PATH.exists(): st.caption(str(SCALER_PATH))
    with c3:
        st.write("Global model:", "✅" if GLOBAL_MODEL_PATH.exists() else "❌")
        if GLOBAL_MODEL_PATH.exists(): st.caption(str(GLOBAL_MODEL_PATH))

if not FEATURE_COLS_PATH.exists() or not SCALER_PATH.exists() or not GLOBAL_MODEL_PATH.exists():
    st.stop()

feature_cols= pd.read_csv(FEATURE_COLS_PATH)["col"].astype(str).tolist()
scaler= joblib.load(SCALER_PATH)

#personalized model path
PERSONAL_MODEL_PATH= PERSONALIZED_DIR / f"{sme_id}_personalized_best.pt"
has_personal= PERSONAL_MODEL_PATH.exists()

if not has_personal:
    st.warning(f"Personalized model not found for {sme_id} (expected {PERSONAL_MODEL_PATH}). Page will compare Global vs Local only.")

#handle date (sort chronologically for time split)
has_date= False
if "Date" in df.columns:
    df["Date"]= to_datetime_series(df["Date"])
    has_date= df["Date"].notna().any()
    if has_date:
        df= df.sort_values("Date").reset_index(drop=True)

#build features using same schema as training/inference
drop_cols= [c for c in ["Sales", "PredictedSales_FL", "PredictedSales_Local", "ModelUsed"] if c in df.columns]
if "Date" in df.columns:
    drop_cols.append("Date")

features= df.drop(columns=drop_cols, errors="ignore").copy()
X_df= pd.get_dummies(features, drop_first=True).reindex(columns=feature_cols, fill_value=0).fillna(0)

y_all= pd.to_numeric(df["Sales"], errors="coerce").to_numpy(dtype=float)

valid_mask= np.isfinite(y_all)
X_all= X_df.to_numpy(dtype=float)[valid_mask]
y_all= y_all[valid_mask]

if has_date:
    date_all= df.loc[valid_mask, "Date"].reset_index(drop=True)
else:
    date_all= pd.Series(range(len(y_all)), name="Index")

if len(y_all) < 50:
    st.warning("Not enough valid rows after cleaning to compare reliably (need ~50+)!")
    st.stop()

#time split + scale using global scaler
X_train, X_test, y_train, y_test= time_split(X_all, y_all, test_ratio=0.2)
X_train_s= scaler.transform(X_train)
X_test_s= scaler.transform(X_test)

#compute global + personalized predictions on test window
with st.spinner("Running Global/Personalized inference..."):
    yhat_global_test= predict_model(X_test_s, GLOBAL_MODEL_PATH)

    if has_personal:
        yhat_personal_test= predict_model(X_test_s, PERSONAL_MODEL_PATH)
    else:
        yhat_personal_test= np.full_like(yhat_global_test, np.nan, dtype=float)

#local baseline training UI
with st.container(border=True):
    st.subheader("Local baseline settings")

    c1, c2, c3= st.columns(3)
    with c1:
        epochs= st.slider("Local epochs", min_value=1, max_value=50, value=10, step=1)
    with c2:
        lr= st.selectbox("Local learning rate", [1e-4, 5e-4, 1e-3, 5e-3, 1e-2], index=2)
    with c3:
        batch= st.selectbox("Batch size", [16, 32, 64, 128], index=1)
    
    with st.expander("Advanced"):
        seed= st.number_input("Local training seed", min_value=0, max_value=9999, value=0, step=1)

    run= st.button("Train local model + compare", type="primary", use_container_width=True)

if not run:
    st.stop()

with st.spinner("Training local model..."):
    set_seed(int(seed))
    yhat_local_test= train_local_mlp(X_train_s, y_train, X_test_s, epochs=epochs, lr=lr, batch_size=batch)
    
#metrics on test window
m_global= compute_metrics(y_test, yhat_global_test)
m_local= compute_metrics(y_test, yhat_local_test)
m_pers= compute_metrics(y_test, yhat_personal_test) if has_personal else {"mae": np.nan, "rmse": np.nan, "r2": np.nan, "n": m_global["n"]}

st.markdown("### Comparison on TEST window (last 20% of rows after date-sorting)")
k1, k2, k3, k4= st.columns(4)
kpi_card(k1, "Test rows", f"{m_global['n']:,}")
kpi_card(k2, "Global MAE", f"{m_global['mae']:.2f}")
kpi_card(k3, "Personalized MAE", f"{m_pers['mae']:.2f}" if np.isfinite(m_pers["mae"]) else "—")
kpi_card(k4, "Local MAE", f"{m_local['mae']:.2f}")

k5, k6, k7, k8= st.columns(4)
kpi_card(k5, "Global R²", f"{m_global['r2']:.3f}")
kpi_card(k6, "Personalized R²", f"{m_pers['r2']:.3f}" if np.isfinite(m_pers["r2"]) else "—")
kpi_card(k7, "Local R²", f"{m_local['r2']:.3f}")
kpi_card(k8, "Winner (MAE)", "Personalized" if (np.isfinite(m_pers["mae"]) and m_pers["mae"] < min(m_global["mae"], m_local["mae"])) else ("Local" if m_local["mae"] < m_global["mae"] else "Global"))

#build comparison dataframe (test-level)
n_train= len(y_train)
cmp= pd.DataFrame({
    "Date": date_all.iloc[n_train:] if has_date else date_all.iloc[n_train:],
    "Sales": y_test,
    "Pred_Global": yhat_global_test,
    "Pred_Personalized": yhat_personal_test,
    "Pred_Local": yhat_local_test,
})

#tabs
tab1, tab2, tab3= st.tabs(["Time series", "Diagnostics", "Data / Export"])

with tab1:
    with st.container(border=True):
        st.subheader("Time series (daily total)")

        if not has_date:
            st.info("No usable Date column found, so daily aggregation/time series is not available.")
        else:
            smooth= st.checkbox("Smooth (7-day moving average)", value=True)
            show_full= st.checkbox("Show full timeline (train + test)", value=False)

            #for full timeline, only have predictions for test rows so plot test window only.
            daily_test= make_daily_3(
                cmp.dropna(subset=["Sales", "Pred_Global", "Pred_Local"]),
                date_col="Date",
                actual_col="Sales",
                global_col="Pred_Global",
                pers_col="Pred_Personalized",
                local_col="Pred_Local",
            )
            split_date= daily_test["Date"].min()

            fig= plot_compare_timeseries_3(
                daily=daily_test,
                split_date=split_date,
                smooth=smooth,
                ma_window=7,
                show_full=False,
            )
            st.pyplot(fig, clear_figure=True)

with tab2:
    with st.container(border=True):
        st.subheader("Scatter: Actual vs Predicted (Test window)")
        y_true= cmp["Sales"].to_numpy(dtype=float)
        y_g= cmp["Pred_Global"].to_numpy(dtype=float)
        y_p= cmp["Pred_Personalized"].to_numpy(dtype=float)
        y_l= cmp["Pred_Local"].to_numpy(dtype=float)

        fig= scatter_3(y_true, y_g, y_p, y_l, title="Actual vs Predicted — Test window")
        st.pyplot(fig, clear_figure=True)

    with st.container(border=True):
        st.subheader("Errors: |Error| distribution (Test window)")
        fig= abs_error_hist_3(y_true, y_g, y_p, y_l, bins=50, clip_q=0.98)
        st.pyplot(fig, clear_figure=True)

with tab3:
    with st.container(border=True):
        st.subheader("Export comparison table (TEST window)")

        export_df= cmp.copy().rename(columns={"Date": "DateOrIndex"})
        csv_bytes= export_df.to_csv(index=False).encode("utf-8")

        st.download_button(
            "Download Global vs Personalized vs Local comparison CSV",
            data=csv_bytes,
            file_name=f"compare_global_personal_local_{sme_id}.csv",
            mime="text/csv",
            use_container_width=True,
        )

        st.caption("Preview (last 50 rows):")
        st.dataframe(export_df.tail(50), use_container_width=True, hide_index=True)

st.caption("Comparison uses SAME preprocessing (schema + global scaler). Global and Personalized are deployed checkpoints; Local is trained on train split only.")


'''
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

#plot helpers
def make_daily(df: pd.DataFrame,
               date_col="Date",
               actual_col="Sales",
               fl_col="PredictedSales_FL",
               local_col="PredictedSales_Local") -> pd.DataFrame:
    out= df.copy()
    out[date_col]= pd.to_datetime(out[date_col], errors="coerce")
    out= out.dropna(subset=[date_col]).sort_values(date_col)

    for c in [actual_col, fl_col, local_col]:
        if c in out.columns:
            out[c]= pd.to_numeric(out[c], errors="coerce")

    agg= {actual_col: "sum", fl_col: "sum", local_col: "sum"}

    #group by calendar day (date only)
    daily= out.groupby(out[date_col].dt.date).agg(agg).reset_index()

    #the first column might be called date_col or 0 or something else — normalize it
    first_col= daily.columns[0]
    daily= daily.rename(columns={first_col: "Date"})

    daily["Date"]= pd.to_datetime(daily["Date"])
    daily= daily.sort_values("Date")
    return daily

def plot_compare_timeseries(daily: pd.DataFrame,
                            split_date: pd.Timestamp,
                            smooth=True,
                            ma_window=7,
                            show_full=False,
                            max_points=1200):
    d= daily.copy().sort_values("Date")

    if not show_full:
        d= d[d["Date"] >= split_date].copy()

    plot_df= d.set_index("Date")[["Sales", "PredictedSales_FL", "PredictedSales_Local"]].copy()

    if smooth:
        plot_df= plot_df.rolling(ma_window, min_periods=1).mean()

    if len(plot_df) > max_points:
        step= int(np.ceil(len(plot_df) / max_points))
        plot_df= plot_df.iloc[::step]

    fig, ax= plt.subplots()
    ax.plot(plot_df.index, plot_df["Sales"], label="Actual")
    ax.plot(plot_df.index, plot_df["PredictedSales_FL"], label="Federated")
    ax.plot(plot_df.index, plot_df["PredictedSales_Local"], label="Local")

    if show_full:
        ax.axvline(split_date, linestyle="--")

    ax.set_xlabel("Date")
    ax.set_ylabel("Sales (daily total)")
    title= "Actual vs Federated vs Local"
    title += " (MA7)" if smooth else " (raw daily)"
    title += " — FULL" if show_full else " — TEST window"
    ax.set_title(title)
    ax.legend()
    return fig

def plot_actual_vs_pred_scatter(y_true: np.ndarray,
                                y_fl: np.ndarray,
                                y_local: np.ndarray,
                                title="Actual vs Predicted (Test window)"):
    mask= np.isfinite(y_true) & np.isfinite(y_fl) & np.isfinite(y_local)
    y= y_true[mask]
    fl= y_fl[mask]
    lc= y_local[mask]
    if len(y) == 0:
        fig, ax= plt.subplots()
        ax.set_title("No valid points for scatter")
        return fig

    lo= float(np.min([y.min(), fl.min(), lc.min()]))
    hi= float(np.max([y.max(), fl.max(), lc.max()]))

    fig, ax= plt.subplots()
    ax.scatter(y, fl, s=10, alpha=0.35, label="Federated")
    ax.scatter(y, lc, s=10, alpha=0.35, label="Local")
    ax.plot([lo, hi], [lo, hi], linestyle="--", label="Perfect (y=x)")
    ax.set_xlabel("Actual Sales")
    ax.set_ylabel("Predicted Sales")
    ax.set_title(title)
    ax.legend()
    return fig

def plot_abs_error_boxplot(y_true: np.ndarray, y_fl: np.ndarray, y_local: np.ndarray):
    mask= np.isfinite(y_true) & np.isfinite(y_fl) & np.isfinite(y_local)
    y= y_true[mask]
    fl= y_fl[mask]
    lc= y_local[mask]
    err_fl= np.abs(y - fl)
    err_lc= np.abs(y - lc)

    fig, ax= plt.subplots()
    ax.boxplot([err_fl, err_lc], labels=["Federated", "Local"], showfliers=False)
    ax.set_title("Absolute error (Test window) — boxplot (outliers hidden)")
    ax.set_ylabel("|Error|")
    return fig

def plot_abs_error_hist_zoom(y_true: np.ndarray, y_fl: np.ndarray, y_local: np.ndarray, bins=50, clip_q=0.98):
    mask= np.isfinite(y_true) & np.isfinite(y_fl) & np.isfinite(y_local)
    y= y_true[mask]
    fl= y_fl[mask]
    lc= y_local[mask]
    err_fl= np.abs(y - fl)
    err_lc= np.abs(y - lc)

    all_err= np.concatenate([err_fl, err_lc])
    xmax= float(np.quantile(all_err, clip_q)) if len(all_err) else 1.0

    fig, ax= plt.subplots()
    ax.hist(err_fl, bins=bins, alpha=0.6, label="Federated", range=(0, xmax))
    ax.hist(err_lc, bins=bins, alpha=0.6, label="Local", range=(0, xmax))
    ax.set_title(f"Absolute error distribution (Test) — zoom to {int(clip_q*100)}th percentile")
    ax.set_xlabel("|Error|")
    ax.set_ylabel("Count")
    ax.legend()
    return fig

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
        preds= model(X_test_t).cpu().numpy().flatten()
    return preds

#header
sme_id= st.session_state.get("sme_id", "Unknown")

left, right= st.columns([5, 1])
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

df= pd.read_csv(latest_path)

#validate required columns
required_for_eval= {"PredictedSales_FL", "Sales"}
missing= [c for c in required_for_eval if c not in df.columns]
if missing:
    st.warning(
        "This uploaded file cannot be evaluated because it is missing:\n"
        + "\n".join([f"- {m}" for m in missing])
        + "\n\nIf this is a future forecast file (no Sales), that's OK! but then comparison metrics are not possible."
    )
    st.stop()

#handle date
has_date= False
if "Date" in df.columns:
    df["Date"]= to_datetime_series(df["Date"])
    has_date= df["Date"].notna().any()

#build features for local training
drop_cols= [c for c in ["Sales", "PredictedSales_FL"] if c in df.columns]
if "Date" in df.columns:
    drop_cols.append("Date")

X_df= df.drop(columns=drop_cols, errors="ignore").copy()

#one-hot encode non-numeric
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

#aligned date series (for split_date calculation)
if has_date:
    date_all= df.loc[valid_mask, "Date"].reset_index(drop=True)
else:
    date_all= pd.Series(range(len(y_all)), name="Index")

if len(y_all) < 50:
    st.warning("Not enough valid rows after cleaning to train a local model reliably (need ~50+)!")
    st.stop()

#time split
X_train, X_test, y_train, y_test= time_split(X_all, y_all, test_ratio=0.2)

#standardize using train only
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
yhat_fl_test= yhat_fl_all[n_train:]

#metrics
m_local= compute_metrics(y_test, yhat_local_test)
m_fl= compute_metrics(y_test, yhat_fl_test)

#KPI row
st.markdown("### Comparison on TEST window (last 20% of uploaded rows)")
k1, k2, k3, k4= st.columns(4)
kpi_card(k1, "Test rows", f"{m_fl['n']:,}")
kpi_card(k2, "Federated MAE", f"{m_fl['mae']:.2f}")
kpi_card(k3, "Local MAE", f"{m_local['mae']:.2f}")
gap= ((m_fl["mae"] - m_local["mae"]) / m_local["mae"]) * 100 if np.isfinite(m_local["mae"]) and m_local["mae"] != 0 else np.nan
kpi_card(k4, "MAE gap (FL vs Local)", f"{gap:.1f}%" if np.isfinite(gap) else "—")

k5, k6, k7, k8= st.columns(4)
kpi_card(k5, "Federated RMSE", f"{m_fl['rmse']:.2f}")
kpi_card(k6, "Local RMSE", f"{m_local['rmse']:.2f}")
kpi_card(k7, "Federated R²", f"{m_fl['r2']:.3f}")
kpi_card(k8, "Local R²", f"{m_local['r2']:.3f}")

st.markdown("<div style='height: 10px;'></div>", unsafe_allow_html=True)

#build comparison dataframe (test-level)
cmp= pd.DataFrame({
    "Date": date_all,
    "Sales": y_all,
    "PredictedSales_FL": yhat_fl_all
})

cmp["PredictedSales_Local"]= np.nan
cmp.loc[n_train:, "PredictedSales_Local"]= yhat_local_test

#only test window for scatter/error plots
test_df= cmp.iloc[n_train:].copy()
y_test_series= test_df["Sales"].to_numpy(dtype=float)
yhat_fl_series= test_df["PredictedSales_FL"].to_numpy(dtype=float)
yhat_local_series= test_df["PredictedSales_Local"].to_numpy(dtype=float)

#tabs
tab1, tab2, tab3= st.tabs(["Time series", "Diagnostics", "Data / Export"])

#TAB 1: Time series (daily total)
with tab1:
    with st.container(border=True):
        st.subheader("Time series (daily total)")

        if not has_date:
            st.info("No usable Date column found, so daily aggregation/time series is not available.")
        else:
            smooth= st.checkbox("Smooth (7-day moving average)", value=True)
            show_full= st.checkbox("Show full timeline (train + test)", value=False)

            #train/test split is by row index, not by date
            #local predictions exist only for the TEST rows (cmp.loc[n_train:])

            if show_full:
                st.caption(
                    "Note: Local predictions are only generated for the TEST window in this page. "
                    "So the FULL timeline view will show Actual + Federated over the full period, "
                    "and Local will only appear in the TEST portion."
                )

                #full timeline daily aggregation (Local will be NaN for train days)
                daily_full= make_daily(
                    cmp.dropna(subset=["Sales", "PredictedSales_FL"]),
                    date_col="Date",
                    actual_col="Sales",
                    fl_col="PredictedSales_FL",
                    local_col="PredictedSales_Local",
                )

                split_date= pd.to_datetime(date_all.iloc[n_train])  #first row of test window
                fig= plot_compare_timeseries(
                    daily=daily_full,
                    split_date=split_date,
                    smooth=smooth,
                    ma_window=7,
                    show_full=True,
                )
                st.pyplot(fig, clear_figure=True)

            else:
                #test-only daily aggregation (best clean comparison of Actual vs FL vs Local)
                cmp_test= cmp.iloc[n_train:].copy()

                daily_test= make_daily(
                    cmp_test.dropna(subset=["Sales", "PredictedSales_FL", "PredictedSales_Local"]),
                    date_col="Date",
                    actual_col="Sales",
                    fl_col="PredictedSales_FL",
                    local_col="PredictedSales_Local",
                )

                #for test-only plot, split_date just equals the first day in this dataframe
                split_date= daily_test["Date"].min()

                fig= plot_compare_timeseries(
                    daily=daily_test,
                    split_date=split_date,
                    smooth=smooth,
                    ma_window=7,
                    show_full=False,  #test-only view
                )
                st.pyplot(fig, clear_figure=True)

#TAB 2: Diagnostics (scatter + better error plots)
with tab2:
    with st.container(border=True):
        st.subheader("Scatter: Actual vs Predicted (Test window)")
        fig= plot_actual_vs_pred_scatter(
            y_true=y_test_series,
            y_fl=yhat_fl_series,
            y_local=yhat_local_series,
            title="Actual vs Predicted — Test window"
        )
        st.pyplot(fig, clear_figure=True)

    with st.container(border=True):
        st.subheader("Errors: summary + distribution (Test window)")

        cA, cB= st.columns(2)
        with cA:
            fig= plot_abs_error_boxplot(y_test_series, yhat_fl_series, yhat_local_series)
            st.pyplot(fig, clear_figure=True)

        with cB:
            fig= plot_abs_error_hist_zoom(y_test_series, yhat_fl_series, yhat_local_series, bins=50, clip_q=0.98)
            st.pyplot(fig, clear_figure=True)

#TAB 3: Export table
with tab3:
    with st.container(border=True):
        st.subheader("Export comparison table")

        export_df= cmp.copy()
        export_df= export_df.rename(columns={"Date": "DateOrIndex"})
        csv_bytes= export_df.to_csv(index=False).encode("utf-8")

        st.download_button(
            "Download Local vs FL comparison CSV",
            data=csv_bytes,
            file_name=f"compare_local_vs_fl_{sme_id}.csv",
            mime="text/csv",
            use_container_width=True,
        )

        st.caption("Preview (last 50 rows):")
        st.dataframe(export_df.tail(50), use_container_width=True, hide_index=True)

st.caption("Comparison uses the same uploaded data • Local baseline is trained only on the first 80% (time split).")
''' 