import streamlit as st
import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime

import matplotlib.pyplot as plt

from frontend.auth import require_login, logout, login_sidebar


# ----------------------------
# Page setup
# ----------------------------
st.set_page_config(page_title="Central vs Federated", page_icon="⚖️", layout="wide")

require_login()

# Sidebar (uniform with other pages)
# If your login_sidebar signature is different, adjust the args accordingly.
try:
    login_sidebar(show_session=True, show_logout=False)
except TypeError:
    login_sidebar()

# Theme CSS (same as other pages)
ROOT = Path(__file__).resolve().parents[1]
def load_css():
    css_path = ROOT / "frontend" / "styles" / "theme.css"
    if css_path.exists():
        st.markdown(f"<style>{css_path.read_text()}</style>", unsafe_allow_html=True)

load_css()

RESULTS_DIR = ROOT / "results"

# ----------------------------
# Helpers
# ----------------------------
def file_info(p: Path) -> str:
    ts = datetime.fromtimestamp(p.stat().st_mtime).strftime("%Y-%m-%d %H:%M")
    return f"{p.name} • {ts}"

def safe_read_csv(p: Path) -> pd.DataFrame:
    return pd.read_csv(p)

def to_datetime_series(s):
    return pd.to_datetime(s, errors="coerce")

def compute_metrics(y: np.ndarray, yhat: np.ndarray) -> dict:
    # drop NaNs safely
    mask = np.isfinite(y) & np.isfinite(yhat)
    y = y[mask]
    yhat = yhat[mask]

    if len(y) == 0:
        return {"mae": np.nan, "rmse": np.nan, "r2": np.nan, "n": 0}

    err = y - yhat
    mae = np.mean(np.abs(err))
    rmse = np.sqrt(np.mean(err**2))

    ss_res = np.sum((y - yhat) ** 2)
    ss_tot = np.sum((y - np.mean(y)) ** 2)
    r2 = 1 - (ss_res / ss_tot) if ss_tot != 0 else np.nan

    return {"mae": float(mae), "rmse": float(rmse), "r2": float(r2), "n": int(len(y))}

def kpi_card(col, label: str, value: str):
    with col:
        with st.container(border=True):
            st.caption(label)
            st.markdown(f"<div class='kpi-value'>{value}</div>", unsafe_allow_html=True)

# Optional: add a CSS class for KPI value if you want bigger numbers
st.markdown(
    """
    <style>
      .kpi-value{
        font-size: 34px;
        font-weight: 800;
        line-height: 1.1;
        margin-top: 2px;
      }
      .subtitle-tight { margin-top: -6px; margin-bottom: 10px; color: #475569; }
      .topbar-btn button { height: 42px !important; border-radius: 12px !important; font-weight: 700 !important; }
    </style>
    """,
    unsafe_allow_html=True
)

# ----------------------------
# Header row
# ----------------------------
left, right = st.columns([5, 1])
with left:
    st.markdown("## Centralized vs Federated")
    st.markdown(
        "<div class='subtitle-tight'>Offline evaluation: merges centralized ground truth with federated predictions to compare performance fairly.</div>",
        unsafe_allow_html=True
    )
with right:
    st.markdown("<div class='topbar-btn'>", unsafe_allow_html=True)
    if st.button("Logout", use_container_width=True):
        logout()  # your auth.py logout() reruns and returns to landing/login
    st.markdown("</div>", unsafe_allow_html=True)

st.divider()

# ----------------------------
# Locate input files
# ----------------------------
# Default filenames you told me you have:
CENTRAL_PATH_DEFAULT = RESULTS_DIR / "predicted_sales_centralized.csv"
FL_PATH_DEFAULT = RESULTS_DIR / "predicted_sales_FL.csv"

# If you stored them elsewhere, you can browse from UI:
with st.container(border=True):
    st.subheader("Select evaluation files")

    c1, c2 = st.columns(2)
    with c1:
        central_path_str = st.text_input(
            "Centralized file path",
            value=str(CENTRAL_PATH_DEFAULT),
            help="Expected columns: Date, Store, Sales, PredictedSales_Centralized (or similar)"
        )
    with c2:
        fl_path_str = st.text_input(
            "Federated predictions file path",
            value=str(FL_PATH_DEFAULT),
            help="Expected columns: Date, Store, PredictedSales_FL"
        )

    central_path = Path(central_path_str)
    fl_path = Path(fl_path_str)

    ok1 = central_path.exists()
    ok2 = fl_path.exists()

    st.write(f"**Centralized:** {'✅ ' + file_info(central_path) if ok1 else '❌ Not found'}")
    st.write(f"**Federated:** {'✅ ' + file_info(fl_path) if ok2 else '❌ Not found'}")

    if not (ok1 and ok2):
        st.info("Fix the file paths above. Once both exist, this page will load metrics and plots.")
        st.stop()

# ----------------------------
# Load data
# ----------------------------
central = safe_read_csv(central_path)
fl = safe_read_csv(fl_path)

# Normalize expected column names (be tolerant)
# Central must have: Date, Store, Sales, and some centralized prediction column
central_cols = {c.lower(): c for c in central.columns}
fl_cols = {c.lower(): c for c in fl.columns}

def find_col(df_map, candidates):
    for cand in candidates:
        if cand in df_map:
            return df_map[cand]
    return None

central_date_col = find_col(central_cols, ["date"])
central_store_col = find_col(central_cols, ["store"])
sales_col = find_col(central_cols, ["actualsales"])

central_pred_col = find_col(central_cols, ["predictedsales_centralized", "predicted_centralized", "yhat_central", "predicted", "predicted_sales"])
fl_date_col = find_col(fl_cols, ["date"])
fl_store_col = find_col(fl_cols, ["store"])
fl_pred_col = find_col(fl_cols, ["predictedsales_fl", "predicted_fl", "yhat_fl", "predicted"])

missing = []
if central_date_col is None: missing.append("Centralized: Date column missing")
if central_store_col is None: missing.append("Centralized: Store column missing")
if sales_col is None: missing.append("Centralized: Sales (ground truth) column missing")
if central_pred_col is None: missing.append("Centralized: prediction column missing (e.g., PredictedSales_Centralized)")
if fl_date_col is None: missing.append("Federated: Date column missing")
if fl_store_col is None: missing.append("Federated: Store column missing")
if fl_pred_col is None: missing.append("Federated: prediction column missing (e.g., PredictedSales_FL)")

if missing:
    st.error("Your files are missing required columns:")
    for m in missing:
        st.write(f"- {m}")
    st.stop()

# Parse dates
central = central.copy()
fl = fl.copy()
central[central_date_col] = to_datetime_series(central[central_date_col])
fl[fl_date_col] = to_datetime_series(fl[fl_date_col])

# Drop invalid dates
central = central.dropna(subset=[central_date_col])
fl = fl.dropna(subset=[fl_date_col])

# Keep only needed columns + rename for merge clarity
central_small = central[[central_date_col, central_store_col, sales_col, central_pred_col]].rename(
    columns={
        central_date_col: "Date",
        central_store_col: "Store",
        sales_col: "Sales",
        central_pred_col: "PredictedSales_Centralized",
    }
)

fl_small = fl[[fl_date_col, fl_store_col, fl_pred_col]].rename(
    columns={
        fl_date_col: "Date",
        fl_store_col: "Store",
        fl_pred_col: "PredictedSales_FL",
    }
)

# Merge
merged = central_small.merge(fl_small, on=["Date", "Store"], how="inner")

if merged.empty:
    st.error("Merge result is empty. Check that both files share matching Date+Store keys.")
    st.stop()

# Ensure numeric
for col in ["Sales", "PredictedSales_Centralized", "PredictedSales_FL"]:
    merged[col] = pd.to_numeric(merged[col], errors="coerce")

# ----------------------------
# Metrics
# ----------------------------
y = merged["Sales"].to_numpy(dtype=float)
yhat_c = merged["PredictedSales_Centralized"].to_numpy(dtype=float)
yhat_fl = merged["PredictedSales_FL"].to_numpy(dtype=float)

m_c = compute_metrics(y, yhat_c)
m_fl = compute_metrics(y, yhat_fl)

# Date range text
dmin = merged["Date"].min()
dmax = merged["Date"].max()
date_range_txt = f"{dmin.date()} → {dmax.date()}" if pd.notna(dmin) and pd.notna(dmax) else "—"

# ----------------------------
# KPI row
# ----------------------------
st.markdown("### Summary metrics")
k1, k2, k3, k4 = st.columns(4)

kpi_card(k1, "Rows compared", f"{m_c['n']:,}")
kpi_card(k2, "Date range", date_range_txt)
kpi_card(k3, "Centralized MAE", f"{m_c['mae']:.2f}" if pd.notna(m_c["mae"]) else "—")
kpi_card(k4, "Federated MAE", f"{m_fl['mae']:.2f}" if pd.notna(m_fl["mae"]) else "—")

st.markdown("<div style='height: 10px;'></div>", unsafe_allow_html=True)

# Secondary KPIs (RMSE/R2)
k5, k6, k7, k8 = st.columns(4)
kpi_card(k5, "Centralized RMSE", f"{m_c['rmse']:.2f}" if pd.notna(m_c["rmse"]) else "—")
kpi_card(k6, "Federated RMSE", f"{m_fl['rmse']:.2f}" if pd.notna(m_fl["rmse"]) else "—")
kpi_card(k7, "Centralized R²", f"{m_c['r2']:.3f}" if pd.notna(m_c["r2"]) else "—")
kpi_card(k8, "Federated R²", f"{m_fl['r2']:.3f}" if pd.notna(m_fl["r2"]) else "—")

st.markdown("<div style='height: 16px;'></div>", unsafe_allow_html=True)

# ----------------------------
# Tabs for clean layout
# ----------------------------
tab1, tab2, tab3, tab4 = st.tabs(["📊 Metrics", "📈 Time series", "📉 Error analysis", "🗂 Data"])

# ----------------------------
# TAB 1: Metrics comparison charts
# ----------------------------
with tab1:
    with st.container(border=True):
        st.subheader("Model comparison (lower is better)")

        # Bar chart: MAE/RMSE
        metrics_df = pd.DataFrame(
            {
                "Centralized": [m_c["mae"], m_c["rmse"]],
                "Federated": [m_fl["mae"], m_fl["rmse"]],
            },
            index=["MAE", "RMSE"]
        )

        fig, ax = plt.subplots()
        x = np.arange(len(metrics_df.index))
        width = 0.35

        ax.bar(x - width/2, metrics_df["Centralized"].values, width, label="Centralized")
        ax.bar(x + width/2, metrics_df["Federated"].values, width, label="Federated")

        ax.set_xticks(x)
        ax.set_xticklabels(metrics_df.index)
        ax.set_ylabel("Error")
        ax.legend()
        st.pyplot(fig, use_container_width=True)

    with st.container(border=True):
        st.subheader("R² comparison (higher is better)")

        fig2, ax2 = plt.subplots()
        ax2.bar(["Centralized", "Federated"], [m_c["r2"], m_fl["r2"]])
        ax2.set_ylabel("R²")
        st.pyplot(fig2, use_container_width=True)

# ----------------------------
# TAB 2: Time series plot
# ----------------------------
with tab2:
    with st.container(border=True):
        st.subheader("Sales vs Predictions over time")

        store_options = sorted(merged["Store"].dropna().unique().tolist())
        default_store = store_options[0] if store_options else None

        cA, cB, cC = st.columns([1.2, 1.2, 1.6])
        with cA:
            store_pick = st.selectbox("Store", store_options, index=0) if default_store else None
        with cB:
            smooth = st.checkbox("7-day moving average", value=True)
        with cC:
            st.caption("Tip: This is the clearest plot for showing performance visually.")

        if store_pick is None:
            st.info("No store ids found.")
        else:
            df_s = merged[merged["Store"] == store_pick].copy().sort_values("Date")
            if df_s.empty:
                st.info("No rows for this store after merge.")
            else:
                plot_df = df_s[["Date", "Sales", "PredictedSales_Centralized", "PredictedSales_FL"]].set_index("Date")

                if smooth:
                    plot_df = plot_df.rolling(7, min_periods=1).mean()

                fig3, ax3 = plt.subplots()
                ax3.plot(plot_df.index, plot_df["Sales"].values, label="Sales (Actual)")
                ax3.plot(plot_df.index, plot_df["PredictedSales_Centralized"].values, label="Centralized")
                ax3.plot(plot_df.index, plot_df["PredictedSales_FL"].values, label="Federated")
                ax3.set_ylabel("Sales")
                ax3.legend()
                st.pyplot(fig3, use_container_width=True)

# ----------------------------
# TAB 3: Error analysis
# ----------------------------
with tab3:
    with st.container(border=True):
        st.subheader("Absolute error distribution")

        err_c = np.abs(merged["Sales"].to_numpy(dtype=float) - merged["PredictedSales_Centralized"].to_numpy(dtype=float))
        err_fl = np.abs(merged["Sales"].to_numpy(dtype=float) - merged["PredictedSales_FL"].to_numpy(dtype=float))

        # Drop NaNs
        err_c = err_c[np.isfinite(err_c)]
        err_fl = err_fl[np.isfinite(err_fl)]

        fig4, ax4 = plt.subplots()
        ax4.hist(err_c, bins=40, alpha=0.6, label="Centralized")
        ax4.hist(err_fl, bins=40, alpha=0.6, label="Federated")
        ax4.set_xlabel("|Error|")
        ax4.set_ylabel("Count")
        ax4.legend()
        st.pyplot(fig4, use_container_width=True)

    with st.container(border=True):
        st.subheader("Per-store MAE (top 15 stores by volume)")

        tmp = merged.copy()
        tmp["abs_err_c"] = (tmp["Sales"] - tmp["PredictedSales_Centralized"]).abs()
        tmp["abs_err_fl"] = (tmp["Sales"] - tmp["PredictedSales_FL"]).abs()

        agg = tmp.groupby("Store").agg(
            n=("Sales", "size"),
            mae_c=("abs_err_c", "mean"),
            mae_fl=("abs_err_fl", "mean"),
        ).reset_index()

        agg = agg.sort_values("n", ascending=False).head(15)

        fig5, ax5 = plt.subplots()
        x = np.arange(len(agg))
        width = 0.35

        ax5.bar(x - width/2, agg["mae_c"].values, width, label="Centralized")
        ax5.bar(x + width/2, agg["mae_fl"].values, width, label="Federated")
        ax5.set_xticks(x)
        ax5.set_xticklabels(agg["Store"].astype(str).tolist(), rotation=45, ha="right")
        ax5.set_ylabel("MAE")
        ax5.legend()
        st.pyplot(fig5, use_container_width=True)

# ----------------------------
# TAB 4: Data preview + download merged
# ----------------------------
with tab4:
    with st.container(border=True):
        st.subheader("Merged evaluation table")
        st.caption("This merged dataset is what makes fair evaluation possible (Sales comes from centralized file).")
        st.dataframe(merged.head(100), use_container_width=True, hide_index=True)

        merged_bytes = merged.to_csv(index=False).encode("utf-8")
        st.download_button(
            "Download merged evaluation CSV",
            data=merged_bytes,
            file_name="merged_central_vs_federated.csv",
            mime="text/csv",
            use_container_width=True
        )

st.caption("Federated training is offline • This page performs offline evaluation only (fair comparison using ground truth).")