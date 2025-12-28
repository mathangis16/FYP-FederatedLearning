import streamlit as st
import pandas as pd
import numpy as np
from pathlib import Path

from frontend.auth import require_login, logout, login_sidebar

# ----------------------------
# Setup + Auth
# ----------------------------
st.set_page_config(page_title="Dashboard", page_icon="📊", layout="wide")
require_login()
login_sidebar(show_session=True, show_logout=False)

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"

def apply_theme():
    css_path = ROOT / "frontend" / "styles" / "theme.css"
    if css_path.exists():
        st.markdown(f"<style>{css_path.read_text()}</style>", unsafe_allow_html=True)

apply_theme()

# ----------------------------
# Helpers
# ----------------------------
def compute_metrics(df: pd.DataFrame) -> dict:
    metrics = {"rows": len(df)}

    # Pred stats
    if "PredictedSales_FL" in df.columns:
        pred = pd.to_numeric(df["PredictedSales_FL"], errors="coerce")
        metrics["pred_mean"] = float(pred.mean())
        metrics["pred_median"] = float(pred.median())

    # Actual vs Pred metrics
    if "Sales" in df.columns and "PredictedSales_FL" in df.columns:
        y = pd.to_numeric(df["Sales"], errors="coerce")
        yhat = pd.to_numeric(df["PredictedSales_FL"], errors="coerce")
        mask = y.notna() & yhat.notna()
        y, yhat = y[mask], yhat[mask]

        if len(y) > 0:
            err = y - yhat
            metrics["mae"] = float(err.abs().mean())
            metrics["rmse"] = float(np.sqrt((err ** 2).mean()))

            ss_res = float(((y - yhat) ** 2).sum())
            ss_tot = float(((y - y.mean()) ** 2).sum())
            metrics["r2"] = float(1 - ss_res / ss_tot) if ss_tot != 0 else float("nan")
        else:
            metrics["mae"] = metrics["rmse"] = metrics["r2"] = float("nan")

    # Store info
    if "Store" in df.columns:
        metrics["stores"] = int(pd.to_numeric(df["Store"], errors="coerce").nunique())

    return metrics

def kpi_card(col, label, value):
    with col:
        with st.container(border=True):
            st.markdown(
                f"""
                <div class="kpi-card">
                    <div class="kpi-label">{label}</div>
                    <div class="kpi-value">{value}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

# ----------------------------
# Header row (consistent with your pages)
# ----------------------------
sme_id = st.session_state.get("sme_id", "Unknown")

left, right = st.columns([5, 1])
with left:
    st.markdown("## Dashboard")
    st.markdown(
        "<div class='subtitle-tight'>Review the latest inference results generated from the Upload & Predict page! </div>",
        unsafe_allow_html=True,
    )
with right:
    st.markdown("<div class='topbar-btn'>", unsafe_allow_html=True)
    if st.button("Logout", use_container_width=True):
        logout()
    st.markdown("</div>", unsafe_allow_html=True)

st.divider()

# ----------------------------
# Load SME latest predictions
# ----------------------------
latest_path = RESULTS_DIR / f"latest_predictions_{sme_id}.csv"

if not latest_path.exists():
    # -------- State A: No run yet --------
    with st.container(border=True):
        st.subheader("No predictions yet")
        st.write(
            "You haven’t generated forecasts for this SME session.\n\n"
            "Go to **Upload & Predict** to upload a CSV and run inference! "
            "Once completed, your metrics and charts will appear here :) "
        )
        st.page_link("pages/upload_predict.py", label="Go to Upload & Predict", use_container_width=True)

    st.stop()

# -------- State B: Run exists --------
df = pd.read_csv(latest_path)

# ----------------------------
# KPI row
# ----------------------------
metrics = compute_metrics(df)

k1, k2, k3, k4 = st.columns(4)

if "mae" in metrics:
    kpi_card(k1, "MAE", f"{metrics['mae']:.2f}" if pd.notna(metrics["mae"]) else "—")
    kpi_card(k2, "RMSE", f"{metrics['rmse']:.2f}" if pd.notna(metrics["rmse"]) else "—")
    kpi_card(k3, "R²", f"{metrics['r2']:.3f}" if pd.notna(metrics["r2"]) else "—")
    kpi_card(k4, "Rows predicted", f"{metrics['rows']:,}")
else:
    kpi_card(k1, "Rows predicted", f"{metrics['rows']:,}")
    kpi_card(k2, "Pred mean", f"{metrics.get('pred_mean', float('nan')):.2f}" if "pred_mean" in metrics else "—")
    kpi_card(k3, "Pred median", f"{metrics.get('pred_median', float('nan')):.2f}" if "pred_median" in metrics else "—")
    kpi_card(k4, "# Stores", f"{metrics.get('stores','—')}")

st.markdown("<div style='height: 20px;'></div>", unsafe_allow_html=True)

# ----------------------------
# Filters
# ----------------------------
with st.container(border=True):
    st.subheader("Filters")

    c1, c2, c3 = st.columns([2, 2, 2])

    # Store filter
    store_choice = None
    if "Store" in df.columns:
        stores = sorted(pd.to_numeric(df["Store"], errors="coerce").dropna().unique().astype(int).tolist())
        with c1:
            store_choice = st.selectbox("Store", options=["All"] + stores, index=0)
    else:
        with c1:
            st.info("No Store column found in this file.")

    # Smoothing toggle
    with c2:
        smooth = st.toggle("Smooth (7-day MA)", value=True)

    # Date range if Date exists
    with c3:
        date_range = None
        if "Date" in df.columns:
            tmp_dates = pd.to_datetime(df["Date"], errors="coerce")
            if tmp_dates.notna().any():
                dmin, dmax = tmp_dates.min().date(), tmp_dates.max().date()
                date_range = st.date_input("Date range", value=(dmin, dmax))
        else:
            st.caption("Date filter unavailable (no Date column).")

# Apply filters
tmp = df.copy()

if "Date" in tmp.columns:
    tmp["Date"] = pd.to_datetime(tmp["Date"], errors="coerce")
    tmp = tmp.dropna(subset=["Date"]).sort_values("Date")

if store_choice is not None and store_choice != "All" and "Store" in tmp.columns:
    tmp["Store"] = pd.to_numeric(tmp["Store"], errors="coerce")
    tmp = tmp[tmp["Store"] == int(store_choice)]

if "Date" in tmp.columns and date_range and len(date_range) == 2:
    start, end = pd.to_datetime(date_range[0]), pd.to_datetime(date_range[1])
    tmp = tmp[(tmp["Date"] >= start) & (tmp["Date"] <= end)]

# ----------------------------
# Main chart: Sales vs Predicted over time
# ----------------------------
import matplotlib.pyplot as plt

with st.container(border=True):
    st.subheader("Sales vs Federated Prediction")

    if "Date" not in tmp.columns:
        st.info("No Date column found — cannot plot time series.")
    else:
        plot_cols = []
        if "Sales" in tmp.columns:
            plot_cols.append("Sales")
        if "PredictedSales_FL" in tmp.columns:
            plot_cols.append("PredictedSales_FL")

        if not plot_cols:
            st.info("No plot columns found (expected Sales and/or PredictedSales_FL).")
        else:
            chart_df = tmp[["Date"] + plot_cols].set_index("Date")

            if smooth:
                chart_df = chart_df.rolling(7, min_periods=1).mean()

            fig, ax = plt.subplots()
            for col in chart_df.columns:
                ax.plot(chart_df.index, chart_df[col], label=col)

            ax.set_xlabel("Date")
            ax.set_ylabel("Value")
            ax.legend()
            st.pyplot(fig, clear_figure=True)

# ---------- Error Distribution (if Sales exists) ----------
if "Sales" in tmp.columns and "PredictedSales_FL" in tmp.columns:
    with st.container(border=True):
        st.subheader("Error distribution (Actual − Predicted)")

        y = pd.to_numeric(tmp["Sales"], errors="coerce")
        yhat = pd.to_numeric(tmp["PredictedSales_FL"], errors="coerce")
        err = (y - yhat).dropna()

        if err.empty:
            st.info("Not enough valid rows to compute error distribution.")
        else:
            fig, ax = plt.subplots()
            ax.hist(err, bins=30)
            ax.set_xlabel("Error")
            ax.set_ylabel("Count")
            st.pyplot(fig, clear_figure=True)

# ----------------------------
# Preview + Download
# ----------------------------
with st.container(border=True):
    st.subheader("Preview")
    st.dataframe(tmp.head(100), use_container_width=True, hide_index=True)

    st.download_button(
        "Download latest predictions CSV",
        data=latest_path.read_bytes(),
        file_name=latest_path.name,
        mime="text/csv",
        use_container_width=True,
    )

st.caption("Federated inference • No raw data leaves the SME")
