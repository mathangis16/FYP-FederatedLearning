import streamlit as st
import pandas as pd
import numpy as np
from pathlib import Path
from frontend.auth import require_login, logout, login_sidebar
import matplotlib.pyplot as plt

#setup + auth
st.set_page_config(page_title="Dashboard", layout="wide")
require_login()
login_sidebar(show_session=True, show_logout=False)

ROOT= Path(__file__).resolve().parents[1]
RESULTS_DIR= ROOT / "results"

def apply_theme():
    css_path= ROOT / "frontend" / "styles" / "theme.css"
    if css_path.exists():
        st.markdown(f"<style>{css_path.read_text()}</style>", unsafe_allow_html=True)

apply_theme()

#helpers
def aggregate_daily(df: pd.DataFrame) -> pd.DataFrame:
    """
    Convert row-level (Date, Store, Sales, PredictedSales_FL) into
    one row per day by summing across stores.
    Returns columns: Date, Sales, PredictedSales_FL, Error (if Sales exists)
    """
    out= df.copy()

    #parse date
    out["Date"]= pd.to_datetime(out["Date"], errors="coerce")
    out= out.dropna(subset=["Date"])

    #make an explicit Day column (safe for groupby)
    out["Day"]= out["Date"].dt.floor("D")

    #numeric conversion
    if "Sales" in out.columns:
        out["Sales"]= pd.to_numeric(out["Sales"], errors="coerce")
    if "PredictedSales_FL" in out.columns:
        out["PredictedSales_FL"]= pd.to_numeric(out["PredictedSales_FL"], errors="coerce")

    agg_map= {}
    if "Sales" in out.columns:
        agg_map["Sales"]= "sum"
    if "PredictedSales_FL" in out.columns:
        agg_map["PredictedSales_FL"]= "sum"

    daily= (
        out.groupby("Day", as_index=False)
           .agg(agg_map)
           .rename(columns={"Day": "Date"})
           .sort_values("Date")
    )

    if "Sales" in daily.columns and "PredictedSales_FL" in daily.columns:
        daily["Error"]= daily["Sales"] - daily["PredictedSales_FL"]

    return daily

def compute_metrics(df: pd.DataFrame) -> dict:
    metrics= {"rows": len(df)}

    #pred stats
    if "PredictedSales_FL" in df.columns:
        pred= pd.to_numeric(df["PredictedSales_FL"], errors="coerce")
        metrics["pred_mean"]= float(pred.mean())
        metrics["pred_median"]= float(pred.median())

    #actual vs pred metrics
    if "Sales" in df.columns and "PredictedSales_FL" in df.columns:
        y= pd.to_numeric(df["Sales"], errors="coerce")
        yhat= pd.to_numeric(df["PredictedSales_FL"], errors="coerce")
        mask= y.notna() & yhat.notna()
        y, yhat= y[mask], yhat[mask]

        if len(y) > 0:
            err= y - yhat
            metrics["mae"]= float(err.abs().mean())
            metrics["rmse"]= float(np.sqrt((err ** 2).mean()))

            ss_res= float(((y - yhat) ** 2).sum())
            ss_tot= float(((y - y.mean()) ** 2).sum())
            metrics["r2"]= float(1 - ss_res / ss_tot) if ss_tot != 0 else float("nan")
        else:
            metrics["mae"]= metrics["rmse"] = metrics["r2"] = float("nan")

    #store info
    if "Store" in df.columns:
        metrics["stores"]= int(pd.to_numeric(df["Store"], errors="coerce").nunique())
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

#header row
raw_sme_id = st.session_state.get("sme_id", "Unknown")
sme_id = str(raw_sme_id).strip().lower().replace(" ", "").replace("_", "")

left, right= st.columns([5, 1])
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

#load SME latest predictions
latest_path= RESULTS_DIR / f"latest_predictions_{sme_id}.csv"

if not latest_path.exists():
    #state A: No run yet
    with st.container(border=True):
        st.subheader("No predictions yet")
        st.write(
            "You haven’t generated forecasts for this SME session.\n\n"
            "Go to **Upload & Predict** to upload a CSV and run inference! "
            "Once completed, your metrics and charts will appear here :) "
        )
        st.page_link("pages/upload_predict.py", label="Go to Upload & Predict", use_container_width=True)

    st.stop()

#state B: Run exists
df= pd.read_csv(latest_path)

#shows which model was used (Global vs Personalized)
model_used = "—"
if "ModelUsed" in df.columns and len(df) > 0:
    model_used = str(df["ModelUsed"].iloc[0])

st.info(f"Model used for this run: **{model_used}**")

#KPI row
metrics= compute_metrics(df)

k1, k2, k3, k4= st.columns(4)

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

#filters
with st.container(border=True):
    st.subheader("Filters")

    c1, c2, c3= st.columns([2, 2, 2])

    #store filter
    store_choice= None
    if "Store" in df.columns:
        stores= sorted(pd.to_numeric(df["Store"], errors="coerce").dropna().unique().astype(int).tolist())
        with c1:
            store_choice= st.selectbox("Store", options=["All"] + stores, index=0)
    else:
        with c1:
            st.info("No Store column found in this file.")

    #smoothing toggle
    with c2:
        smooth= st.toggle("Smooth (7-day MA)", value=True)

    #date range if date exists
    with c3:
        date_range= None
        if "Date" in df.columns:
            tmp_dates= pd.to_datetime(df["Date"], errors="coerce")
            if tmp_dates.notna().any():
                dmin, dmax= tmp_dates.min().date(), tmp_dates.max().date()
                date_range= st.date_input("Date range", value=(dmin, dmax))
        else:
            st.caption("Date filter unavailable (no Date column).")

#apply filters
tmp= df.copy()

if "Date" in tmp.columns:
    tmp["Date"]= pd.to_datetime(tmp["Date"], errors="coerce")
    tmp= tmp.dropna(subset=["Date"]).sort_values("Date")

if store_choice is not None and store_choice != "All" and "Store" in tmp.columns:
    tmp["Store"]= pd.to_numeric(tmp["Store"], errors="coerce")
    tmp= tmp[tmp["Store"] == int(store_choice)]

if "Date" in tmp.columns and date_range and len(date_range) == 2:
    start, end= pd.to_datetime(date_range[0]), pd.to_datetime(date_range[1])
    tmp= tmp[(tmp["Date"] >= start) & (tmp["Date"] <= end)]

#main chart: Sales vs Predicted over time
with st.container(border=True):
    st.subheader("Sales vs Federated Prediction (Daily total)")

    if "Date" not in tmp.columns:
        st.info("No Date column found — cannot plot time series.")
    elif "PredictedSales_FL" not in tmp.columns:
        st.info("No PredictedSales_FL column found — cannot plot time series.")
    else:
        daily= aggregate_daily(tmp)

        if daily.empty:
            st.info("No valid rows after aggregation.")
        else:
            plot_df= daily.set_index("Date")

            if smooth:
                plot_df= plot_df.rolling(7, min_periods=1).mean()

            fig, ax= plt.subplots()

            if "Sales" in plot_df.columns:
                ax.plot(plot_df.index, plot_df["Sales"], label="Actual (daily total)")

            ax.plot(plot_df.index, plot_df["PredictedSales_FL"], label="Predicted (daily total)")

            ax.set_xlabel("Date")
            ax.set_ylabel("Total Sales")
            ax.legend()
            st.pyplot(fig, clear_figure=True)

#actual vs predicted scatter plot
with st.container(border=True):
    st.subheader("Actual vs Predicted (Scatter, daily totals)")

    if "Date" in tmp.columns and "Sales" in tmp.columns and "PredictedSales_FL" in tmp.columns:
        daily= aggregate_daily(tmp)

        if daily.empty:
            st.info("No valid rows for scatter plot.")
        else:
            daily= daily.dropna(subset=["Sales", "PredictedSales_FL"])

            if daily.empty:
                st.info("Not enough valid rows for scatter plot.")
            else:
                x= daily["Sales"].to_numpy()
                y= daily["PredictedSales_FL"].to_numpy()

                fig, ax= plt.subplots()
                ax.scatter(x, y, alpha=0.6)

                #y=x reference line
                mn= float(np.nanmin([x.min(), y.min()]))
                mx= float(np.nanmax([x.max(), y.max()]))
                ax.plot([mn, mx], [mn, mx], linestyle="--", label="Perfect prediction (y=x)")

                ax.set_xlabel("Actual Sales (daily total)")
                ax.set_ylabel("Predicted Sales (daily total)")
                ax.legend()
                st.pyplot(fig, clear_figure=True)
    else:
        st.info("Need Sales + PredictedSales_FL + Date columns to show scatter plot.")

#error distribution (if Sales exists)
with st.container(border=True):
    st.subheader("Error distribution (Daily total error = Actual − Predicted)")

    if "Date" in tmp.columns and "Sales" in tmp.columns and "PredictedSales_FL" in tmp.columns:
        daily= aggregate_daily(tmp)

        if "Error" not in daily.columns or daily.empty:
            st.info("Not enough valid rows to compute error distribution.")
        else:
            err= pd.to_numeric(daily["Error"], errors="coerce").dropna()

            if err.empty:
                st.info("Not enough valid rows to compute error distribution.")
            else:
                fig, ax= plt.subplots()
                ax.hist(err, bins=30)
                ax.set_xlabel("Daily Error (Actual − Predicted)")
                ax.set_ylabel("Count")
                st.pyplot(fig, clear_figure=True)
    else:
        st.info("Need Sales + PredictedSales_FL + Date columns for error histogram.")

#preview + download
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
