import os
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error

#config
#PRED_FL_PATH= "results/predicted_sales_FL.csv"
PRED_FL_PATH = "results/predicted_sales_FL_testonly_combined.csv"   
STORE_SUMMARY_PATH = "results/metrics_central_vs_fl_store_summary.csv"  
FL_RESULTS_PATH= "results/fl_results.csv"
#STORE_SUMMARY_PATH= "results/metrics_central_vs_fl_store_summary.csv"

SME_FILES= [
    "data/sme_non-iid/sme_1.csv",
    "data/sme_non-iid/sme_2.csv",
    "data/sme_non-iid/sme_3.csv",
    "data/sme_non-iid/sme_4.csv",
]

OUT_DIR= "results/figures"
MA_WINDOW= 7  #moving average window (days)

#helpers
def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)

def safe_read_csv(path: str, parse_dates=None) -> pd.DataFrame:
    if not os.path.exists(path):
        raise FileNotFoundError(f"Missing file: {path}")
    return pd.read_csv(path, parse_dates=parse_dates)

def resolve_pred_col(df: pd.DataFrame) -> str:
    """Return the predicted sales column name from FL predictions."""
    if "PredictedSales_FL" in df.columns:
        return "PredictedSales_FL"
    if "PredictedSales" in df.columns:
        return "PredictedSales"
    raise ValueError(
        "Could not find predicted column in FL predictions CSV. "
        "Expected 'PredictedSales_FL' or 'PredictedSales'."
    )

def compute_mae(y_true, y_pred) -> float:
    return float(mean_absolute_error(y_true, y_pred))

#FL training curve
def plot_fl_training_curve():
    df= safe_read_csv(FL_RESULTS_PATH)

    required= {"round", "mae"}
    missing= required - set(df.columns)
    if missing:
        raise ValueError(f"{FL_RESULTS_PATH} is missing columns: {missing}")

    #MAE vs round
    plt.figure(figsize=(10, 4))
    plt.plot(df["round"], df["mae"], marker="o")
    plt.title("Federated Learning Training Curve (MAE vs Round)")
    plt.xlabel("Round")
    plt.ylabel("MAE")
    plt.grid(True)
    plt.tight_layout()

    out_path= os.path.join(OUT_DIR, "fl_mae_vs_round.png")
    plt.savefig(out_path, dpi=200)
    plt.close()
    print(f"Saved: {out_path}")

    #R2 vs round if available
    if "r2" in df.columns:
        plt.figure(figsize=(10, 4))
        plt.plot(df["round"], df["r2"], marker="o")
        plt.title("Federated Learning Training Curve (R² vs Round)")
        plt.xlabel("Round")
        plt.ylabel("R²")
        plt.grid(True)
        plt.tight_layout()

        out_path= os.path.join(OUT_DIR, "fl_r2_vs_round.png")
        plt.savefig(out_path, dpi=200)
        plt.close()
        print(f"Saved: {out_path}")

#per-SME MAE % change bar chart (uses metrics_central_vs_fl_store_summary.csv)
def plot_mae_pct_change():
    df= safe_read_csv(STORE_SUMMARY_PATH)

    #store summary CSV uses the index name 'Group' (store id), not 'Store'
    if "Store" not in df.columns and "Group" in df.columns:
        df= df.rename(columns={"Group": "Store"})
    elif "Store" not in df.columns:
        raise ValueError(f"{STORE_SUMMARY_PATH} missing 'Store' or 'Group' column.")

    #prefer MAE_pct_change if present else compute it
    if "MAE_pct_change" in df.columns:
        df["MAE_pct_change_used"]= df["MAE_pct_change"]
    else:
        needed= {"MAE_Centralized_MLP", "MAE_Federated_MLP"}
        missing= needed - set(df.columns)
        if missing:
            raise ValueError(
                f"{STORE_SUMMARY_PATH} missing columns for % change: {missing}"
            )
        df["MAE_pct_change_used"]= (
            (df["MAE_Federated_MLP"] - df["MAE_Centralized_MLP"])
            / df["MAE_Centralized_MLP"] * 100
        )

    plt.figure(figsize=(10, 4))
    plt.bar(df["Store"].astype(str), df["MAE_pct_change_used"])
    plt.title("MAE % Change (Federated vs Centralized)")
    plt.xlabel("Client (SME / Store ID in evaluation)")
    plt.ylabel("MAE % Change (FL relative to Centralized)")
    plt.grid(True, axis="y")
    plt.tight_layout()

    out_path= os.path.join(OUT_DIR, "mae_pct_change_clients.png")
    plt.savefig(out_path, dpi=200)
    plt.close()
    print(f"Saved: {out_path}")

#actual vs FL predicted (MA7) overall + per-SME
'''
def plot_actual_vs_predicted_ma7():
    pred= safe_read_csv(PRED_FL_PATH, parse_dates=["Date"])
    pred_col= resolve_pred_col(pred)

    #all SME files concatenated
    actual_dfs= []
    for f in SME_FILES:
        d= safe_read_csv(f, parse_dates=["Date"])
        needed= {"Date", "Store", "Sales"}
        missing= needed - set(d.columns)
        if missing:
            raise ValueError(f"{f} missing columns: {missing}")
        actual_dfs.append(d[["Date", "Store", "Sales"]].copy())

    actual_all= pd.concat(actual_dfs, ignore_index=True)

    merged_all= pred.merge(actual_all, on=["Date", "Store"], how="inner")
    if merged_all.empty:
        raise ValueError(
            "Merged dataframe is empty. Check Date+Store keys between "
            "predictions and actual SME files."
        )

    overall= merged_all.groupby("Date", as_index=False).agg(
        ActualSales=("Sales", "sum"),
        PredictedSales=(pred_col, "sum"),
    ).sort_values("Date")

    overall["Actual_MA"]= overall["ActualSales"].rolling(MA_WINDOW, min_periods=1).mean()
    overall["Pred_MA"]= overall["PredictedSales"].rolling(MA_WINDOW, min_periods=1).mean()

    plt.figure(figsize=(12, 5))
    plt.plot(overall["Date"], overall["Actual_MA"], label=f"Actual Total (MA{MA_WINDOW})", linewidth=2)
    plt.plot(overall["Date"], overall["Pred_MA"], label=f"Predicted Total (MA{MA_WINDOW})", linewidth=2)
    plt.title(f"ALL SMEs – Total Actual vs FL Predicted Sales (MA{MA_WINDOW})")
    plt.xlabel("Date")
    plt.ylabel("Total Sales")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    out_path= os.path.join(OUT_DIR, f"fl_actual_vs_pred_ma{MA_WINDOW}_ALL.png")
    plt.savefig(out_path, dpi=200)
    plt.close()
    print(f"Saved: {out_path}")

    #per SME: aggregate within each SME by date 
    for i, sme_file in enumerate(SME_FILES, start=1):
        sme_df= safe_read_csv(sme_file, parse_dates=["Date"])

        sme_merged= pred.merge(
            sme_df[["Date", "Store", "Sales"]],
            on=["Date", "Store"],
            how="inner",
        )

        if sme_merged.empty:
            print(f"Warning: No overlap between predictions and {sme_file}. Skipping SME {i}.")
            continue

        sme_daily= sme_merged.groupby("Date", as_index=False).agg(
            ActualSales=("Sales", "sum"),
            PredictedSales=(pred_col, "sum"),
        ).sort_values("Date")

        sme_daily["Actual_MA"]= sme_daily["ActualSales"].rolling(MA_WINDOW, min_periods=1).mean()
        sme_daily["Pred_MA"]= sme_daily["PredictedSales"].rolling(MA_WINDOW, min_periods=1).mean()

        plt.figure(figsize=(12, 5))
        plt.plot(sme_daily["Date"], sme_daily["Actual_MA"], label=f"Actual (MA{MA_WINDOW})", linewidth=2)
        plt.plot(sme_daily["Date"], sme_daily["Pred_MA"], label=f"Predicted (MA{MA_WINDOW})", linewidth=2)
        plt.title(f"SME {i} – Actual vs FL Predicted Sales (MA{MA_WINDOW})")
        plt.xlabel("Date")
        plt.ylabel("Total Sales")
        plt.legend()
        plt.grid(True)
        plt.tight_layout()

        out_path= os.path.join(OUT_DIR, f"fl_actual_vs_pred_ma{MA_WINDOW}_SME{i}.png")
        plt.savefig(out_path, dpi=200)
        plt.close()
        print(f"Saved: {out_path}")'''
        
def plot_actual_vs_predicted_ma7():
    pred= safe_read_csv(PRED_FL_PATH, parse_dates=["Date"])

    if "PredictedSales_FL" not in pred.columns:
        raise ValueError("Expected 'PredictedSales_FL' in FL test-only predictions.")
    if "ActualSales" not in pred.columns:
        raise ValueError("Expected 'ActualSales' in FL test-only predictions.")
    if "SME" not in pred.columns:
        raise ValueError("Expected 'SME' in FL test-only predictions.")

    #overall (sum across SMEs by date)
    overall= pred.groupby("Date", as_index=False).agg(
        ActualSales=("ActualSales", "sum"),
        PredictedSales=("PredictedSales_FL", "sum"),
    ).sort_values("Date")

    overall["Actual_MA"]= overall["ActualSales"].rolling(MA_WINDOW, min_periods=1).mean()
    overall["Pred_MA"]= overall["PredictedSales"].rolling(MA_WINDOW, min_periods=1).mean()

    plt.figure(figsize=(12, 5))
    plt.plot(overall["Date"], overall["Actual_MA"], label=f"Actual Total (MA{MA_WINDOW})", linewidth=2)
    plt.plot(overall["Date"], overall["Pred_MA"], label=f"Predicted Total (MA{MA_WINDOW})", linewidth=2)
    plt.title(f"ALL SMEs – Total Actual vs FL Predicted Sales (MA{MA_WINDOW}) [TEST ONLY]")
    plt.xlabel("Date")
    plt.ylabel("Total Sales")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    out_path= os.path.join(OUT_DIR, f"fl_actual_vs_pred_ma{MA_WINDOW}_ALL_TESTONLY.png")
    plt.savefig(out_path, dpi=200)
    plt.close()
    print(f"Saved: {out_path}")

    #per SME
    for sme_id, g in pred.groupby("SME"):
        sme_daily= g.groupby("Date", as_index=False).agg(
            ActualSales=("ActualSales", "sum"),
            PredictedSales=("PredictedSales_FL", "sum"),
        ).sort_values("Date")

        sme_daily["Actual_MA"]= sme_daily["ActualSales"].rolling(MA_WINDOW, min_periods=1).mean()
        sme_daily["Pred_MA"]= sme_daily["PredictedSales"].rolling(MA_WINDOW, min_periods=1).mean()

        plt.figure(figsize=(12, 5))
        plt.plot(sme_daily["Date"], sme_daily["Actual_MA"], label=f"Actual (MA{MA_WINDOW})", linewidth=2)
        plt.plot(sme_daily["Date"], sme_daily["Pred_MA"], label=f"Predicted (MA{MA_WINDOW})", linewidth=2)
        plt.title(f"SME {sme_id} – Actual vs FL Predicted Sales (MA{MA_WINDOW}) [TEST ONLY]")
        plt.xlabel("Date")
        plt.ylabel("Total Sales")
        plt.legend()
        plt.grid(True)
        plt.tight_layout()

        out_path= os.path.join(OUT_DIR, f"fl_actual_vs_pred_ma{MA_WINDOW}_SME{sme_id}_TESTONLY.png")
        plt.savefig(out_path, dpi=200)
        plt.close()
        print(f"Saved: {out_path}")

#main
def main():
    ensure_dir(OUT_DIR)
    print("\n=== Generating figures (SME-level) ===")

    plot_fl_training_curve()
    plot_mae_pct_change()
    plot_actual_vs_predicted_ma7()

    print("\nDone. All figures saved to:", OUT_DIR)

if __name__ == "__main__":
    main()
    

'''
import pandas as pd
import matplotlib.pyplot as plt
import os

# -----------------------------
# Load predictions
# -----------------------------
print("Loading predictions...")
pred = pd.read_csv("results/predicted_sales_FL.csv", parse_dates=["Date"])

# -----------------------------
# Load all SME data (actuals)
# -----------------------------
print("Loading actual SME data...")
sme_files = [
    "data/sme_non-iid/sme_1.csv",
    "data/sme_non-iid/sme_2.csv",
    "data/sme_non-iid/sme_3.csv",
    "data/sme_non-iid/sme_4.csv",
]

dfs = [pd.read_csv(f, parse_dates=["Date"]) for f in sme_files]
actual = pd.concat(dfs, ignore_index=True)

# -----------------------------
# Merge actual and predicted
# -----------------------------
merged = pred.merge(actual[["Date", "Store", "Sales"]], on=["Date", "Store"])

# -----------------------------
# Filter for a single store (Store 1)
# -----------------------------
store_id = 1
plot_df = merged[merged["Store"] == store_id].sort_values("Date").copy()

# -----------------------------
# 7-day moving average (smoothing)
# -----------------------------
plot_df["Actual_MA7"] = plot_df["Sales"].rolling(7, min_periods=1).mean()
plot_df["Pred_MA7"] = plot_df["PredictedSales_FL"].rolling(7, min_periods=1).mean()

# -----------------------------
# Plot smoothed curves
# -----------------------------
plt.figure(figsize=(12, 5))
plt.plot(plot_df["Date"], plot_df["Actual_MA7"], label="Actual (MA7)", linewidth=2)
plt.plot(plot_df["Date"], plot_df["Pred_MA7"], label="Predicted (MA7)", linewidth=2)

plt.title(f"Store {store_id} – 7-Day Smoothed Actual vs FL Predicted Sales")
plt.xlabel("Date")
plt.ylabel("Sales")
plt.legend()
plt.grid(True)
plt.tight_layout()

os.makedirs("results", exist_ok=True)
out_path = "results/fl_actual_vs_pred_ma7_store1.png"
plt.savefig(out_path, dpi=200)
plt.show()

print(f"Saved plot: {out_path}")'''