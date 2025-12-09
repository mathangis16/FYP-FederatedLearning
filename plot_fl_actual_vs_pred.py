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

print(f"Saved plot: {out_path}")