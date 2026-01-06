import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score, mean_squared_error
import os

# =========================
# 1. Load predictions
# =========================
print("Loading centralized predictions...")
central = pd.read_csv("results/predicted_sales_centralized.csv", parse_dates=["Date"])

print("Loading FL predictions...")
fl = pd.read_csv("results/predicted_sales_FL.csv", parse_dates=["Date"])

# --- Make sure column names are consistent ---
# (in case they are still called 'PredictedSales' in your CSVs)
central = central.rename(columns={
    "PredictedSales": "PredictedSales_Centralized"
})
fl = fl.rename(columns={
    "PredictedSales": "PredictedSales_FL"
})

# =========================
# 2. Merge on Date + Store
# =========================
merged = central.merge(
    fl[["Date", "Store", "PredictedSales_FL"]],
    on=["Date", "Store"],
    how="inner",
)

print("Merged shape:", merged.shape)
print(merged.head())

# =========================
# 3. Metric helper
# =========================
def compute_metrics(y_true, y_pred):
    return {
        "MAE":  mean_absolute_error(y_true, y_pred),
        "RMSE": mean_squared_error(y_true, y_pred, squared=False),
        "R2":   r2_score(y_true, y_pred),
    }

rows = []

# ---------- Overall (ALL stores together) ----------
y_true_all = merged["ActualSales"]

m_c_all = compute_metrics(y_true_all, merged["PredictedSales_Centralized"])
m_f_all = compute_metrics(y_true_all, merged["PredictedSales_FL"])

rows.append({
    "Store": "ALL",
    "Model": "Centralized_MLP",
    **m_c_all,
})
rows.append({
    "Store": "ALL",
    "Model": "Federated_MLP",
    **m_f_all,
})

# ---------- Per store ----------
for store_id, g in merged.groupby("Store"):
    y = g["ActualSales"]

    m_c = compute_metrics(y, g["PredictedSales_Centralized"])
    m_f = compute_metrics(y, g["PredictedSales_FL"])

    rows.append({
        "Store": store_id,
        "Model": "Centralized_MLP",
        **m_c,
    })
    rows.append({
        "Store": store_id,
        "Model": "Federated_MLP",
        **m_f,
    })

df_metrics = pd.DataFrame(rows)

# =========================
# 4. Make it neat & concise
# =========================

# Round for nicer display
num_cols = ["MAE", "RMSE", "R2"]
df_metrics[num_cols] = df_metrics[num_cols].round(3)

# --- Overall (Store = "ALL") with Centralized & FL as rows ---
overall = df_metrics[df_metrics["Store"] == "ALL"].copy()

print("\n=== OVERALL metrics (ALL stores, rows = models) ===")
print(overall[["Store", "Model", "MAE", "RMSE", "R2"]])

# --- Per-store concise comparison: one row per store ---
# Filter out ALL; we handle stores only here
stores_only = df_metrics[df_metrics["Store"] != "ALL"].copy()

# Pivot so each store has columns for each model
wide = stores_only.pivot(index="Store", columns="Model", values=["MAE", "RMSE", "R2"])

# Flatten multi-index columns: e.g. ('MAE', 'Centralized_MLP') -> 'MAE_Centralized_MLP'
wide.columns = [f"{metric}_{model}" for metric, model in wide.columns]

# Compute differences: FL - Centralized (negative = FL better for MAE/RMSE, positive = FL better for R2)
wide["MAE_diff"]  = (wide["MAE_Federated_MLP"]  - wide["MAE_Centralized_MLP"]).round(3)
wide["RMSE_diff"] = (wide["RMSE_Federated_MLP"] - wide["RMSE_Centralized_MLP"]).round(3)
wide["R2_diff"]   = (wide["R2_Federated_MLP"]   - wide["R2_Centralized_MLP"]).round(3)

# Percentage change in MAE (relative to centralized)
wide["MAE_pct_change"] = (
    (wide["MAE_Federated_MLP"] - wide["MAE_Centralized_MLP"])
    / wide["MAE_Centralized_MLP"] * 100
).round(2)

# Optional: a 'winner' column for each metric
def winner_mae(row):
    return "Federated" if row["MAE_diff"] < 0 else "Centralized"

def winner_r2(row):
    return "Federated" if row["R2_diff"] > 0 else "Centralized"

wide["Best_MAE"] = wide.apply(winner_mae, axis=1)
wide["Best_R2"]  = wide.apply(winner_r2,  axis=1)

# Sort stores by MAE_diff (places where FL helps the most first)
wide_sorted = wide.sort_values("MAE_diff")

print("\n=== Per-store comparison (one row per store) ===")
print(
    wide_sorted[
        [
            "MAE_Centralized_MLP", "MAE_Federated_MLP", "MAE_diff", "MAE_pct_change",
            "RMSE_Centralized_MLP", "RMSE_Federated_MLP", "RMSE_diff",
            "R2_Centralized_MLP", "R2_Federated_MLP", "R2_diff",
            "Best_MAE", "Best_R2",
        ]
    ].head(20)
)

# =========================
# 5. Save results
# =========================
os.makedirs("results", exist_ok=True)
df_metrics.to_csv("results/metrics_central_vs_fl_long.csv", index=False)
wide_sorted.to_csv("results/metrics_central_vs_fl_store_summary.csv")

print("\nSaved:")
print("results/metrics_central_vs_fl_long.csv (rows = Store, Model)")
print("results/metrics_central_vs_fl_store_summary.csv (one row per store, with diffs)")
