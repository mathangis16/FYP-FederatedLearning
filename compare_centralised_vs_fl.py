import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score, mean_squared_error
import os

#load aligned TEST-ONLY predictions
print("Loading centralized TEST-ONLY predictions...")
central= pd.read_csv(
    "results/predicted_sales_centralized_testonly_combined.csv",
    parse_dates=["Date"]
)

print("Loading FL TEST-ONLY predictions...")
fl= pd.read_csv(
    "results/predicted_sales_FL_testonly_combined.csv",
    parse_dates=["Date"]
)

#standardize column names
central= central.rename(columns={
    "PredictedSales_Centralized": "Pred_Central",
    "ActualSales": "ActualSales"
})
fl= fl.rename(columns={
    "PredictedSales_FL": "Pred_FL",
    "ActualSales": "ActualSales"
})

#merge on exact row identity keys
merge_keys= ["SME", "Store", "Date", "ActualSales"]

merged= central.merge(
    fl[merge_keys + ["Pred_FL"]],
    on=merge_keys,
    how="inner",
)

print("Merged shape:", merged.shape)
print(merged.head())

#metric helper
def compute_metrics(y_true, y_pred):
    return {
        "MAE": mean_absolute_error(y_true, y_pred),
        "RMSE": mean_squared_error(y_true, y_pred, squared=False),
        "R2": r2_score(y_true, y_pred),
    }

rows= []

#overall metrics
y_true_all= merged["ActualSales"]
rows.append({"Group": "ALL", "Type": "OVERALL", "Model": "Centralized_MLP", **compute_metrics(y_true_all, merged["Pred_Central"])})
rows.append({"Group": "ALL", "Type": "OVERALL", "Model": "Federated_MLP", **compute_metrics(y_true_all, merged["Pred_FL"])})

#per-SME metrics
for sme_id, g in merged.groupby("SME"):
    y= g["ActualSales"]
    rows.append({"Group": f"SME{sme_id}", "Type": "SME", "Model": "Centralized_MLP", **compute_metrics(y, g["Pred_Central"])})
    rows.append({"Group": f"SME{sme_id}", "Type": "SME", "Model": "Federated_MLP", **compute_metrics(y, g["Pred_FL"])})

#per-store metrics
for store_id, g in merged.groupby("Store"):
    y= g["ActualSales"]
    rows.append({"Group": f"{store_id}", "Type": "STORE", "Model": "Centralized_MLP", **compute_metrics(y, g["Pred_Central"])})
    rows.append({"Group": f"{store_id}", "Type": "STORE", "Model": "Federated_MLP", **compute_metrics(y, g["Pred_FL"])})

df_metrics= pd.DataFrame(rows)
df_metrics[["MAE", "RMSE", "R2"]] = df_metrics[["MAE", "RMSE", "R2"]].round(3)

#print overall
overall= df_metrics[df_metrics["Type"] == "OVERALL"].copy()
print("\n=== OVERALL metrics ===")
print(overall[["Group", "Model", "MAE", "RMSE", "R2"]])

#SME summary (pivot)
sme_only= df_metrics[df_metrics["Type"] == "SME"].copy()
wide_sme= sme_only.pivot(index="Group", columns="Model", values=["MAE", "RMSE", "R2"])
wide_sme.columns= [f"{metric}_{model}" for metric, model in wide_sme.columns]

wide_sme["MAE_diff"]= (wide_sme["MAE_Federated_MLP"] - wide_sme["MAE_Centralized_MLP"]).round(3)
wide_sme["RMSE_diff"]= (wide_sme["RMSE_Federated_MLP"] - wide_sme["RMSE_Centralized_MLP"]).round(3)
wide_sme["R2_diff"]= (wide_sme["R2_Federated_MLP"] - wide_sme["R2_Centralized_MLP"]).round(3)
wide_sme["MAE_pct_change"]= (
    (wide_sme["MAE_Federated_MLP"] - wide_sme["MAE_Centralized_MLP"])
    / wide_sme["MAE_Centralized_MLP"] * 100
).round(2)

print("\n=== Per-SME summary ===")
print(wide_sme)

#store summary (pivot)  
store_only= df_metrics[df_metrics["Type"] == "STORE"].copy()
wide_store= store_only.pivot(index="Group", columns="Model", values=["MAE", "RMSE", "R2"])
wide_store.columns= [f"{metric}_{model}" for metric, model in wide_store.columns]

wide_store["MAE_diff"]= (wide_store["MAE_Federated_MLP"] - wide_store["MAE_Centralized_MLP"]).round(3)
wide_store["RMSE_diff"]= (wide_store["RMSE_Federated_MLP"] - wide_store["RMSE_Centralized_MLP"]).round(3)
wide_store["R2_diff"]= (wide_store["R2_Federated_MLP"] - wide_store["R2_Centralized_MLP"]).round(3)
wide_store["MAE_pct_change"]= (
    (wide_store["MAE_Federated_MLP"] - wide_store["MAE_Centralized_MLP"])
    / wide_store["MAE_Centralized_MLP"] * 100
).round(2)

def winner_mae(row):
    return "Federated" if row["MAE_diff"] < 0 else "Centralized"

def winner_r2(row):
    return "Federated" if row["R2_diff"] > 0 else "Centralized"

wide_store["Best_MAE"]= wide_store.apply(winner_mae, axis=1)
wide_store["Best_R2"]= wide_store.apply(winner_r2, axis=1)

wide_store_sorted= wide_store.sort_values("MAE_diff")

print("\n=== Per-STORE summary (top 20) ===")
print(wide_store_sorted.head(20))

#save outputs
os.makedirs("results", exist_ok=True)
df_metrics.to_csv("results/metrics_central_vs_fl_long.csv", index=False)
wide_sme.to_csv("results/metrics_central_vs_fl_sme_summary.csv")
wide_store_sorted.to_csv("results/metrics_central_vs_fl_store_summary.csv")

print("\nSaved:")
print("results/metrics_central_vs_fl_long.csv")
print("results/metrics_central_vs_fl_sme_summary.csv")
print("results/metrics_central_vs_fl_store_summary.csv")


'''
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score, mean_squared_error
import os

#load predictions
print("Loading centralized predictions...")
central= pd.read_csv("results/predicted_sales_centralized.csv", parse_dates=["Date"])

print("Loading FL predictions...")
fl= pd.read_csv("results/predicted_sales_FL.csv", parse_dates=["Date"])

#making sure column names are consistentin case they are still called 'PredictedSales' in the CSVs
central= central.rename(columns={
    "PredictedSales": "PredictedSales_Centralized"
})
fl= fl.rename(columns={
    "PredictedSales": "PredictedSales_FL"
})

#merge on date + store
merged= central.merge(
    fl[["Date", "Store", "PredictedSales_FL"]],
    on=["Date", "Store"],
    how="inner",
)
print("Merged shape:", merged.shape)
print(merged.head())

#metric helper
def compute_metrics(y_true, y_pred):
    return {
        "MAE":  mean_absolute_error(y_true, y_pred),
        "RMSE": mean_squared_error(y_true, y_pred, squared=False),
        "R2":   r2_score(y_true, y_pred),
    }
rows= []

#overall (ALL stores together)
y_true_all= merged["ActualSales"]

m_c_all= compute_metrics(y_true_all, merged["PredictedSales_Centralized"])
m_f_all= compute_metrics(y_true_all, merged["PredictedSales_FL"])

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

#per store
for store_id, g in merged.groupby("Store"):
    y= g["ActualSales"]

    m_c= compute_metrics(y, g["PredictedSales_Centralized"])
    m_f= compute_metrics(y, g["PredictedSales_FL"])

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

df_metrics= pd.DataFrame(rows)

#making it neat & concise
#round for nicer display
num_cols= ["MAE", "RMSE", "R2"]
df_metrics[num_cols]= df_metrics[num_cols].round(3)

#overall (Store = "ALL") with centralized & FL as rows
overall= df_metrics[df_metrics["Store"] == "ALL"].copy()

print("\n=== OVERALL metrics (ALL stores, rows = models) ===")
print(overall[["Store", "Model", "MAE", "RMSE", "R2"]])

#per-store concise comparison: one row per store 
#filter out ALL; handle stores only here
stores_only= df_metrics[df_metrics["Store"] != "ALL"].copy()

#pivot so each store has columns for each model
wide= stores_only.pivot(index="Store", columns="Model", values=["MAE", "RMSE", "R2"])

#flatten multi-index columns: e.g. ('MAE', 'Centralized_MLP') -> 'MAE_Centralized_MLP'
wide.columns= [f"{metric}_{model}" for metric, model in wide.columns]

#compute differences: FL - centralized (negative = FL better for MAE/RMSE, positive = FL better for R2)
wide["MAE_diff"]= (wide["MAE_Federated_MLP"]  - wide["MAE_Centralized_MLP"]).round(3)
wide["RMSE_diff"]= (wide["RMSE_Federated_MLP"] - wide["RMSE_Centralized_MLP"]).round(3)
wide["R2_diff"]= (wide["R2_Federated_MLP"]   - wide["R2_Centralized_MLP"]).round(3)

#percentage change in MAE (relative to centralized)
wide["MAE_pct_change"]= (
    (wide["MAE_Federated_MLP"] - wide["MAE_Centralized_MLP"])
    / wide["MAE_Centralized_MLP"] * 100
).round(2)

#a 'winner' column for each metric
def winner_mae(row):
    return "Federated" if row["MAE_diff"] < 0 else "Centralized"

def winner_r2(row):
    return "Federated" if row["R2_diff"] > 0 else "Centralized"

wide["Best_MAE"]= wide.apply(winner_mae, axis=1)
wide["Best_R2"]= wide.apply(winner_r2,  axis=1)

#sort stores by MAE_diff (places where FL helps the most first)
wide_sorted= wide.sort_values("MAE_diff")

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

#save results
os.makedirs("results", exist_ok=True)
df_metrics.to_csv("results/metrics_central_vs_fl_long.csv", index=False)
wide_sorted.to_csv("results/metrics_central_vs_fl_store_summary.csv")

print("\nSaved:")
print("results/metrics_central_vs_fl_long.csv (rows = Store, Model)")
print("results/metrics_central_vs_fl_store_summary.csv (one row per store, with diffs)")
'''