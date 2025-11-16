import torch
import torch.nn as nn
import pandas as pd
import numpy as np
import os

# -----------------------------
# MLP model definition
# -----------------------------
class MLPRegressor(nn.Module):
    def __init__(self, input_dim):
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


# -----------------------------
# Load all SME data
# -----------------------------
print("Loading SME combined dataset...")

sme_paths = [
    f"data/sme_non-iid/sme_{i}.csv"
    for i in range(1, 5)
    if os.path.exists(f"data/sme_non-iid/sme_{i}.csv")
]

dfs = [pd.read_csv(p, parse_dates=["Date"]) for p in sme_paths]
df_all = pd.concat(dfs, ignore_index=True).sort_values("Date")

# Drop output columns
features = df_all.drop(columns=["Date", "Sales", "sales_up"])

# Align with global feature schema
all_cols = pd.read_csv("data/sme/feature_columns.csv")["col"].tolist()
X_all = pd.get_dummies(features, drop_first=True).reindex(columns=all_cols, fill_value=0)

# -----------------------------
# 🔥 FIX: Force all columns numeric
# -----------------------------
print("Converting all values to numeric...")
X_all = X_all.astype(str)  # convert everything to string
X_all = X_all.apply(pd.to_numeric, errors="coerce")  # convert invalid → NaN
X_all = X_all.fillna(0)  # fill missing with 0

# final check
objs = X_all.select_dtypes(include=["object"]).columns.tolist()
if len(objs) > 0:
    print("Still has object columns:", objs)
else:
    print("All columns numeric ✓")

input_dim = X_all.shape[1]
print(f"Input features: {input_dim}")

# -----------------------------
# Load ONE federated model file
# -----------------------------
model_path = "federated_global_model_sme1.pt"   # you can change to sme2, sme3, sme4
print(f"Loading model: {model_path}")

device = torch.device("cpu")

model = MLPRegressor(input_dim)
model.load_state_dict(torch.load(model_path, map_location=device))
model.to(device)
model.eval()

# -----------------------------
# Convert to tensor
# -----------------------------
X_tensor = torch.tensor(X_all.values, dtype=torch.float32).to(device)

# -----------------------------
# Predict
# -----------------------------
with torch.no_grad():
    preds = model(X_tensor).cpu().numpy().flatten()

# -----------------------------
# Save predictions
# -----------------------------
os.makedirs("results", exist_ok=True)

output = pd.DataFrame({
    "Date": df_all["Date"],
    "Store": df_all["Store"],
    "PredictedSales_FL": preds
})

output.to_csv("results/predicted_sales_FL.csv", index=False)

print("\nSaved predictions → results/predicted_sales_FL.csv\n")