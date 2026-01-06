import torch
import torch.nn as nn
import pandas as pd
import numpy as np
import os
import joblib   # << NEW

# -----------------------------
# MLP Model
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
# Load Combined SME Data
# -----------------------------
print("Loading SME combined dataset...")

sme_paths = [
    f"data/sme_non-iid/sme_{i}.csv"
    for i in range(1, 5)
    if os.path.exists(f"data/sme_non-iid/sme_{i}.csv")
]

dfs = [pd.read_csv(p, parse_dates=["Date"]) for p in sme_paths]
df_all = pd.concat(dfs, ignore_index=True).sort_values("Date")

features = df_all.drop(columns=["Date", "Sales", "sales_up"])

all_cols = pd.read_csv("data/sme/feature_columns.csv")["col"].tolist()
X_all = pd.get_dummies(features, drop_first=True).reindex(columns=all_cols, fill_value=0)
X_all = X_all.fillna(0)

# -----------------------------
# 🔥 LOAD SME1 SCALER
# -----------------------------
'''
print("Loading SME1 scaler...")
scaler = joblib.load("scaler_sme1.pkl")

X_scaled = scaler.transform(X_all)

input_dim = X_scaled.shape[1]
print("Input dimension:", input_dim)'''

# load global scalar 
import joblib
scaler = joblib.load("data/sme/scaler_global.pkl")

X_scaled = scaler.transform(X_all)

input_dim = X_scaled.shape[1]
print("Input dimension:", input_dim)

# -----------------------------
# Load Global Model
# -----------------------------
#model_path = "federated_global_model_sme1.pt"
model_path = "models/federated_best.pt"
print("Loading model:", model_path)

device = torch.device("cpu")
model = MLPRegressor(input_dim)
model.load_state_dict(torch.load(model_path, map_location=device))
model.to(device)
model.eval()

# -----------------------------
# Predict
# -----------------------------
X_tensor = torch.tensor(X_scaled, dtype=torch.float32)

with torch.no_grad():
    preds = model(X_tensor).cpu().numpy().flatten()

# -----------------------------
# Save Output
# -----------------------------
os.makedirs("results", exist_ok=True)

output = pd.DataFrame({
    "Date": df_all["Date"],
    "Store": df_all["Store"],
    "PredictedSales_FL": preds
})

output.to_csv("results/predicted_sales_FL.csv", index=False)

print("Saved → results/predicted_sales_FL.csv")