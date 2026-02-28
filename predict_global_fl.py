import torch
import torch.nn as nn
import pandas as pd
import numpy as np
import os
import joblib

#model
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

#config
MODEL_PATH= "models/federated_best.pt"
SCALER_PATH= "data/sme/scaler_global.pkl"
FEATURE_COLS_PATH= "data/sme/feature_columns.csv"
SME_DIR= "data/sme_non-iid"
OUT_DIR= "results"

os.makedirs(OUT_DIR, exist_ok=True)

#load schema + scaler
all_cols = pd.read_csv(FEATURE_COLS_PATH)["col"].tolist()
scaler = joblib.load(SCALER_PATH)

#load model
input_dim= len(all_cols)
device= torch.device("cpu")
model= MLPRegressor(input_dim=input_dim)
model.load_state_dict(torch.load(MODEL_PATH, map_location=device), strict=True)
model.to(device)
model.eval()

print("Loaded model:", MODEL_PATH)
print("Input dim:", input_dim)

combined_outputs= []
combined_test_outputs= []

#predict per SME (aligned with training split)
for sme_id in [1, 2, 3, 4]:
    sme_path = os.path.join(SME_DIR, f"sme_{sme_id}.csv")
    if not os.path.exists(sme_path):
        print(f"Missing: {sme_path}, skipping")
        continue

    df= pd.read_csv(sme_path, parse_dates=["Date"])
    #enforce chronological order (same as training)
    df= df.sort_values("Date").reset_index(drop=True)

    #build features
    features= df.drop(columns=["Date", "Sales", "sales_up"])
    X= pd.get_dummies(features, drop_first=True).reindex(columns=all_cols, fill_value=0).fillna(0)

    #scale
    X_scaled= scaler.transform(X)

    #predict
    X_tensor= torch.tensor(X_scaled, dtype=torch.float32)
    with torch.no_grad():
        preds= model(X_tensor).cpu().numpy().flatten()

    store_col = df["Store"] if "Store" in df.columns else np.nan

    out = pd.DataFrame({
        "SME": sme_id,
        "Store": store_col,
        "Date": df["Date"],
        "ActualSales": df["Sales"],
        "PredictedSales_FL": preds,
    })

    #save per-SME test-only split (last 20%)
    split= int(len(out) * 0.8)
    out_test= out.iloc[split:].copy()

    out_test_path= os.path.join(OUT_DIR, f"predicted_sales_FL_SME{sme_id}_testonly.csv")
    out_test.to_csv(out_test_path, index=False)
    print("Saved →", out_test_path)

    combined_outputs.append(out)
    combined_test_outputs.append(out_test)

#save combined outputs
if combined_outputs:
    all_out= pd.concat(combined_outputs, ignore_index=True).sort_values(["Date", "SME"]).reset_index(drop=True)
    all_out.to_csv(os.path.join(OUT_DIR, "predicted_sales_FL.csv"), index=False)
    print("Saved → results/predicted_sales_FL.csv")

if combined_test_outputs:
    all_test= pd.concat(combined_test_outputs, ignore_index=True).sort_values(["Date", "SME"]).reset_index(drop=True)
    all_test.to_csv(os.path.join(OUT_DIR, "predicted_sales_FL_testonly_combined.csv"), index=False)
    print("Saved → results/predicted_sales_FL_testonly_combined.csv")


'''
import torch
import torch.nn as nn
import pandas as pd
import numpy as np
import os
import joblib

#MLP Model
class MLPRegressor(nn.Module):
    def __init__(self, input_dim):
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

#load Combined SME Data
print("Loading SME combined dataset...")

sme_paths= [
    f"data/sme_non-iid/sme_{i}.csv"
    for i in range(1, 5)
    if os.path.exists(f"data/sme_non-iid/sme_{i}.csv")
]

dfs= [pd.read_csv(p, parse_dates=["Date"]) for p in sme_paths]

#df_all= pd.concat(dfs, ignore_index=True).sort_values("Date")
df_all = pd.concat(dfs, ignore_index=True).sort_values("Date").reset_index(drop=True)

features= df_all.drop(columns=["Date", "Sales", "sales_up"])

all_cols= pd.read_csv("data/sme/feature_columns.csv")["col"].tolist()
X_all= pd.get_dummies(features, drop_first=True).reindex(columns=all_cols, fill_value=0)
X_all= X_all.fillna(0)

#load sme1 scaler
"""
print("Loading SME1 scaler...")
scaler = joblib.load("scaler_sme1.pkl")

X_scaled = scaler.transform(X_all)

input_dim = X_scaled.shape[1]
print("Input dimension:", input_dim)"""

#load global scaler 
import joblib
scaler= joblib.load("data/sme/scaler_global.pkl")

X_scaled= scaler.transform(X_all)

input_dim= X_scaled.shape[1]
print("Input dimension:", input_dim)

#load global model (the best federated model saved during training that has low MAE)
model_path= "models/federated_best.pt"
print("Loading model:", model_path)

device= torch.device("cpu")
model= MLPRegressor(input_dim)
model.load_state_dict(torch.load(model_path, map_location=device))
model.to(device)
model.eval()

#predict
X_tensor= torch.tensor(X_scaled, dtype=torch.float32)

with torch.no_grad():
    preds= model(X_tensor).cpu().numpy().flatten()

#save output
os.makedirs("results", exist_ok=True)

output= pd.DataFrame({
    "Date": df_all["Date"],
    "Store": df_all["Store"],
    "ActualSales": df_all["Sales"],
    "PredictedSales_FL": preds
})

output.to_csv("results/predicted_sales_FL.csv", index=False)
print("Saved → results/predicted_sales_FL.csv")'''