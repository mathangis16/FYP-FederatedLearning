import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import joblib
from sklearn.model_selection import train_test_split

#model definition (must match training)
class MLPRegressor(nn.Module):
    def __init__(self, input_dim: int):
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

def load_schema_and_scaler():
    feature_cols= pd.read_csv("data/sme/feature_columns.csv")["col"].astype(str).tolist()
    scaler= joblib.load("data/sme/scaler_global.pkl")
    return feature_cols, scaler

def build_X(df: pd.DataFrame, feature_cols: list[str]) -> pd.DataFrame:
    df= df.copy()
    df= df.sort_values("Date").reset_index(drop=True)  #ensure chronological
    features= df.drop(columns=["Date", "Sales", "sales_up"], errors="ignore")
    X= pd.get_dummies(features, drop_first=True).reindex(columns=feature_cols, fill_value=0).fillna(0)
    return X

def predict_for_sme(sme_id: int, ckpt_path: str, feature_cols, scaler):
    sme_file= f"data/sme_non-iid/sme_{sme_id}.csv"
    df= pd.read_csv(sme_file, parse_dates=["Date"])
    df= df.sort_values("Date").reset_index(drop=True)

    X= build_X(df, feature_cols)
    y= df["Sales"].astype(float)

    #same time split: last 20% is test
    X_train, X_test, y_train, y_test= train_test_split(X, y, shuffle=False, test_size=0.2)

    X_test_scaled= scaler.transform(X_test)
    X_test_t= torch.tensor(X_test_scaled, dtype=torch.float32)

    #load model
    model= MLPRegressor(input_dim=X_test.shape[1])
    state= torch.load(ckpt_path, map_location="cpu")
    model.load_state_dict(state, strict=True)
    model.eval()

    with torch.no_grad():
        preds= model(X_test_t).cpu().numpy().flatten()

    out= pd.DataFrame({
        "SME": sme_id,
        "Date": df.loc[X_test.index, "Date"].values,
        "Store": df.loc[X_test.index, "Store"].values if "Store" in df.columns else np.nan,
        "ActualSales": y_test.values,
        "PredictedSales_Personalized": preds,
    })

    return out

def main():
    os.makedirs("results", exist_ok=True)

    feature_cols, scaler= load_schema_and_scaler()

    combined= []
    for sme_id in [1,2,3,4]:
        ckpt= f"models/personalized_best/sme{sme_id}_personalized_best.pt"
        if not os.path.exists(ckpt):
            raise FileNotFoundError(f"Missing personalized checkpoint: {ckpt}")

        out= predict_for_sme(sme_id, ckpt, feature_cols, scaler)

        out_path= f"results/predicted_sales_personalized_SME{sme_id}_testonly.csv"
        out.to_csv(out_path, index=False)
        print("Saved:", out_path)

        combined.append(out)

    combined_df= pd.concat(combined, ignore_index=True)
    combined_df.to_csv("results/predicted_sales_personalized_testonly_combined.csv", index=False)
    print("Saved: results/predicted_sales_personalized_testonly_combined.csv")

if __name__ == "__main__":
    main()