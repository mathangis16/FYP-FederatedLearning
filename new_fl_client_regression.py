import argparse
import flwr as fl
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, r2_score, mean_squared_error
import joblib   # << NEW
import os

# =====================================================
# 1. MLP MODEL
# =====================================================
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


# =====================================================
# 2. PREPARE SME DATA
# =====================================================
def prepare_data(sme_file, sme_id):
    df = pd.read_csv(sme_file, parse_dates=["Date"])
    features = df.drop(columns=["Date", "Sales", "sales_up"])
    y = df["Sales"]

    all_cols = pd.read_csv("data/sme/feature_columns.csv")["col"].tolist()
    X = pd.get_dummies(features, drop_first=True).reindex(columns=all_cols, fill_value=0)
    X = X.fillna(0)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, shuffle=False, test_size=0.2
    )
    '''
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    # SAVE THE SCALER SO THAT PREDICTION CAN USE THE SAME SCALE
    joblib.dump(scaler, f"scaler_sme{sme_id}.pkl")'''
    
    #global scalar
    scaler = joblib.load("data/sme/scaler_global.pkl")
    print(f"[SME {sme_id}] Using GLOBAL scaler with n_features={scaler.mean_.shape[0]}")

    X_train = scaler.transform(X_train)
    X_test = scaler.transform(X_test)

    return (
        torch.tensor(X_train, dtype=torch.float32),
        torch.tensor(X_test, dtype=torch.float32),
        torch.tensor(y_train.values, dtype=torch.float32).view(-1, 1),
        torch.tensor(y_test.values, dtype=torch.float32).view(-1, 1),
    )


# =====================================================
# 3. FEDERATED CLIENT
# =====================================================
class SMEClient(fl.client.NumPyClient):
    def __init__(self, model, X_train, X_test, y_train, y_test, sme_id):
        self.model = model
        self.X_train, self.X_test = X_train, X_test
        self.y_train, self.y_test = y_train, y_test
        self.sme_id = sme_id

        self.device = torch.device("cpu")
        self.model.to(self.device)

        self.criterion = nn.MSELoss()
        self.optimizer = optim.Adam(self.model.parameters(), lr=0.001)

    def get_parameters(self, config=None):
        return [p.cpu().numpy().astype(np.float32) for p in self.model.state_dict().values()]

    def set_parameters(self, params):
        new_state_dict = {}
        for (name, _), p in zip(self.model.state_dict().items(), params):
            new_state_dict[name] = torch.tensor(p, dtype=torch.float32)
        self.model.load_state_dict(new_state_dict, strict=True)

    def fit(self, params, config=None):
        self.set_parameters(params)

        loader = DataLoader(TensorDataset(self.X_train, self.y_train),
                            batch_size=32, shuffle=True)

        '''
        self.model.train()
        for Xb, yb in loader:
            Xb, yb = Xb.to(self.device), yb.to(self.device)
            pred = self.model(Xb)
            loss = self.criterion(pred, yb)
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()'''
        
        local_epochs = 1  #start with 2

        self.model.train()
        for _ in range(local_epochs):
            for Xb, yb in loader:
                Xb, yb = Xb.to(self.device), yb.to(self.device)
                pred = self.model(Xb)
                loss = self.criterion(pred, yb)
                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()

        return self.get_parameters(), len(self.X_train), {}

    def evaluate(self, parameters, config=None):
        self.set_parameters(parameters)

        # -----------------------------
        # SAVE CHECKPOINT EVERY ROUND
        # -----------------------------
        server_round = -1
        num_rounds = -1
        if config is not None:
            server_round = int(config.get("server_round", -1))
            num_rounds = int(config.get("num_rounds", -1))

        os.makedirs("checkpoints", exist_ok=True)
        ckpt_path = f"checkpoints/global_round_{server_round}_sme{self.sme_id}.pt"
        torch.save(self.model.state_dict(), ckpt_path)
        print(f"[SME {self.sme_id}] Saved checkpoint: {ckpt_path}")

        # -----------------------------
        # OPTIONAL: ALSO SAVE FINAL MODEL
        # -----------------------------
        if server_round == num_rounds:
            fname = f"federated_global_model_sme{self.sme_id}.pt"
            torch.save(self.model.state_dict(), fname)
            print(f"\n[SME {self.sme_id}] Saved FINAL global model: {fname}\n")

        # -----------------------------
        # Evaluate
        # -----------------------------
        self.model.eval()
        with torch.no_grad():
            preds = self.model(self.X_test).cpu().numpy().flatten()
            y = self.y_test.cpu().numpy().flatten()

        mae = mean_absolute_error(y, preds)
        rmse = mean_squared_error(y, preds, squared=False)
        r2 = r2_score(y, preds)

        metrics = {"mae": float(mae), "rmse": float(rmse), "r2": float(r2)}
        return float(mae), len(self.X_test), metrics

# =====================================================
# 4. MAIN
# =====================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--sme", type=int, required=True)
    args = parser.parse_args()

    sme_file = f"data/sme_non-iid/sme_{args.sme}.csv"

    X_train, X_test, y_train, y_test = prepare_data(sme_file, args.sme)
    model = MLPRegressor(input_dim=X_train.shape[1])

    fl.client.start_numpy_client(
        server_address="localhost:8080",
        client=SMEClient(model, X_train, X_test, y_train, y_test, args.sme),
    )