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
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.metrics import root_mean_squared_error

#define MLP model
class MLPRegressor(nn.Module):
    def __init__(self, input_dim):
        super(MLPRegressor, self).__init__()
        self.model = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1)
        )

    def forward(self, x):
        return self.model(x)

#load and preprocess data
def prepare_data(sme_file):
    df= pd.read_csv(sme_file, parse_dates=["Date"])
    features= df.drop(columns=["Date", "Sales", "sales_up"])
    y= df["Sales"]

    all_cols= pd.read_csv("data/sme/feature_columns.csv")["col"].tolist()
    X= pd.get_dummies(features, drop_first=True).reindex(columns=all_cols, fill_value=0)
    X= X.fillna(0)

    X_train, X_test, y_train, y_test= train_test_split(X, y, test_size=0.2, shuffle=False)

    scaler= StandardScaler()
    X_train= scaler.fit_transform(X_train)
    X_test= scaler.transform(X_test)

    X_train_t= torch.tensor(X_train, dtype=torch.float32)
    X_test_t= torch.tensor(X_test, dtype=torch.float32)
    y_train_t= torch.tensor(y_train.values, dtype=torch.float32).view(-1, 1)
    y_test_t= torch.tensor(y_test.values, dtype=torch.float32).view(-1, 1)

    return X_train_t, X_test_t, y_train_t, y_test_t

#federated client
class SMEClient(fl.client.NumPyClient):
    def __init__(self, model, X_train, X_test, y_train, y_test, sme_id):
        self.model= model
        self.X_train, self.X_test= X_train, X_test
        self.y_train, self.y_test= y_train, y_test
        self.sme_id= sme_id
        self.device= torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        self.criterion= nn.MSELoss()
        self.optimizer= optim.Adam(self.model.parameters(), lr=0.001)

    def get_parameters(self, config=None):
        return [val.cpu().numpy() for _, val in self.model.state_dict().items()]

    def set_parameters(self, parameters):
        params_dict= zip(self.model.state_dict().keys(), parameters)
        state_dict= {k: torch.tensor(v) for k, v in params_dict}
        self.model.load_state_dict(state_dict, strict=True)

    def fit(self, parameters, config=None):
        self.set_parameters(parameters)
        self.model.train()

        dataset= TensorDataset(self.X_train, self.y_train)
        train_dl= DataLoader(dataset, batch_size=32, shuffle=True)

        for epoch in range(3):  #local training epochs
            for Xb, yb in train_dl:
                Xb, yb= Xb.to(self.device), yb.to(self.device)
                preds= self.model(Xb)
                loss= self.criterion(preds, yb)
                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()

        return self.get_parameters(), len(self.X_train), {}

    def evaluate(self, parameters, config=None):
        self.set_parameters(parameters)
        self.model.eval()
        with torch.no_grad():
            preds= self.model(self.X_test.to(self.device)).cpu().numpy().flatten()
            y_true= self.y_test.cpu().numpy().flatten()

        mae= mean_absolute_error(y_true, preds)
        #rmse= mean_squared_error(y_true, preds, squared=False)
        rmse = root_mean_squared_error(y_true, preds)
        r2= r2_score(y_true, preds)

        print(f"[Client SME {self.sme_id}] MAE={mae:.2f}, RMSE={rmse:.2f}, R²={r2:.4f}")
        return float(mae), len(self.X_test), {"mae": mae, "rmse": rmse, "r2": r2}

#main
if __name__ == "__main__":
    parser= argparse.ArgumentParser()
    parser.add_argument("--sme", type=int, required=True, help="SME client ID (1–4)")
    args= parser.parse_args()
    sme_id= args.sme
    sme_file= f"data/sme_non-iid/sme_{sme_id}.csv"

    X_train, X_test, y_train, y_test= prepare_data(sme_file)
    model= MLPRegressor(input_dim=X_train.shape[1])

    fl.client.start_numpy_client(
        server_address="localhost:8080",
        client=SMEClient(model, X_train, X_test, y_train, y_test, sme_id),
    )
