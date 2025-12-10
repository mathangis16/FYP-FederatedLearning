import argparse
import flwr as fl
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

#Load SME data
def prepare_data(sme_file):
    df= pd.read_csv(sme_file, parse_dates=["Date"])
    features= df.drop(columns=["Date", "Sales", "sales_up"])  #keep predictors
    y= df["Sales"]  #regression target = sales quantity
    #Load global feature schema
    all_cols= pd.read_csv("data/sme/feature_columns.csv")["col"].tolist()
    #One-hot encode & align to schema
    X= pd.get_dummies(features, drop_first=True).reindex(columns=all_cols, fill_value=0)
    X= X.fillna(0)  #remove any NaNs
    return train_test_split(X, y, test_size=0.2, shuffle=False)

#Regression FL client
class SMEClient(fl.client.NumPyClient):
    def __init__(self, X_train, X_test, y_train, y_test, sme_id):
        self.model = LinearRegression()
        self.X_train, self.X_test = X_train, X_test
        self.y_train, self.y_test = y_train, y_test
        self.sme_id = sme_id

    def get_parameters(self, config=None):
        return []

    def fit(self, parameters, config=None):
        self.model.fit(self.X_train, self.y_train)
        return [], len(self.X_train), {}

    def evaluate(self, parameters, config=None):
        preds= self.model.predict(self.X_test)
        mae= mean_absolute_error(self.y_test, preds)
        mse= mean_squared_error(self.y_test, preds)
        rmse= np.sqrt(mse)
        r2= r2_score(self.y_test, preds)
        print(f"[Client SME {self.sme_id}] MAE={mae:.2f}, RMSE={rmse:.2f}, R²={r2:.4f}")
        return float(mae), len(self.X_test), {
            "mae": float(mae),
            "rmse": float(rmse),
            "r2": float(r2),
        }

#Main
if __name__ == "__main__":
    parser= argparse.ArgumentParser()
    parser.add_argument("--sme", type=int, required=True, help="SME client ID (1, 2, or 3)")
    args= parser.parse_args()
    sme_id= args.sme
    sme_file= f"data/sme/sme_{sme_id}.csv"

    X_train, X_test, y_train, y_test= prepare_data(sme_file)

    fl.client.start_numpy_client(
        server_address="localhost:8080",
        client=SMEClient(X_train, X_test, y_train, y_test, sme_id),
    )