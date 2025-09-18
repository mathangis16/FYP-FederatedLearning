import argparse
import flwr as fl
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

#Data preparation
def prepare_data(sme_file):
    df= pd.read_csv(sme_file, parse_dates=["Date"])
    #date, sales and sales_up are dropped since thats the target
    features= df.drop(columns=["Date", "Sales", "sales_up"])
    y = df["sales_up"]
    #load a shared reference list of columns
    all_cols = pd.read_csv("data/sme/feature_columns.csv")["col"].tolist()
    #one-hot encode and align columns
    X = pd.get_dummies(features, drop_first=True).reindex(columns=all_cols, fill_value=0)
    #ensure no NaNs remain
    X= X.fillna(0)
    return train_test_split(X, y, test_size=0.2, shuffle=False)

#Flower client
class SMEClient(fl.client.NumPyClient):
    def __init__(self, X_train, X_test, y_train, y_test, sme_id):
        self.model= LogisticRegression(max_iter=500)
        self.X_train, self.X_test= X_train, X_test
        self.y_train, self.y_test= y_train, y_test
        self.sme_id= sme_id   #tracks which SME this client is

    '''
    def get_parameters(self, config=None):
        #return empty because sklearn doesn't expose weights until fit
        #called by server to ask for model params
        return []
    '''
    def get_parameters(self, config=None):
        return [self.model.coef_, self.model.intercept_] if hasattr(self.model, "coef_") else []

    '''
    def fit(self, parameters, config=None):
        #called by server to request local training
        self.model.fit(self.X_train, self.y_train)
        #return model parameters, number of samples used which is important for weighted averaging and the metadata dictionary
        return [], len(self.X_train), {}
    '''
    def fit(self, parameters, config=None):
        if parameters:
            self.model.coef_, self.model.intercept_= parameters
        self.model.fit(self.X_train, self.y_train)
        return [self.model.coef_, self.model.intercept_], len(self.X_train), {}

    '''
    def evaluate(self, parameters, config=None):
        #called by server to test model
        #client predicts on its local test data
        preds= self.model.predict(self.X_test)
        acc= accuracy_score(self.y_test, preds)
        return float(acc), len(self.X_test), {"accuracy": float(acc)}
    '''
    def evaluate(self, parameters, config=None):
        if parameters:
            self.model.coef_, self.model.intercept_= parameters
        preds= self.model.predict(self.X_test)
        acc= accuracy_score(self.y_test, preds)
        print(f"[Client SME {self.sme_id}] Accuracy: {acc:.4f}")  #log locally
        return float(1 - acc), len(self.X_test), {"accuracy": float(acc)}

#Main
if __name__ == "__main__":
    parser= argparse.ArgumentParser()
    parser.add_argument("--sme", type=int, required=True, help="SME client ID (1, 2, or 3)")
    args= parser.parse_args()

    sme_id = args.sme
    sme_file= f"data/sme/sme_{args.sme}.csv"
    X_train, X_test, y_train, y_test= prepare_data(sme_file)

    #start_numpy_client connects the SME to the server
    fl.client.start_numpy_client(
        server_address="localhost:8080",
        client=SMEClient(X_train, X_test, y_train, y_test, sme_id),
    )
