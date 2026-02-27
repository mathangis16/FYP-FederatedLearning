import flwr as fl
import pandas as pd
import os
import torch
import torch.nn as nn

#model definition (same as client)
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

#weighted metric aggregation
def weighted_average(metrics):
    total= sum([n for n, _ in metrics])
    mae= sum([n * m["mae"] for n, m in metrics]) / total
    rmse= sum([n * m["rmse"] for n, m in metrics]) / total
    r2= sum([n * m["r2"] for n, m in metrics]) / total
    return {"mae": mae, "rmse": rmse, "r2": r2}

def evaluate_config(server_round: int):
    return {"server_round": server_round, "num_rounds": 20}

#custom strategy: save SERVER-aggregated global model every round
class SaveGlobalFedAvg(fl.server.strategy.FedAvg):
    def __init__(self, input_dim: int, ckpt_dir: str = "checkpoints_global", *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.model= MLPRegressor(input_dim=input_dim)
        self.ckpt_dir= ckpt_dir
        os.makedirs(self.ckpt_dir, exist_ok=True)

    def aggregate_fit(self, server_round, results, failures):
        aggregated_parameters, aggregated_metrics= super().aggregate_fit(server_round, results, failures)

        if aggregated_parameters is not None:
            ndarrays= fl.common.parameters_to_ndarrays(aggregated_parameters)
            state_dict = {}
            for (k, v), arr in zip(self.model.state_dict().items(), ndarrays):
                state_dict[k]= torch.tensor(arr, dtype=v.dtype)

            path= os.path.join(self.ckpt_dir, f"global_round_{server_round}.pt")
            torch.save(state_dict, path)
            print(f"[SERVER] Saved GLOBAL checkpoint: {path}")

        return aggregated_parameters, aggregated_metrics

#main
if __name__ == "__main__":
    NUM_ROUNDS = 20

    #input_dim must match the client's input features
    all_cols= pd.read_csv("data/sme/feature_columns.csv")["col"].tolist()
    input_dim= len(all_cols)

    strategy= SaveGlobalFedAvg(
        input_dim=input_dim,
        ckpt_dir="checkpoints_global",
        fraction_fit=1.0,
        fraction_evaluate=1.0,
        min_fit_clients=4,
        min_evaluate_clients=4,
        min_available_clients=4,
        evaluate_metrics_aggregation_fn=weighted_average,
        on_evaluate_config_fn=evaluate_config,
    )

    print("\n===== Starting Federated Learning =====")

    history= fl.server.start_server(
        server_address="localhost:8080",
        config=fl.server.ServerConfig(num_rounds=NUM_ROUNDS),
        strategy=strategy,
    )

    print("\n===== Federated Learning Complete =====")

    #save aggregated metrics to CSV
    os.makedirs("results", exist_ok=True)
    
    metrics = history.metrics_distributed
    
    df = pd.DataFrame({
        "round": [r for r, _ in metrics["mae"]],
        "mae": [v for _, v in metrics["mae"]],
        "rmse": [v for _, v in metrics["rmse"]],
        "r2": [v for _, v in metrics["r2"]],
    })
    
    df.to_csv("results/fl_results.csv", index=False)
    print("Saved: results/fl_results.csv")
    print("\n===== SERVER DONE =====")


'''
import flwr as fl
import pandas as pd
import os

#weighted metric aggregation [how server combines client metrics]
def weighted_average(metrics):
    total= sum([n for n, _ in metrics])
    mae= sum([n * m["mae"]  for n, m in metrics]) / total
    rmse= sum([n * m["rmse"] for n, m in metrics]) / total
    r2= sum([n * m["r2"]   for n, m in metrics]) / total
    return {"mae": mae, "rmse": rmse, "r2": r2}

#send round info to evaluate()
def evaluate_config(server_round: int):
    return {"server_round": server_round, "num_rounds": 20}

strategy = fl.server.strategy.FedAvg(
    fraction_fit=1.0,
    fraction_evaluate=1.0,
    min_fit_clients=4,
    min_evaluate_clients=4,
    min_available_clients=4,
    evaluate_metrics_aggregation_fn=weighted_average,
    on_evaluate_config_fn=evaluate_config,   
)

print("\n===== Starting Federated Learning =====")

#runs entire training loop internally
history= fl.server.start_server(
    server_address="localhost:8080",
    config=fl.server.ServerConfig(num_rounds=20),
    strategy=strategy,
)

print("\n===== Federated Learning Complete =====")

#save metrics
os.makedirs("results", exist_ok=True)

metrics= history.metrics_distributed
df= pd.DataFrame({
    "round": [r for r,_ in metrics["mae"]],
    "mae":  [v for _, v in metrics["mae"]],
    "rmse": [v for _, v in metrics["rmse"]],
    "r2":   [v for _, v in metrics["r2"]],
})

df.to_csv("results/fl_results.csv", index=False)
print("Saved: results/fl_results.csv")

print("\n===== SERVER DONE =====")'''