import flwr as fl
import pandas as pd
import os

# -----------------------------
# Weighted metric aggregation
# -----------------------------
def weighted_average(metrics):
    total = sum([n for n, _ in metrics])
    mae  = sum([n * m["mae"]  for n, m in metrics]) / total
    rmse = sum([n * m["rmse"] for n, m in metrics]) / total
    r2   = sum([n * m["r2"]   for n, m in metrics]) / total
    return {"mae": mae, "rmse": rmse, "r2": r2}

# -----------------------------
# Send round info ONLY to evaluate()
# -----------------------------
def evaluate_config(server_round: int):
    return {"server_round": server_round, "num_rounds": 5}

strategy = fl.server.strategy.FedAvg(
    fraction_fit=1.0,
    fraction_evaluate=1.0,
    min_fit_clients=4,
    min_evaluate_clients=4,
    min_available_clients=4,
    evaluate_metrics_aggregation_fn=weighted_average,
    on_evaluate_config_fn=evaluate_config,   # <---- THIS IS THE FIX
)

print("\n===== Starting Federated Learning =====")

history = fl.server.start_server(
    server_address="localhost:8080",
    config=fl.server.ServerConfig(num_rounds=20),
    strategy=strategy,
)

print("\n===== Federated Learning Complete =====")

# Save metrics
os.makedirs("results", exist_ok=True)

metrics = history.metrics_distributed
df = pd.DataFrame({
    "round": [r for r,_ in metrics["mae"]],
    "mae":  [v for _, v in metrics["mae"]],
    "rmse": [v for _, v in metrics["rmse"]],
    "r2":   [v for _, v in metrics["r2"]],
})

df.to_csv("results/fl_results.csv", index=False)
print("Saved: results/fl_results.csv")

print("\n===== SERVER DONE =====")