import flwr as fl
import pandas as pd
import os

#weighted average for regression metrics
def weighted_average(metrics):
    total_examples= sum([num for num, _ in metrics])
    avg_mae= sum([num * m["mae"]  for num, m in metrics]) / total_examples
    avg_rmse= sum([num * m["rmse"] for num, m in metrics]) / total_examples
    avg_r2= sum([num * m["r2"]   for num, m in metrics]) / total_examples
    return {"mae": avg_mae, "rmse": avg_rmse, "r2": avg_r2}

if __name__ == "__main__":
    strategy= fl.server.strategy.FedAvg(
        fraction_fit=1.0,
        fraction_evaluate=1.0,
        min_fit_clients=3,
        min_evaluate_clients=3,
        min_available_clients=3,
        evaluate_metrics_aggregation_fn=weighted_average,
    )

    #capture the History object
    history= fl.server.start_server(
        server_address="localhost:8080",
        config=fl.server.ServerConfig(num_rounds=5),
        strategy=strategy,
    )

#save metrics to CSV
import os, pandas as pd

os.makedirs("results", exist_ok=True)

metrics = history.metrics_distributed  #already has 'mae', 'rmse', 'r2'
print("Found top-level metrics:", list(metrics.keys()))

#build a results table
rounds= [r for r, _ in metrics["mae"]]
mae_vals= [v for _, v in metrics["mae"]]
rmse_vals= [v for _, v in metrics["rmse"]]
r2_vals= [v for _, v in metrics["r2"]]

df_hist = pd.DataFrame({
    "round": rounds,
    "mae": mae_vals,
    "rmse": rmse_vals,
    "r2": r2_vals
})

df_hist.to_csv("results/fl_results.csv", index=False)
print("Saved: results/fl_results.csv")
