import flwr as fl

#weighted average for regression metrics
def weighted_average(metrics):
    total_examples= sum([num for num, _ in metrics])

    avg_mae= sum([num * m["mae"] for num, m in metrics]) / total_examples
    avg_rmse= sum([num * m["rmse"] for num, m in metrics]) / total_examples
    avg_r2= sum([num * m["r2"] for num, m in metrics]) / total_examples

    return {"mae": avg_mae, "rmse": avg_rmse, "r2": avg_r2}

if __name__ == "__main__":
    strategy= fl.server.strategy.FedAvg(
        min_fit_clients=3,
        min_available_clients=3,
        fraction_fit=1.0,
        fraction_evaluate=1.0,
        evaluate_metrics_aggregation_fn=weighted_average,
    )
    fl.server.start_server(
        server_address="localhost:8080",
        config=fl.server.ServerConfig(num_rounds=3),
        strategy=strategy,
    )