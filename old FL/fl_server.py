import flwr as fl

def weighted_average(metrics):
    #metrics: list of (num_examples, metrics_dict) from clients
    total_examples= sum([num for num, _ in metrics])
    avg_accuracy= sum([num * m["accuracy"] for num, m in metrics]) / total_examples
    return {"accuracy": avg_accuracy}

#starting a Flower server
if __name__ == "__main__":
    #using FedAvg method for aggregation
    strategy= fl.server.strategy.FedAvg(
        min_fit_clients=3,       #at least 3 clients train per round
        min_available_clients=3, #wait for all 3 clients to be connected
        fraction_fit=1.0,        #use 100% of available clients each round
        fraction_evaluate=1.0,    #evaluate on all clients
        evaluate_metrics_aggregation_fn=weighted_average  #aggregate client accuracies
    )

    fl.server.start_server(
        server_address="localhost:8080",
        config=fl.server.ServerConfig(num_rounds=5),
        strategy=strategy,
    )
