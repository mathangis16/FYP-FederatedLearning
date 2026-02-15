import os
import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from new_fl_client_regression import MLPRegressor, prepare_data

def evaluate(model, X_test, y_test):
    model.eval()
    with torch.no_grad():
        preds= model(X_test).cpu().numpy().flatten()
        y= y_test.cpu().numpy().flatten()
    mae= mean_absolute_error(y, preds)
    rmse= mean_squared_error(y, preds, squared=False)
    r2= r2_score(y, preds)
    return mae, rmse, r2

def finetune_one_sme(sme_id, global_ckpt_path, ft_epochs=5, lr=5e-4):
    sme_file= f"data/sme_non-iid/sme_{sme_id}.csv"
    X_train, X_test, y_train, y_test = prepare_data(sme_file, sme_id)

    model= MLPRegressor(input_dim=X_train.shape[1])
    model.load_state_dict(torch.load(global_ckpt_path, map_location="cpu"), strict=True)

    criterion= nn.MSELoss()
    optimizer= optim.Adam(model.parameters(), lr=lr)

    loader= DataLoader(TensorDataset(X_train, y_train), batch_size=32, shuffle=True)

    #before fine-tune (global performance on this SME)
    base_mae, base_rmse, base_r2= evaluate(model, X_test, y_test)

    model.train()
    for _ in range(ft_epochs):
        for xb, yb in loader:
            pred = model(xb)
            loss = criterion(pred, yb)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

    #after fine-tune (personalized performance)
    ft_mae, ft_rmse, ft_r2= evaluate(model, X_test, y_test)

    os.makedirs("models/personalized", exist_ok=True)
    out_path= f"models/personalized/sme{sme_id}_ft{ft_epochs}.pt"
    torch.save(model.state_dict(), out_path)

    return {
        "sme": sme_id,
        "global_mae": base_mae,
        "global_rmse": base_rmse,
        "global_r2": base_r2,
        "personal_mae": ft_mae,
        "personal_rmse": ft_rmse,
        "personal_r2": ft_r2,
        "ft_epochs": ft_epochs,
        "lr": lr,
        "saved_model": out_path,
    }

if __name__ == "__main__":
    GLOBAL_CKPT = "models/federated_best.pt"  
    #trying a small sweep of fine-tuning epochs
    epochs_list= [1, 3, 5, 10]
    results= []

    for sme in [1, 2, 3, 4]:
        for e in epochs_list:
            row= finetune_one_sme(sme, GLOBAL_CKPT, ft_epochs=e, lr=5e-4)
            results.append(row)
            print(f"SME{sme} | FT={e} | MAE {row['global_mae']:.3f} -> {row['personal_mae']:.3f}")

    os.makedirs("results", exist_ok=True)
    df= pd.DataFrame(results)
    df.to_csv("results/personalization_fedavg_finetune.csv", index=False)
    print("Saved: results/personalization_fedavg_finetune.csv")
