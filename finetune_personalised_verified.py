#1) Loads best global FedAvg checkpoint (models/federated_best.pt)
#2) Evaluates "GLOBAL baseline" per SME
#3) Fine-tunes locally per SME for a few epochs
#4) Saves personalized checkpoints + a results CSV
# Credibility/validation modes included:
# - default: uses existing prepare_data() which uses scaler_global.pkl
# - --trainonly-scaler: fits a StandardScaler on the SME's TRAIN split only (no possible leakage)
# - --shuffle-labels: shuffles y_train before fine-tuning (performance should collapse if pipeline is correct)

import os
import argparse
import copy
import random
import numpy as np
import pandas as pd
import joblib

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from new_fl_client_regression import MLPRegressor, prepare_data

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)  #safe even if no CUDA
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def evaluate(model: torch.nn.Module, X_test: torch.Tensor, y_test: torch.Tensor):
    model.eval()
    with torch.no_grad():
        preds= model(X_test).cpu().numpy().reshape(-1)
        y= y_test.cpu().numpy().reshape(-1)
    mae= mean_absolute_error(y, preds)
    rmse= mean_squared_error(y, preds, squared=False)
    r2= r2_score(y, preds)
    return mae, rmse, r2


def print_split_dates(sme_file: str, sme_id: int, test_size: float = 0.2) -> None:
    df= pd.read_csv(sme_file, parse_dates=["Date"])
    split_point= int(len(df) * (1 - test_size))
    #basic boundary values (informational)
    train_last = df.iloc[split_point - 1]["Date"]
    test_first = df.iloc[split_point]["Date"]
    print(f"[SME {sme_id}] Last train date: {train_last}")
    print(f"[SME {sme_id}] First test date: {test_first}")
    #stronger correctness check: are rows sorted by Date?
    is_sorted = df["Date"].is_monotonic_increasing
    print(f"[SME {sme_id}] Date monotonic increasing? {is_sorted}")
    #Do NOT assert train_last < test_first because dates can repeat (e.g., weekly aggregates).


def prepare_data_sme_trainonly_scaler(sme_file: str):
    """
    Train-only scaler (per SME): fits StandardScaler on SME TRAIN split only,
    then transforms TRAIN and TEST. This removes any doubt about scaler leakage.
    """
    df= pd.read_csv(sme_file, parse_dates=["Date"])
    features= df.drop(columns=["Date", "Sales", "sales_up"])
    y= df["Sales"]

    all_cols= pd.read_csv("data/sme/feature_columns.csv")["col"].tolist()
    X= pd.get_dummies(features, drop_first=True).reindex(columns=all_cols, fill_value=0)
    X= X.fillna(0)

    X_train, X_test, y_train, y_test= train_test_split(X, y, shuffle=False, test_size=0.2)

    scaler= StandardScaler()
    X_train= scaler.fit_transform(X_train)  #FIT ONLY ON TRAIN
    X_test= scaler.transform(X_test)

    return (
        torch.tensor(X_train, dtype=torch.float32),
        torch.tensor(X_test, dtype=torch.float32),
        torch.tensor(y_train.values, dtype=torch.float32).view(-1, 1),
        torch.tensor(y_test.values, dtype=torch.float32).view(-1, 1),
    )

def finetune_one_sme(
    sme_id: int,
    global_ckpt_path: str,
    ft_epochs: int,
    lr: float,
    batch_size: int,
    use_trainonly_scaler: bool,
    shuffle_labels: bool,
    seed: int,
):
    set_seed(seed)

    sme_file= f"data/sme_non-iid/sme_{sme_id}.csv"
    print_split_dates(sme_file, sme_id)

    #prepare data
    if use_trainonly_scaler:
        X_train, X_test, y_train, y_test= prepare_data_sme_trainonly_scaler(sme_file)
        scaler_mode= "TRAINONLY_SCALER"
    else:
        #uses project’s global scaler: data/sme/scaler_global.pkl
        X_train, X_test, y_train, y_test= prepare_data(sme_file, sme_id)
        scaler_mode= "GLOBAL_SCALER"

    #build model and load global checkpoint (FedAvg best)
    model= MLPRegressor(input_dim=X_train.shape[1])
    state= torch.load(global_ckpt_path, map_location="cpu")
    model.load_state_dict(state, strict=True)

    #baseline evaluation before fine-tune
    global_mae, global_rmse, global_r2= evaluate(model, X_test, y_test)

    #sanity: shuffled labels control (should make performance bad)
    if shuffle_labels:
        perm= torch.randperm(y_train.size(0))
        y_train= y_train[perm]
        label_mode= "SHUFFLED_LABELS"
    else:
        label_mode= "NORMAL_LABELS"

    #track weight change to confirm fine-tuning actually updates params
    before= copy.deepcopy({k: v.clone() for k, v in model.state_dict().items()})

    #fine-tune
    criterion= nn.MSELoss()
    optimizer= optim.Adam(model.parameters(), lr=lr)
    loader= DataLoader(TensorDataset(X_train, y_train), batch_size=batch_size, shuffle=True)

    model.train()
    for _ in range(ft_epochs):
        for xb, yb in loader:
            pred = model(xb)
            loss = criterion(pred, yb)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

    #confirm weights changed
    after= model.state_dict()
    delta= sum((before[k] - after[k]).abs().sum().item() for k in before)
    assert delta > 0, f"[SME {sme_id}] ERROR: Weights didn't change. Fine-tuning may not have run."
    print(f"[SME {sme_id}] Total weight change after FT: {delta:.4f}")

    #evaluate after fine-tune
    personal_mae, personal_rmse, personal_r2= evaluate(model, X_test, y_test)

    #save personalized model checkpoint
    os.makedirs("models/personalized", exist_ok=True)
    tag= []
    tag.append(f"sme{sme_id}")
    tag.append(f"ft{ft_epochs}")
    tag.append(f"lr{lr}")
    tag.append(f"bs{batch_size}")
    tag.append(scaler_mode.lower())
    tag.append(label_mode.lower())
    tag.append(f"seed{seed}")
    out_name= "_".join(str(t).replace(".", "p") for t in tag) + ".pt"
    out_path= os.path.join("models/personalized", out_name)
    torch.save(model.state_dict(), out_path)

    return {
        "sme": sme_id,
        "ft_epochs": ft_epochs,
        "lr": lr,
        "batch_size": batch_size,
        "seed": seed,
        "scaler_mode": scaler_mode,
        "label_mode": label_mode,
        "global_mae": global_mae,
        "global_rmse": global_rmse,
        "global_r2": global_r2,
        "personal_mae": personal_mae,
        "personal_rmse": personal_rmse,
        "personal_r2": personal_r2,
        "weight_delta": delta,
        "saved_model": out_path,
        "global_ckpt": global_ckpt_path,
    }

def parse_epochs_list(s: str):
    # e.g. "1,3,5" -> [1, 3, 5]
    parts= [p.strip() for p in s.split(",") if p.strip()]
    return [int(p) for p in parts]

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--global-ckpt", type=str, default="models/federated_best.pt")
    parser.add_argument("--smes", type=str, default="1,2,3,4", help="Comma list, e.g. 2 or 1,2,3,4")
    parser.add_argument("--epochs", type=str, default="1,3,5,10", help="Comma list, e.g. 1,3,5")
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--trainonly-scaler", action="store_true", help="Fit scaler on TRAIN split only (per SME)")
    parser.add_argument("--shuffle-labels", action="store_true", help="Shuffle y_train before fine-tuning (control test)")
    parser.add_argument("--out-csv", type=str, default="results/personalization_fedavg_finetune_verified.csv")
    args= parser.parse_args()

    if not os.path.exists(args.global_ckpt):
        raise FileNotFoundError(f"Global checkpoint not found: {args.global_ckpt}")

    smes= parse_epochs_list(args.smes)
    epochs_list= parse_epochs_list(args.epochs)

    results= []
    for sme in smes:
        for e in epochs_list:
            row= finetune_one_sme(
                sme_id=sme,
                global_ckpt_path=args.global_ckpt,
                ft_epochs=e,
                lr=args.lr,
                batch_size=args.batch_size,
                use_trainonly_scaler=args.trainonly_scaler,
                shuffle_labels=args.shuffle_labels,
                seed=args.seed,
            )
            results.append(row)
            print(
                f"[SME {sme}] {row['scaler_mode']} {row['label_mode']} "
                f"FT={e} | MAE {row['global_mae']:.3f} -> {row['personal_mae']:.3f} | "
                f"R2 {row['global_r2']:.3f} -> {row['personal_r2']:.3f}"
            )

    os.makedirs(os.path.dirname(args.out_csv), exist_ok=True)
    df= pd.DataFrame(results)
    df.to_csv(args.out_csv, index=False)
    print(f"\nSaved results: {args.out_csv}")

if __name__ == "__main__":
    main()