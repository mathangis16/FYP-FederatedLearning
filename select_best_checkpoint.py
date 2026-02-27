import os
import shutil
import pandas as pd

RESULTS_CSV= "results/fl_results.csv"
CKPT_DIR= "checkpoints_global"
OUT_MODEL= "models/federated_best.pt"

def main():
    df= pd.read_csv(RESULTS_CSV)

    if "mae" not in df.columns or "round" not in df.columns:
        raise ValueError("fl_results.csv must contain columns: round, mae")

    best_idx= df["mae"].idxmin()
    best_round= int(df.loc[best_idx, "round"])
    best_mae= float(df.loc[best_idx, "mae"])

    os.makedirs("models", exist_ok=True)
    src= os.path.join(CKPT_DIR, f"global_round_{best_round}.pt")

    if not os.path.exists(src):
        raise FileNotFoundError(f"Global checkpoint not found: {src}")

    shutil.copyfile(src, OUT_MODEL)

    print(f"Best round: {best_round} (MAE={best_mae:.4f})")
    print(f"Saved best global model to: {OUT_MODEL}")

if __name__ == "__main__":
    main()