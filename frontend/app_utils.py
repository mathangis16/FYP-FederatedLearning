from pathlib import Path
import pandas as pd
import torch
import torch.nn as nn
import joblib

# --------- Paths (adjust if your structure is slightly different) ---------
DATA_DIR = Path("data")
RESULTS_DIR = Path("results")
MODELS_DIR = Path("models")  # you can also keep scalers here if you want

# Feature columns file (one shared schema for all SMEs)
FEATURE_COLS_PATH = DATA_DIR / "sme" / "feature_columns.csv"

# Global FL model (copy of federated_global_model_sme1.pt)
GLOBAL_MODEL_PATH = "federated_global_model_sme1.pt"
# or, if you renamed it:
# GLOBAL_MODEL_PATH = RESULTS_DIR / "federated_global_model.pt"

# Where your scaler_sme*.pkl live.
# If they are in the project root, change this to Path(".")
SCALER_DIR = Path(".")   # or Path("models") if you move them there

# Map SME IDs to scaler filenames
SCALER_MAP = {
    "SME_1": "scaler_sme1.pkl",
    "SME_2": "scaler_sme2.pkl",
    "SME_3": "scaler_sme3.pkl",
    "SME_4": "scaler_sme4.pkl",
}

# --------- Model definition (same as training MLP) ---------
class MLPRegressor(nn.Module):
    def __init__(self, input_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )

    def forward(self, x):
        return self.net(x)


# --------- Loaders used by the app ---------
def load_feature_columns() -> list[str]:
    """Load the shared feature column order used during training."""
    df = pd.read_csv(FEATURE_COLS_PATH)
    # Expect a single column named "feature"
    if "feature" in df.columns:
        return df["feature"].tolist()
    # Fallback: use first column if name differs
    return df.iloc[:, 0].tolist()


def load_fl_model(feature_cols: list[str]) -> nn.Module:
    """
    Load the federated global model.

    Same model is used regardless of SME, because FL produced a shared global model.
    """
    model = MLPRegressor(input_dim=len(feature_cols))
    state_dict = torch.load(GLOBAL_MODEL_PATH, map_location="cpu")
    model.load_state_dict(state_dict)
    model.eval()
    return model


def load_scaler(sme_id: str):
    """
    Load the correct scaler for a given SME.

    Example:
        SME_1 -> scaler_sme1.pkl
        SME_2 -> scaler_sme2.pkl
    """
    sme_id = sme_id.upper().strip()  # normalize
    if sme_id not in SCALER_MAP:
        raise ValueError(f"Unknown SME ID '{sme_id}'. Expected one of {list(SCALER_MAP.keys())}.")

    scaler_filename = SCALER_MAP[sme_id]
    scaler_path = SCALER_DIR / scaler_filename

    if not scaler_path.exists():
        raise FileNotFoundError(
            f"Scaler file '{scaler_path}' not found. "
            f"Make sure {scaler_filename} is located in {SCALER_DIR}."
        )

    return joblib.load(scaler_path)


def load_predictions():
    """
    Load centralized and FL predictions that you already generated
    (for dashboards / comparison pages).
    """
    central = pd.read_csv(
        RESULTS_DIR / "predicted_sales_centralized.csv", parse_dates=["Date"]
    )
    fl = pd.read_csv(
        RESULTS_DIR / "predicted_sales_FL.csv", parse_dates=["Date"]
    )
    return central, fl


def load_store_summary_metrics():
    """
    Load per-store metrics comparing centralized vs FL models.

    Expected file: results/metrics_central_vs_fl_store_summary.csv
    """
    path = RESULTS_DIR / "metrics_central_vs_fl_store_summary.csv"
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


def load_fl_training_results():
    """
    Load FL training curves over rounds.

    Expected file: results/fl_results.csv
    """
    path = RESULTS_DIR / "fl_results.csv"
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)
