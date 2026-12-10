"""
utils/data_loader.py
--------------------
Loads the shared clustering dataset and provides basic preprocessing.
"""

import numpy as np
import pandas as pd
from pathlib import Path


def load_dataset(path: str = None) -> tuple[np.ndarray, np.ndarray]:
    """
    Load clustering_dataset.csv and return feature matrix and true labels.

    Parameters:
        path (str): Optional override path to the CSV file.

    Returns:
        X (np.ndarray): Shape (n, 2) — the x, y feature columns.
        true_labels (np.ndarray): Shape (n,) — reference labels (not used by algorithms).

    Raises:
        FileNotFoundError: If the CSV file cannot be found.
    """
    if path is None:
        # Resolve relative to this file so it works from any working directory
        path = Path(__file__).parent.parent / "datasets" / "clustering_dataset.csv"

    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at: {path}\n"
            "Run datasets/generate_dataset.py to create it."
        )

    df = pd.read_csv(path)

    required_cols = {"x", "y"}
    if not required_cols.issubset(df.columns):
        raise ValueError(f"Dataset must contain columns: {required_cols}. Found: {list(df.columns)}")

    X = df[["x", "y"]].values.astype(float)

    if "true_label" in df.columns:
        true_labels = df["true_label"].values
    else:
        true_labels = np.full(len(X), -999)

    return X, true_labels


def normalize(X: np.ndarray) -> np.ndarray:
    """
    Standardize features to zero mean and unit variance (z-score normalization).

    Parameters:
        X (np.ndarray): Input feature matrix.

    Returns:
        np.ndarray: Normalized feature matrix.
    """
    mean = X.mean(axis=0)
    std = X.std(axis=0)
    std[std == 0] = 1  # Avoid division by zero for constant features
    return (X - mean) / std


def dataset_summary(X: np.ndarray, true_labels: np.ndarray) -> None:
    """Print a brief summary of the loaded dataset."""
    print(f"  Observations : {X.shape[0]}")
    print(f"  Features     : {X.shape[1]} (x, y)")
    unique = np.unique(true_labels)
    noise = (true_labels == -1).sum()
    real_groups = [l for l in unique if l != -1]
    print(f"  True groups  : {len(real_groups)}  (reference only)")
    print(f"  Noise points : {noise}")
    print(f"  x range      : [{X[:, 0].min():.2f}, {X[:, 0].max():.2f}]")
    print(f"  y range      : [{X[:, 1].min():.2f}, {X[:, 1].max():.2f}]")
