import pandas as pd
import numpy as np


def load_data(path):
    """
    Load and preprocess the Breast Cancer Wisconsin Diagnostic dataset.
    """

    # Read CSV
    df = pd.read_csv(path)

    # Encode target labels
    df["Diagnosis"] = df["Diagnosis"].map({"M": 1, "B": 0})

    # Split features and target
    X = df.drop(columns=["ID", "Diagnosis"]).values.astype(float)
    y = df["Diagnosis"].values.astype(int)

    # Standardize features
    mean = X.mean(axis=0)
    std = X.std(axis=0)

    # Prevent division by zero
    std[std == 0] = 1

    X = (X - mean) / std

    return X, y
