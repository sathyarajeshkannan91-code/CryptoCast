"""
src/data/preprocessor.py
Load, clean, scale, and generate sequences from Bitcoin price CSV data.
"""

import io
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from typing import Tuple, List


PRICE_COL = "Price"
DATE_COL = "Date"
ALL_FEATURE_COLS = ["Price", "Open", "High", "Low"]


def _clean_numeric(series: pd.Series) -> pd.Series:
    """Remove commas, percentage signs and cast to float."""
    return (
        series.astype(str)
        .str.replace(",", "", regex=False)
        .str.replace("%", "", regex=False)
        .str.strip()
        .replace("", np.nan)
        .astype(float)
    )


def load_and_preprocess(
    file_obj,
    use_multivariate: bool = False,
) -> Tuple[pd.DataFrame, MinMaxScaler, np.ndarray, List[str]]:
    """
    Load CSV, clean data, scale features.

    Returns
    -------
    df           : cleaned DataFrame sorted ascending by date
    scaler       : fitted MinMaxScaler
    scaled_data  : numpy array of shape (n_rows, n_features)
    feature_cols : list of feature column names used
    """
    df = pd.read_csv(file_obj)

    # Normalise column names
    df.columns = [c.strip() for c in df.columns]

    # Parse dates — try multiple formats
    df[DATE_COL] = pd.to_datetime(df[DATE_COL], infer_datetime_format=True)
    df = df.sort_values(DATE_COL).reset_index(drop=True)

    # Clean numeric columns
    for col in ["Price", "Open", "High", "Low"]:
        if col in df.columns:
            df[col] = _clean_numeric(df[col])

    if "Vol." in df.columns:
        df["Vol."] = _clean_volume(df["Vol."])

    if "Change %" in df.columns:
        df["Change %"] = _clean_numeric(df["Change %"])

    # Select features
    if use_multivariate:
        feature_cols = [c for c in ALL_FEATURE_COLS if c in df.columns]
    else:
        feature_cols = [PRICE_COL]

    # Drop rows with missing target
    df = df.dropna(subset=[PRICE_COL]).reset_index(drop=True)

    # Scale
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaled_data = scaler.fit_transform(df[feature_cols].values)

    return df, scaler, scaled_data, feature_cols


def _clean_volume(series: pd.Series) -> pd.Series:
    """Convert volume strings like '1.2K', '3.5M' to floats."""
    def parse(v):
        v = str(v).strip().upper().replace(",", "")
        if v in ("", "NAN", "-"):
            return np.nan
        multiplier = 1
        if v.endswith("K"):
            multiplier = 1_000
            v = v[:-1]
        elif v.endswith("M"):
            multiplier = 1_000_000
            v = v[:-1]
        elif v.endswith("B"):
            multiplier = 1_000_000_000
            v = v[:-1]
        try:
            return float(v) * multiplier
        except ValueError:
            return np.nan
    return series.apply(parse)


def generate_sequences(
    scaled_data: np.ndarray,
    seq_len: int = 60,
    horizon: int = 1,
    train_ratio: float = 0.80,
) -> Tuple[np.ndarray, np.ndarray, int]:
    """
    Create sliding-window (X, y) sequences.

    Parameters
    ----------
    scaled_data  : 2D array (n_rows, n_features)
    seq_len      : number of past days as input
    horizon      : number of future days to predict
    train_ratio  : fraction of sequences for training

    Returns
    -------
    X          : shape (n_samples, seq_len, n_features)
    y          : shape (n_samples, horizon)   — uses only price col (index 0)
    train_size : int, number of training samples
    """
    X, y = [], []
    price_col_idx = 0  # Price is always index 0

    total = len(scaled_data)
    for i in range(seq_len, total - horizon + 1):
        X.append(scaled_data[i - seq_len: i])
        y.append(scaled_data[i: i + horizon, price_col_idx])

    X = np.array(X)   # (n, seq_len, n_features)
    y = np.array(y)   # (n, horizon)

    train_size = int(len(X) * train_ratio)
    return X, y, train_size
