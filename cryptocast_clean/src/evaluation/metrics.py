"""
src/evaluation/metrics.py
Regression metrics for evaluating price forecast accuracy.
"""

import numpy as np
from typing import Dict


def mean_absolute_error(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs(y_true - y_pred)))


def root_mean_squared_error(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def mean_absolute_percentage_error(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """MAPE — ignores zero actual values to avoid division by zero."""
    mask = y_true != 0
    if mask.sum() == 0:
        return float("nan")
    return float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100)


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> Dict[str, float]:
    """
    Compute MAE, RMSE, and MAPE for forecast evaluation.

    Parameters
    ----------
    y_true : array of actual prices (inverse-scaled)
    y_pred : array of predicted prices (inverse-scaled)

    Returns
    -------
    dict with keys: MAE, RMSE, MAPE
    """
    y_true = np.array(y_true).flatten()
    y_pred = np.array(y_pred).flatten()

    return {
        "MAE": mean_absolute_error(y_true, y_pred),
        "RMSE": root_mean_squared_error(y_true, y_pred),
        "MAPE": mean_absolute_percentage_error(y_true, y_pred),
    }
