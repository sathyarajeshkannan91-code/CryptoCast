"""
src/utils/trainer.py
Model training utilities with callbacks, early stopping, and inverse scaling.
"""

import numpy as np
import tensorflow as tf
from sklearn.preprocessing import MinMaxScaler
from typing import Tuple


def train_model(
    model: tf.keras.Model,
    X_train: np.ndarray,
    y_train: np.ndarray,
    epochs: int = 30,
    batch_size: int = 32,
    validation_split: float = 0.1,
    verbose: int = 0,
):
    """
    Train a Keras model with early stopping and learning rate reduction.

    Parameters
    ----------
    model            : compiled Keras model
    X_train          : training sequences (n, seq_len, n_features)
    y_train          : training targets   (n, horizon)
    epochs           : max training epochs
    batch_size       : mini-batch size
    validation_split : fraction of training data used for validation
    verbose          : Keras verbosity level

    Returns
    -------
    history : Keras History object
    """
    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=10,
            restore_best_weights=True,
            verbose=0,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=5,
            min_lr=1e-6,
            verbose=0,
        ),
    ]

    history = model.fit(
        X_train,
        y_train,
        epochs=epochs,
        batch_size=batch_size,
        validation_split=validation_split,
        callbacks=callbacks,
        shuffle=False,   # preserve time order within training set
        verbose=verbose,
    )
    return history


def multi_step_predict(
    y_scaled: np.ndarray,
    scaler: MinMaxScaler,
    n_features: int,
    horizon: int,
) -> np.ndarray:
    """
    Inverse-transform scaled predictions back to USD prices.

    The scaler was fitted on all features, so we must reconstruct a
    full-feature matrix to invert correctly (padding other cols with zeros).

    Parameters
    ----------
    y_scaled   : (n_samples, horizon) scaled predictions
    scaler     : fitted MinMaxScaler
    n_features : total number of features the scaler knows about
    horizon    : number of forecast steps

    Returns
    -------
    y_inv : (n_samples, horizon) prices in USD
    """
    n_samples = y_scaled.shape[0]
    y_inv = np.zeros_like(y_scaled)

    for step in range(horizon):
        # Build a dummy full-feature matrix — price is always col 0
        dummy = np.zeros((n_samples, n_features))
        dummy[:, 0] = y_scaled[:, step]
        inverted = scaler.inverse_transform(dummy)
        y_inv[:, step] = inverted[:, 0]

    return y_inv
