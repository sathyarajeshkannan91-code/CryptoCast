"""
src/models/cnn_model.py
1D Convolutional Neural Network for time-series forecasting.
Captures local temporal patterns via convolutional filters.
"""

import tensorflow as tf
from tensorflow.keras import layers, models, Input


def build_cnn(
    seq_len: int = 60,
    n_features: int = 1,
    horizon: int = 1,
    filters: int = 64,
    kernel_size: int = 3,
    dropout_rate: float = 0.2,
) -> tf.keras.Model:
    """
    Build a 1D-CNN model for multi-step price forecasting.

    Architecture:
        Input → Conv1D × 2 → GlobalAvgPool → Dense → Dense(horizon)

    Parameters
    ----------
    seq_len      : input sequence length (lookback window)
    n_features   : number of input features
    horizon      : number of future steps to predict
    filters      : number of convolutional filters
    kernel_size  : size of the convolution kernel
    dropout_rate : dropout probability

    Returns
    -------
    Compiled Keras model
    """
    inp = Input(shape=(seq_len, n_features), name="cnn_input")

    x = layers.Conv1D(filters, kernel_size, padding="causal", activation="relu")(inp)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(dropout_rate)(x)

    x = layers.Conv1D(filters * 2, kernel_size, padding="causal", activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(dropout_rate)(x)

    x = layers.GlobalAveragePooling1D()(x)

    x = layers.Dense(64, activation="relu")(x)
    x = layers.Dropout(dropout_rate)(x)
    out = layers.Dense(horizon, name="forecast_output")(x)

    model = models.Model(inputs=inp, outputs=out, name="1D_CNN")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="mse",
        metrics=["mae"],
    )
    return model
