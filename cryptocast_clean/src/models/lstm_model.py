"""
src/models/lstm_model.py
Long Short-Term Memory network for time-series forecasting.
Handles long-term dependencies and reduces vanishing gradient problem.
"""

import tensorflow as tf
from tensorflow.keras import layers, models, Input


def build_lstm(
    seq_len: int = 60,
    n_features: int = 1,
    horizon: int = 1,
    units: int = 128,
    num_layers: int = 2,
    dropout_rate: float = 0.2,
) -> tf.keras.Model:
    """
    Build a stacked Bidirectional LSTM model.

    Architecture:
        Input → BiLSTM × num_layers → Dense(64) → Dense(horizon)

    Parameters
    ----------
    seq_len      : input sequence length
    n_features   : number of input features
    horizon      : number of future steps to predict
    units        : LSTM hidden units per layer
    num_layers   : number of stacked LSTM layers
    dropout_rate : dropout probability

    Returns
    -------
    Compiled Keras model
    """
    inp = Input(shape=(seq_len, n_features), name="lstm_input")
    x = inp

    for i in range(num_layers):
        return_seq = (i < num_layers - 1)
        x = layers.Bidirectional(
            layers.LSTM(units, return_sequences=return_seq),
            name=f"bilstm_layer_{i+1}",
        )(x)
        x = layers.Dropout(dropout_rate)(x)

    x = layers.Dense(64, activation="relu")(x)
    x = layers.Dropout(dropout_rate / 2)(x)
    out = layers.Dense(horizon, name="forecast_output")(x)

    model = models.Model(inputs=inp, outputs=out, name="LSTM")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=5e-4),
        loss="mse",
        metrics=["mae"],
    )
    return model
