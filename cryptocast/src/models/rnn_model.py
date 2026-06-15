"""
src/models/rnn_model.py
Vanilla Recurrent Neural Network for time-series forecasting.
Baseline sequential dependency model.
"""

import tensorflow as tf
from tensorflow.keras import layers, models, Input


def build_rnn(
    seq_len: int = 60,
    n_features: int = 1,
    horizon: int = 1,
    units: int = 64,
    num_layers: int = 2,
    dropout_rate: float = 0.2,
) -> tf.keras.Model:
    """
    Build a stacked SimpleRNN model.

    Architecture:
        Input → SimpleRNN × num_layers → Dense → Dense(horizon)

    Parameters
    ----------
    seq_len      : input sequence length
    n_features   : number of input features
    horizon      : number of future steps to predict
    units        : RNN hidden units per layer
    num_layers   : number of stacked RNN layers
    dropout_rate : dropout probability

    Returns
    -------
    Compiled Keras model
    """
    inp = Input(shape=(seq_len, n_features), name="rnn_input")
    x = inp

    for i in range(num_layers):
        return_seq = (i < num_layers - 1)
        x = layers.SimpleRNN(
            units,
            return_sequences=return_seq,
            activation="tanh",
            name=f"rnn_layer_{i+1}",
        )(x)
        x = layers.Dropout(dropout_rate)(x)

    x = layers.Dense(32, activation="relu")(x)
    out = layers.Dense(horizon, name="forecast_output")(x)

    model = models.Model(inputs=inp, outputs=out, name="RNN")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="mse",
        metrics=["mae"],
    )
    return model
