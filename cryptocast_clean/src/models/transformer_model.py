"""
src/models/transformer_model.py
Time-Series Transformer with multi-head self-attention for forecasting.
Captures global temporal dependencies across the entire sequence.
"""

import tensorflow as tf
from tensorflow.keras import layers, models, Input
import numpy as np


class PositionalEncoding(layers.Layer):
    """Sinusoidal positional encoding layer."""

    def __init__(self, seq_len: int, d_model: int, **kwargs):
        super().__init__(**kwargs)
        self.seq_len = seq_len
        self.d_model = d_model

        # Precompute encoding matrix
        positions = np.arange(seq_len)[:, np.newaxis]
        dims = np.arange(d_model)[np.newaxis, :]
        angles = positions / np.power(10000, (2 * (dims // 2)) / d_model)
        angles[:, 0::2] = np.sin(angles[:, 0::2])
        angles[:, 1::2] = np.cos(angles[:, 1::2])
        self.encoding = tf.constant(angles[np.newaxis, :, :], dtype=tf.float32)

    def call(self, x):
        return x + self.encoding[:, : tf.shape(x)[1], :]

    def get_config(self):
        config = super().get_config()
        config.update({"seq_len": self.seq_len, "d_model": self.d_model})
        return config


class TransformerBlock(layers.Layer):
    """Single Transformer encoder block."""

    def __init__(self, d_model: int, num_heads: int, ff_dim: int, dropout: float, **kwargs):
        super().__init__(**kwargs)
        self.attention = layers.MultiHeadAttention(num_heads=num_heads, key_dim=d_model // num_heads)
        self.ffn = tf.keras.Sequential([
            layers.Dense(ff_dim, activation="relu"),
            layers.Dense(d_model),
        ])
        self.norm1 = layers.LayerNormalization(epsilon=1e-6)
        self.norm2 = layers.LayerNormalization(epsilon=1e-6)
        self.drop1 = layers.Dropout(dropout)
        self.drop2 = layers.Dropout(dropout)

    def call(self, x, training=False):
        attn_out = self.attention(x, x)
        attn_out = self.drop1(attn_out, training=training)
        x = self.norm1(x + attn_out)
        ffn_out = self.ffn(x)
        ffn_out = self.drop2(ffn_out, training=training)
        return self.norm2(x + ffn_out)


def build_transformer(
    seq_len: int = 60,
    n_features: int = 1,
    horizon: int = 1,
    d_model: int = 64,
    num_heads: int = 4,
    ff_dim: int = 128,
    num_blocks: int = 2,
    dropout_rate: float = 0.1,
) -> tf.keras.Model:
    """
    Build a Transformer encoder model for time-series forecasting.

    Architecture:
        Input → Linear Projection → Positional Encoding →
        TransformerBlock × num_blocks → GlobalAvgPool → Dense(horizon)

    Parameters
    ----------
    seq_len      : input sequence length
    n_features   : number of input features
    horizon      : steps ahead to forecast
    d_model      : embedding dimension (must be divisible by num_heads)
    num_heads    : number of self-attention heads
    ff_dim       : feed-forward network hidden size
    num_blocks   : number of stacked transformer blocks
    dropout_rate : dropout probability

    Returns
    -------
    Compiled Keras model
    """
    # Ensure d_model divisible by num_heads
    d_model = max(d_model, num_heads) // num_heads * num_heads

    inp = Input(shape=(seq_len, n_features), name="transformer_input")

    # Project input to d_model dimensions
    x = layers.Dense(d_model, name="input_projection")(inp)
    x = PositionalEncoding(seq_len, d_model, name="positional_encoding")(x)
    x = layers.Dropout(dropout_rate)(x)

    for i in range(num_blocks):
        x = TransformerBlock(d_model, num_heads, ff_dim, dropout_rate,
                             name=f"transformer_block_{i+1}")(x)

    x = layers.GlobalAveragePooling1D()(x)
    x = layers.Dense(64, activation="relu")(x)
    x = layers.Dropout(dropout_rate)(x)
    out = layers.Dense(horizon, name="forecast_output")(x)

    model = models.Model(inputs=inp, outputs=out, name="Transformer")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="mse",
        metrics=["mae"],
    )
    return model
