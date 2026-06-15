# CryptoCast — Architecture

## System Flow

```
┌──────────────────────────────────────────────────────────────┐
│                   Streamlit Dashboard (app.py)               │
│   Upload CSV │ Configure Params │ Select Models & Horizons   │
└──────────────────────────┬───────────────────────────────────┘
                           │
                           ▼
┌──────────────────────────────────────────────────────────────┐
│              Data Pipeline  (src/data/preprocessor.py)       │
│                                                              │
│  CSV → Clean Numerics → Sort by Date → MinMaxScaler →        │
│  Sliding Window → (X: seq_len×features, y: horizon)          │
│  → Time-based 80/20 Train-Test Split (no shuffle)            │
└──────────────────────────┬───────────────────────────────────┘
                           │  X_train, y_train, X_test, y_test
            ┌──────────────┼──────────────┐
            ▼              ▼              ▼              ▼
     ┌──────────┐  ┌──────────┐  ┌──────────┐  ┌──────────────┐
     │  1D-CNN  │  │   RNN    │  │   LSTM   │  │ Transformer  │
     │ Local    │  │ Baseline │  │ BiLSTM   │  │ Self-Attn    │
     │ patterns │  │ temporal │  │ Long-dep │  │ Global ctx   │
     └────┬─────┘  └────┬─────┘  └────┬─────┘  └──────┬───────┘
          └─────────────┴──────────────┴────────────────┘
                           │
                           ▼  y_pred (scaled)
┌──────────────────────────────────────────────────────────────┐
│         Inverse Transform  (src/utils/trainer.py)            │
│         MinMaxScaler.inverse_transform → USD prices          │
└──────────────────────────┬───────────────────────────────────┘
                           │
                           ▼
┌──────────────────────────────────────────────────────────────┐
│         Evaluation  (src/evaluation/)                        │
│   metrics.py  → MAE, RMSE, MAPE                              │
│   visualizer.py → Forecast plots, Loss curves,              │
│                   Horizon comparison, Error distribution      │
└──────────────────────────────────────────────────────────────┘
```

## Model Architectures

### 1D-CNN
- 2× Causal Conv1D (64, 128 filters, kernel=3)
- BatchNorm + Dropout after each conv
- GlobalAveragePooling1D
- Dense(64) → Dense(horizon)

### RNN
- 2× SimpleRNN (64 units, tanh)
- Dropout between layers
- Dense(32) → Dense(horizon)

### LSTM (Bidirectional)
- 2× Bidirectional LSTM (128 units each direction)
- Dropout after each BiLSTM
- Dense(64) → Dense(horizon)

### Transformer
- Linear projection to d_model=64
- Sinusoidal Positional Encoding
- 2× Transformer blocks (MultiHeadAttention + FFN + LayerNorm)
- GlobalAveragePooling1D
- Dense(64) → Dense(horizon)

## Sequence Generation

```
Past 60 days                         Future
[t-60, t-59, ..., t-1]  →  [t, t+1, ..., t+horizon-1]
     Input X                        Target y
```

Sliding window advances 1 day at a time across the full dataset.
Train/test split is strictly time-based — no shuffling to prevent data leakage.

## Evaluation Strategy

- **Time-series split**: last 20% of sequences form the test set
- **No shuffling**: preserves temporal order
- **Fixed seed**: reproducible results across runs
- **Metrics on inverse-transformed prices**: real USD scale
