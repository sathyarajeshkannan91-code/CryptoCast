# ₿ CryptoCast — Multi-Horizon Bitcoin Price Forecasting

> **Deep Learning Time-Series Forecasting: 1D-CNN · RNN · LSTM · Transformer**
> Predict Bitcoin prices 1-day, 3-day, and 7-day ahead using sequence models.

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue)](https://python.org)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.16%2B-orange)](https://tensorflow.org)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.35%2B-red)](https://streamlit.io)
[![License: MIT](https://img.shields.io/badge/License-MIT-green)](LICENSE)

---

## 📌 Overview

CryptoCast trains and compares four deep learning architectures on historical Bitcoin price data
to forecast prices at multiple future horizons using a 60-day sliding window approach.

| Architecture | Strength | Best For |
|---|---|---|
| **1D-CNN** | Local pattern detection | Short-term trends |
| **RNN** | Sequential baseline | Simple temporal learning |
| **LSTM** | Long-range dependencies | 1–3 day forecasting |
| **Transformer** | Global context via attention | 3–7 day forecasting |

---

## 🗂️ Project Structure

```
cryptocast/
├── app.py                          # Streamlit dashboard
├── requirements.txt
├── README.md
├── LICENSE
├── .gitignore
├── .streamlit/config.toml          # Dark Bitcoin-themed UI
├── assets/style.css                # Custom styles
├── src/
│   ├── data/
│   │   └── preprocessor.py        # Load, clean, scale, sequence generation
│   ├── models/
│   │   ├── cnn_model.py           # 1D Causal CNN
│   │   ├── rnn_model.py           # Stacked SimpleRNN
│   │   ├── lstm_model.py          # Bidirectional LSTM
│   │   └── transformer_model.py   # Time-Series Transformer
│   ├── evaluation/
│   │   ├── metrics.py             # MAE, RMSE, MAPE
│   │   └── visualizer.py          # Plotly forecast/loss/error charts
│   └── utils/
│       ├── trainer.py             # Training loop + inverse scaling
│       └── seed.py                # Reproducibility seeds
├── notebooks/
│   └── CryptoCast_Analysis.ipynb  # Full EDA + training + visualisation
├── tests/
│   └── test_pipeline.py           # 25+ pytest unit & integration tests
└── docs/
    └── ARCHITECTURE.md
```

---

## 🚀 Quick Start

### 1. Clone
```bash
git clone https://github.com/yourusername/cryptocast.git
cd cryptocast
```

### 2. Install
```bash
python -m venv venv
source venv/bin/activate   # macOS/Linux
venv\Scripts\activate      # Windows

pip install -r requirements.txt
```

### 3. Get the Dataset
Download Bitcoin historical data from [Investing.com](https://www.investing.com/crypto/bitcoin/historical-data)
or the project dataset link. Save as `data/raw/bitcoin_price.csv`.

### 4. Run the Dashboard
```bash
streamlit run app.py
```

### 5. Run the Notebook
```bash
jupyter lab notebooks/CryptoCast_Analysis.ipynb
```

---

## 📊 Dataset Format

| Column | Description |
|---|---|
| `Date` | Trading date |
| `Price` | Closing price (target) |
| `Open` | Opening price |
| `High` | Daily high |
| `Low` | Daily low |
| `Vol.` | Trading volume (e.g. "1.2K", "3.5M") |
| `Change %` | Daily percentage change |

---

## 🏗️ Methodology

### Sequence Generation
- **Lookback window**: 60 days of past data as input
- **Sliding window**: advances 1 day at a time
- **Horizons**: 1D, 3D, 7D (separate model outputs)

### Data Split
- **80% train / 20% test** — strictly time-ordered, no shuffling
- No data leakage between train and test

### Preprocessing
- Sort by date ascending
- Clean volume strings (K/M/B suffixes)
- `MinMaxScaler` on price (and optionally OHLC)
- Inverse-transform predictions back to USD

---

## 📈 Evaluation Metrics

| Metric | Formula | Meaning |
|---|---|---|
| **MAE** | mean(|actual − predicted|) | Average absolute error in USD |
| **RMSE** | √mean((actual − predicted)²) | Penalises large errors more |
| **MAPE** | mean(|actual − predicted| / actual) × 100 | % error, scale-independent |

---

## 🧪 Tests

```bash
pytest tests/ -v

# With coverage report
pytest tests/ -v --cov=src --cov-report=term-missing
```

---

## 🚢 Deployment

### Hugging Face Spaces
1. Create a new Streamlit Space
2. Connect your GitHub repo
3. Set `app_file = app.py` in Space settings

### Streamlit Cloud
1. Push to GitHub
2. Go to [share.streamlit.io](https://share.streamlit.io)
3. Select `app.py` as entry point

---

## 📄 License

MIT License — see [LICENSE](LICENSE)

---

*Built as a Deep Learning Time-Series project for financial forecasting education.*
