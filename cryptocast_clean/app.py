"""
CryptoCast — Multi-Horizon Bitcoin Price Forecasting
Main Streamlit Dashboard
"""

import streamlit as st
import os
import numpy as np
import pandas as pd
from pathlib import Path

st.set_page_config(
    page_title="CryptoCast — Bitcoin Forecasting",
    page_icon="₿",
    layout="wide",
    initial_sidebar_state="expanded",
)

css_path = Path(__file__).parent / "assets" / "style.css"
if css_path.exists():
    with open(css_path) as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

from src.data.preprocessor import load_and_preprocess, generate_sequences
from src.models.cnn_model import build_cnn
from src.models.rnn_model import build_rnn
from src.models.lstm_model import build_lstm
from src.models.transformer_model import build_transformer
from src.evaluation.metrics import compute_metrics
from src.evaluation.visualizer import (
    plot_forecast, plot_loss_curves, plot_horizon_comparison, plot_error_distribution
)
from src.utils.trainer import train_model, multi_step_predict


# ── Header ────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="app-header">
    <h1>₿ CryptoCast</h1>
    <p class="subtitle">Multi-Horizon Bitcoin Price Forecasting · CNN · RNN · LSTM · Transformer</p>
</div>
""", unsafe_allow_html=True)

# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ⚙️ Configuration")

    uploaded_file = st.file_uploader("Upload Bitcoin CSV", type=["csv"],
                                     help="CSV with Date, Price, Open, High, Low, Vol., Change % columns")

    st.markdown("### 🔧 Model Settings")
    seq_len = st.slider("Lookback Window (days)", 30, 120, 60, step=10)
    horizons = st.multiselect("Forecast Horizons", [1, 3, 7], default=[1, 3, 7])
    models_to_run = st.multiselect(
        "Models to Train",
        ["1D-CNN", "RNN", "LSTM", "Transformer"],
        default=["LSTM", "1D-CNN"],
    )
    epochs = st.slider("Training Epochs", 10, 100, 30, step=5)
    batch_size = st.selectbox("Batch Size", [16, 32, 64], index=1)
    use_multivariate = st.checkbox("Use All Features (Multivariate)", value=False)

    st.markdown("---")
    run_btn = st.button("🚀 Train & Forecast", type="primary", use_container_width=True)

# ── Data Preview ──────────────────────────────────────────────────────────────
if uploaded_file:
    st.markdown("### 📊 Dataset Preview")
    df_raw = pd.read_csv(uploaded_file)
    col1, col2, col3 = st.columns(3)
    col1.metric("Total Records", f"{len(df_raw):,}")
    col2.metric("Date Range", f"{df_raw.iloc[-1, 0]} → {df_raw.iloc[0, 0]}")
    col3.metric("Features", len(df_raw.columns))
    with st.expander("View Raw Data"):
        st.dataframe(df_raw.head(20), use_container_width=True)
    uploaded_file.seek(0)

# ── Training & Results ────────────────────────────────────────────────────────
if run_btn:
    if not uploaded_file:
        st.error("Please upload a Bitcoin CSV file first.")
        st.stop()
    if not horizons:
        st.error("Select at least one forecast horizon.")
        st.stop()
    if not models_to_run:
        st.error("Select at least one model.")
        st.stop()

    uploaded_file.seek(0)

    with st.spinner("Preprocessing data..."):
        df, scaler, scaled_data, feature_cols = load_and_preprocess(
            uploaded_file, use_multivariate=use_multivariate
        )

    st.success(f"✓ Loaded {len(df)} records | Features: {feature_cols}")

    # Store all results
    all_results = {}  # model_name -> {horizon -> {metrics, y_pred, y_true, history}}

    MODEL_BUILDERS = {
        "1D-CNN": build_cnn,
        "RNN": build_rnn,
        "LSTM": build_lstm,
        "Transformer": build_transformer,
    }

    n_features = len(feature_cols)
    progress = st.progress(0)
    total_runs = len(models_to_run) * len(horizons)
    run_count = 0

    for model_name in models_to_run:
        all_results[model_name] = {}
        for horizon in horizons:
            run_count += 1
            progress.progress(run_count / total_runs,
                              text=f"Training {model_name} | Horizon {horizon}D ...")

            X, y, train_size = generate_sequences(
                scaled_data, seq_len=seq_len, horizon=horizon
            )

            X_train, X_test = X[:train_size], X[train_size:]
            y_train, y_test = y[:train_size], y[train_size:]

            model = MODEL_BUILDERS[model_name](
                seq_len=seq_len, n_features=n_features, horizon=horizon
            )
            history = train_model(
                model, X_train, y_train,
                epochs=epochs, batch_size=batch_size
            )

            y_pred_scaled = model.predict(X_test)
            y_pred = multi_step_predict(y_pred_scaled, scaler, n_features, horizon)
            y_true = multi_step_predict(y_test, scaler, n_features, horizon)

            metrics = compute_metrics(y_true.flatten(), y_pred.flatten())

            all_results[model_name][horizon] = {
                "metrics": metrics,
                "y_pred": y_pred,
                "y_true": y_true,
                "history": history,
                "dates": df["Date"].values[train_size + seq_len:],
            }

    progress.progress(1.0, text="✓ All models trained!")
    st.session_state["results"] = all_results
    st.session_state["horizons"] = horizons
    st.session_state["models"] = models_to_run

# ── Display Results ───────────────────────────────────────────────────────────
if "results" in st.session_state:
    all_results = st.session_state["results"]
    horizons = st.session_state["horizons"]
    models_list = st.session_state["models"]

    st.markdown("---")
    st.markdown("## 📈 Results")

    # ── Metrics Table ──────────────────────────────────────────────────────────
    st.markdown("### 🏆 Model Comparison — Metrics")
    rows = []
    for model_name, horizon_data in all_results.items():
        for h, res in horizon_data.items():
            m = res["metrics"]
            rows.append({
                "Model": model_name,
                "Horizon": f"{h}D",
                "MAE": f"${m['MAE']:,.2f}",
                "RMSE": f"${m['RMSE']:,.2f}",
                "MAPE": f"{m['MAPE']:.2f}%",
            })
    metrics_df = pd.DataFrame(rows)
    st.dataframe(metrics_df, use_container_width=True, hide_index=True)

    st.markdown("---")

    # ── Forecast Plots ─────────────────────────────────────────────────────────
    st.markdown("### 📉 Forecast vs Actual")
    for horizon in horizons:
        st.markdown(f"#### Horizon: {horizon}-Day Forecast")
        cols = st.columns(len(models_list))
        for idx, model_name in enumerate(models_list):
            with cols[idx]:
                res = all_results[model_name][horizon]
                fig = plot_forecast(
                    res["y_true"].flatten(),
                    res["y_pred"].flatten(),
                    model_name,
                    horizon,
                )
                st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")

    # ── Loss Curves ────────────────────────────────────────────────────────────
    st.markdown("### 📉 Training Loss Curves")
    loss_cols = st.columns(len(models_list))
    for idx, model_name in enumerate(models_list):
        with loss_cols[idx]:
            h = horizons[0]
            history = all_results[model_name][h]["history"]
            fig = plot_loss_curves(history, model_name)
            st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")

    # ── Horizon Comparison ─────────────────────────────────────────────────────
    st.markdown("### 🔭 Horizon-Wise RMSE Comparison")
    fig_hc = plot_horizon_comparison(all_results, horizons)
    st.plotly_chart(fig_hc, use_container_width=True)

    st.markdown("---")

    # ── Error Distribution ─────────────────────────────────────────────────────
    st.markdown("### 📊 Error Distribution")
    for model_name in models_list:
        h = horizons[0]
        res = all_results[model_name][h]
        errors = res["y_true"].flatten() - res["y_pred"].flatten()
        fig_ed = plot_error_distribution(errors, model_name)
        st.plotly_chart(fig_ed, use_container_width=True)

    st.markdown("---")
    st.markdown("""
    <div style='text-align:center; color:#888; font-size:0.85rem'>
        CryptoCast · Multi-Horizon Bitcoin Price Forecasting · Deep Learning
    </div>
    """, unsafe_allow_html=True)

elif not uploaded_file:
    st.info("👆 Upload a Bitcoin price CSV from the sidebar and click **Train & Forecast** to begin.")
