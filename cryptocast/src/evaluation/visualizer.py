"""
src/evaluation/visualizer.py
Plotly-based visualisation functions for forecast results.
"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from typing import Dict, Any, List


PALETTE = ["#f7931a", "#00c4ff", "#7cfc00", "#ff6b6b", "#b48eff"]


def plot_forecast(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    model_name: str,
    horizon: int,
) -> go.Figure:
    """Line chart — actual vs predicted prices."""
    idx = list(range(len(y_true)))
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=idx, y=y_true,
        name="Actual",
        line=dict(color="#ffffff", width=1.5),
        opacity=0.8,
    ))
    fig.add_trace(go.Scatter(
        x=idx, y=y_pred,
        name="Predicted",
        line=dict(color="#f7931a", width=2, dash="dot"),
    ))
    fig.update_layout(
        title=f"{model_name} — {horizon}D Forecast",
        xaxis_title="Test Sample Index",
        yaxis_title="BTC Price (USD)",
        template="plotly_dark",
        height=300,
        margin=dict(l=40, r=20, t=40, b=40),
        legend=dict(orientation="h", yanchor="bottom", y=1.02),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(15,25,35,1)",
    )
    return fig


def plot_loss_curves(history, model_name: str) -> go.Figure:
    """Training and validation loss curves."""
    epochs = list(range(1, len(history.history["loss"]) + 1))
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=epochs, y=history.history["loss"],
        name="Train Loss", line=dict(color="#f7931a", width=2),
    ))
    if "val_loss" in history.history:
        fig.add_trace(go.Scatter(
            x=epochs, y=history.history["val_loss"],
            name="Val Loss", line=dict(color="#00c4ff", width=2, dash="dash"),
        ))
    fig.update_layout(
        title=f"{model_name} — Loss Curve",
        xaxis_title="Epoch",
        yaxis_title="MSE Loss",
        template="plotly_dark",
        height=300,
        margin=dict(l=40, r=20, t=40, b=40),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(15,25,35,1)",
    )
    return fig


def plot_horizon_comparison(
    all_results: Dict[str, Dict[int, Any]],
    horizons: List[int],
) -> go.Figure:
    """Grouped bar chart — RMSE per model per horizon."""
    fig = go.Figure()
    for idx, (model_name, horizon_data) in enumerate(all_results.items()):
        rmse_vals = [
            horizon_data[h]["metrics"]["RMSE"]
            for h in horizons
            if h in horizon_data
        ]
        fig.add_trace(go.Bar(
            name=model_name,
            x=[f"{h}D" for h in horizons],
            y=rmse_vals,
            marker_color=PALETTE[idx % len(PALETTE)],
            text=[f"${v:,.0f}" for v in rmse_vals],
            textposition="outside",
        ))
    fig.update_layout(
        barmode="group",
        title="RMSE by Model and Forecast Horizon",
        xaxis_title="Forecast Horizon",
        yaxis_title="RMSE (USD)",
        template="plotly_dark",
        height=400,
        margin=dict(l=40, r=20, t=50, b=40),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(15,25,35,1)",
    )
    return fig


def plot_error_distribution(errors: np.ndarray, model_name: str) -> go.Figure:
    """Histogram of prediction errors."""
    fig = go.Figure(go.Histogram(
        x=errors,
        nbinsx=40,
        marker_color="#f7931a",
        opacity=0.75,
        name="Error",
    ))
    fig.add_vline(x=0, line_dash="dash", line_color="white", opacity=0.5)
    fig.update_layout(
        title=f"{model_name} — Error Distribution (Actual − Predicted)",
        xaxis_title="Error (USD)",
        yaxis_title="Frequency",
        template="plotly_dark",
        height=300,
        margin=dict(l=40, r=20, t=40, b=40),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(15,25,35,1)",
    )
    return fig
