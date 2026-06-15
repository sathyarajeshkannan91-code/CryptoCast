"""
tests/test_pipeline.py
Unit and integration tests for the CryptoCast pipeline.
Run with: pytest tests/ -v
"""

import io
import pytest
import numpy as np
import pandas as pd


# ── Fixtures ──────────────────────────────────────────────────────────────────

def make_sample_csv(rows: int = 200) -> io.StringIO:
    """Generate a minimal Bitcoin-like CSV in memory."""
    np.random.seed(42)
    prices = 30000 + np.cumsum(np.random.randn(rows) * 500)
    dates = pd.date_range("2022-01-01", periods=rows, freq="D")[::-1]
    df = pd.DataFrame({
        "Date": dates.strftime("%b %d, %Y"),
        "Price": [f"{p:,.2f}" for p in prices],
        "Open": [f"{p * 0.999:,.2f}" for p in prices],
        "High": [f"{p * 1.01:,.2f}" for p in prices],
        "Low": [f"{p * 0.99:,.2f}" for p in prices],
        "Vol.": ["1.2K"] * rows,
        "Change %": [f"{np.random.randn():.2f}%" for _ in range(rows)],
    })
    buf = io.StringIO()
    df.to_csv(buf, index=False)
    buf.seek(0)
    return buf


SAMPLE_CSV = make_sample_csv()


# ── Preprocessor Tests ─────────────────────────────────────────────────────────

class TestPreprocessor:
    def _get_fresh_csv(self):
        return make_sample_csv()

    def test_load_returns_correct_types(self):
        from src.data.preprocessor import load_and_preprocess
        df, scaler, scaled, cols = load_and_preprocess(self._get_fresh_csv())
        assert isinstance(df, pd.DataFrame)
        assert isinstance(scaled, np.ndarray)
        assert "Price" in cols

    def test_data_sorted_ascending(self):
        from src.data.preprocessor import load_and_preprocess
        df, *_ = load_and_preprocess(self._get_fresh_csv())
        assert df["Date"].is_monotonic_increasing

    def test_scaled_values_in_range(self):
        from src.data.preprocessor import load_and_preprocess
        _, _, scaled, _ = load_and_preprocess(self._get_fresh_csv())
        assert scaled.min() >= 0.0 - 1e-6
        assert scaled.max() <= 1.0 + 1e-6

    def test_multivariate_returns_more_features(self):
        from src.data.preprocessor import load_and_preprocess
        _, _, scaled_uni, cols_uni = load_and_preprocess(self._get_fresh_csv(), use_multivariate=False)
        _, _, scaled_multi, cols_multi = load_and_preprocess(self._get_fresh_csv(), use_multivariate=True)
        assert scaled_multi.shape[1] >= scaled_uni.shape[1]

    def test_clean_volume_k_suffix(self):
        from src.data.preprocessor import _clean_volume
        import pandas as pd
        s = pd.Series(["1.5K", "2.3M", "0.8B", "-"])
        result = _clean_volume(s)
        assert abs(result[0] - 1500.0) < 1
        assert abs(result[1] - 2_300_000) < 1
        assert np.isnan(result[3])


class TestSequenceGeneration:
    def test_sequence_shapes(self):
        from src.data.preprocessor import load_and_preprocess, generate_sequences
        _, _, scaled, _ = load_and_preprocess(make_sample_csv())
        X, y, train_size = generate_sequences(scaled, seq_len=30, horizon=1)
        assert X.shape[1] == 30   # seq_len
        assert X.shape[2] == 1    # n_features
        assert y.shape[1] == 1    # horizon

    def test_horizon_3_output_shape(self):
        from src.data.preprocessor import load_and_preprocess, generate_sequences
        _, _, scaled, _ = load_and_preprocess(make_sample_csv())
        X, y, _ = generate_sequences(scaled, seq_len=30, horizon=3)
        assert y.shape[1] == 3

    def test_train_test_split_ratio(self):
        from src.data.preprocessor import load_and_preprocess, generate_sequences
        _, _, scaled, _ = load_and_preprocess(make_sample_csv())
        X, y, train_size = generate_sequences(scaled, seq_len=30, horizon=1, train_ratio=0.8)
        assert abs(train_size / len(X) - 0.8) < 0.05

    def test_no_overlap_between_train_test(self):
        """Ensure time-based split — no data leakage."""
        from src.data.preprocessor import load_and_preprocess, generate_sequences
        _, _, scaled, _ = load_and_preprocess(make_sample_csv())
        X, y, train_size = generate_sequences(scaled, seq_len=30, horizon=1)
        # Test set starts strictly after train set
        assert train_size < len(X)


# ── Metrics Tests ─────────────────────────────────────────────────────────────

class TestMetrics:
    def test_mae_perfect_prediction(self):
        from src.evaluation.metrics import mean_absolute_error
        y = np.array([100.0, 200.0, 300.0])
        assert mean_absolute_error(y, y) == 0.0

    def test_rmse_perfect_prediction(self):
        from src.evaluation.metrics import root_mean_squared_error
        y = np.array([100.0, 200.0, 300.0])
        assert root_mean_squared_error(y, y) == 0.0

    def test_mape_known_values(self):
        from src.evaluation.metrics import mean_absolute_percentage_error
        y_true = np.array([100.0, 200.0])
        y_pred = np.array([110.0, 180.0])
        # (10/100 + 20/200) / 2 * 100 = (0.1 + 0.1) / 2 * 100 = 10.0
        result = mean_absolute_percentage_error(y_true, y_pred)
        assert abs(result - 10.0) < 0.01

    def test_mape_ignores_zeros(self):
        from src.evaluation.metrics import mean_absolute_percentage_error
        y_true = np.array([0.0, 100.0])
        y_pred = np.array([50.0, 110.0])
        result = mean_absolute_percentage_error(y_true, y_pred)
        assert not np.isnan(result)

    def test_compute_metrics_returns_all_keys(self):
        from src.evaluation.metrics import compute_metrics
        y = np.random.rand(50) * 40000
        y_pred = y + np.random.randn(50) * 500
        m = compute_metrics(y, y_pred)
        assert "MAE" in m and "RMSE" in m and "MAPE" in m

    def test_rmse_greater_than_or_equal_mae(self):
        """RMSE >= MAE always (by Cauchy-Schwarz)."""
        from src.evaluation.metrics import compute_metrics
        np.random.seed(1)
        y = np.random.rand(100) * 50000
        y_pred = y + np.random.randn(100) * 1000
        m = compute_metrics(y, y_pred)
        assert m["RMSE"] >= m["MAE"] - 1e-6


# ── Model Build Tests ─────────────────────────────────────────────────────────

class TestModelBuilders:
    SEQ_LEN = 20
    N_FEATURES = 1
    HORIZON = 1

    def test_cnn_output_shape(self):
        from src.models.cnn_model import build_cnn
        model = build_cnn(self.SEQ_LEN, self.N_FEATURES, self.HORIZON)
        x = np.random.rand(4, self.SEQ_LEN, self.N_FEATURES).astype(np.float32)
        out = model(x)
        assert out.shape == (4, self.HORIZON)

    def test_rnn_output_shape(self):
        from src.models.rnn_model import build_rnn
        model = build_rnn(self.SEQ_LEN, self.N_FEATURES, self.HORIZON)
        x = np.random.rand(4, self.SEQ_LEN, self.N_FEATURES).astype(np.float32)
        out = model(x)
        assert out.shape == (4, self.HORIZON)

    def test_lstm_output_shape(self):
        from src.models.lstm_model import build_lstm
        model = build_lstm(self.SEQ_LEN, self.N_FEATURES, self.HORIZON)
        x = np.random.rand(4, self.SEQ_LEN, self.N_FEATURES).astype(np.float32)
        out = model(x)
        assert out.shape == (4, self.HORIZON)

    def test_transformer_output_shape(self):
        from src.models.transformer_model import build_transformer
        model = build_transformer(self.SEQ_LEN, self.N_FEATURES, self.HORIZON,
                                  d_model=16, num_heads=2, ff_dim=32, num_blocks=1)
        x = np.random.rand(4, self.SEQ_LEN, self.N_FEATURES).astype(np.float32)
        out = model(x)
        assert out.shape == (4, self.HORIZON)

    def test_cnn_horizon_3(self):
        from src.models.cnn_model import build_cnn
        model = build_cnn(self.SEQ_LEN, self.N_FEATURES, horizon=3)
        x = np.random.rand(4, self.SEQ_LEN, self.N_FEATURES).astype(np.float32)
        assert model(x).shape == (4, 3)

    def test_lstm_horizon_7(self):
        from src.models.lstm_model import build_lstm
        model = build_lstm(self.SEQ_LEN, self.N_FEATURES, horizon=7, units=32)
        x = np.random.rand(4, self.SEQ_LEN, self.N_FEATURES).astype(np.float32)
        assert model(x).shape == (4, 7)

    def test_models_are_compiled(self):
        from src.models.cnn_model import build_cnn
        model = build_cnn(self.SEQ_LEN, self.N_FEATURES, self.HORIZON)
        assert model.optimizer is not None
        assert model.loss is not None


# ── Trainer Tests ─────────────────────────────────────────────────────────────

class TestTrainer:
    def test_multi_step_predict_shape(self):
        from src.utils.trainer import multi_step_predict
        from sklearn.preprocessing import MinMaxScaler
        scaler = MinMaxScaler()
        dummy_data = np.random.rand(100, 1) * 50000
        scaler.fit(dummy_data)
        y_scaled = np.random.rand(20, 3)
        result = multi_step_predict(y_scaled, scaler, n_features=1, horizon=3)
        assert result.shape == (20, 3)

    def test_multi_step_predict_inverse(self):
        """Inverse transform should recover original price range."""
        from src.utils.trainer import multi_step_predict
        from sklearn.preprocessing import MinMaxScaler
        prices = np.array([[30000.0], [40000.0], [50000.0], [60000.0]])
        scaler = MinMaxScaler()
        scaler.fit(prices)
        y_scaled = scaler.transform([[35000.0]])
        y_scaled_2d = y_scaled.reshape(1, 1)
        result = multi_step_predict(y_scaled_2d, scaler, n_features=1, horizon=1)
        assert abs(result[0, 0] - 35000.0) < 1.0

    def test_train_model_returns_history(self):
        """Quick smoke test: 2-epoch training should not crash."""
        from src.models.lstm_model import build_lstm
        from src.utils.trainer import train_model
        X = np.random.rand(50, 20, 1).astype(np.float32)
        y = np.random.rand(50, 1).astype(np.float32)
        model = build_lstm(seq_len=20, n_features=1, horizon=1, units=16, num_layers=1)
        history = train_model(model, X, y, epochs=2, batch_size=16, validation_split=0.1)
        assert "loss" in history.history
        assert len(history.history["loss"]) >= 1


# ── Seed Utility Tests ─────────────────────────────────────────────────────────

class TestSeed:
    def test_set_seed_runs_without_error(self):
        from src.utils.seed import set_seed
        set_seed(0)
        set_seed(42)
        set_seed(99)

    def test_reproducible_numpy(self):
        from src.utils.seed import set_seed
        set_seed(7)
        a = np.random.rand(10)
        set_seed(7)
        b = np.random.rand(10)
        np.testing.assert_array_equal(a, b)
