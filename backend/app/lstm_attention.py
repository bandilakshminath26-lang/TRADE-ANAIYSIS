from __future__ import annotations

from dataclasses import dataclass
import importlib

import numpy as np
from sklearn.preprocessing import RobustScaler


def make_ohlcv_windows(
    ohlcv: np.ndarray,
    seq_len: int = 60,
    horizon: int = 5,
) -> tuple[np.ndarray, np.ndarray, RobustScaler]:
    """
    Convert OHLCV array [N,5] into supervised windows:
    X: [samples, seq_len, 5]
    y: [samples] binary next-horizon direction
    """
    if ohlcv.ndim != 2 or ohlcv.shape[1] != 5:
        raise ValueError("ohlcv must have shape [N, 5]")

    scaler = RobustScaler()
    z = scaler.fit_transform(ohlcv)

    close = ohlcv[:, 3]
    x_list: list[np.ndarray] = []
    y_list: list[int] = []

    max_i = len(z) - seq_len - horizon
    for i in range(max_i):
        j = i + seq_len
        xw = z[i:j]
        yv = 1 if close[j + horizon] > close[j] else 0
        x_list.append(xw)
        y_list.append(yv)

    if not x_list:
        return np.empty((0, seq_len, 5)), np.empty((0,), dtype=int), scaler
    return np.array(x_list, dtype=np.float32), np.array(y_list, dtype=int), scaler


@dataclass
class LSTMAttentionArtifacts:
    model: object
    scaler: RobustScaler
    seq_len: int


def build_lstm_attention_model(seq_len: int = 60, n_features: int = 5):
    """Self-attention LSTM binary classifier (TensorFlow/Keras)."""
    try:
        tf = importlib.import_module("tensorflow")
    except Exception as exc:  # pragma: no cover - runtime optional
        raise RuntimeError(
            "TensorFlow is not installed. Install TensorFlow to use LSTM+Attention scaffold."
        ) from exc

    Model = tf.keras.Model
    LSTM = tf.keras.layers.LSTM
    Dense = tf.keras.layers.Dense
    Dropout = tf.keras.layers.Dropout
    Input = tf.keras.layers.Input
    LayerNormalization = tf.keras.layers.LayerNormalization
    MultiHeadAttention = tf.keras.layers.MultiHeadAttention

    x_in = Input(shape=(seq_len, n_features), name="ohlcv_seq")
    x = LSTM(128, return_sequences=True, name="lstm_1")(x_in)
    x = Dropout(0.2, name="dropout_1")(x)

    attn = MultiHeadAttention(num_heads=2, key_dim=32, name="self_attention")
    a = attn(query=x, value=x, key=x)
    x = LayerNormalization(name="attn_norm")(x + a)

    x = LSTM(64, return_sequences=False, name="lstm_2")(x)
    x = Dropout(0.2, name="dropout_2")(x)
    out = Dense(1, activation="sigmoid", name="prob_up")(x)

    model = Model(inputs=x_in, outputs=out, name="lstm_attention_classifier")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="binary_crossentropy",
        metrics=[
            tf.keras.metrics.Precision(name="precision"),
            tf.keras.metrics.Recall(name="recall"),
            tf.keras.metrics.AUC(name="auc"),
        ],
    )
    return model


def train_lstm_attention(
    ohlcv: np.ndarray,
    seq_len: int = 60,
    horizon: int = 5,
    epochs: int = 8,
    batch_size: int = 32,
) -> LSTMAttentionArtifacts:
    try:
        tf = importlib.import_module("tensorflow")
    except Exception as exc:  # pragma: no cover - runtime optional
        raise RuntimeError(
            "TensorFlow is not installed. Install TensorFlow to train LSTM+Attention scaffold."
        ) from exc

    x, y, scaler = make_ohlcv_windows(ohlcv, seq_len=seq_len, horizon=horizon)
    if len(x) < 200:
        raise RuntimeError("Not enough samples for LSTM training")

    model = build_lstm_attention_model(seq_len=seq_len, n_features=ohlcv.shape[1])
    cb = [tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, min_lr=1e-5)]
    model.fit(x, y, validation_split=0.2, epochs=epochs, batch_size=batch_size, callbacks=cb, verbose=0)
    return LSTMAttentionArtifacts(model=model, scaler=scaler, seq_len=seq_len)


def predict_lstm_probability(artifacts: LSTMAttentionArtifacts, recent_ohlcv: np.ndarray) -> float:
    if recent_ohlcv.shape[0] < artifacts.seq_len:
        return 0.5
    w = recent_ohlcv[-artifacts.seq_len :]
    wz = artifacts.scaler.transform(w)
    p = artifacts.model.predict(wz[None, :, :], verbose=0)[0, 0]
    return float(p)

