from __future__ import annotations

import math
from dataclasses import dataclass
import importlib

import numpy as np
import pandas as pd
from sklearn.preprocessing import RobustScaler


HFT_FEATURE_COLUMNS = [
    "open",
    "high",
    "low",
    "close",
    "volume",
    "sin_seconds",
    "cos_seconds",
    "seconds_since_open",
    "dist_from_open",
    "micro_vol_60",
    "broker_latency_ms",
]


def _seconds_of_day(ts_s: pd.Series) -> pd.Series:
    dt = pd.to_datetime(ts_s, unit="s", utc=True)
    return dt.dt.hour * 3600 + dt.dt.minute * 60 + dt.dt.second


def add_hft_timing_features(
    df: pd.DataFrame,
    session_open_h: int = 9,
    session_open_m: int = 30,
) -> pd.DataFrame:
    out = df.copy()
    if "ts" not in out:
        raise ValueError("DataFrame must contain 'ts' in seconds")

    for c in ["open", "high", "low", "close", "volume"]:
        if c not in out:
            raise ValueError(f"Missing required OHLCV column: {c}")

    sod = _seconds_of_day(out["ts"])  # [0..86399]
    out["sin_seconds"] = np.sin(2 * math.pi * sod / 86_400.0)
    out["cos_seconds"] = np.cos(2 * math.pi * sod / 86_400.0)

    session_open_sod = session_open_h * 3600 + session_open_m * 60
    out["seconds_since_open"] = sod - session_open_sod
    out["seconds_since_open"] = out["seconds_since_open"].clip(lower=0)

    # opening price: first close at/after session open for each UTC day
    dt = pd.to_datetime(out["ts"], unit="s", utc=True)
    out["session_date"] = dt.dt.strftime("%Y-%m-%d")
    out["sod"] = sod

    open_px = []
    grouped = out.groupby("session_date", sort=False)
    for _, g in grouped:
        valid = g[g["sod"] >= session_open_sod]
        op = float(valid.iloc[0]["close"]) if not valid.empty else float(g.iloc[0]["close"])
        open_px.extend([op] * len(g))

    out["session_open_price"] = np.array(open_px, dtype=float)
    out["dist_from_open"] = (out["close"] - out["session_open_price"]) / (out["session_open_price"].abs() + 1e-12)

    # micro-volatility in first 60 seconds after open
    out["ret1"] = out["close"].pct_change().fillna(0.0)
    out["micro_vol_60"] = 0.0
    for d, g in out.groupby("session_date", sort=False):
        idx = g.index
        gate = (g["seconds_since_open"] >= 0) & (g["seconds_since_open"] <= 60)
        mv = float(g.loc[gate, "ret1"].std()) if gate.any() else 0.0
        out.loc[idx, "micro_vol_60"] = mv

    if "feed_ts_ms" in out and "local_ts_ms" in out:
        out["broker_latency_ms"] = (out["local_ts_ms"] - out["feed_ts_ms"]).astype(float)
    else:
        out["broker_latency_ms"] = 0.0

    return out


def put_sell_context_label(seconds_since_open: float) -> str:
    if seconds_since_open <= 5:
        return "opening_sell"
    if seconds_since_open <= 15:
        return "opening_discovery_noise"
    return "momentum_sell"


def apply_put_filters(
    put_probability: float,
    seconds_since_open: float,
    dist_from_open: float,
    micro_vol_60: float,
    broker_latency_ms: float,
) -> tuple[float, str]:
    p = float(put_probability)
    reason = "baseline"

    # Opening flush filter: suppress very early put noise
    if seconds_since_open <= 15:
        p *= 0.65
        reason = "opening_flush_suppressed"

    # Reversal sensitivity near second :30 in first minute
    if 25 <= seconds_since_open <= 35 and dist_from_open > 0.0015:
        p = min(1.0, p + 0.15)
        reason = "opening_range_reversal_boost"

    # Latency and abnormal micro-vol lower confidence
    if broker_latency_ms > 250:
        p *= 0.8
        reason = "latency_penalty"
    if micro_vol_60 > 0.004:
        p *= 0.85
        reason = "micro_vol_penalty"

    return p, reason


def make_hft_windows(
    df: pd.DataFrame,
    seq_len: int = 60,
    horizon: int = 5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, RobustScaler]:
    fdf = add_hft_timing_features(df).dropna().reset_index(drop=True)
    x_raw = fdf[HFT_FEATURE_COLUMNS].values.astype(float)
    scaler = RobustScaler()
    x_scaled = scaler.fit_transform(x_raw)

    close = fdf["close"].values
    x_list: list[np.ndarray] = []
    mask_list: list[np.ndarray] = []
    y_list: list[int] = []

    max_i = len(fdf) - seq_len - horizon
    for i in range(max_i):
        j = i + seq_len
        xw = x_scaled[i:j]

        # attention masking: ignore first 5 seconds after open
        sso = fdf.iloc[i:j]["seconds_since_open"].values
        keep = (sso > 5).astype(np.float32)

        y = 1 if close[j + horizon] > close[j] else 0
        x_list.append(xw)
        mask_list.append(keep)
        y_list.append(y)

    if not x_list:
        return (
            np.empty((0, seq_len, len(HFT_FEATURE_COLUMNS)), dtype=np.float32),
            np.empty((0, seq_len), dtype=np.float32),
            np.empty((0,), dtype=int),
            scaler,
        )

    return (
        np.array(x_list, dtype=np.float32),
        np.array(mask_list, dtype=np.float32),
        np.array(y_list, dtype=int),
        scaler,
    )


@dataclass
class HFTLSTMArtifacts:
    model: object
    scaler: RobustScaler
    seq_len: int


def build_hft_lstm_attention_model(seq_len: int = 60, n_features: int = len(HFT_FEATURE_COLUMNS)):
    try:
        tf = importlib.import_module("tensorflow")
    except Exception as exc:  # pragma: no cover
        raise RuntimeError("TensorFlow is required for HFT LSTM+Attention") from exc

    Model = tf.keras.Model
    Dense = tf.keras.layers.Dense
    Dropout = tf.keras.layers.Dropout
    Input = tf.keras.layers.Input
    LSTM = tf.keras.layers.LSTM
    LayerNormalization = tf.keras.layers.LayerNormalization
    MultiHeadAttention = tf.keras.layers.MultiHeadAttention
    Lambda = tf.keras.layers.Lambda

    x_in = Input(shape=(seq_len, n_features), name="x_seq")
    m_in = Input(shape=(seq_len,), name="time_mask")

    x = LSTM(128, return_sequences=True, name="lstm_1")(x_in)
    x = Dropout(0.2, name="dropout_1")(x)

    # Convert [B,T] -> [B,T,T] keep-mask for attention
    m2d = Lambda(lambda z: tf.einsum("bi,bj->bij", z, z), name="mask_expand")(m_in)
    attn = MultiHeadAttention(num_heads=2, key_dim=32, name="self_attention")
    a = attn(query=x, value=x, key=x, attention_mask=m2d)
    x = LayerNormalization(name="attn_norm")(x + a)

    x = LSTM(64, return_sequences=False, name="lstm_2")(x)
    x = Dropout(0.2, name="dropout_2")(x)
    y = Dense(1, activation="sigmoid", name="prob_up")(x)

    model = Model(inputs=[x_in, m_in], outputs=y, name="hft_lstm_attention")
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


def train_hft_lstm_attention(
    df: pd.DataFrame,
    seq_len: int = 60,
    horizon: int = 5,
    epochs: int = 8,
    batch_size: int = 32,
) -> HFTLSTMArtifacts:
    try:
        tf = importlib.import_module("tensorflow")
    except Exception as exc:  # pragma: no cover
        raise RuntimeError("TensorFlow is required for HFT LSTM+Attention") from exc

    x, mask, y, scaler = make_hft_windows(df, seq_len=seq_len, horizon=horizon)
    if len(x) < 200:
        raise RuntimeError("Not enough HFT samples to train")

    model = build_hft_lstm_attention_model(seq_len=seq_len, n_features=x.shape[-1])
    cb = [tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, min_lr=1e-5)]
    model.fit([x, mask], y, validation_split=0.2, epochs=epochs, batch_size=batch_size, callbacks=cb, verbose=0)
    return HFTLSTMArtifacts(model=model, scaler=scaler, seq_len=seq_len)


def distinguish_sell_type(seconds_since_open: float) -> str:
    if seconds_since_open <= 5:
        return "opening_sell"
    return "momentum_sell"

