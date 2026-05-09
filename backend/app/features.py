from __future__ import annotations

import numpy as np
import pandas as pd


FEATURE_COLUMNS = [
    "ret_1",
    "ret_3",
    "ret_5",
    "atr_14",
    "vol_10",
    "vol_20",
    "volume_z20",
    "mom_5",
    "mom_10",
]


def _to_df(ticks: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(ticks)
    if df.empty:
        return df
    return df.sort_values("ts").reset_index(drop=True)


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if "close" not in out:
        out["close"] = out["reference_price"]
    if "high" not in out:
        out["high"] = out["reference_price"]
    if "low" not in out:
        out["low"] = out["reference_price"]
    if "volume" not in out:
        out["volume"] = 1.0

    out["ret_1"] = out["reference_price"].pct_change(1)
    out["ret_3"] = out["reference_price"].pct_change(3)
    out["ret_5"] = out["reference_price"].pct_change(5)

    prev_close = out["close"].shift(1)
    tr = pd.concat(
        [
            (out["high"] - out["low"]).abs(),
            (out["high"] - prev_close).abs(),
            (out["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    out["atr_14"] = tr.rolling(14).mean() / (out["close"].abs() + 1e-12)

    out["vol_10"] = out["ret_1"].rolling(10).std()
    out["vol_20"] = out["ret_1"].rolling(20).std()

    vol_mean_20 = out["volume"].rolling(20).mean()
    vol_std_20 = out["volume"].rolling(20).std() + 1e-12
    out["volume_z20"] = (out["volume"] - vol_mean_20) / vol_std_20

    out["mom_5"] = out["reference_price"] - out["reference_price"].rolling(5).mean()
    out["mom_10"] = out["reference_price"] - out["reference_price"].rolling(10).mean()
    return out


def latest_feature_row(ticks: list[dict]) -> np.ndarray:
    df = _to_df(ticks)
    if len(df) < 30:
        return np.zeros((1, len(FEATURE_COLUMNS)), dtype=float)

    fdf = add_features(df).dropna().reset_index(drop=True)
    if fdf.empty:
        return np.zeros((1, len(FEATURE_COLUMNS)), dtype=float)

    row = fdf.iloc[-1][FEATURE_COLUMNS].values.astype(float)
    return row.reshape(1, -1)


def training_matrix_from_ticks(ticks: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    df = _to_df(ticks)
    fdf = add_features(df)
    fdf["target_up"] = (fdf["reference_price"].shift(-1) > fdf["reference_price"]).astype(int)
    fdf = fdf.dropna().reset_index(drop=True)
    if fdf.empty:
        return np.empty((0, len(FEATURE_COLUMNS))), np.empty((0,))

    x = fdf[FEATURE_COLUMNS].values.astype(float)
    y = fdf["target_up"].values.astype(int)
    return x, y

