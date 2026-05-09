from __future__ import annotations

import argparse
import json
import random
import time

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss
from sklearn.model_selection import train_test_split

from .ensemble import (
    predict_bagged_probability,
    predict_stacking_probability,
    train_bagged_xgboost,
    train_stacking_classifier,
)
from .features import training_matrix_from_ticks
from .lstm_attention import train_lstm_attention
from .hft_timing import train_hft_lstm_attention


def _generate_ticks(n: int = 3200, start: float = 100.0) -> list[dict]:
    price = start
    ts = time.time() - n
    ticks: list[dict] = []
    for _ in range(n):
        shock = random.gauss(0, 0.0012)
        price *= 1 + 0.00004 + shock
        vol = abs(random.gauss(1200, 450))
        ticks.append(
            {
                "ts": ts,
                "reference_price": float(price),
                "close": float(price),
                "high": float(price * (1 + abs(random.gauss(0, 0.0003)))),
                "low": float(price * (1 - abs(random.gauss(0, 0.0003)))),
                "volume": float(vol),
            }
        )
        ts += 1
    return ticks


def _generate_ohlcv(n: int = 4000, start: float = 100.0) -> np.ndarray:
    price = start
    rows = []
    for _ in range(n):
        r = random.gauss(0, 0.001)
        price *= 1 + r
        high = price * (1 + abs(random.gauss(0, 0.0007)))
        low = price * (1 - abs(random.gauss(0, 0.0007)))
        vol = abs(random.gauss(1300, 500))
        rows.append([price, high, low, price, vol])
    return np.array(rows, dtype=np.float32)


def run_stacking() -> dict:
    ticks = _generate_ticks()
    x, y = training_matrix_from_ticks(ticks)
    x_tr, x_te, y_tr, y_te = train_test_split(x, y, test_size=0.2, random_state=42, stratify=y)
    bundle = train_stacking_classifier(x_tr, y_tr)
    p = predict_stacking_probability(bundle, x_te)
    return {
        "model": "stacking(xgb+rf+svm->logreg)",
        "samples": int(len(x)),
        "test_log_loss": float(log_loss(y_te, p)),
    }


def run_bagging() -> dict:
    ticks = _generate_ticks()
    x, y = training_matrix_from_ticks(ticks)
    x_tr, x_te, y_tr, y_te = train_test_split(x, y, test_size=0.2, random_state=42, stratify=y)
    models = train_bagged_xgboost(x_tr, y_tr, n_models=10)
    p = predict_bagged_probability(models, x_te)
    return {
        "model": "bagged_xgboost_soft_voting",
        "samples": int(len(x)),
        "ensemble_size": int(len(models)),
        "test_log_loss": float(log_loss(y_te, p)),
    }


def run_lstm() -> dict:
    ohlcv = _generate_ohlcv()
    artifacts = train_lstm_attention(ohlcv, seq_len=60, horizon=5, epochs=2)
    return {
        "model": "lstm_attention",
        "seq_len": int(artifacts.seq_len),
        "note": "Trained scaffold successfully. Save/export code path can be extended.",
    }


def run_hft_lstm() -> dict:
    n = 4200
    ts0 = int(time.time()) - n
    price = 100.0
    rows = []
    for i in range(n):
        ts = ts0 + i
        price *= 1 + random.gauss(0, 0.0009)
        high = price * (1 + abs(random.gauss(0, 0.0005)))
        low = price * (1 - abs(random.gauss(0, 0.0005)))
        rows.append(
            {
                "ts": ts,
                "open": price,
                "high": high,
                "low": low,
                "close": price,
                "volume": abs(random.gauss(1200, 500)),
                "feed_ts_ms": ts * 1000,
                "local_ts_ms": ts * 1000 + int(abs(random.gauss(80, 50))),
            }
        )

    df = pd.DataFrame(rows)
    artifacts = train_hft_lstm_attention(df, seq_len=60, horizon=5, epochs=2)
    return {
        "model": "hft_lstm_attention",
        "seq_len": int(artifacts.seq_len),
        "note": "HFT timing features + attention masking scaffold trained.",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Advanced model training entrypoints")
    parser.add_argument("--mode", choices=["stacking", "bagging", "lstm", "hft_lstm"], required=True)
    args = parser.parse_args()

    if args.mode == "stacking":
        out = run_stacking()
    elif args.mode == "bagging":
        out = run_bagging()
    elif args.mode == "lstm":
        out = run_lstm()
    else:
        out = run_hft_lstm()

    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()

