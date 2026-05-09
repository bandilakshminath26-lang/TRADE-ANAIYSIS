from __future__ import annotations

import asyncio
import random
import time

from sklearn.metrics import log_loss

from .config import settings
from .features import training_matrix_from_ticks
from .model import build_model, save_model
from .market_data import fetch_market_data


def _generate_synthetic_ticks(n: int = 2500, start: float = 100.0) -> list[dict]:
    price = start
    ticks: list[dict] = []
    ts = time.time() - n
    for _ in range(n):
        drift = 0.00006
        shock = random.gauss(0, 0.0012)
        price *= 1 + drift + shock
        ticks.append({"ts": ts, "reference_price": float(price)})
        ts += 1
    return ticks


def _load_market_ticks(n: int = 1200) -> list[dict]:
    """
    Prefer real OHLCV data for training; fallback to synthetic when unavailable.
    """
    try:
        df = asyncio.run(
            fetch_market_data(
                symbol=settings.market_symbol,
                interval=settings.market_interval,
                outputsize=n,
                provider=settings.market_data_provider,
            )
        )
        if df.empty:
            return _generate_synthetic_ticks(max(2500, n * 2))

        ticks: list[dict] = []
        for row in df.itertuples(index=False):
            ticks.append(
                {
                    "ts": float(row.ts),
                    "reference_price": float(row.close),
                    "close": float(row.close),
                    "high": float(row.high),
                    "low": float(row.low),
                    "volume": float(row.volume),
                }
            )
        return ticks
    except Exception:
        return _generate_synthetic_ticks(max(2500, n * 2))


def _time_series_split(x, y, test_ratio: float = 0.2):
    n = len(x)
    split = max(100, int(n * (1.0 - test_ratio)))
    split = min(split, n - 1)
    return x[:split], x[split:], y[:split], y[split:]


def _safe_log_loss(y_true, p) -> float:
    # Time-series validation can occasionally contain one class in short windows.
    if len(set(y_true.tolist())) < 2:
        return float("nan")
    return float(log_loss(y_true, p, labels=[0, 1]))


def run_training() -> dict:
    ticks = _load_market_ticks()
    x, y = training_matrix_from_ticks(ticks)
    if len(x) < 100:
        raise RuntimeError("Insufficient data to train XGBoost model")

    x_train, x_val, y_train, y_val = _time_series_split(x, y, test_ratio=0.2)

    pos = int((y_train == 1).sum())
    neg = int((y_train == 0).sum())
    scale_pos_weight = float(neg / max(pos, 1))

    candidates = [
        {
            "name": "balanced_depth4",
            "max_depth": 4,
            "n_estimators": 300,
            "learning_rate": 0.04,
        },
        {
            "name": "balanced_depth5",
            "max_depth": 5,
            "n_estimators": 420,
            "learning_rate": 0.03,
        },
        {
            "name": "robust_depth6",
            "max_depth": 6,
            "n_estimators": 520,
            "learning_rate": 0.025,
        },
    ]

    best_model = None
    best_name = ""
    best_loss = float("inf")

    for cfg in candidates:
        model = build_model(
            max_depth=cfg["max_depth"],
            n_estimators=cfg["n_estimators"],
            learning_rate=cfg["learning_rate"],
            scale_pos_weight=scale_pos_weight,
        )
        model.fit(x_train, y_train, eval_set=[(x_val, y_val)], verbose=False)
        p = model.predict_proba(x_val)[:, 1]
        loss = _safe_log_loss(y_val, p)
        if loss == loss and loss < best_loss:
            best_loss = loss
            best_model = model
            best_name = cfg["name"]

    if best_model is None:
        # Fallback if all candidates produced non-finite validation loss.
        best_model = build_model(scale_pos_weight=scale_pos_weight)
        best_model.fit(x_train, y_train)
        p = best_model.predict_proba(x_val)[:, 1]
        best_loss = _safe_log_loss(y_val, p)
        best_name = "default_fallback"

    save_model(best_model, settings.model_path)
    return {
        "model_path": settings.model_path,
        "n_samples": int(len(x)),
        "n_train": int(len(x_train)),
        "n_val": int(len(x_val)),
        "val_log_loss": float(best_loss),
        "selected_model": best_name,
        "market_symbol": settings.market_symbol,
        "market_interval": settings.market_interval,
    }


if __name__ == "__main__":
    result = run_training()
    print(result)

