from __future__ import annotations

import math

import numpy as np
import pandas as pd


def add_technical_indicators(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()

    out["ret_1"] = out["close"].pct_change(1)
    out["sma_9"] = out["close"].rolling(9).mean()
    out["sma_21"] = out["close"].rolling(21).mean()

    delta = out["close"].diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean() + 1e-12
    rs = gain / loss
    out["rsi_14"] = 100 - (100 / (1 + rs))

    ema12 = out["close"].ewm(span=12, adjust=False).mean()
    ema26 = out["close"].ewm(span=26, adjust=False).mean()
    out["macd"] = ema12 - ema26
    out["macd_signal"] = out["macd"].ewm(span=9, adjust=False).mean()
    out["macd_hist"] = out["macd"] - out["macd_signal"]

    bb_mid = out["close"].rolling(20).mean()
    bb_std = out["close"].rolling(20).std() + 1e-12
    out["bb_z"] = (out["close"] - bb_mid) / bb_std

    return out


def indicator_score(latest: pd.Series) -> tuple[float, dict]:
    trend = np.tanh(((latest["sma_9"] / latest["sma_21"]) - 1.0) * 200)
    rsi = (float(latest["rsi_14"]) - 50.0) / 50.0
    macd = np.tanh(float(latest["macd_hist"]) * 120)
    mean_reversion = -np.tanh(float(latest["bb_z"]) / 2.5)

    score = 0.42 * trend + 0.24 * rsi + 0.24 * macd + 0.10 * mean_reversion
    score = float(np.clip(score, -1.0, 1.0))

    details = {
        "trend": float(trend),
        "rsi_bias": float(rsi),
        "macd_bias": float(macd),
        "mean_reversion": float(mean_reversion),
        "rsi_14": float(latest["rsi_14"]),
        "sma_9": float(latest["sma_9"]),
        "sma_21": float(latest["sma_21"]),
        "macd_hist": float(latest["macd_hist"]),
        "bb_z": float(latest["bb_z"]),
    }
    return score, details


def score_to_signal(score: float) -> tuple[str, float]:
    if score > 0.15:
        direction = "CALL"
    elif score < -0.15:
        direction = "PUT"
    else:
        direction = "HOLD"

    confidence = float(min(0.98, max(0.0, abs(score))))
    return direction, confidence


def build_indicator_signal(df: pd.DataFrame) -> dict:
    fdf = add_technical_indicators(df).dropna().reset_index(drop=True)
    if len(fdf) < 40:
        raise RuntimeError("Not enough bars after indicator warmup")

    latest = fdf.iloc[-1]
    score, indicators = indicator_score(latest)
    direction, confidence = score_to_signal(score)

    return {
        "ts": int(latest["ts"]),
        "close": float(latest["close"]),
        "direction": direction,
        "confidence": confidence,
        "score": score,
        "indicators": indicators,
    }


def run_backtest(df: pd.DataFrame) -> dict:
    fdf = add_technical_indicators(df).dropna().reset_index(drop=True)
    if len(fdf) < 60:
        raise RuntimeError("Not enough bars for backtest")

    rets = fdf["close"].pct_change().shift(-1).fillna(0.0).values

    equity = 1.0
    equity_curve = [equity]
    trade_returns: list[float] = []
    wins = 0
    losses = 0
    trades = 0

    for i in range(len(fdf) - 1):
        row = fdf.iloc[i]
        score, _ = indicator_score(row)
        direction, _ = score_to_signal(score)
        next_ret = float(rets[i])

        pnl = 0.0
        if direction == "CALL":
            pnl = next_ret
            trades += 1
        elif direction == "PUT":
            pnl = -next_ret
            trades += 1

        if direction != "HOLD":
            trade_returns.append(pnl)
            if pnl > 0:
                wins += 1
            elif pnl < 0:
                losses += 1

        equity *= 1 + pnl
        equity_curve.append(equity)

    accuracy = wins / max(1, wins + losses)
    cumulative_return = equity - 1.0

    peak = -math.inf
    max_dd = 0.0
    for v in equity_curve:
        peak = max(peak, v)
        dd = 0.0 if peak <= 0 else (peak - v) / peak
        max_dd = max(max_dd, dd)

    if trade_returns:
        mu = float(np.mean(trade_returns))
        sd = float(np.std(trade_returns)) + 1e-12
        sharpe_like = float((mu / sd) * math.sqrt(len(trade_returns)))
    else:
        sharpe_like = 0.0

    return {
        "bars": int(len(fdf)),
        "trades": int(trades),
        "wins": int(wins),
        "losses": int(losses),
        "win_rate": float(accuracy),
        "accuracy": float(accuracy),
        "cumulative_return": float(cumulative_return),
        "max_drawdown": float(max_dd),
        "sharpe_like": float(sharpe_like),
        "equity_curve": [float(x) for x in equity_curve[-300:]],
    }

