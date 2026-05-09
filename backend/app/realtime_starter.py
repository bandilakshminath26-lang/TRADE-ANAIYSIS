from __future__ import annotations

import asyncio
import json
import random
import statistics
import time
from collections import deque

import pandas as pd
import websockets

from .config import settings
from .market_data import fetch_market_data
from .strategy import add_technical_indicators, indicator_score, score_to_signal


class SlidingMedian:
    def __init__(self, window: int):
        self.buf = deque(maxlen=max(3, window))

    def push(self, v: float) -> float:
        self.buf.append(float(v))
        return float(statistics.median(self.buf))


def simulate_broker_price(anchor_price: float) -> float:
    off = settings.simulated_broker_offset_bps / 10_000.0
    noise = random.gauss(0.0, settings.simulated_broker_noise_bps / 10_000.0)
    return float(anchor_price * (1.0 + off + noise))


def slippage_bps(anchor_price: float, broker_price: float) -> float:
    return ((broker_price - anchor_price) / anchor_price) * 10_000.0


def confluence_decision(technical_direction: str, sentiment_score: float) -> bool:
    if not settings.require_confluence:
        return True
    if technical_direction == "CALL":
        return sentiment_score >= 0.0
    if technical_direction == "PUT":
        return sentiment_score <= 0.0
    return False


def veto_by_sentiment(technical_direction: str, sentiment_score: float) -> bool:
    t = settings.sentiment_veto_threshold
    if technical_direction == "CALL" and sentiment_score <= t:
        return True
    if technical_direction == "PUT" and sentiment_score >= abs(t):
        return True
    return False


def build_live_signal(df: pd.DataFrame, anchor_price: float, sentiment_score: float) -> dict:
    fdf = add_technical_indicators(df).dropna().reset_index(drop=True)
    if len(fdf) < 40:
        return {
            "direction": "HOLD",
            "confidence": 0.0,
            "score": 0.0,
            "reason": "not_enough_history",
        }

    score, indicators = indicator_score(fdf.iloc[-1])
    direction, confidence = score_to_signal(score)

    broker_price = simulate_broker_price(anchor_price)
    slip = slippage_bps(anchor_price, broker_price)
    slippage_ok = abs(slip) <= settings.max_slippage_bps

    veto = veto_by_sentiment(direction, sentiment_score)
    confluent = confluence_decision(direction, sentiment_score)

    trade_allowed = direction != "HOLD" and slippage_ok and confluent and not veto
    if not slippage_ok:
        reason = "blocked_slippage"
    elif veto:
        reason = "blocked_sentiment_veto"
    elif not confluent:
        reason = "blocked_no_confluence"
    elif direction == "HOLD":
        reason = "blocked_hold"
    else:
        reason = "trade_allowed"

    return {
        "direction": direction,
        "confidence": confidence,
        "score": score,
        "indicators": indicators,
        "anchor_price": anchor_price,
        "broker_price": broker_price,
        "slippage_bps": slip,
        "slippage_ok": slippage_ok,
        "sentiment_score": sentiment_score,
        "sentiment_veto": veto,
        "confluence_ok": confluent,
        "trade_allowed": trade_allowed,
        "reason": reason,
    }


async def bootstrap_history(symbol: str, interval: str, outputsize: int, provider: str) -> pd.DataFrame:
    try:
        df = await fetch_market_data(symbol=symbol, interval=interval, outputsize=outputsize, provider=provider)
        return df.copy().reset_index(drop=True)
    except Exception:
        # Fallback so starter can run even without free-data API keys.
        now = int(time.time())
        price = 100.0
        rows = []
        for i in range(600):
            price *= 1 + random.gauss(0.0, 0.0008)
            ts = now - (600 - i)
            rows.append(
                {
                    "ts": ts,
                    "open": price,
                    "high": price,
                    "low": price,
                    "close": price,
                    "volume": 0.0,
                }
            )
        return pd.DataFrame(rows)


async def run_realtime_demo() -> None:
    symbol = settings.anchor_symbol.lower()
    ws_url = f"{settings.anchor_ws_base_url}/{symbol}@trade"

    hist = await bootstrap_history(settings.market_symbol, settings.market_interval, 500, settings.market_data_provider)
    med = SlidingMedian(settings.median_filter_window)

    sentiment_score = 0.0
    last_print = 0.0

    print("Connected starter will stream. Press Ctrl+C to stop.")
    print(f"Anchor: {ws_url}")

    async with websockets.connect(ws_url, ping_interval=15, ping_timeout=15) as ws:
        async for raw in ws:
            msg = json.loads(raw)
            # Binance trade: p=price, T=trade time ms
            p = float(msg.get("p", 0.0))
            ts_ms = int(msg.get("T", int(time.time() * 1000)))
            ts = ts_ms // 1000

            filtered = med.push(p)
            hist.loc[len(hist)] = {
                "ts": ts,
                "open": filtered,
                "high": filtered,
                "low": filtered,
                "close": filtered,
                "volume": 0.0,
            }
            if len(hist) > 1200:
                hist = hist.iloc[-1200:].reset_index(drop=True)

            # demo sentiment drift so confluence logic is visible
            sentiment_score = max(-1.0, min(1.0, sentiment_score + random.gauss(0.0, 0.02)))

            signal = build_live_signal(hist, filtered, sentiment_score)

            now = time.time()
            if now - last_print >= 1.0:
                last_print = now
                print(
                    json.dumps(
                        {
                            "ts": ts,
                            "anchor": round(signal["anchor_price"], 5),
                            "broker": round(signal["broker_price"], 5),
                            "slip_bps": round(signal["slippage_bps"], 3),
                            "dir": signal["direction"],
                            "conf": round(signal["confidence"], 3),
                            "sent": round(signal["sentiment_score"], 3),
                            "trade_allowed": signal["trade_allowed"],
                            "reason": signal["reason"],
                        }
                    )
                )


if __name__ == "__main__":
    asyncio.run(run_realtime_demo())

