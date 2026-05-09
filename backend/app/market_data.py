from __future__ import annotations

from dataclasses import dataclass
import time
import random

import pandas as pd
import httpx

from .config import settings


@dataclass
class MarketCandle:
    ts: int
    open: float
    high: float
    low: float
    close: float
    volume: float


class MarketDataError(RuntimeError):
    pass


def _synthetic_ohlcv(outputsize: int = 300, start: float = 100.0) -> pd.DataFrame:
    now = int(time.time())
    price = float(start)
    rows = []
    for i in range(outputsize):
        shock = random.gauss(0.0, 0.0009)
        price *= 1 + shock
        ts = now - (outputsize - i)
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


def _normalize_df(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    out = df.copy()
    out = out.rename(
        columns={
            "datetime": "ts",
            "timestamp": "ts",
            "Date": "ts",
        }
    )
    out["ts"] = pd.to_datetime(out["ts"], utc=True, errors="coerce")
    out = out.dropna(subset=["ts"]).copy()
    out["ts"] = (out["ts"].view("int64") // 10**9).astype(int)
    for c in ["open", "high", "low", "close", "volume"]:
        if c not in out:
            if c == "volume":
                out[c] = 0.0
            else:
                raise MarketDataError(f"Missing required column: {c}")
        out[c] = pd.to_numeric(out[c], errors="coerce")

    out = out.dropna(subset=["open", "high", "low", "close"]).copy()
    out = out.sort_values("ts").drop_duplicates(subset=["ts"], keep="last")
    return out[["ts", "open", "high", "low", "close", "volume"]].reset_index(drop=True)


async def _fetch_twelvedata(symbol: str, interval: str, outputsize: int) -> pd.DataFrame:
    if not settings.twelve_data_api_key:
        raise MarketDataError("Twelve Data API key missing")

    params = {
        "symbol": symbol,
        "interval": interval,
        "outputsize": outputsize,
        "apikey": settings.twelve_data_api_key,
        "format": "JSON",
    }

    url = "https://api.twelvedata.com/time_series"
    async with httpx.AsyncClient(timeout=20) as client:
        res = await client.get(url, params=params)
        res.raise_for_status()
        data = res.json()

    values = data.get("values", [])
    if not values:
        raise MarketDataError(f"Twelve Data returned no values: {data.get('message', 'unknown error')}")

    df = pd.DataFrame(values)
    return _normalize_df(df)


async def _fetch_alpha_vantage(symbol: str, interval: str, outputsize: int) -> pd.DataFrame:
    if not settings.alpha_vantage_api_key:
        raise MarketDataError("Alpha Vantage API key missing")

    av_interval = interval if interval in {"1min", "5min", "15min", "30min", "60min"} else "1min"
    params = {
        "function": "FX_INTRADAY",
        "from_symbol": symbol.split("/")[0],
        "to_symbol": symbol.split("/")[1] if "/" in symbol else "USD",
        "interval": av_interval,
        "outputsize": "full" if outputsize > 100 else "compact",
        "apikey": settings.alpha_vantage_api_key,
    }
    url = "https://www.alphavantage.co/query"
    async with httpx.AsyncClient(timeout=20) as client:
        res = await client.get(url, params=params)
        res.raise_for_status()
        data = res.json()

    key = f"Time Series FX ({av_interval})"
    series = data.get(key)
    if not isinstance(series, dict) or not series:
        raise MarketDataError("Alpha Vantage returned no time series data")

    rows = []
    for dt, v in series.items():
        rows.append(
            {
                "datetime": dt,
                "open": v.get("1. open"),
                "high": v.get("2. high"),
                "low": v.get("3. low"),
                "close": v.get("4. close"),
                "volume": 0.0,
            }
        )

    df = pd.DataFrame(rows)
    df = _normalize_df(df)
    if len(df) > outputsize:
        df = df.iloc[-outputsize:].reset_index(drop=True)
    return df


async def fetch_market_data(
    symbol: str | None = None,
    interval: str | None = None,
    outputsize: int | None = None,
    provider: str | None = None,
) -> pd.DataFrame:
    symbol = symbol or settings.market_symbol
    interval = interval or settings.market_interval
    outputsize = int(outputsize or settings.market_outputsize)
    provider = (provider or settings.market_data_provider or "twelvedata").lower()

    errors: list[str] = []
    ordered = [provider, "alphavantage" if provider == "twelvedata" else "twelvedata"]

    for p in ordered:
        try:
            if p == "twelvedata":
                return await _fetch_twelvedata(symbol, interval, outputsize)
            if p == "alphavantage":
                return await _fetch_alpha_vantage(symbol, interval, outputsize)
        except Exception as exc:
            errors.append(f"{p}: {exc}")

    # Non-fatal fallback for local/demo mode when free API keys/rate limits block data.
    return _synthetic_ohlcv(outputsize=outputsize, start=100.0)

