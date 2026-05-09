from __future__ import annotations

import asyncio
from contextlib import suppress

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware

from .config import settings
from .drift import DriftEstimator
from .feed import TickFeed
from .features import latest_feature_row
from .model import load_model, predict_up_probability
from .market_data import fetch_market_data
from .schemas import (
    BacktestReport,
    BacktestRequest,
    DriftObservationRequest,
    DriftSnapshot,
    IndicatorSignalResponse,
    MarketDataRequest,
    SentimentRequest,
    SentimentResponse,
    SignalResponse,
)
from .strategy import build_indicator_signal, run_backtest
from .sentiment import analyze_sentiment


app = FastAPI(title=settings.app_name, version=settings.app_version)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

feed = TickFeed()
drift_estimator = DriftEstimator()
latest_sentiment_score = 0.0

try:
    model = load_model(settings.model_path)
except Exception:
    model = None


def _combine_probability(model_p_up: float, sentiment_score: float, drift_penalty: float) -> tuple[float, float]:
    sentiment_edge = 0.12 * sentiment_score
    combined = model_p_up + sentiment_edge
    combined = max(0.0, min(1.0, combined))
    confidence = abs(combined - 0.5) * 2.0
    confidence = max(0.0, min(1.0, confidence - drift_penalty))
    return combined, confidence


def _direction(prob_up: float) -> str:
    if prob_up >= settings.signal_threshold:
        return "CALL"
    if prob_up <= (1 - settings.signal_threshold):
        return "PUT"
    return "HOLD"


def _build_signal() -> SignalResponse:
    global latest_sentiment_score
    tick = feed.next_tick()
    x = latest_feature_row(feed.history(settings.lookback_window))

    model_p = 0.5 if model is None else predict_up_probability(model, x)
    drift = drift_estimator.snapshot()
    combined_p, confidence = _combine_probability(model_p, latest_sentiment_score, drift["confidence_penalty"])
    direction = _direction(combined_p)

    return SignalResponse(
        ts=tick["ts"],
        reference_price=tick["reference_price"],
        direction=direction,
        model_probability_up=model_p,
        sentiment_score=latest_sentiment_score,
        combined_probability_up=combined_p,
        confidence=confidence,
        approximate=True,
        warning="Signals are approximate due to potential broker feed mismatch.",
        drift=DriftSnapshot(**drift),
    )


@app.get("/health")
async def health() -> dict:
    return {"status": "ok", "model_loaded": model is not None}


@app.get("/api/signal/latest", response_model=SignalResponse)
async def get_latest_signal() -> SignalResponse:
    return _build_signal()


@app.post("/api/drift/observe", response_model=DriftSnapshot)
async def observe_drift(payload: DriftObservationRequest) -> DriftSnapshot:
    drift = drift_estimator.observe(payload.reference_price, payload.broker_price)
    return DriftSnapshot(**drift)


@app.post("/api/sentiment/analyze", response_model=SentimentResponse)
async def sentiment_analyze(payload: SentimentRequest) -> SentimentResponse:
    global latest_sentiment_score
    label, score, source = await analyze_sentiment(payload.text)
    latest_sentiment_score = score
    return SentimentResponse(label=label, score=score, source=source)


@app.post("/api/market/candles")
async def market_candles(payload: MarketDataRequest) -> dict:
    df = await fetch_market_data(
        symbol=payload.symbol,
        interval=payload.interval,
        outputsize=payload.outputsize,
        provider=payload.provider,
    )
    return {
        "symbol": payload.symbol,
        "interval": payload.interval,
        "provider": payload.provider,
        "count": int(len(df)),
        "candles": df.tail(300).to_dict(orient="records"),
        "note": "Feed may differ from broker data; values are for analysis.",
    }


@app.post("/api/market/signal", response_model=IndicatorSignalResponse)
async def market_signal(payload: MarketDataRequest) -> IndicatorSignalResponse:
    df = await fetch_market_data(
        symbol=payload.symbol,
        interval=payload.interval,
        outputsize=payload.outputsize,
        provider=payload.provider,
    )
    signal = build_indicator_signal(df)
    return IndicatorSignalResponse(
        symbol=payload.symbol,
        interval=payload.interval,
        ts=signal["ts"],
        close=signal["close"],
        direction=signal["direction"],
        confidence=signal["confidence"],
        score=signal["score"],
        indicators=signal["indicators"],
        approximate=True,
        warning="External feed may not match Pocket Option exactly. Use as transparent analysis only.",
    )


@app.post("/api/market/backtest", response_model=BacktestReport)
async def market_backtest(payload: BacktestRequest) -> BacktestReport:
    df = await fetch_market_data(
        symbol=payload.symbol,
        interval=payload.interval,
        outputsize=payload.outputsize,
        provider=payload.provider,
    )
    report = run_backtest(df)
    return BacktestReport(
        symbol=payload.symbol,
        interval=payload.interval,
        bars=report["bars"],
        trades=report["trades"],
        wins=report["wins"],
        losses=report["losses"],
        win_rate=report["win_rate"],
        accuracy=report["accuracy"],
        cumulative_return=report["cumulative_return"],
        max_drawdown=report["max_drawdown"],
        sharpe_like=report["sharpe_like"],
        equity_curve=report["equity_curve"],
    )


@app.websocket("/ws/signals")
async def signals_socket(websocket: WebSocket) -> None:
    await websocket.accept()
    task = asyncio.create_task(_stream_signals(websocket))
    try:
        while True:
            # Keep connection alive and allow optional client pings/messages.
            await websocket.receive_text()
    except WebSocketDisconnect:
        task.cancel()
        with suppress(asyncio.CancelledError):
            await task


async def _stream_signals(websocket: WebSocket) -> None:
    while True:
        signal = _build_signal()
        await websocket.send_json(signal.model_dump())
        await asyncio.sleep(settings.tick_interval_seconds)

