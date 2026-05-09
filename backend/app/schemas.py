from pydantic import BaseModel, Field


class Tick(BaseModel):
    ts: float
    reference_price: float


class DriftObservationRequest(BaseModel):
    reference_price: float = Field(..., gt=0)
    broker_price: float = Field(..., gt=0)


class SentimentRequest(BaseModel):
    text: str = Field(..., min_length=3)


class SentimentResponse(BaseModel):
    label: str
    score: float
    source: str


class DriftSnapshot(BaseModel):
    spread: float
    spread_bps: float
    ewma_spread: float
    spread_std: float
    drift_z: float
    confidence_penalty: float


class SignalResponse(BaseModel):
    ts: float
    reference_price: float
    direction: str
    model_probability_up: float
    sentiment_score: float
    combined_probability_up: float
    confidence: float
    approximate: bool
    warning: str
    drift: DriftSnapshot


class MarketDataRequest(BaseModel):
    symbol: str = "EUR/USD"
    interval: str = "1min"
    outputsize: int = Field(300, ge=50, le=5000)
    provider: str = "twelvedata"


class IndicatorSignalResponse(BaseModel):
    symbol: str
    interval: str
    ts: int
    close: float
    direction: str
    confidence: float
    score: float
    indicators: dict
    approximate: bool
    warning: str


class BacktestRequest(BaseModel):
    symbol: str = "EUR/USD"
    interval: str = "1min"
    outputsize: int = Field(500, ge=120, le=5000)
    provider: str = "twelvedata"


class BacktestReport(BaseModel):
    symbol: str
    interval: str
    bars: int
    trades: int
    wins: int
    losses: int
    win_rate: float
    accuracy: float
    cumulative_return: float
    max_drawdown: float
    sharpe_like: float
    equity_curve: list[float]

