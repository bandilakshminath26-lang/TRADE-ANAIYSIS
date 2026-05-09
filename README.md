
# Real-Time Trading Signal Platform (WebSocket + XGBoost + LLM Sentiment + Real Market Data)

This project is a **pro-level starter** for binary/options-style signal research with:

- Real-time ticks over WebSocket
- XGBoost model (replacing RandomForest)
- LLM-assisted news sentiment
- React dashboard for live signal visualization
- Explicit handling of **feed mismatch / approximate signals**
- Real market data integration (Twelve Data / Alpha Vantage)
- Transparent indicator backtesting and accuracy metrics

## Important Reality Check

Different platforms (including Pocket Option) can have different data feeds.

- Prices can differ by a few points/ticks.
- Execution candles and timing can differ.
- Therefore, generated signals are **approximate, not exact**.

This repository includes **drift mitigation** and confidence penalties when feeds diverge.

---

## Architecture

### Backend ([`backend/app/main.py`](backend/app/main.py))

- FastAPI REST + WebSocket
- Tick simulator/provider layer
- Feature engineering (returns, volatility, momentum)
- Feature engineering now includes ATR(14) and volume anomaly (`volume_z20`) to reduce fake-spike sensitivity
- XGBoost training/inference
- LLM/heuristic sentiment analysis
- Real OHLCV data provider fallback (`twelvedata -> alphavantage`)
- Technical indicator strategy (SMA/RSI/MACD/Bollinger)
- Backtest engine (win rate, accuracy, cumulative return, drawdown, equity curve)
- Drift estimator (`reference vs broker` spread EWMA)
- Combined signal engine with confidence degradation when drift grows

### Frontend ([`frontend/src/App.jsx`](frontend/src/App.jsx))

- React + Vite
- Live WebSocket stream
- Signal card (direction/confidence/reason)
- Drift panel and broker observation input
- News sentiment test panel
- Real-data analysis panel (provider/symbol/interval)
- Indicator signal transparency panel
- Backtest transparency panel with equity sparkline
- Explicit warning badge: "Approximate Signal"

---

## Quick Start

## 1) Backend

```bash
cd backend
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python -m app.train
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

### Optional: Run Pro Real-Time Starter (Anchor WS + Median Filter + Confluence)

```bash
cd backend
.venv\Scripts\activate
python -m app.realtime_starter
```

This starter consumes an anchor WebSocket feed, applies a median filter to suppress outlier ticks, computes technical signal direction, simulates broker slippage, and blocks/permits trades using confluence + sentiment veto logic.

Backend API: `http://localhost:8000`

## 2) Frontend

```bash
cd frontend
npm install
npm run dev
```

Frontend: `http://localhost:5173`

---

## Environment Variables

Create [`backend/.env`](backend/.env) (optional):

```env
OPENAI_API_KEY=
OPENAI_MODEL=gpt-4o-mini
LLM_PROVIDER=openai

MARKET_DATA_PROVIDER=twelvedata
MARKET_SYMBOL=EUR/USD
MARKET_INTERVAL=1min
MARKET_OUTPUTSIZE=500
TWELVE_DATA_API_KEY=
ALPHA_VANTAGE_API_KEY=
```

If no API key is provided, sentiment falls back to deterministic keyword scoring.

---

## Key Endpoints

- `GET /health`
- `GET /api/signal/latest`
- `POST /api/drift/observe`
- `POST /api/sentiment/analyze`
- `POST /api/market/candles`
- `POST /api/market/signal`
- `POST /api/market/backtest`
- `WS /ws/signals`

### Real-data request body example

```json
{
  "symbol": "EUR/USD",
  "interval": "1min",
  "outputsize": 500,
  "provider": "twelvedata"
}
```

---

## Backtesting Transparency

The backtest endpoint returns:

- Trades, wins, losses
- Win rate / directional accuracy
- Cumulative return
- Max drawdown
- Sharpe-like score
- Equity curve (visualized in dashboard)

This is designed so you can **see if the strategy is actually working** instead of trading blindly.

---

## Drift Mitigation Logic

1. Receive your broker observation (`broker_price`) and reference feed (`reference_price`).
2. Track EWMA drift and spread volatility.
3. Penalize model confidence as drift increases.
4. Always surface UX warning: **signals are approximate**.

---

## Notes

- This is for research/education, not financial advice.
- For production, connect real market/news feeds, persistent storage, auth, and risk controls.
- Free data APIs have limits, occasional gaps, and may revise candles.
- Feed prices may still differ from broker execution prices.
- Historical backtests can overstate real-world performance (latency, slippage, spread changes).

---

## Advanced Model Experiments (Stacking / Bagging / LSTM+Attention)

New modules:

- Stacking + bagging utilities: [`backend/app/ensemble.py`](backend/app/ensemble.py)
- LSTM+Attention scaffold: [`backend/app/lstm_attention.py`](backend/app/lstm_attention.py)
- Entrypoints: [`backend/app/advanced_train.py`](backend/app/advanced_train.py)

### Run stacking

```bash
cd backend
python -m app.advanced_train --mode stacking
```

### Run bagged XGBoost soft-voting

```bash
cd backend
python -m app.advanced_train --mode bagging
```

### Run LSTM+Attention scaffold

```bash
cd backend
python -m app.advanced_train --mode lstm
```

### Run HFT micro-timing LSTM+Attention scaffold

```bash
cd backend
python -m app.advanced_train --mode hft_lstm
```

HFT timing features are implemented in [`backend/app/hft_timing.py`](backend/app/hft_timing.py), including:

- second-level cyclical encoding (`sin_seconds`, `cos_seconds`)
- exact `seconds_since_open`
- first-minute `micro_vol_60`
- `dist_from_open` (opening range reversal context)
- `broker_latency_ms`
- attention masking for the first 5 seconds after open

Put/sell context logic is included via [`put_sell_context_label()`](backend/app/hft_timing.py:106), [`distinguish_sell_type()`](backend/app/hft_timing.py:244), and [`apply_put_filters()`](backend/app/hft_timing.py:114).

### Important caveats

- LSTM mode requires TensorFlow installed in your Python environment.
- These scripts are research scaffolds; production deployment needs model persistence, feature store versioning, and strict walk-forward validation.

---

## Pro Real-Time Starter Behavior

Implemented in [`backend/app/realtime_starter.py`](backend/app/realtime_starter.py).

- Anchor feed from Binance WebSocket (`ANCHOR_WS_BASE_URL` + `ANCHOR_SYMBOL`)
- Median filter (`MEDIAN_FILTER_WINDOW`) to reduce bad ticks/spikes
- Slippage gate (`MAX_SLIPPAGE_BPS`) against simulated broker price
- Sentiment veto (`SENTIMENT_VETO_THRESHOLD`)
- Confluence requirement (`REQUIRE_CONFLUENCE`): technical + sentiment alignment

Output is line-by-line JSON showing:
- anchor/broker prices
- slippage in bps
- direction/confidence
- whether trade is allowed
- explicit block reason

This is a learning/analysis scaffold and not a production execution engine.

# TRADE-ANAIYSIS

