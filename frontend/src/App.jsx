import { useEffect, useMemo, useRef, useState } from "react";

const HOST = window.location.hostname || "127.0.0.1";
const API_BASE = `http://${HOST}:8000`;
const WS_URL = `ws://${HOST}:8000/ws/signals`;

function pct(v) {
  return `${(v * 100).toFixed(1)}%`;
}

function price(v) {
  return Number(v).toFixed(5);
}

function sparklinePoints(values, width = 360, height = 90) {
  if (!values?.length) return "";
  const min = Math.min(...values);
  const max = Math.max(...values);
  const range = max - min || 1;
  return values
    .map((v, i) => {
      const x = (i / Math.max(1, values.length - 1)) * width;
      const y = height - ((v - min) / range) * height;
      return `${x},${y}`;
    })
    .join(" ");
}

export default function App() {
  const [signal, setSignal] = useState(null);
  const [status, setStatus] = useState("connecting");
  const [error, setError] = useState("");
  const [history, setHistory] = useState([]);

  const [refPrice, setRefPrice] = useState("");
  const [brokerPrice, setBrokerPrice] = useState("");
  const [driftResult, setDriftResult] = useState(null);

  const [newsText, setNewsText] = useState("US inflation cools, equity index futures rally on risk-on sentiment.");
  const [sentimentResult, setSentimentResult] = useState(null);

  const [marketParams, setMarketParams] = useState({
    symbol: "EUR/USD",
    interval: "1min",
    outputsize: 500,
    provider: "twelvedata",
  });
  const [marketSignal, setMarketSignal] = useState(null);
  const [backtestReport, setBacktestReport] = useState(null);
  const [marketMeta, setMarketMeta] = useState(null);

  const wsRef = useRef(null);

  useEffect(() => {
    const ws = new WebSocket(WS_URL);
    wsRef.current = ws;

    ws.onopen = () => {
      setStatus("connected");
      ws.send("ping");
    };

    ws.onmessage = (evt) => {
      try {
        const data = JSON.parse(evt.data);
        setSignal(data);
        setHistory((prev) => [...prev.slice(-59), data]);
      } catch {
        // ignore malformed packets
      }
    };

    ws.onerror = () => {
      setStatus("error");
      setError("WebSocket connection failed.");
    };

    ws.onclose = () => {
      setStatus("disconnected");
    };

    const timer = setInterval(() => {
      if (ws.readyState === WebSocket.OPEN) ws.send("ping");
    }, 15_000);

    return () => {
      clearInterval(timer);
      ws.close();
    };
  }, []);

  const trend = useMemo(() => {
    if (history.length < 2) return 0;
    return history[history.length - 1].reference_price - history[0].reference_price;
  }, [history]);

  const submitDriftObservation = async (e) => {
    e.preventDefault();
    setError("");
    try {
      const res = await fetch(`${API_BASE}/api/drift/observe`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          reference_price: Number(refPrice),
          broker_price: Number(brokerPrice),
        }),
      });
      if (!res.ok) throw new Error("Failed to update drift");
      const data = await res.json();
      setDriftResult(data);
    } catch {
      setError("Could not submit drift observation.");
    }
  };

  const submitSentiment = async (e) => {
    e.preventDefault();
    setError("");
    try {
      const res = await fetch(`${API_BASE}/api/sentiment/analyze`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text: newsText }),
      });
      if (!res.ok) throw new Error("Sentiment call failed");
      const data = await res.json();
      setSentimentResult(data);
    } catch {
      setError("Could not analyze sentiment.");
    }
  };

  const fetchMarketSignal = async () => {
    setError("");
    try {
      const res = await fetch(`${API_BASE}/api/market/signal`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(marketParams),
      });
      if (!res.ok) throw new Error("Signal fetch failed");
      const data = await res.json();
      setMarketSignal(data);
    } catch {
      setError("Could not fetch real-data indicator signal.");
    }
  };

  const runBacktest = async () => {
    setError("");
    try {
      const res = await fetch(`${API_BASE}/api/market/backtest`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(marketParams),
      });
      if (!res.ok) throw new Error("Backtest failed");
      const data = await res.json();
      setBacktestReport(data);
    } catch {
      setError("Could not run backtest on market data.");
    }
  };

  const fetchCandles = async () => {
    setError("");
    try {
      const res = await fetch(`${API_BASE}/api/market/candles`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(marketParams),
      });
      if (!res.ok) throw new Error("Candle fetch failed");
      const data = await res.json();
      setMarketMeta({ count: data.count, provider: data.provider, note: data.note });
    } catch {
      setError("Could not fetch candles from market provider.");
    }
  };

  return (
    <div className="container">
      <header className="header">
        <h1>Realtime Signal Dashboard</h1>
        <div className={`status ${status}`}>WS: {status}</div>
      </header>

      <section className="card warning">
        <strong>Approximate Signal:</strong> Prices may differ from Pocket Option or other brokers due to feed mismatch.
      </section>

      <section className="grid">
        <article className="card">
          <h2>Live Signal</h2>
          {!signal ? (
            <p>Waiting for stream...</p>
          ) : (
            <>
              <div className="metric-row">
                <span>Direction</span>
                <span className={`badge ${signal.direction.toLowerCase()}`}>{signal.direction}</span>
              </div>
              <div className="metric-row"><span>Reference Price</span><span>{price(signal.reference_price)}</span></div>
              <div className="metric-row"><span>Model P(UP)</span><span>{pct(signal.model_probability_up)}</span></div>
              <div className="metric-row"><span>Sentiment</span><span>{signal.sentiment_score.toFixed(2)}</span></div>
              <div className="metric-row"><span>Combined P(UP)</span><span>{pct(signal.combined_probability_up)}</span></div>
              <div className="metric-row"><span>Confidence</span><span>{pct(signal.confidence)}</span></div>
              <small>{signal.warning}</small>
            </>
          )}
        </article>

        <article className="card">
          <h2>Micro Trend (last {history.length} ticks)</h2>
          <div className={`trend ${trend >= 0 ? "up" : "down"}`}>{trend >= 0 ? "▲" : "▼"} {Math.abs(trend).toFixed(5)}</div>
          <p className="muted">Use this with confidence + drift, not alone.</p>

          <h3>Drift Snapshot</h3>
          <div className="metric-row"><span>EWMA Spread</span><span>{signal ? signal.drift.ewma_spread.toFixed(6) : "-"}</span></div>
          <div className="metric-row"><span>Spread Std</span><span>{signal ? signal.drift.spread_std.toFixed(6) : "-"}</span></div>
          <div className="metric-row"><span>Penalty</span><span>{signal ? pct(signal.drift.confidence_penalty) : "-"}</span></div>
        </article>
      </section>

      <section className="grid">
        <article className="card">
          <h2>Broker Drift Input</h2>
          <form onSubmit={submitDriftObservation}>
            <label>
              Reference Price
              <input value={refPrice} onChange={(e) => setRefPrice(e.target.value)} placeholder="100.12345" required />
            </label>
            <label>
              Broker Price
              <input value={brokerPrice} onChange={(e) => setBrokerPrice(e.target.value)} placeholder="100.12410" required />
            </label>
            <button type="submit">Submit Drift Observation</button>
          </form>

          {driftResult && (
            <div className="result">
              <div>Spread bps: {driftResult.spread_bps.toFixed(3)}</div>
              <div>Drift Z: {driftResult.drift_z.toFixed(3)}</div>
              <div>Penalty: {pct(driftResult.confidence_penalty)}</div>
            </div>
          )}
        </article>

        <article className="card">
          <h2>News Sentiment (LLM)</h2>
          <form onSubmit={submitSentiment}>
            <label>
              News Text
              <textarea value={newsText} onChange={(e) => setNewsText(e.target.value)} rows={5} />
            </label>
            <button type="submit">Analyze Sentiment</button>
          </form>

          {sentimentResult && (
            <div className="result">
              <div>Label: {sentimentResult.label}</div>
              <div>Score: {sentimentResult.score.toFixed(3)}</div>
              <div>Source: {sentimentResult.source}</div>
            </div>
          )}
        </article>
      </section>

      <section className="card" style={{ marginTop: 16 }}>
        <h2>Real Data Analysis (Transparent)</h2>
        <p className="muted">Use Twelve Data / Alpha Vantage feeds for indicator signals and backtesting metrics.</p>

        <div className="grid grid-4">
          <label>
            Symbol
            <input
              value={marketParams.symbol}
              onChange={(e) => setMarketParams((p) => ({ ...p, symbol: e.target.value }))}
              placeholder="EUR/USD"
            />
          </label>
          <label>
            Interval
            <input
              value={marketParams.interval}
              onChange={(e) => setMarketParams((p) => ({ ...p, interval: e.target.value }))}
              placeholder="1min"
            />
          </label>
          <label>
            Provider
            <select
              value={marketParams.provider}
              onChange={(e) => setMarketParams((p) => ({ ...p, provider: e.target.value }))}
            >
              <option value="twelvedata">twelvedata</option>
              <option value="alphavantage">alphavantage</option>
            </select>
          </label>
          <label>
            Output Bars
            <input
              type="number"
              min={120}
              max={5000}
              value={marketParams.outputsize}
              onChange={(e) => setMarketParams((p) => ({ ...p, outputsize: Number(e.target.value) || 500 }))}
            />
          </label>
        </div>

        <div className="actions">
          <button onClick={fetchCandles}>Fetch Candles</button>
          <button onClick={fetchMarketSignal}>Get Indicator Signal</button>
          <button onClick={runBacktest}>Run Backtest</button>
        </div>

        {marketMeta && (
          <div className="result">
            <div>Provider: {marketMeta.provider}</div>
            <div>Candles: {marketMeta.count}</div>
            <div className="muted">{marketMeta.note}</div>
          </div>
        )}

        <div className="grid">
          <article className="card">
            <h3>Indicator Signal</h3>
            {!marketSignal ? (
              <p className="muted">No signal yet.</p>
            ) : (
              <>
                <div className="metric-row"><span>Direction</span><span className={`badge ${marketSignal.direction.toLowerCase()}`}>{marketSignal.direction}</span></div>
                <div className="metric-row"><span>Close</span><span>{price(marketSignal.close)}</span></div>
                <div className="metric-row"><span>Score</span><span>{marketSignal.score.toFixed(3)}</span></div>
                <div className="metric-row"><span>Confidence</span><span>{pct(marketSignal.confidence)}</span></div>
                <small>{marketSignal.warning}</small>
              </>
            )}
          </article>

          <article className="card">
            <h3>Backtest Transparency</h3>
            {!backtestReport ? (
              <p className="muted">No backtest report yet.</p>
            ) : (
              <>
                <div className="metric-row"><span>Trades</span><span>{backtestReport.trades}</span></div>
                <div className="metric-row"><span>Win Rate</span><span>{pct(backtestReport.win_rate)}</span></div>
                <div className="metric-row"><span>Accuracy</span><span>{pct(backtestReport.accuracy)}</span></div>
                <div className="metric-row"><span>Cumulative Return</span><span>{pct(backtestReport.cumulative_return)}</span></div>
                <div className="metric-row"><span>Max Drawdown</span><span>{pct(backtestReport.max_drawdown)}</span></div>
                <div className="metric-row"><span>Sharpe-like</span><span>{backtestReport.sharpe_like.toFixed(3)}</span></div>
                <svg viewBox="0 0 360 90" className="sparkline" preserveAspectRatio="none">
                  <polyline
                    fill="none"
                    stroke="currentColor"
                    strokeWidth="2"
                    points={sparklinePoints(backtestReport.equity_curve, 360, 90)}
                  />
                </svg>
              </>
            )}
          </article>
        </div>
      </section>

      {error && <div className="error">{error}</div>}
    </div>
  );
}

