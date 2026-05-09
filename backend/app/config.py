from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    app_name: str = "Realtime Signal API"
    app_version: str = "0.1.0"

    model_path: str = "models/xgb_signal.json"
    llm_provider: str = "openai"
    openai_api_key: str = ""
    openai_model: str = "gpt-4o-mini"

    tick_interval_seconds: float = 1.0
    lookback_window: int = 60
    signal_threshold: float = 0.55

    market_data_provider: str = "twelvedata"
    market_symbol: str = "EUR/USD"
    market_interval: str = "1min"
    market_outputsize: int = 300
    twelve_data_api_key: str = ""
    alpha_vantage_api_key: str = ""

    anchor_ws_base_url: str = "wss://stream.binance.com:9443/ws"
    anchor_symbol: str = "btcusdt"
    median_filter_window: int = 5
    max_slippage_bps: float = 3.0
    sentiment_veto_threshold: float = -0.35
    require_confluence: bool = True
    simulated_broker_offset_bps: float = 1.2
    simulated_broker_noise_bps: float = 0.7

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


settings = Settings()

