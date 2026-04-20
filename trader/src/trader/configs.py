from __future__ import annotations

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Central config.

    Keep secrets out of the repo by using environment variables or a local `.env`.
    """

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8")

    data_dir: str = "data"
    duckdb_path: str = "data/eh_trader.duckdb"

    # Universe + frequency
    universe: str = "sp500"  # or 'nasdaq100', 'custom'
    bar_interval: str = "1d"  # start with 1d; add 1m later

    # Backtest assumptions
    commission_bps: float = 1.0
    slippage_bps: float = 2.0

    # SEC EDGAR requires a real User-Agent with contact info.
    sec_user_agent: str | None = None

    # Optional API keys
    openai_api_key: str | None = None
    alpaca_key_id: str | None = None
    alpaca_secret_key: str | None = None


settings = Settings()
