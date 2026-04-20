from __future__ import annotations

import pandas as pd
from rich import print

from trader.utils.storage import db


def _require_yfinance():
    try:
        import yfinance as yf  # noqa: F401

        return yf
    except Exception as e:  # noqa: BLE001
        raise RuntimeError("yfinance is required. Install with: pip install -e '.[ ]' (base deps)") from e


def ingest_yahoo_daily(symbol: str) -> int:
    """Ingest daily bars for a single symbol from Yahoo Finance via yfinance.

    Notes:
      - Uses unadjusted OHLCV (Adj Close ignored) to match our existing feature pipeline.
      - Yahoo can be rate-limited; prefer universe-level throttling/concurrency.
    """

    yf = _require_yfinance()

    ticker = symbol.upper().strip()
    print(f"Yahoo download: {ticker}")

    # yfinance returns a DataFrame indexed by date/time.
    df = yf.download(
        tickers=ticker,
        period="max",
        interval="1d",
        auto_adjust=False,
        actions=False,
        progress=False,
        threads=False,
    )

    if df is None or df.empty:
        print(f"[yellow]No data returned for {ticker} (yahoo)[/yellow]")
        return 0

    # yfinance may return MultiIndex columns: (PriceField, Ticker)
    # Flatten to plain strings like "Open", "Close", ...
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [str(c[0]).strip() for c in df.columns]

    # Normalize columns
    df = df.reset_index()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [str(c[0]).strip() for c in df.columns]

    # yfinance sometimes names the index column "Date" or leaves it as "index".
    if "Date" in df.columns:
        df.rename(columns={"Date": "ts"}, inplace=True)
    elif "Datetime" in df.columns:
        df.rename(columns={"Datetime": "ts"}, inplace=True)
    elif "ts" not in df.columns:
        # Fall back to the first column (should be the index after reset_index)
        df.rename(columns={df.columns[0]: "ts"}, inplace=True)

    rename = {
        "Open": "open",
        "High": "high",
        "Low": "low",
        "Close": "close",
        "Volume": "volume",
    }
    df.rename(columns=rename, inplace=True)

    # Drop Adj Close if present (we keep raw close)
    if "Adj Close" in df.columns:
        df.drop(columns=["Adj Close"], inplace=True)

    required = ["ts", "open", "high", "low", "close", "volume"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise RuntimeError(f"Yahoo schema missing columns: {missing} for {ticker}. Columns={list(df.columns)}")

    df["ts"] = pd.to_datetime(df["ts"], utc=True)
    df["symbol"] = ticker
    df["source"] = "yahoo"

    con = db()
    con.register("_df", df)
    con.execute(
        """
        insert into bars
        select ts, symbol, open, high, low, close, volume, source
        from _df
        on conflict do nothing
        """
    )

    n = len(df)
    print(f"[green]Ingested {n} rows for {ticker} (yahoo)[/green]")
    return n
