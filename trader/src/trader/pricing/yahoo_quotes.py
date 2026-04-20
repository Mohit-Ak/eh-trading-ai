from __future__ import annotations

import datetime as dt

import pandas as pd


def get_yahoo_quote(symbol: str) -> dict:
    """Best-effort real-time-ish quote via yfinance.

    Returns dict with:
      - symbol
      - price (float|None)
      - ts (pandas.Timestamp|None)  (UTC)
      - source ("yahoo")

    Note: yfinance quotes can be delayed/inconsistent. We treat this as best-effort for live entry.
    """

    import yfinance as yf

    sym = symbol.upper().strip()
    tk = yf.Ticker(sym)

    price = None
    tsec = None
    try:
        info = tk.info or {}
        price = info.get("regularMarketPrice")
        tsec = info.get("regularMarketTime")
    except Exception:  # noqa: BLE001
        info = {}

    ts = None
    if tsec:
        try:
            ts = pd.to_datetime(dt.datetime.utcfromtimestamp(int(tsec)), utc=True)
        except Exception:  # noqa: BLE001
            ts = None

    return {
        "symbol": sym,
        "price": float(price) if price is not None else None,
        "ts": ts,
        "source": "yahoo",
    }
