from __future__ import annotations

from io import StringIO
import httpx
import pandas as pd
from rich import print

from trader.utils.storage import db


import re


def _stooq_url(symbol: str) -> str:
    """Build a Stooq daily CSV URL.

    Notes:
    - Stooq expects lowercase.
    - Most US equities use the `.us` suffix (e.g., aapl.us, brk-b.us).
    - Some tickers include `-` or `.` (class shares). We normalize `.` -> `-` for Stooq.
    """

    sym = symbol.strip().lower()

    # If user already provided a market suffix like .us/.uk/etc, keep it.
    # Only normalize dots in the *base* symbol (e.g., BRK.B -> brk-b.us), not the suffix.
    m = re.search(r"(\.[a-z]{2,4})$", sym)
    if m:
        suffix = m.group(1)
        base = sym[: -len(suffix)]
        base = base.replace(".", "-")
        sym = f"{base}{suffix}"
    else:
        sym = sym.replace(".", "-")
        sym = f"{sym}.us"

    return f"https://stooq.com/q/d/l/?s={sym}&i=d"


def ingest_stooq_daily(symbol: str, stooq_symbol: str | None = None) -> int:
    """Ingest daily bars from Stooq.

    Args:
        symbol: canonical ticker stored in DB (e.g., "BRK.B")
        stooq_symbol: optional Stooq-normalized ticker for fetching (e.g., "BRK-B")
    """

    url = _stooq_url(stooq_symbol or symbol)
    print(f"Downloading: {url}")

    r = httpx.get(url, timeout=30)
    r.raise_for_status()

    df = pd.read_csv(StringIO(r.text))
    if df.empty:
        print(f"[yellow]No data returned for {symbol}[/yellow]")
        return 0

    df.rename(
        columns={
            "Date": "ts",
            "Open": "open",
            "High": "high",
            "Low": "low",
            "Close": "close",
            "Volume": "volume",
        },
        inplace=True,
    )
    df["ts"] = pd.to_datetime(df["ts"], utc=True)
    df["symbol"] = symbol.upper()
    df["source"] = "stooq"

    con = db()
    # Upsert-ish: insert or ignore duplicates via primary key
    con.register("_df", df)
    con.execute(
        """
        insert into bars select ts, symbol, open, high, low, close, volume, source from _df
        on conflict do nothing
        """
    )
    n = len(df)
    print(f"[green]Ingested {n} rows for {symbol}[/green]")
    return n
