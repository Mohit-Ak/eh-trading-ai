from __future__ import annotations

import datetime as dt

import pandas as pd

from trader.utils.storage import db
from trader.universe.registry import UniverseResult, register
from trader.universe.sec_tickers import fetch_company_tickers_json


def _normalize_stooq_symbol(symbol: str) -> str:
    # Stooq expects BRK-B style for dot tickers.
    return symbol.replace(".", "-")


def _ensure_edgar_rows_exist() -> None:
    con = db()
    # If no EDGAR rows, universe would be empty.
    n = con.execute("select count(*) from text_events where source='sec_edgar'").fetchone()[0]
    if n == 0:
        raise RuntimeError(
            "No EDGAR filings ingested yet. Run `eh-trader ingest-edgar ...` first to seed text_events."
        )


def load_edgar_recent_universe(
    forms: list[str] | None = None,
    days: int = 365,
    limit: int = 2000,
) -> pd.DataFrame:
    """Build a ticker universe from recently ingested EDGAR filings.

    NOTE: Uses SEC company_tickers.json for CIK→ticker mapping (current, not point-in-time).
    Good enough to start testing the pipeline; we will improve to point-in-time mapping later.
    """

    forms = forms or ["10-K", "10-Q", "8-K"]

    _ensure_edgar_rows_exist()
    con = db()

    # text_events.symbol is CIK##########
    cutoff = dt.datetime.utcnow().date() - dt.timedelta(days=int(days))
    q = """
      select distinct symbol
      from text_events
      where source='sec_edgar'
        and ts >= ?
    """
    ciks = [r[0] for r in con.execute(q, [cutoff]).fetchall()]
    if not ciks:
        return pd.DataFrame(columns=["symbol", "stooq_symbol", "source"])

    # Map CIK -> ticker via SEC json
    # NOTE: SEC json already contains a "ticker" column. We create a *separate* cik_symbol
    # column to avoid colliding with the final equity ticker "symbol" column.
    sec_map = fetch_company_tickers_json()
    sec_map["cik_symbol"] = "CIK" + sec_map["cik"]

    df = sec_map[sec_map["cik_symbol"].isin(ciks)].copy()
    if df.empty:
        return pd.DataFrame(columns=["symbol", "stooq_symbol", "source"])

    # Final universe uses equity ticker in "symbol"
    df.rename(columns={"ticker": "symbol"}, inplace=True)
    df["stooq_symbol"] = df["symbol"].astype(str).map(_normalize_stooq_symbol)
    df["source"] = "sec_edgar_recent"

    df = df[["symbol", "stooq_symbol", "source"]].drop_duplicates().head(int(limit))
    return df


@register("edgar_recent")
def _loader() -> UniverseResult:
    df = load_edgar_recent_universe()
    asof = pd.Timestamp.utcnow().normalize()
    return UniverseResult(name="edgar_recent", asof_date=asof, df=df)


@register("edgar_recent_8k")
def _loader_8k() -> UniverseResult:
    df = load_edgar_recent_universe(forms=["8-K"], days=365, limit=2000)
    asof = pd.Timestamp.utcnow().normalize()
    return UniverseResult(name="edgar_recent_8k", asof_date=asof, df=df)


@register("edgar_recent_10q10k")
def _loader_10q10k() -> UniverseResult:
    df = load_edgar_recent_universe(forms=["10-Q", "10-K"], days=730, limit=2000)
    asof = pd.Timestamp.utcnow().normalize()
    return UniverseResult(name="edgar_recent_10q10k", asof_date=asof, df=df)
