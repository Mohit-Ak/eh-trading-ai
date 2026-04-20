from __future__ import annotations

import time

import httpx
import pandas as pd

from trader.configs import settings


SEC_TICKERS_JSON = "https://www.sec.gov/files/company_tickers.json"


def _headers() -> dict[str, str]:
    if not settings.sec_user_agent:
        raise RuntimeError("SEC_USER_AGENT missing; required for SEC requests.")
    return {"User-Agent": settings.sec_user_agent, "Accept": "application/json"}


def fetch_company_tickers_json(sleep_s: float = 0.2) -> pd.DataFrame:
    """Fetch SEC company_tickers.json and return a DataFrame with cik,ticker,title.

    This file is a convenient *current* mapping. It's not point-in-time.
    We'll still use it to connect EDGAR CIKs to tickers for initial prototyping.
    """

    time.sleep(float(sleep_s))
    r = httpx.get(SEC_TICKERS_JSON, headers=_headers(), timeout=60)
    r.raise_for_status()
    obj = r.json()

    rows = []
    for _, v in obj.items():
        cik = str(v.get("cik_str", "")).zfill(10)
        ticker = (v.get("ticker") or "").upper().strip()
        title = (v.get("title") or "").strip()
        if cik and ticker:
            rows.append({"cik": cik, "ticker": ticker, "title": title})

    return pd.DataFrame(rows)
