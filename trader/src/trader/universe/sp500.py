from __future__ import annotations

import datetime as dt

import httpx
import pandas as pd
from bs4 import BeautifulSoup
from rich import print



WIKI_SP500_URL = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"


def load_sp500_from_wikipedia(asof: dt.date | None = None) -> pd.DataFrame:
    """Load current S&P 500 constituents from Wikipedia.

    Uses BeautifulSoup instead of `pandas.read_html()` to avoid requiring `lxml`.

    Returns columns:
      - symbol (canonical/"standard" ticker; class shares keep '.' e.g. BRK.B)
      - stooq_symbol (normalized for Stooq; '.' -> '-')
      - name
      - sector
      - sub_industry
      - source
      - asof_date
    """

    asof = asof or dt.date.today()

    r = httpx.get(
        WIKI_SP500_URL,
        timeout=30,
        headers={
            "User-Agent": "eh-trader/0.1 (+https://github.com/) research bot",
            "Accept-Language": "en-US,en;q=0.9",
        },
    )
    r.raise_for_status()

    soup = BeautifulSoup(r.text, "html.parser")
    table = soup.find("table", {"id": "constituents"})
    if table is None:
        # fallback: first wikitable
        table = soup.find("table", {"class": "wikitable"})
    if table is None:
        raise RuntimeError("Could not find constituents table on Wikipedia")

    rows = table.find_all("tr")
    headers = [th.get_text(strip=True) for th in rows[0].find_all(["th", "td"])]
    # Expected headers include: Symbol, Security, GICS Sector, GICS Sub-Industry

    out_rows: list[dict] = []
    for tr in rows[1:]:
        cols = [td.get_text(strip=True) for td in tr.find_all(["th", "td"])]
        if len(cols) != len(headers):
            continue
        rec = dict(zip(headers, cols))
        sym = rec.get("Symbol")
        name = rec.get("Security")
        sector = rec.get("GICS Sector")
        sub_ind = rec.get("GICS Sub-Industry")
        if not sym:
            continue
        out_rows.append(
            {
                "symbol": str(sym).strip().upper(),
                "name": str(name).strip() if name is not None else None,
                "sector": str(sector).strip() if sector is not None else None,
                "sub_industry": str(sub_ind).strip() if sub_ind is not None else None,
            }
        )

    df = pd.DataFrame(out_rows)
    if df.empty:
        raise RuntimeError("Parsed 0 symbols from Wikipedia")

    df["stooq_symbol"] = df["symbol"].str.replace(".", "-", regex=False)
    df["source"] = "wikipedia"
    df["asof_date"] = pd.to_datetime(asof)

    print(f"Loaded {len(df)} S&P 500 symbols from Wikipedia")
    return df
