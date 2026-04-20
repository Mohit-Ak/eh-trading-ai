from __future__ import annotations

import datetime as dt
import time
from dataclasses import dataclass
from io import StringIO

import httpx
import orjson
import pandas as pd
from rich import print

from trader.utils.storage import db


SEC_ARCHIVES = "https://www.sec.gov/Archives"


@dataclass(frozen=True)
class EdgarIndexRow:
    cik: str
    company_name: str
    form: str
    filing_date: dt.date
    filename: str


def _sec_headers(user_agent: str | None = None) -> dict[str, str]:
    # SEC requires a descriptive UA with contact.
    ua = user_agent or "eh-trader research (contact: unknown@example.com)"
    return {
        "User-Agent": ua,
        "Accept-Encoding": "gzip, deflate, br",
        "Accept": "text/plain, text/html, */*",
    }


def fetch_master_index(year: int, qtr: int, user_agent: str | None = None) -> pd.DataFrame:
    """Download and parse EDGAR master.idx for a given year/quarter."""

    url = f"{SEC_ARCHIVES}/edgar/full-index/{int(year)}/QTR{int(qtr)}/master.idx"
    print(f"Downloading EDGAR index: {url}")

    r = httpx.get(url, headers=_sec_headers(user_agent), timeout=60)
    r.raise_for_status()

    text = r.text

    # Find header separator (line starting with dashes)
    lines = text.splitlines()
    start = 0
    for i, line in enumerate(lines):
        if line.startswith("-----"):
            start = i + 1
            break

    body = "\n".join(lines[start:])
    df = pd.read_csv(
        StringIO(body),
        sep="|",
        header=None,
        names=["cik", "company_name", "form", "filing_date", "filename"],
        dtype={"cik": str, "company_name": str, "form": str, "filename": str},
    )

    df["filing_date"] = pd.to_datetime(df["filing_date"]).dt.date
    df["cik"] = df["cik"].astype(str).str.zfill(10)
    return df


def ingest_edgar_filings(
    year: int,
    qtr: int,
    forms: list[str] | None = None,
    limit: int = 50,
    user_agent: str | None = None,
    sleep_s: float = 0.2,
    max_body_chars: int = 200_000,
) -> int:
    """Fetch a quarter index and ingest a sample of filing texts into text_events.

    Storage:
      - symbol: CIK##########
      - source: sec_edgar
      - url: full SEC Archives URL
      - title: "FORM - Company Name"
      - body: raw filing text (truncated)
      - raw_json: metadata (cik, form, filing_date, filename)

    This is intentionally a starter ingestion path (research-only).
    """

    df = fetch_master_index(year=year, qtr=qtr, user_agent=user_agent)

    if forms:
        wanted = {f.strip().upper() for f in forms}
        df = df[df["form"].str.upper().isin(wanted)]

    if df.empty:
        print("[yellow]No matching filings found[/yellow]")
        return 0

    df = df.sort_values(["filing_date"], ascending=False).head(int(limit))

    con = db()
    n_ingested = 0

    for _, r in df.iterrows():
        cik = str(r["cik"]).zfill(10)
        form = str(r["form"]).upper()
        filing_date = r["filing_date"]
        filename = str(r["filename"])

        symbol = f"CIK{cik}"
        url = f"{SEC_ARCHIVES}/{filename}"
        title = f"{form} - {r['company_name']}"

        # polite rate limiting
        time.sleep(float(sleep_s))

        try:
            resp = httpx.get(url, headers=_sec_headers(user_agent), timeout=60)
            resp.raise_for_status()
            body = resp.text
        except Exception as e:  # noqa: BLE001
            print(f"[red]Failed fetch {url}: {e}[/red]")
            continue

        if len(body) > max_body_chars:
            body = body[:max_body_chars] + "\n\n[TRUNCATED]"

        meta = {
            "cik": cik,
            "form": form,
            "filing_date": str(filing_date),
            "filename": filename,
            "url": url,
            "company_name": r["company_name"],
            "year": int(year),
            "qtr": int(qtr),
        }

        created_ts = pd.to_datetime(filing_date)

        con.execute(
            """
            insert into text_events (ts, symbol, source, url, title, body, raw_json)
            values (?, ?, ?, ?, ?, ?, ?)
            on conflict do nothing
            """,
            [
                created_ts,
                symbol,
                "sec_edgar",
                url,
                title,
                body,
                orjson.dumps(meta).decode("utf-8"),
            ],
        )
        n_ingested += 1

    print(f"[green]EDGAR ingested:[/green] {n_ingested} filings (year={year} qtr={qtr})")
    return n_ingested
