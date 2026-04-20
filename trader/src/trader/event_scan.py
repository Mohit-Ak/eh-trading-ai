from __future__ import annotations

import datetime as dt
import re
from dataclasses import dataclass

import pandas as pd

from trader.pricing.yahoo_quotes import get_yahoo_quote
from trader.scan import scan_latest
from trader.text_features.extract import _call_llm_extract
from trader.configs import settings
from trader.utils.storage import db


@dataclass
class EventScanResult:
    event_ts: pd.Timestamp
    source: str
    url: str
    title: str
    body: str
    tickers: list[str]
    entry_ts: pd.Timestamp
    entry_prices: dict[str, float | None]
    scan: dict


_TICKER_RE = re.compile(r"\$([A-Z]{1,6})(?:\b|\s)")
_PAREN_TICKER_RE = re.compile(r"\(([A-Z]{1,6})\)")


def _heuristic_tickers(text: str) -> list[str]:
    # Basic heuristic for fast-path (before LLM entity linking)
    cands = set()
    for m in _TICKER_RE.findall(text or ""):
        cands.add(m)
    for m in _PAREN_TICKER_RE.findall(text or ""):
        cands.add(m)
    # prune common false positives
    blacklist = {"USD", "GDP", "CPI", "PMI", "FOMC", "ECB", "BIS", "UN"}
    cands = [c for c in cands if c not in blacklist]
    return sorted(cands)


def event_scan_from_latest_text_event(
    source: str,
    horizon_days: int = 1,
    top_n: int = 5,
    model: str = "logreg",
    calibration: str = "platt",
    min_confidence: float = 0.55,
    long_short: bool = True,
    entry_mode: str = "now",
) -> dict:
    """Event-driven scan: take the latest text_event for a source, extract tickers, then scan just that micro-universe.

    entry_mode:
      - "now": attach live-ish quote price/time (best effort, Yahoo)
      - "close": use last daily close (already stored in features)
    """

    con = db()
    ev = con.execute(
        """
        select ts, source, url, title, body
        from text_events
        where source = ?
        order by ts desc
        limit 1
        """,
        [source],
    ).df()

    if ev.empty:
        raise RuntimeError(f"No text_events found for source={source}")

    r = ev.iloc[0]
    event_ts = pd.to_datetime(r["ts"], utc=True)
    title = ("" if r["title"] is None else str(r["title"])).strip()
    body = r["body"]
    if body is None or (isinstance(body, float) and pd.isna(body)):
        body = ""
    body = str(body).strip()

    text = (title + "\n\n" + body).strip()[:20000]

    tickers = _heuristic_tickers(text)

    # If we have OpenAI key, ask for tickers too (better coverage). If not, fall back.
    if settings.openai_api_key:
        try:
            j = _call_llm_extract(text=text, model="gpt-4o-mini")
            llm_tickers = [str(t.get("symbol") or "").upper().strip() for t in (j.get("tickers") or [])]
            tickers = sorted({t for t in (tickers + llm_tickers) if t})
        except Exception:  # noqa: BLE001
            pass

    # Always include GLOBAL context, but don't scan it (it's not tradable)
    scan_tickers = [t for t in tickers if t != "__GLOBAL__"]

    if not scan_tickers:
        # if nothing, run a pure-macro scan? For now: no-op result
        return {
            "event_ts": str(event_ts),
            "source": source,
            "url": r["url"],
            "title": title,
            "tickers": [],
            "note": "No tickers detected (yet). Stored as __GLOBAL__ only.",
        }

    # Entry = now: attach quotes (best effort)
    entry_ts = pd.to_datetime(dt.datetime.utcnow(), utc=True)
    entry_prices: dict[str, float | None] = {}
    if entry_mode == "now":
        for sym in scan_tickers:
            q = get_yahoo_quote(sym)
            entry_prices[sym] = q.get("price")
            if q.get("ts") is not None:
                # Use quote timestamp if provided
                entry_ts = q["ts"]
    else:
        entry_prices = {sym: None for sym in scan_tickers}

    # For now, reuse the daily scan_latest on the micro-universe.
    # This produces a daily-horizon prediction; for true intraday, we'll add intraday bars later.
    res = scan_latest(
        universe=f"event_{source}",
        universe_symbols=scan_tickers,
        horizon_days=horizon_days,
        top_n=min(top_n, len(scan_tickers)),
        model=model,
        calibration=calibration,
        min_confidence=min_confidence,
        long_short=long_short,
        persist=True,
    )

    # Attach entry prices into the output payload
    res["entry_mode"] = entry_mode
    res["entry_ts_now"] = str(entry_ts)
    res["entry_prices_now"] = entry_prices
    res["event_ts"] = str(event_ts)
    res["event_title"] = title
    res["event_url"] = r["url"]
    res["tickers_detected"] = scan_tickers

    return res
