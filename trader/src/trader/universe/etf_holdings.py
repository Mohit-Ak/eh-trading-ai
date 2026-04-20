from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import httpx
import pandas as pd
from rich import print


def _cache_dir() -> Path:
    d = Path("data") / "universe_cache"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _download(url: str, cache_name: str, user_agent: str = "eh-trader research") -> str:
    cache_path = _cache_dir() / cache_name
    if cache_path.exists() and cache_path.stat().st_size > 0:
        return cache_path.read_text(encoding="utf-8", errors="ignore")

    time.sleep(0.2)
    r = httpx.get(url, headers={"User-Agent": user_agent}, timeout=60, follow_redirects=True)
    r.raise_for_status()
    text = r.text
    cache_path.write_text(text, encoding="utf-8")
    return text


def _normalize_symbol(sym: str) -> str:
    sym = sym.strip().upper()
    # remove exchange suffixes sometimes used in holdings files
    sym = sym.replace(".US", "").replace(" US", "")
    return sym


def _normalize_stooq_symbol(sym: str) -> str:
    return sym.replace(".", "-")


@dataclass(frozen=True)
class HoldingsSource:
    name: str
    url: str
    format: str  # 'csv'
    ticker_col: str
    cache_name: str


def load_holdings_csv(src: HoldingsSource) -> pd.DataFrame:
    """Best-effort loader for issuer-provided holdings CSV files.

    This is intentionally defensive: providers change formats.
    """

    try:
        text = _download(src.url, src.cache_name)
    except Exception as e:  # noqa: BLE001
        print(f"[yellow]Holdings fetch failed for {src.name}: {e}[/yellow]")
        return pd.DataFrame(columns=["symbol", "stooq_symbol", "source"]) 

    try:
        df = pd.read_csv(pd.io.common.StringIO(text))
    except Exception as e:  # noqa: BLE001
        print(f"[yellow]Holdings parse failed for {src.name}: {e}[/yellow]")
        return pd.DataFrame(columns=["symbol", "stooq_symbol", "source"]) 

    if src.ticker_col not in df.columns:
        # Try common alternatives
        for alt in ["Ticker", "ticker", "Symbol", "symbol"]:
            if alt in df.columns:
                src = HoldingsSource(
                    name=src.name,
                    url=src.url,
                    format=src.format,
                    ticker_col=alt,
                    cache_name=src.cache_name,
                )
                break

    if src.ticker_col not in df.columns:
        return pd.DataFrame(columns=["symbol", "stooq_symbol", "source"]) 

    syms = (
        df[src.ticker_col]
        .astype(str)
        .map(_normalize_symbol)
        .dropna()
        .unique()
        .tolist()
    )

    out = pd.DataFrame({"symbol": syms})
    out = out[out["symbol"].str.match(r"^[A-Z0-9.\-]{1,10}$")]
    out["stooq_symbol"] = out["symbol"].map(_normalize_stooq_symbol)
    out["source"] = f"etf:{src.name}"
    return out


# Known holdings endpoints (may change). These are best-effort and cached.
# Users can refresh by deleting data/universe_cache/*
SOURCES: dict[str, list[HoldingsSource]] = {
    # ARK provides daily CSV holdings.
    "arkg": [
        HoldingsSource(
            name="arkg",
            url="https://www.ark-funds.com/wp-content/fundsiteliterature/csv/ARK_GENOMIC_REVOLUTION_ETF_ARKG_HOLDINGS.csv",
            format="csv",
            ticker_col="ticker",
            cache_name="arkg_holdings.csv",
        )
    ],
    # Global X robotics & AI
    "botz": [
        HoldingsSource(
            name="botz",
            url="https://www.globalxetfs.com/funds/botz/?download_full_holdings=1",
            format="csv",
            ticker_col="Ticker",
            cache_name="botz_holdings.csv",
        )
    ],
    # Global X autonomous & EV
    "driv": [
        HoldingsSource(
            name="driv",
            url="https://www.globalxetfs.com/funds/driv/?download_full_holdings=1",
            format="csv",
            ticker_col="Ticker",
            cache_name="driv_holdings.csv",
        )
    ],
    # Global X lithium & battery tech
    "lit": [
        HoldingsSource(
            name="lit",
            url="https://www.globalxetfs.com/funds/lit/?download_full_holdings=1",
            format="csv",
            ticker_col="Ticker",
            cache_name="lit_holdings.csv",
        )
    ],
}


def load_etf_universe(etf_key: str) -> pd.DataFrame:
    key = etf_key.lower().strip()
    if key not in SOURCES:
        raise KeyError(f"Unknown ETF key '{etf_key}'. Known: {', '.join(sorted(SOURCES.keys()))}")

    frames = [load_holdings_csv(src) for src in SOURCES[key]]
    if not frames:
        return pd.DataFrame(columns=["symbol", "stooq_symbol", "source"]) 

    df = pd.concat(frames, ignore_index=True)
    df = df.drop_duplicates(subset=["symbol"]).reset_index(drop=True)
    return df
