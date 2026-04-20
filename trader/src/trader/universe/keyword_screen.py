from __future__ import annotations

import re

import pandas as pd

from trader.universe.registry import UniverseResult, register
from trader.universe.sec_tickers import fetch_company_tickers_json


def _asof() -> pd.Timestamp:
    return pd.Timestamp.utcnow().normalize()


def _normalize_stooq_symbol(sym: str) -> str:
    return sym.replace(".", "-")


def _screen_by_title_keywords(
    keywords: list[str],
    limit: int = 800,
    source: str = "sec_title_keyword",
) -> pd.DataFrame:
    df = fetch_company_tickers_json()
    if df.empty:
        return pd.DataFrame(columns=["symbol", "stooq_symbol", "name", "source"])

    pat = re.compile("|".join([re.escape(k.upper()) for k in keywords]))
    df["title_u"] = df["title"].astype(str).str.upper()
    out = df[df["title_u"].str.contains(pat, na=False)].copy()

    out.rename(columns={"ticker": "symbol", "title": "name"}, inplace=True)
    out["stooq_symbol"] = out["symbol"].map(_normalize_stooq_symbol)
    out["source"] = source

    out = out[["symbol", "stooq_symbol", "name", "source"]].drop_duplicates().head(int(limit))
    return out


@register("screen_ai_robotics")
def _ai_robotics() -> UniverseResult:
    df = _screen_by_title_keywords(
        keywords=["ROBOT", "ROBOTICS", "AI", "ARTIFICIAL", "AUTONOM", "MACHINE LEARNING"],
        limit=800,
        source="sec_title_keyword:ai_robotics",
    )
    return UniverseResult(name="screen_ai_robotics", asof_date=_asof(), df=df)


@register("screen_biotech_genetics")
def _bio() -> UniverseResult:
    df = _screen_by_title_keywords(
        keywords=["BIO", "BIOTECH", "PHARMA", "THERAPEUT", "GENE", "GENOM", "ONCO"],
        limit=800,
        source="sec_title_keyword:biotech_genetics",
    )
    return UniverseResult(name="screen_biotech_genetics", asof_date=_asof(), df=df)


@register("screen_defense")
def _defense() -> UniverseResult:
    df = _screen_by_title_keywords(
        keywords=["DEFENSE", "AEROSPACE", "NAVAL", "ARMOR", "TACTICAL"],
        limit=800,
        source="sec_title_keyword:defense",
    )
    return UniverseResult(name="screen_defense", asof_date=_asof(), df=df)


@register("screen_ev_battery")
def _ev_batt() -> UniverseResult:
    df = _screen_by_title_keywords(
        keywords=["EV", "ELECTRIC", "BATTERY", "LITHIUM", "CHARG", "SOLID STATE"],
        limit=800,
        source="sec_title_keyword:ev_battery",
    )
    return UniverseResult(name="screen_ev_battery", asof_date=_asof(), df=df)
