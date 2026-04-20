from __future__ import annotations

import pandas as pd

from trader.universe.registry import UniverseResult, register
from trader.universe.etf_holdings import load_etf_universe


def _asof() -> pd.Timestamp:
    return pd.Timestamp.utcnow().normalize()


# Themes from ETF holdings (best-effort; cached).

@register("theme_ai_robotics")
def _ai_robotics() -> UniverseResult:
    # BOTZ = robotics & AI
    df = load_etf_universe("botz")
    return UniverseResult(name="theme_ai_robotics", asof_date=_asof(), df=df)


@register("theme_ev")
def _ev() -> UniverseResult:
    # DRIV = autonomous & EV
    df = load_etf_universe("driv")
    return UniverseResult(name="theme_ev", asof_date=_asof(), df=df)


@register("theme_battery")
def _battery() -> UniverseResult:
    # LIT = lithium & battery tech
    df = load_etf_universe("lit")
    return UniverseResult(name="theme_battery", asof_date=_asof(), df=df)


@register("theme_genomics")
def _genomics() -> UniverseResult:
    # ARKG = genomics
    df = load_etf_universe("arkg")
    return UniverseResult(name="theme_genomics", asof_date=_asof(), df=df)
