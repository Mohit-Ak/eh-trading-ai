from __future__ import annotations

import pandas as pd

from trader.universe.registry import UniverseResult, register
from trader.universe.sp500 import load_sp500_from_wikipedia


@register("sp500")
def _loader() -> UniverseResult:
    df = load_sp500_from_wikipedia()
    asof = pd.Timestamp.utcnow().normalize()
    return UniverseResult(name="sp500", asof_date=asof, df=df)
