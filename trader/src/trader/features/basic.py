from __future__ import annotations

import pandas as pd

from trader.utils.storage import db


def build_basic_features(symbol: str) -> pd.DataFrame:
    con = db()
    q = """
      select ts, close
      from bars
      where symbol = ? and source = 'stooq'
      order by ts
    """
    df = con.execute(q, [symbol.upper()]).df()
    if df.empty:
        raise RuntimeError(f"No bars for {symbol}. Run: eh-trader ingest-prices-demo --symbol {symbol}")

    df["ret_1d"] = df["close"].pct_change()
    df["vol_20d"] = df["ret_1d"].rolling(20).std() * (252 ** 0.5)
    df["mom_20d"] = df["close"].pct_change(20)
    return df
