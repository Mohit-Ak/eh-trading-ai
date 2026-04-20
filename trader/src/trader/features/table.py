from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd
from rich import print
from tqdm import tqdm

from trader.utils.storage import db


def _rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    up = delta.clip(lower=0)
    down = (-delta).clip(lower=0)
    # Wilder's smoothing approximated by EMA
    roll_up = up.ewm(alpha=1 / period, adjust=False).mean()
    roll_down = down.ewm(alpha=1 / period, adjust=False).mean()
    rs = roll_up / roll_down.replace(0, np.nan)
    rsi = 100 - (100 / (1 + rs))
    return rsi


def build_feature_rows_for_symbol(
    symbol: str,
    horizons: tuple[int, ...] = (5, 20),
    source: str = "stooq",
) -> pd.DataFrame:
    """Compute a basic daily feature set + forward-return labels for one symbol."""

    con = db()
    df = con.execute(
        """
        select ts, close
        from bars
        where symbol = ? and source = ?
        order by ts
        """,
        [symbol.upper(), source],
    ).df()

    if df.empty or len(df) < 80:
        return pd.DataFrame()

    df["ret_1d"] = df["close"].pct_change()
    df["mom_5d"] = df["close"].pct_change(5)
    df["mom_20d"] = df["close"].pct_change(20)
    df["vol_20d"] = df["ret_1d"].rolling(20).std() * np.sqrt(252)

    sma20 = df["close"].rolling(20).mean()
    sma50 = df["close"].rolling(50).mean()
    df["sma20_rel"] = (df["close"] / sma20) - 1.0
    df["sma50_rel"] = (df["close"] / sma50) - 1.0
    df["rsi14"] = _rsi(df["close"], 14)

    for h in horizons:
        df[f"fwd_ret_{h}d"] = df["close"].shift(-h) / df["close"] - 1.0
        df[f"y_{h}d_up"] = (df[f"fwd_ret_{h}d"] > 0).astype("int8")

    df["symbol"] = symbol.upper()
    df["computed_at"] = pd.to_datetime(dt.datetime.utcnow(), utc=True)

    # Keep ts/symbol keys first
    base_cols = [
        "ts",
        "symbol",
        "close",
        "ret_1d",
        "mom_5d",
        "mom_20d",
        "vol_20d",
        "sma20_rel",
        "sma50_rel",
        "rsi14",
    ]
    label_cols: list[str] = []
    for h in horizons:
        label_cols += [f"fwd_ret_{h}d", f"y_{h}d_up"]

    cols = base_cols + label_cols + ["computed_at"]
    return df[cols]


def ensure_features_table(horizons: tuple[int, ...] = (5, 20)) -> None:
    con = db()
    # fixed schema for the default horizons
    con.execute(
        """
        create table if not exists features_daily (
          ts timestamp,
          symbol varchar,
          close double,
          ret_1d double,
          mom_5d double,
          mom_20d double,
          vol_20d double,
          sma20_rel double,
          sma50_rel double,
          rsi14 double,
          fwd_ret_5d double,
          y_5d_up tinyint,
          fwd_ret_20d double,
          y_20d_up tinyint,
          computed_at timestamp,
          primary key (ts, symbol)
        );
        """
    )


def write_features_for_symbols(
    symbols: list[str],
    horizons: tuple[int, ...] = (5, 20),
    source: str = "yahoo",
) -> int:
    """Compute and store features for many symbols.

    Returns count of rows inserted (best-effort; duplicates ignored).
    """

    ensure_features_table(horizons=horizons)
    con = db()

    inserted_total = 0
    for sym in tqdm(symbols, desc=f"features[{source}]"):
        df = build_feature_rows_for_symbol(sym, horizons=horizons, source=source)
        if df.empty:
            continue

        # DuckDB doesn't provide inserted-rowcount for ON CONFLICT easily, so count new keys first.
        existing = con.execute(
            "select count(*) as n from features_daily where symbol = ?", [sym.upper()]
        ).fetchone()[0]

        con.register("_f", df)
        con.execute(
            """
            insert into features_daily
            select * from _f
            on conflict do nothing
            """
        )

        now_existing = con.execute(
            "select count(*) as n from features_daily where symbol = ?", [sym.upper()]
        ).fetchone()[0]
        inserted_total += max(0, now_existing - existing)

    print(f"[green]Features inserted: {inserted_total}[/green]")
    return inserted_total
