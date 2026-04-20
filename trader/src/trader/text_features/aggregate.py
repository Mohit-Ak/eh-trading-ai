from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd
from rich import print

from trader.utils.storage import db


def _polarity_to_score(p: str) -> float:
    p = (p or "").lower().strip()
    if p in {"pos", "positive"}:
        return 1.0
    if p in {"neg", "negative"}:
        return -1.0
    if p in {"neutral"}:
        return 0.0
    return 0.0


def build_text_feature_aggregates(
    symbols: list[str] | None = None,
    windows_days: list[int] | None = None,
    include_global: bool = True,
    asof_date: str | None = None,
) -> int:
    """Aggregate text_features into daily windows per symbol.

    Produces one row per (date, symbol, window_days).

    Leakage policy:
      - uses event_ts <= end of day (UTC) for the date.
      - we will refine to market calendars later.
    """

    con = db()
    windows_days = windows_days or [1, 3, 7, 20]

    syms = [s.upper() for s in (symbols or [])]
    if include_global:
        syms = list(set(syms + ["__GLOBAL__"])) if syms else ["__GLOBAL__"]

    # Determine date range from features_daily if present, else from text_features.
    if asof_date is None:
        row = con.execute("select max(ts) from features_daily").fetchone()
        max_ts = row[0]
        if max_ts is None:
            row = con.execute("select max(event_ts) from text_features").fetchone()
            max_ts = row[0]
        if max_ts is None:
            print("[yellow]No data to aggregate[/yellow]")
            return 0
        asof_date = pd.to_datetime(max_ts).date().isoformat()

    end_day = pd.to_datetime(asof_date).normalize() + pd.Timedelta(days=1) - pd.Timedelta(microseconds=1)

    # Pull relevant features up to end_day; optionally filter symbols list
    if syms and syms != ["__GLOBAL__"]:
        df = con.execute(
            """
            select event_ts, symbol, polarity, importance, novelty
            from text_features
            where event_ts <= ?
              and symbol in (select unnest(?))
            """,
            [end_day, syms],
        ).df()
    else:
        df = con.execute(
            """
            select event_ts, symbol, polarity, importance, novelty
            from text_features
            where event_ts <= ?
            """,
            [end_day],
        ).df()

    if df.empty:
        print("[yellow]No text_features available for aggregation[/yellow]")
        return 0

    df["event_ts"] = pd.to_datetime(df["event_ts"], utc=True)
    df["date"] = df["event_ts"].dt.date
    df["sent"] = df["polarity"].map(_polarity_to_score).astype(float)
    df["importance"] = df["importance"].astype(float).fillna(0.0)
    df["novelty"] = df["novelty"].astype(float).fillna(np.nan)

    created_at = pd.to_datetime(dt.datetime.utcnow(), utc=True)

    rows = []
    # For each date in range, compute trailing windows
    dates = sorted(df["date"].unique())
    for d in dates:
        dts = pd.to_datetime(d)
        for w in windows_days:
            start = (dts - pd.Timedelta(days=int(w) - 1)).date()
            sub = df[(df["date"] >= start) & (df["date"] <= d)]
            if sub.empty:
                continue
            g = sub.groupby("symbol")
            for sym, gg in g:
                rows.append(
                    {
                        "ts": pd.to_datetime(d),
                        "symbol": sym,
                        "window_days": int(w),
                        "n_events": int(len(gg)),
                        "sentiment_mean": float(gg["sent"].mean()) if len(gg) else 0.0,
                        "sentiment_std": float(gg["sent"].std(ddof=0)) if len(gg) > 1 else 0.0,
                        "importance_sum": float(gg["importance"].sum()),
                        "novelty_max": float(gg["novelty"].max()) if gg["novelty"].notna().any() else None,
                        "created_at": created_at,
                    }
                )

    if not rows:
        return 0

    out = pd.DataFrame(rows)
    con.register("_tfa", out)
    con.execute(
        """
        insert into text_features_agg_daily
        select * from _tfa
        on conflict (ts, symbol, window_days) do update set
          n_events = excluded.n_events,
          sentiment_mean = excluded.sentiment_mean,
          sentiment_std = excluded.sentiment_std,
          importance_sum = excluded.importance_sum,
          novelty_max = excluded.novelty_max,
          created_at = excluded.created_at
        """
    )

    print(f"[green]Upserted[/green] {len(out)} text_features_agg_daily rows")
    return int(len(out))
