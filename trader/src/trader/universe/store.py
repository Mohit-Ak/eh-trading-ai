from __future__ import annotations

import pandas as pd
from rich import print

from trader.utils.storage import db


def ensure_universe_tables() -> None:
    con = db()
    con.execute(
        """
        create table if not exists universe_members (
          universe varchar,
          symbol varchar,
          stooq_symbol varchar,
          name varchar,
          sector varchar,
          sub_industry varchar,
          source varchar,
          asof_date date,
          primary key (universe, symbol)
        );
        """
    )


def upsert_universe(universe: str, df: pd.DataFrame, asof_date: pd.Timestamp | None = None) -> int:
    """Upsert (universe, symbol) rows.

    Notes:
      - Universes may be empty (0 members) or may not provide optional metadata.
      - If df doesn't include `asof_date`, the provided `asof_date` (or today UTC) is used.
    """

    ensure_universe_tables()
    con = db()

    df2 = df.copy()

    # Ensure required columns exist (even for empty universes)
    for col in ["symbol", "stooq_symbol"]:
        if col not in df2.columns:
            df2[col] = pd.Series(dtype="object")

    df2["universe"] = universe

    # Ensure optional columns exist for universes that don't provide metadata
    for col in ["name", "sector", "sub_industry"]:
        if col not in df2.columns:
            df2[col] = None
    if "source" not in df2.columns:
        df2["source"] = None

    # Normalize dtypes
    if "asof_date" not in df2.columns or df2["asof_date"].isna().all():
        ad = asof_date or pd.Timestamp.now(tz="UTC").normalize()
        df2["asof_date"] = ad
    df2["asof_date"] = pd.to_datetime(df2["asof_date"]).dt.date

    if df2.empty:
        print(f"[yellow]Universe '{universe}' returned 0 symbols (nothing to upsert).[/yellow]")
        return 0

    con.register("_u", df2)
    con.execute(
        """
        insert into universe_members
        select universe, symbol, stooq_symbol, name, sector, sub_industry, source, asof_date
        from _u
        on conflict (universe, symbol) do update set
          stooq_symbol = excluded.stooq_symbol,
          name = excluded.name,
          sector = excluded.sector,
          sub_industry = excluded.sub_industry,
          source = excluded.source,
          asof_date = excluded.asof_date
        """
    )

    n = len(df2)
    print(f"[green]Universe '{universe}' upserted: {n} symbols[/green]")
    return n


def get_loaded_universes() -> list[str]:
    """Universes that have been loaded into DuckDB (i.e., have members)."""

    ensure_universe_tables()
    con = db()
    rows = con.execute(
        """select distinct universe from universe_members order by universe"""
    ).fetchall()
    return [r[0] for r in rows]


def universe_has_members(universe: str) -> bool:
    ensure_universe_tables()
    con = db()
    row = con.execute(
        """select 1 from universe_members where universe = ? limit 1""",
        [universe],
    ).fetchone()
    return row is not None


def universe_has_features(universe: str) -> bool:
    """Return True if there is at least one feature row for any member symbol.

    If the features table doesn't exist yet, returns False.
    """

    ensure_universe_tables()
    con = db()
    try:
        row = con.execute(
            """
            select 1
            from features_daily
            where symbol in (select symbol from universe_members where universe = ?)
            limit 1
            """,
            [universe],
        ).fetchone()
    except Exception:  # noqa: BLE001
        return False
    return row is not None


def get_universe_symbols(universe: str) -> list[str]:
    con = db()
    rows = con.execute(
        """select symbol from universe_members where universe = ? order by symbol""",
        [universe],
    ).fetchall()
    return [r[0] for r in rows]


def get_universe_stooq_symbols(universe: str) -> list[tuple[str, str]]:
    """Return (symbol, stooq_symbol) pairs."""
    con = db()
    rows = con.execute(
        """select symbol, stooq_symbol from universe_members where universe = ? order by symbol""",
        [universe],
    ).fetchall()
    return [(r[0], r[1]) for r in rows]
