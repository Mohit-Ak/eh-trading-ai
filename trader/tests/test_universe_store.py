from __future__ import annotations

import pandas as pd

from trader.universe.store import get_loaded_universes, get_universe_symbols, upsert_universe


def test_upsert_universe_handles_empty_df(temp_duckdb_path):
    # Empty DF with no columns should not crash.
    df = pd.DataFrame()
    n = upsert_universe("empty_universe", df)
    assert n == 0

    # Nothing should be loaded.
    assert get_universe_symbols("empty_universe") == []
    assert "empty_universe" not in get_loaded_universes()


def test_upsert_universe_roundtrip_symbols(temp_duckdb_path):
    df = pd.DataFrame(
        {
            "symbol": ["AAA", "BBB"],
            "stooq_symbol": ["aaa.us", "bbb.us"],
        }
    )
    n = upsert_universe("u1", df, asof_date=pd.Timestamp("2026-01-01"))
    assert n == 2
    assert get_universe_symbols("u1") == ["AAA", "BBB"]
    assert "u1" in get_loaded_universes()
