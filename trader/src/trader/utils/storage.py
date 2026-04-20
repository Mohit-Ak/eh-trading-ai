from __future__ import annotations

import duckdb
from pathlib import Path

from trader.configs import settings


def db() -> duckdb.DuckDBPyConnection:
    Path(settings.duckdb_path).parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(settings.duckdb_path)
    return con
