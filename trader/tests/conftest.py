from __future__ import annotations

import duckdb
import pytest


@pytest.fixture()
def temp_duckdb_path(tmp_path, monkeypatch):
    """Isolate DuckDB per test run.

    We patch trader.configs.settings.duckdb_path (used by trader.utils.storage.db).
    """

    p = tmp_path / "test.duckdb"
    monkeypatch.setattr("trader.configs.settings.duckdb_path", str(p))
    return p


@pytest.fixture()
def con(temp_duckdb_path):
    # Ensure the file exists and return a connection for setup if needed.
    return duckdb.connect(str(temp_duckdb_path))
