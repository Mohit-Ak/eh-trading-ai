from __future__ import annotations

import numpy as np

from trader.scan import scan_latest


def test_scan_latest_return_schema(monkeypatch, temp_duckdb_path, con):
    # Minimal features table for 2 symbols over 2 days.
    con.execute(
        """
        create table features_daily (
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
          y_5d_up tinyint
        );
        """
    )

    rows = [
        # day 1 (train labels known)
        ("2026-01-01", "AAA", 10.0, 0.0, 0.1, 0.2, 0.3, 1.0, 1.0, 50.0, 0.01, 1),
        ("2026-01-01", "BBB", 20.0, 0.0, -0.1, -0.2, 0.4, 1.0, 1.0, 40.0, -0.01, 0),
        # day 2 (latest/test)
        ("2026-01-02", "AAA", 11.0, 0.1, 0.2, 0.2, 0.3, 1.0, 1.0, 55.0, None, None),
        ("2026-01-02", "BBB", 19.0, -0.05, -0.2, -0.2, 0.4, 1.0, 1.0, 35.0, None, None),
    ]
    con.executemany(
        """
        insert into features_daily values (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        rows,
    )

    # Avoid any sklearn dependency by stubbing the model output.
    def _fake_fit_predict(*, train, test, ycol, spec):
        assert ycol == "y_5d_up"
        assert len(test) == 2
        return np.array([0.9, 0.2])

    monkeypatch.setattr("trader.scan.fit_predict_proba_up", _fake_fit_predict)

    res = scan_latest(
        universe="u1",
        universe_symbols=["AAA", "BBB"],
        horizon_days=5,
        top_n=2,
        model="logreg",
        calibration="none",
        min_confidence=0.0,
        long_short=True,
        persist=False,
    )

    assert set(res.keys()) == {"run_id", "universe", "asof_date", "scanned", "top"}
    assert res["run_id"] is None
    assert res["universe"] == "u1"
    assert res["scanned"] == 2

    top = res["top"]
    assert isinstance(top, list)
    assert top and all("symbol" in r for r in top)

    # Ensure each row has the documented fields.
    for r in top:
        assert set(r.keys()) >= {"symbol", "direction", "confidence", "proba_up", "horizon_days"}
        assert r["direction"] in {"UP", "DOWN"}
        assert 0.0 <= float(r["proba_up"]) <= 1.0
        assert 0.5 <= float(r["confidence"]) <= 1.0
        assert int(r["horizon_days"]) == 5
