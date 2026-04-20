from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd
from rich import print

from trader.models import ModelSpec
from trader.models.baseline import FEATURE_COLS
from trader.models.modeling import fit_predict_proba_up
from trader.policy import select_top_n
from trader.utils.storage import db


def ensure_scan_tables() -> None:
    con = db()
    con.execute(
        """
        create table if not exists scan_runs (
          run_id varchar primary key,
          universe varchar,
          horizon_days integer,
          model varchar,
          calibration varchar,
          asof_ts timestamp,
          created_at timestamp
        );

        create table if not exists scan_predictions (
          run_id varchar,
          ts timestamp,
          symbol varchar,
          horizon_days integer,
          proba_up double,
          direction varchar,
          confidence double,
          entry_ts timestamp,
          entry_close double,
          created_at timestamp,
          primary key (run_id, symbol, horizon_days)
        );
        """
    )

    con.execute("alter table scan_runs add column if not exists model varchar")
    con.execute("alter table scan_runs add column if not exists calibration varchar")
    con.execute("alter table scan_predictions add column if not exists entry_ts timestamp")
    con.execute("alter table scan_predictions add column if not exists entry_close double")


def scan_latest(
    universe: str,
    universe_symbols: list[str],
    horizon_days: int,
    top_n: int = 5,
    model: str = "logreg",
    calibration: str = "none",
    min_confidence: float = 0.55,
    long_short: bool = True,
    persist: bool = True,
) -> dict:
    """Train on all labeled history and predict on the latest date for each symbol.

    Returns dict with:
      - scanned (int)
      - asof_date (date)
      - top (list[dict])
      - run_id (optional)
    """

    ensure_scan_tables()
    con = db()

    sym_list = [s.upper() for s in universe_symbols]
    feats = con.execute(
        """
        select *
        from features_daily
        where symbol in (select unnest(?))
        order by ts, symbol
        """,
        [sym_list],
    ).df()

    if feats.empty:
        raise RuntimeError("No features found. Run feature generation first.")

    feats["date"] = pd.to_datetime(feats["ts"]).dt.date
    latest_date = feats["date"].max()

    # Latest row per symbol (on latest_date). Some symbols might be missing that day.
    test = feats[feats["date"] == latest_date].copy()

    ycol = f"y_{horizon_days}d_up"

    # Train only where label is known; this also automatically enforces 'asof' correctness.
    train = feats.dropna(subset=[ycol]).copy()

    # Ensure test rows passed to model match prediction output shape exactly.
    # (fit_predict_proba_up drops rows with missing FEATURE_COLS.)
    test_model = test.dropna(subset=FEATURE_COLS).copy()

    spec = ModelSpec(name=model, calibration=calibration)
    proba = fit_predict_proba_up(train=train, test=test_model, ycol=ycol, spec=spec)
    if proba.size == 0:
        raise RuntimeError("Model could not produce predictions (insufficient training/test data).")

    out = test_model[["ts", "symbol", "close"]].copy()
    out["horizon_days"] = horizon_days
    out["proba_up"] = proba
    out["entry_ts"] = out["ts"]
    out["entry_close"] = out["close"].astype(float)

    out["direction"] = np.where(out["proba_up"] >= 0.5, "UP", "DOWN")
    out["confidence"] = np.maximum(out["proba_up"], 1 - out["proba_up"])

    scanned = len(out)
    top = select_top_n(out, top_n=top_n, min_confidence=min_confidence, long_short=long_short)

    run_id = None
    if persist:
        run_id = (
            f"scan_{universe}_{horizon_days}d_{model}_{calibration}_"
            f"{dt.datetime.utcnow().strftime('%Y%m%dT%H%M%SZ')}"
        )
        created_at = pd.to_datetime(dt.datetime.utcnow(), utc=True)

        con.execute(
            """
            insert into scan_runs (run_id, universe, horizon_days, asof_ts, created_at, model, calibration)
            values (?, ?, ?, ?, ?, ?, ?)
            """,
            [
                run_id,
                universe,
                horizon_days,
                pd.to_datetime(latest_date),
                created_at,
                model,
                calibration,
            ],
        )

        store = out.copy()
        store["run_id"] = run_id
        store["created_at"] = created_at

        con.register("_sp", store)
        con.execute(
            """
            insert into scan_predictions (
              run_id, ts, symbol, horizon_days, proba_up, direction, confidence, entry_ts, entry_close, created_at
            )
            select run_id, ts, symbol, horizon_days, proba_up, direction, confidence, entry_ts, entry_close, created_at
            from _sp
            on conflict do nothing
            """
        )

    # Pretty print
    print(f"[green]Scanned[/green] {scanned} symbols on {latest_date} (horizon {horizon_days}d)")
    print("[green]Top predictions:[/green]")
    for _, r in top.iterrows():
        print(
            f"  {r['symbol']:>6s}  {r['direction']:>4s}  P(up)={r['proba_up']:.3f}  conf={r['confidence']:.3f}"
        )

    return {
        "run_id": run_id,
        "universe": universe,
        "asof_date": str(latest_date),
        "scanned": int(scanned),
        "top": top.to_dict(orient="records"),
    }


def run_scan(
    universe: str,
    horizon_days: int,
    top_n: int = 5,
    model: str = "logreg",
    calibration: str = "none",
    min_confidence: float = 0.55,
    long_short: bool = True,
    persist: bool = True,
) -> dict:
    from trader.universe.store import get_universe_symbols

    symbols = get_universe_symbols(universe)
    if not symbols:
        raise RuntimeError(f"Universe '{universe}' is empty. Run: eh-trader load-universe --universe {universe}")

    return scan_latest(
        universe=universe,
        universe_symbols=symbols,
        horizon_days=horizon_days,
        top_n=top_n,
        model=model,
        calibration=calibration,
        min_confidence=min_confidence,
        long_short=long_short,
        persist=persist,
    )
