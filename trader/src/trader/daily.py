from __future__ import annotations

import json

import pandas as pd
from rich import print

from trader.universe.registry import list_universes
from trader.scan import run_scan
from trader.universe.store import get_loaded_universes, universe_has_features, universe_has_members
from trader.utils.storage import db


def ensure_daily_tables() -> None:
    con = db()
    con.execute(
        """
        create table if not exists daily_runs (
          run_id varchar primary key,
          ts timestamp,
          model varchar,
          calibration varchar,
          horizon_days integer,
          universes_json varchar,
          top_n integer
        );

        create table if not exists daily_winners (
          run_id varchar,
          universe varchar,
          symbol varchar,
          direction varchar,
          confidence double,
          horizon_days integer,
          meta_json varchar,
          primary key (run_id, universe)
        );

        create table if not exists daily_overall_winner (
          run_id varchar primary key,
          universe varchar,
          symbol varchar,
          direction varchar,
          confidence double,
          horizon_days integer,
          meta_json varchar
        );
        """
    )


def run_daily_scan_all(
    horizon_days: int = 5,
    top_n: int = 5,
    model: str = "logreg",
    calibration: str = "platt",
    min_confidence: float = 0.55,
    long_short: bool = True,
    universes: list[str] | None = None,
) -> dict:
    """Scan all universes, store top-N per universe, and store the overall winner.

    "overall winner" = the single highest-confidence pick among the winners of each universe.
    """

    ensure_daily_tables()
    con = db()

    if universes is None:
        # Only scan universes that are actually loaded into DuckDB.
        # (Registry may contain best-effort loaders that haven't been materialized yet.)
        universes = get_loaded_universes()

        # If nothing has been loaded yet, fall back to registry list for discoverability,
        # but we will still skip anything without members/features.
        if not universes:
            universes = list_universes()

    # Scan only universes with loaded members AND at least some computed features.
    universes = [u for u in universes if universe_has_members(u) and universe_has_features(u)]

    run_id = f"daily_{pd.Timestamp.utcnow().strftime('%Y%m%d_%H%M%S')}"
    ts = pd.Timestamp.utcnow()

    con.execute(
        """
        insert into daily_runs (run_id, ts, model, calibration, horizon_days, universes_json, top_n)
        values (?, ?, ?, ?, ?, ?, ?)
        """,
        [run_id, ts, model, calibration, int(horizon_days), json.dumps(universes, default=str), int(top_n)],
    )

    winners = []

    for u in universes:
        try:
            res = run_scan(
                universe=u,
                horizon_days=horizon_days,
                top_n=top_n,
                model=model,
                calibration=calibration,
                min_confidence=min_confidence,
                long_short=long_short,
                persist=True,
            )
        except Exception as e:  # noqa: BLE001
            print(f"[yellow]Scan failed for {u}: {e}[/yellow]")
            continue

        if not res["top"]:
            continue

        w = res["top"][0]
        winners.append({"universe": u, **w})

        con.execute(
            """
            insert into daily_winners (run_id, universe, symbol, direction, confidence, horizon_days, meta_json)
            values (?, ?, ?, ?, ?, ?, ?)
            on conflict do nothing
            """,
            [
                run_id,
                u,
                w["symbol"],
                w["direction"],
                float(w["confidence"]),
                int(horizon_days),
                json.dumps(w, default=str),
            ],
        )

    if not winners:
        return {"run_id": run_id, "overall": None, "winners": []}

    overall = sorted(winners, key=lambda r: float(r["confidence"]), reverse=True)[0]
    con.execute(
        """
        insert into daily_overall_winner (run_id, universe, symbol, direction, confidence, horizon_days, meta_json)
        values (?, ?, ?, ?, ?, ?, ?)
        on conflict do nothing
        """,
        [
            run_id,
            overall["universe"],
            overall["symbol"],
            overall["direction"],
            float(overall["confidence"]),
            int(horizon_days),
            json.dumps(overall, default=str),
        ],
    )

    return {"run_id": run_id, "overall": overall, "winners": winners}
