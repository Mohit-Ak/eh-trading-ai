from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from trader.utils.storage import db


def export_latest_signals(out_path: str) -> None:
    """Export latest scan results (overall winner + per-universe winners) to CSV.

    Output schema (CSV):
      date, universe, symbol, direction, confidence, horizon_days

    This is intentionally simple so LEAN can consume it.
    """

    con = db()

    # Find latest daily run
    try:
        row = con.execute("select run_id from daily_runs order by ts desc limit 1").fetchone()
    except Exception as e:  # noqa: BLE001
        raise RuntimeError("No daily_runs table found. Run scan-all at least once.") from e

    if not row:
        raise RuntimeError("No daily run found. Run scan-all first.")

    run_id = row[0]

    winners = con.execute(
        """
        select d.ts as date, w.universe, w.symbol, w.direction, w.confidence, w.horizon_days
        from daily_runs d
        join daily_winners w on w.run_id = d.run_id
        where d.run_id = ?
        order by w.confidence desc
        """,
        [run_id],
    ).df()

    overall = con.execute(
        """
        select d.ts as date, o.universe, o.symbol, o.direction, o.confidence, o.horizon_days
        from daily_runs d
        join daily_overall_winner o on o.run_id = d.run_id
        where d.run_id = ?
        """,
        [run_id],
    ).df()

    df = pd.concat([overall.assign(rank="overall"), winners.assign(rank="universe_winner")], ignore_index=True)
    if df.empty:
        raise RuntimeError("No winners found to export (did scan-all produce any results?).")

    # normalize date
    df["date"] = pd.to_datetime(df["date"]).dt.date

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    export_latest_signals(args.out)


if __name__ == "__main__":
    main()
