from __future__ import annotations

import datetime as dt
from dataclasses import dataclass

import numpy as np
import pandas as pd
from rich import print
from tqdm import tqdm

from trader.models import ModelSpec
from trader.models.modeling import fit_predict_proba_up
from trader.utils.storage import db


@dataclass
class WalkForwardResult:
    horizon_days: int
    n_preds: int
    accuracy: float
    brier: float
    auc: float | None = None
    logloss: float | None = None
    precision: float | None = None
    recall: float | None = None
    f1: float | None = None
    ece_10: float | None = None

    # returns-based "trade" metrics (not a full portfolio simulator)
    mean_trade_return: float | None = None
    hit_rate: float | None = None


def ensure_backtest_tables() -> None:
    con = db()
    con.execute(
        """
        create table if not exists backtest_predictions (
          ts timestamp,
          symbol varchar,
          horizon_days integer,
          proba_up double,
          y_true tinyint,
          run_id varchar,
          created_at timestamp,
          primary key (ts, symbol, horizon_days, run_id)
        );

        create table if not exists backtest_runs (
          run_id varchar primary key,
          universe varchar,
          start_date date,
          end_date date,
          min_train_obs integer,
          created_at timestamp
        );

        create table if not exists backtest_metrics (
          run_id varchar,
          horizon_days integer,
          model varchar,
          calibration varchar,
          n_preds integer,
          accuracy double,
          brier double,
          auc double,
          logloss double,
          precision double,
          recall double,
          f1 double,
          ece_10 double,
          mean_trade_return double,
          hit_rate double,
          created_at timestamp,
          primary key (run_id, horizon_days)
        );
        """
    )

    # lightweight migrations (DuckDB supports IF NOT EXISTS)
    con.execute("alter table backtest_metrics add column if not exists model varchar")
    con.execute("alter table backtest_metrics add column if not exists calibration varchar")
    con.execute("alter table backtest_metrics add column if not exists auc double")
    con.execute("alter table backtest_metrics add column if not exists logloss double")
    con.execute("alter table backtest_metrics add column if not exists precision double")
    con.execute("alter table backtest_metrics add column if not exists recall double")
    con.execute("alter table backtest_metrics add column if not exists f1 double")
    con.execute("alter table backtest_metrics add column if not exists ece_10 double")
    con.execute("alter table backtest_metrics add column if not exists mean_trade_return double")
    con.execute("alter table backtest_metrics add column if not exists hit_rate double")


def _ece(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> float:
    """Expected calibration error (ECE) with equal-width bins on [0,1]."""

    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (p >= lo) & (p < hi) if i < n_bins - 1 else (p >= lo) & (p <= hi)
        if not mask.any():
            continue
        acc = float(y[mask].mean())
        conf = float(p[mask].mean())
        ece += float(mask.mean()) * abs(acc - conf)
    return float(ece)


def _sk_metrics(y: np.ndarray, p: np.ndarray):
    try:
        from sklearn.metrics import (
            log_loss,
            precision_recall_fscore_support,
            roc_auc_score,
        )

        auc = float(roc_auc_score(y, p))
        ll = float(log_loss(y, p, labels=[0, 1]))
        pr, rc, f1, _ = precision_recall_fscore_support(
            y, (p >= 0.5).astype(int), average="binary", zero_division=0
        )
        return float(auc), float(ll), float(pr), float(rc), float(f1)
    except Exception:  # noqa: BLE001
        return None, None, None, None, None


def run_walkforward_backtest(
    universe_symbols: list[str],
    horizon_days: int,
    start_date: dt.date | None = None,
    end_date: dt.date | None = None,
    min_train_obs: int = 5000,
    model: str = "logreg",
    calibration: str = "none",
    cost_bps: float = 5.0,
    top_n: int | None = None,
    run_id: str | None = None,
) -> WalkForwardResult:
    """Leakage-safe expanding-window backtest.

    For each trading day D:
      - train on rows with ts < D
      - predict P(up) for rows with ts == D
      - evaluate on y_{horizon}d_up (known in hindsight; NaNs dropped)

    Notes:
      - We pool all symbols together (cross-sectional training).
      - This is a baseline, not an investment-grade simulator.
    """

    ensure_backtest_tables()
    con = db()

    run_id = run_id or (
        f"wf_{universe_symbols[0]}_{horizon_days}d_{model}_{calibration}_"
        f"{dt.datetime.utcnow().strftime('%Y%m%dT%H%M%SZ')}"
    )

    sym_list = [s.upper() for s in universe_symbols]
    df = con.execute(
        """
        select *
        from features_daily
        where symbol in (select unnest(?))
        order by ts, symbol
        """,
        [sym_list],
    ).df()

    if df.empty:
        raise RuntimeError("No features found. Run feature generation first.")

    df["date"] = pd.to_datetime(df["ts"]).dt.date

    if start_date:
        df = df[df["date"] >= start_date]
    if end_date:
        df = df[df["date"] <= end_date]

    dates = sorted(df["date"].unique())
    if len(dates) < 50:
        raise RuntimeError("Not enough dates for backtest")

    ycol = f"y_{horizon_days}d_up"
    preds_out: list[pd.DataFrame] = []

    for d in tqdm(dates, desc=f"walkforward_{horizon_days}d"):
        train = df[df["date"] < d]
        test = df[df["date"] == d]

        # Only train on rows whose label is known (i.e., not near the end of series)
        train = train.dropna(subset=[ycol])
        test_labeled = test.dropna(subset=[ycol])

        if len(train) < min_train_obs or test_labeled.empty:
            continue

        spec = ModelSpec(name=model, calibration=calibration)  # random_state default
        proba = fit_predict_proba_up(train=train, test=test_labeled, ycol=ycol, spec=spec)
        if proba.size == 0:
            continue

        # keep forward return too for simple trade-return simulation
        fwd_col = f"fwd_ret_{horizon_days}d"
        cols = ["ts", "symbol", ycol]
        if fwd_col in test_labeled.columns:
            cols.append(fwd_col)

        out = test_labeled[cols].copy()
        out["horizon_days"] = horizon_days
        out["proba_up"] = proba
        out["y_true"] = out[ycol].astype(int)
        out.drop(columns=[ycol], inplace=True)
        if fwd_col in out.columns:
            out.rename(columns={fwd_col: "fwd_ret"}, inplace=True)
        preds_out.append(out)

    if not preds_out:
        raise RuntimeError("No predictions produced. Check min_train_obs / label availability.")

    preds = pd.concat(preds_out, ignore_index=True)
    preds["run_id"] = run_id
    preds["created_at"] = pd.to_datetime(dt.datetime.utcnow(), utc=True)

    con.register("_p", preds)
    con.execute(
        """
        insert into backtest_predictions
        select ts, symbol, horizon_days, proba_up, y_true, run_id, created_at
        from _p
        on conflict do nothing
        """
    )

    # metrics
    y = preds["y_true"].to_numpy()
    p = preds["proba_up"].to_numpy()
    acc = float(((p >= 0.5).astype(int) == y).mean())
    brier = float(np.mean((p - y) ** 2))

    auc, ll, pr, rc, f1 = _sk_metrics(y, p)
    ece10 = _ece(y, p, n_bins=10)

    mean_trade_ret = None
    hit_rate = None
    if "fwd_ret" in preds.columns:
        # Simple per-prediction trade return. This is NOT a portfolio simulator.
        # Direction is long if p>=0.5 else short.
        direction = np.where(p >= 0.5, 1.0, -1.0)
        tc = 2.0 * (cost_bps / 10000.0)  # entry+exit
        preds = preds.copy()
        preds["trade_ret"] = direction * preds["fwd_ret"].astype(float) - tc
        preds["hit"] = (preds["trade_ret"] > 0).astype(int)

        if top_n and top_n > 0:
            preds["date"] = pd.to_datetime(preds["ts"]).dt.date
            preds["conf"] = np.abs(preds["proba_up"] - 0.5)
            daily = (
                preds.sort_values(["date", "conf"], ascending=[True, False])
                .groupby("date")
                .head(int(top_n))
            )
            mean_trade_ret = float(daily["trade_ret"].mean())
            hit_rate = float(daily["hit"].mean())
        else:
            mean_trade_ret = float(preds["trade_ret"].mean())
            hit_rate = float(preds["hit"].mean())

    metrics = WalkForwardResult(
        horizon_days=horizon_days,
        n_preds=int(len(preds)),
        accuracy=acc,
        brier=brier,
        auc=auc,
        logloss=ll,
        precision=pr,
        recall=rc,
        f1=f1,
        ece_10=ece10,
        mean_trade_return=mean_trade_ret,
        hit_rate=hit_rate,
    )

    # Persist metrics (and a minimal run record)
    created_at = pd.to_datetime(dt.datetime.utcnow(), utc=True)
    con.execute(
        """
        insert into backtest_runs values (?, ?, ?, ?, ?, ?)
        on conflict do nothing
        """,
        [
            run_id,
            "(custom)",
            start_date,
            end_date,
            int(min_train_obs),
            created_at,
        ],
    )

    con.execute(
        """
        insert into backtest_metrics (
          run_id, horizon_days, model, calibration,
          n_preds, accuracy, brier,
          auc, logloss, precision, recall, f1, ece_10,
          mean_trade_return, hit_rate,
          created_at
        ) values (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        on conflict (run_id, horizon_days) do update set
          model = excluded.model,
          calibration = excluded.calibration,
          n_preds = excluded.n_preds,
          accuracy = excluded.accuracy,
          brier = excluded.brier,
          auc = excluded.auc,
          logloss = excluded.logloss,
          precision = excluded.precision,
          recall = excluded.recall,
          f1 = excluded.f1,
          ece_10 = excluded.ece_10,
          mean_trade_return = excluded.mean_trade_return,
          hit_rate = excluded.hit_rate,
          created_at = excluded.created_at
        """,
        [
            run_id,
            int(horizon_days),
            model,
            calibration,
            int(metrics.n_preds),
            metrics.accuracy,
            metrics.brier,
            metrics.auc,
            metrics.logloss,
            metrics.precision,
            metrics.recall,
            metrics.f1,
            metrics.ece_10,
            metrics.mean_trade_return,
            metrics.hit_rate,
            created_at,
        ],
    )

    extra = []
    if metrics.auc is not None:
        extra.append(f"auc={metrics.auc:.3f}")
    if metrics.ece_10 is not None:
        extra.append(f"ece10={metrics.ece_10:.3f}")
    if metrics.mean_trade_return is not None:
        extra.append(f"mean_trade_ret={metrics.mean_trade_return:.4f}")

    extra_s = (" " + " ".join(extra)) if extra else ""

    print(
        f"[green]Backtest {horizon_days}d:[/green] n={metrics.n_preds} acc={metrics.accuracy:.3f} brier={metrics.brier:.3f}{extra_s} (run_id={run_id})"
    )

    return metrics
