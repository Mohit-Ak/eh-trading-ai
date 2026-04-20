from __future__ import annotations

import typer
from rich import print

app = typer.Typer(add_completion=False)


@app.command()
def health():
    """Sanity check."""
    print("[green]eh-trader OK[/green]")


@app.command()
def init_db():
    """Initialize DuckDB schema."""
    from trader.utils.storage import db

    con = db()
    con.execute(
        """
        create table if not exists bars (
          ts timestamp,
          symbol varchar,
          open double,
          high double,
          low double,
          close double,
          volume double,
          source varchar,
          primary key (ts, symbol, source)
        );

        create table if not exists text_events (
          ts timestamp,
          symbol varchar,
          source varchar,
          url varchar,
          title varchar,
          body varchar,
          raw_json varchar,
          primary key (ts, symbol, source, url)
        );

        create table if not exists text_features (
          feature_id varchar primary key,
          event_ts timestamp,
          symbol varchar,
          source varchar,
          url varchar,
          title varchar,
          event_type varchar,
          horizon_days integer,
          polarity varchar,
          expected_direction varchar,
          confidence double,
          novelty double,
          importance double,
          json_metrics varchar,
          evidence varchar,
          model varchar,
          prompt_version varchar,
          extractor_version varchar,
          created_at timestamp
        );

        create table if not exists text_features_agg_daily (
          ts timestamp,
          symbol varchar,
          window_days integer,
          n_events integer,
          sentiment_mean double,
          sentiment_std double,
          importance_sum double,
          novelty_max double,
          created_at timestamp,
          primary key (ts, symbol, window_days)
        );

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

        create table if not exists features_daily (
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
          y_5d_up tinyint,
          fwd_ret_20d double,
          y_20d_up tinyint,
          computed_at timestamp,
          primary key (ts, symbol)
        );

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
          created_at timestamp,
          primary key (run_id, symbol, horizon_days)
        );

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
    print("[green]DB initialized[/green]")


@app.command()
def ingest_prices_demo(symbol: str = "SPY"):
    """Demo: ingest daily bars for a single symbol using Yahoo Finance (yfinance)."""

    from trader.ingest.yahoo import ingest_yahoo_daily

    ingest_yahoo_daily(symbol)


@app.command()
def features_demo(symbol: str = "SPY"):
    """Demo: compute basic features (returns/volatility)."""

    from trader.features.basic import build_basic_features

    df = build_basic_features(symbol)
    print(df.tail(5))


@app.command()
def ingest_edgar(
    year: int,
    qtr: int,
    forms: str = "10-K,10-Q,8-K",
    limit: int = 50,
    user_agent: str | None = None,
):
    """Fetch SEC EDGAR master index for a quarter and ingest a sample of filings into text_events.

    Example:
      eh-trader ingest-edgar 2024 4 --forms 10-K,10-Q --limit 25
    """

    from trader.ingest.edgar import ingest_edgar_filings
    from trader.configs import settings

    ua = user_agent or settings.sec_user_agent
    if not ua:
        raise RuntimeError(
            "SEC EDGAR requires a User-Agent with contact info. "
            "Set SEC_USER_AGENT in .env or pass --user-agent."
        )

    ingest_edgar_filings(
        year=year,
        qtr=qtr,
        forms=[f.strip() for f in forms.split(",") if f.strip()],
        limit=limit,
        user_agent=ua,
    )


@app.command()
def list_universes():
    """List available universe loaders."""

    # Ensure registry is populated
    import trader.universe  # noqa: F401

    from trader.universe.registry import list_universes

    for u in list_universes():
        print(u)


@app.command()
def load_universe(universe: str = "sp500"):
    """Load a symbol universe snapshot and store it in DuckDB.

    Examples:
      eh-trader list-universes
      eh-trader load-universe --universe sp500
      eh-trader load-universe --universe theme_ai_robotics
      eh-trader load-universe --universe edgar_recent
    """

    # Ensure registry is populated
    import trader.universe  # noqa: F401

    from trader.universe.registry import load
    from trader.universe.store import upsert_universe

    res = load(universe)
    upsert_universe(universe, res.df, asof_date=res.asof_date)
    print(f"[green]Loaded universe[/green] {universe} ({len(res.df)} symbols)")


@app.command()
def ingest_universe_prices(
    universe: str = "sp500",
    max_workers: int = 4,
    failure_cooldown_days: int = 7,
    use_stooq_fallback: bool = True,
):
    """Ingest daily bars from Yahoo Finance (yfinance) for the entire universe."""

    from trader.universe.store import get_universe_symbols
    from trader.ingest.universe_prices import ingest_universe_daily_yahoo

    symbols = get_universe_symbols(universe)
    if not symbols:
        raise RuntimeError("Universe is empty. Run: eh-trader load-universe")

    ingest_universe_daily_yahoo(
        symbols,
        max_workers=max_workers,
        failure_cooldown_days=failure_cooldown_days,
        use_stooq_fallback=use_stooq_fallback,
    )


@app.command()
def build_features(universe: str = "sp500", bar_source: str = "yahoo"):
    """Generate daily features + forward-return labels and store to DuckDB."""

    from trader.universe.store import get_universe_symbols
    from trader.features.table import write_features_for_symbols

    symbols = get_universe_symbols(universe)
    if not symbols:
        raise RuntimeError("Universe is empty. Run: eh-trader load-universe")

    write_features_for_symbols(symbols, source=bar_source)


@app.command()
def backtest_compare(
    universe: str = "sp500",
    horizon_days: int = 5,
    min_train_obs: int = 5000,
    models: str = "logreg,xgboost",
    calibrations: str = "none,platt",
    cost_bps: float = 5.0,
    top_n: int = 0,
):
    """Run multiple walk-forward backtests and compare headline metrics."""

    import pandas as pd

    from trader.universe.store import get_universe_symbols
    from trader.backtest.walkforward import run_walkforward_backtest

    symbols = get_universe_symbols(universe)
    if not symbols:
        raise RuntimeError("Universe is empty. Run: eh-trader load-universe")

    ms = [m.strip() for m in models.split(",") if m.strip()]
    cs = [c.strip() for c in calibrations.split(",") if c.strip()]

    rows = []
    for m in ms:
        for c in cs:
            try:
                res = run_walkforward_backtest(
                    symbols,
                    horizon_days=horizon_days,
                    min_train_obs=min_train_obs,
                    model=m,
                    calibration=c,
                    cost_bps=cost_bps,
                    top_n=(top_n if top_n > 0 else None),
                )
                rows.append(
                    {
                        "model": m,
                        "calibration": c,
                        "n": res.n_preds,
                        "acc": res.accuracy,
                        "brier": res.brier,
                        "auc": res.auc,
                        "ece10": res.ece_10,
                        "mean_trade_ret": res.mean_trade_return,
                    }
                )
            except Exception as e:  # noqa: BLE001
                print(f"[red]Failed {m}/{c}: {e}[/red]")

    if rows:
        df = pd.DataFrame(rows).sort_values(["auc", "brier"], ascending=[False, True])
        print(df.to_string(index=False))


@app.command()
def backtest(
    universe: str = "sp500",
    horizon_days: int = 5,
    min_train_obs: int = 5000,
    model: str = "logreg",
    calibration: str = "none",
    cost_bps: float = 5.0,
    top_n: int = 0,
):
    """Run an expanding-window walk-forward backtest (no leakage).

    model: logreg|xgboost|lightgbm (if installed)
    calibration: none|platt|isotonic

    If top_n>0, also reports trade-return metrics using the top-N most confident predictions each day.
    """

    from trader.universe.store import get_universe_symbols
    from trader.backtest.walkforward import run_walkforward_backtest

    symbols = get_universe_symbols(universe)
    if not symbols:
        raise RuntimeError("Universe is empty. Run: eh-trader load-universe")

    run_walkforward_backtest(
        symbols,
        horizon_days=horizon_days,
        min_train_obs=min_train_obs,
        model=model,
        calibration=calibration,
        cost_bps=cost_bps,
        top_n=(top_n if top_n > 0 else None),
    )


@app.command()
def scan(
    universe: str = "sp500",
    horizon_days: int = 5,
    top_n: int = 5,
    model: str = "logreg",
    calibration: str = "platt",
    min_confidence: float = 0.55,
    long_short: bool = True,
):
    """Train a model and rank the latest day across the universe.

    model: logreg|xgboost|lightgbm (if installed)
    calibration: none|platt|isotonic
    """

    from trader.scan import run_scan

    run_scan(
        universe=universe,
        horizon_days=horizon_days,
        top_n=top_n,
        model=model,
        calibration=calibration,
        min_confidence=min_confidence,
        long_short=long_short,
        persist=True,
    )


@app.command()
def ingest_rss(
    list_path: str = "data/rss/plenary_all_feeds.csv",
    source: str = "rss",
    limit_items_per_feed: int = 25,
):
    """Ingest unstructured items from a list of RSS/Atom feeds into text_events.

    Defaults to a curated (but expandable) markets/trading feed list.
    """

    from trader.ingest.rss import ingest_rss_from_list

    ingest_rss_from_list(
        list_path=list_path,
        source=source,
        limit_items_per_feed=limit_items_per_feed,
    )


@app.command()
def extract_text_features(
    source: str | None = None,
    limit: int = 50,
    model: str = "gpt-4o-mini",
    include_globals: bool = True,
):
    """Process new text_events -> structured JSON metrics in text_features."""

    from trader.text_features.extract import extract_text_features as _extract

    _extract(source=source, limit=limit, model=model, include_globals=include_globals)


@app.command()
def aggregate_text_features(
    universe: str = "sp500",
    windows_days: str = "1,3,7,20",
    include_global: bool = True,
):
    """Aggregate text_features into daily windows per symbol."""

    from trader.universe.store import get_universe_symbols
    from trader.text_features.aggregate import build_text_feature_aggregates

    syms = get_universe_symbols(universe)
    wins = [int(x.strip()) for x in windows_days.split(",") if x.strip()]
    build_text_feature_aggregates(symbols=syms, windows_days=wins, include_global=include_global)


@app.command()
def event_scan(
    source: str = "macro_rss",
    horizon_days: int = 1,
    top_n: int = 5,
    model: str = "logreg",
    calibration: str = "platt",
    min_confidence: float = 0.55,
    long_short: bool = True,
    entry_mode: str = "now",
):
    """Event-driven scan: detect tickers from latest text_event for a source and scan that micro-universe.

    entry_mode: now|close
    """

    from trader.event_scan import event_scan_from_latest_text_event

    res = event_scan_from_latest_text_event(
        source=source,
        horizon_days=horizon_days,
        top_n=top_n,
        model=model,
        calibration=calibration,
        min_confidence=min_confidence,
        long_short=long_short,
        entry_mode=entry_mode,
    )

    # Pretty print a compact summary
    if res.get("tickers_detected"):
        print(f"[bold green]EVENT-SCAN[/bold green] source={source} tickers={len(res['tickers_detected'])} entry={entry_mode}")
        print(f"  event: {res.get('event_title','')}")
        print(f"  url: {res.get('event_url','')}")
        if entry_mode == "now":
            print(f"  entry_ts: {res.get('entry_ts_now')}")
            for s, p in (res.get('entry_prices_now') or {}).items():
                print(f"    {s}: {p}")

    return res


@app.command()
def scan_all(
    horizon_days: int = 5,
    top_n: int = 5,
    model: str = "logreg",
    calibration: str = "platt",
    min_confidence: float = 0.55,
    long_short: bool = True,
):
    """Scan all universes and store per-universe winners + overall winner."""

    # Ensure registry is populated
    import trader.universe  # noqa: F401

    from trader.daily import run_daily_scan_all

    res = run_daily_scan_all(
        horizon_days=horizon_days,
        top_n=top_n,
        model=model,
        calibration=calibration,
        min_confidence=min_confidence,
        long_short=long_short,
    )

    overall = res.get("overall")
    if overall:
        print(
            f"[bold green]OVERALL WINNER[/bold green] {overall['symbol']} {overall['direction']} "
            f"conf={overall['confidence']:.3f} (universe={overall['universe']})"
        )


if __name__ == "__main__":
    app()
