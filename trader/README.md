# eh-trader (research + backtest)

## Goal (the spec)

Build a **verifiable, company-by-company** US equities research system that:

1) **Ingests multi-modal inputs** over time
- market data (prices/volume/returns)
- company fundamentals/financials ("numbers")
- macro context (inflation, GDP, rates)
- unstructured text (company news, filings, media, broader/global news)

2) **Normalizes + validates** those inputs
- sanity checks on data quality (missingness, outliers, timestamp alignment)
- consistent symbol/entity mapping
- avoid leakage (only use information that was available at that time)

3) **Turns everything into a single decision object** per company
Given the inputs, output:
- **direction**: long / short / no-trade
- **duration / horizon**: e.g., days → up to weeks
- **confidence**: calibrated probability (or a confidence score that matches reality)
- **explanation**: what evidence drove the signal (numbers + cited text snippets)

4) **Ranks opportunities across the market**
When scanning a universe of companies, confidence will vary. Each run should produce:
- total **count of companies scanned**
- the **top N (e.g., top 5) highest-confidence predictions** with direction + horizon + confidence

This is intended to run on a schedule (e.g., daily) so we always have an updated “top picks” list for paper-tracking and later backtesting.

4) **Can be verified in hindsight**
The system must support retrospective testing so we can ask:
- “If we had run this on date X, would the predicted direction/horizon have matched what happened?”
- “How often is confidence actually correct?” (calibration)

The end goal is not a magical guarantee, but a **reusable, testable ‘formula’**:
> if (macro conditions) + (company fundamentals) + (market regime) + (news/filings/media signals)
> ⇒ then predict (up/down), (how long), and (how confident)

Non-goal: claiming certainty like “will definitely go up.” The focus is **reproducible research**, honest backtests, and calibrated probabilities.

## Quick start

```bash
cd eh-trading-ai/trader
python3 -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -e ".[dev,backtest,ml]"

# list commands
eh-trader --help
```

## Daily workflow (typical)

Once you’ve done a full bootstrap at least once for a universe (load → prices → features), the daily loop is:

```bash
# (optional) refresh universe membership snapshots
# eh-trader load-universe --universe sp500

# update prices (fast incremental upserts)
eh-trader ingest-universe-prices --universe sp500 --max-workers 8

# recompute features/labels (idempotent upserts)
eh-trader build-features --universe sp500

# run scans
eh-trader scan --universe sp500 --horizon-days 5 --top-n 5 --model logreg --calibration platt

# scan *all loaded universes* that have features
eh-trader scan-all --horizon-days 5 --top-n 5 --model logreg --calibration platt
```

## US equities scanner (baseline)

This implements a **verifiable baseline scanner**:
- Universe: S&P 500 constituents (Wikipedia bootstrap)
- Prices: daily bars from Stooq
- Features: simple technical/return features + forward-return labels (5d/20d)
- Model: pooled logistic regression (scikit-learn)
- Backtest: leakage-safe expanding-window walk-forward
- Scan: train on history and rank the latest day across the universe

### 1) Initialize DB

```bash
eh-trader init-db
```

### 2) Load universe

```bash
eh-trader load-universe --universe sp500
```

### 3) Ingest daily bars for the universe (Stooq)

```bash
# concurrent ingestion + cached failures

eh-trader ingest-universe-prices --universe sp500 --max-workers 8 --failure-cooldown-days 7
```

### 4) Build feature table

```bash
eh-trader build-features --universe sp500
```

### 5) Walk-forward backtest (no leakage)

```bash
# 5-day direction (logistic regression)

eh-trader backtest --universe sp500 --horizon-days 5 --min-train-obs 5000 --model logreg

# add probability calibration

eh-trader backtest --universe sp500 --horizon-days 5 --model logreg --calibration platt

eh-trader backtest --universe sp500 --horizon-days 5 --model logreg --calibration isotonic

# compare multiple models/calibrations (if installed)

eh-trader backtest-compare --universe sp500 --horizon-days 5 --models logreg,xgboost --calibrations none,platt

# trade-return metrics (top-N most confident per day, with simple costs)

eh-trader backtest --universe sp500 --horizon-days 5 --model xgboost --calibration platt --top-n 10 --cost-bps 5

# 20-day direction

eh-trader backtest --universe sp500 --horizon-days 20 --min-train-obs 5000 --model logreg
```

### 6) Scan latest day and store results in DuckDB

```bash
# Top 5 highest-confidence predictions (optionally calibrated)

eh-trader scan --universe sp500 --horizon-days 5 --top-n 5 --model logreg --calibration platt
```

Results are stored in `data/eh_trader.duckdb` tables:
- `universe_members`, `bars`, `features_daily`
- `scan_runs`, `scan_predictions`
- `backtest_predictions`, `backtest_metrics`

See `SOURCES.md` for data sources and notes.

## Data philosophy

We separate:
- **data acquisition** (`trader.ingest`)
- **canonical storage** in DuckDB/Parquet (`data/`)
- **feature generation** (`trader.features`)
- **labeling + model training** (`trader.models`)
- **walk-forward backtests** (`trader.backtest`)

## Planned sources (free/low-cost)
- Prices/bars: start with **free daily** (Stooq or similar), then add broker/market APIs for intraday.
- Events/text: SEC EDGAR filings, RSS press releases, public macro releases.

## Universes

Run `eh-trader list-universes` to see what's available.

Current universe types:
- `sp500` (Wikipedia)
- `edgar_recent*` (derived from recently ingested EDGAR filings, then mapped to tickers)
- `screen_*` (non-ETF keyword screens using SEC company title list; crude but fast)
- `theme_*` (ETF holdings based; best-effort and may be blocked by some issuers)

### EDGAR ingestion (starter)

```bash
# Ingest a sample of filings for a quarter into `text_events` (research-only)
# IMPORTANT: set a real contact email in the User-Agent string.

eh-trader ingest-edgar --year 2024 --qtr 4 --forms 10-K,10-Q --limit 25 --user-agent "Your Name (email@domain.com)"
```

## Troubleshooting

- **"Universe is empty"**
  - You likely haven’t materialized it into DuckDB yet.
  - Fix:
    - `eh-trader list-universes`
    - `eh-trader load-universe --universe <name>`

- **"No features found"** (scan/backtest)
  - Features are stored in `features_daily` and are universe-agnostic (keyed by symbol).
  - Fix:
    - `eh-trader ingest-universe-prices --universe <name>`
    - `eh-trader build-features --universe <name>`

- **Themes (`theme_*`) show up in `list-universes` but `scan-all` doesn’t scan them**
  - `scan-all` only scans universes that have (a) loaded members and (b) at least some computed features.
  - Fix:
    - `eh-trader load-universe --universe theme_ai_robotics`
    - `eh-trader ingest-universe-prices --universe theme_ai_robotics`
    - `eh-trader build-features --universe theme_ai_robotics`

- **EDGAR ingestion fails with a User-Agent error**
  - SEC requires a real User-Agent string with contact info.
  - Fix:
    - pass `--user-agent "Your Name (email@domain.com)"`
    - or set `SEC_USER_AGENT` in `.env`

- **Stooq returns empty data**
  - Stooq is best-effort and some symbols may be missing.
  - If a symbol has a class-share dot format, we normalize `BRK.B → BRK-B` for Stooq.

## Safety
This repo is for research. Do not deploy live trading without:
- extensive paper trading
- robust risk controls (max position, stop logic, kill-switch)
- compliance with broker/exchange rules
