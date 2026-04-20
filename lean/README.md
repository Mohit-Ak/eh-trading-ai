# LEAN integration (QuantConnect LEAN)

Goal: use **LEAN** as the *truth backtester + risk/execution engine* while keeping our `eh-trader` project as the *signal factory*.

## Architecture

- `eh-trader` produces daily predictions into DuckDB:
  - `scan_predictions` (per-universe, per-symbol, P(up), direction, confidence)
  - `daily_overall_winner` and `daily_winners`

- LEAN reads an exported file (CSV) of the day’s picks and trades them under strict risk controls.

This keeps the ML/LLM side separable from the execution/risk side.

## Step 1: Export today’s picks from DuckDB

From `eh-trading-ai/trader`:

```bash
source .venv/bin/activate
# run daily pipeline first (refresh data, features, scan-all)
bash scripts/daily_pipeline.sh

# export to a LEAN-readable CSV
python3 -m trader.export_signals --out ../lean/data/signals.csv
```

## Step 2: Run LEAN locally via Docker

You have Docker installed. We’ll use the official LEAN image.

```bash
cd eh-trading-ai/lean

docker run --rm -it \
  -v "$PWD":/Lean \
  quantconnect/lean:latest \
  --version
```

## Step 3: Backtest the LEAN algo

```bash
cd eh-trading-ai/lean

docker run --rm -it \
  -v "$PWD":/Lean \
  quantconnect/lean:latest \
  --backtest \
  --algorithm /Lean/Algorithm/EHTraderSignalAlgo.py
```

## Notes
- We’re starting with **daily** (EOD) signals and a **5d/20d** holding horizon.
- Next step after the first successful backtest: migrate from CSV to a small local API or direct DuckDB read (but CSV keeps it reproducible and easy to inspect).
