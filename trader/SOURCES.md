# Data sources

This project is research-only and uses free/public sources to bootstrap a verifiable pipeline.

## Universe
- **S&P 500 constituents**: Wikipedia table “Constituents” on the *List of S&P 500 companies* page.
  - URL: https://en.wikipedia.org/wiki/List_of_S%26P_500_companies
  - Notes: not an official index vendor; used for transparent bootstrapping.

## Prices (daily bars)
- **Stooq daily historical data (CSV endpoint)**
  - Example endpoint pattern: `https://stooq.com/q/d/l/?s={symbol}.us&i=d`
  - Docs/landing: https://stooq.com/
  - Notes: end-of-day bars; suitable for baseline backtests and verifiable research.

## Libraries
- DuckDB: https://duckdb.org/
- scikit-learn: https://scikit-learn.org/
