#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

source .venv/bin/activate

DB_PATH="data/eh_trader.duckdb"

get_latest_scan_ts() {
  python - <<'PY'
import duckdb
try:
    con = duckdb.connect("data/eh_trader.duckdb", read_only=True)
    row = con.execute("select cast(max(created_at) as varchar) from scan_runs").fetchone()
    print((row[0] or "") if row else "")
except Exception:
    print("")
PY
}

BEFORE_SCAN_TS="$(get_latest_scan_ts)"
echo "Before scan_runs max(created_at): ${BEFORE_SCAN_TS:-<none>}"

# 1) init DB (idempotent)
eh-trader init-db

# 2) load universes (idempotent upsert)
for u in $(eh-trader list-universes | grep -v '^theme_'); do
  echo "== load-universe $u =="
  eh-trader load-universe --universe "$u" || true
done

# 3) ingest + features for the biggest universes can take a while.
# Tune MAX_WORKERS for your machine/network.
MAX_WORKERS=${MAX_WORKERS:-8}
COOLDOWN_DAYS=${COOLDOWN_DAYS:-7}

for u in sp500 screen_ai_robotics screen_biotech_genetics screen_defense screen_ev_battery; do
  echo "== ingest $u =="
  eh-trader ingest-universe-prices --universe "$u" --max-workers "$MAX_WORKERS" --failure-cooldown-days "$COOLDOWN_DAYS" || true

  echo "== build-features $u =="
  eh-trader build-features --universe "$u" --bar-source yahoo || true
done

# Optional: ingest RSS news (hundreds of feeds; tune limits in CLI)
# Uncomment when you want continuous text ingestion.
# eh-trader ingest-rss --list-path data/rss/plenary_all_feeds.csv --source rss --limit-items-per-feed 3 || true

# EDGAR universes require EDGAR ingestion first; skip here unless already seeded.

# 4) produce per-universe scan winners + overall winner
# Default to 5d horizon; set HORIZON_DAYS env to 20 for longer.
HORIZON_DAYS=${HORIZON_DAYS:-5}

eh-trader scan-all --horizon-days "$HORIZON_DAYS" --top-n 5 --model logreg --calibration platt --min-confidence 0.55 --long-short || true

AFTER_SCAN_TS="$(get_latest_scan_ts)"
echo "After scan_runs max(created_at): ${AFTER_SCAN_TS:-<none>}"

if [[ -z "${AFTER_SCAN_TS}" || "${AFTER_SCAN_TS}" == "${BEFORE_SCAN_TS}" ]]; then
  echo "ERROR: scan-all did not produce a newer scan run timestamp." >&2
  exit 2
fi

echo "Daily pipeline finished with new scan output."