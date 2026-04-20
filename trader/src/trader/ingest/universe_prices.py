from __future__ import annotations

import os
import re
from concurrent.futures import ThreadPoolExecutor, as_completed

from trader.configs import settings

from rich import print
from tenacity import retry, stop_after_attempt, wait_exponential
from tqdm import tqdm

from trader.ingest.failure_cache import (
    clear_failure,
    load_failures,
    record_failure,
    save_failures,
    should_skip,
)
from trader.ingest.stooq import ingest_stooq_daily
from trader.ingest.yahoo import ingest_yahoo_daily


@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=2, max=20))
def _ingest_one(symbol: str) -> int:
    return ingest_yahoo_daily(symbol=symbol)


def _is_likely_supported_common_equity_symbol(symbol: str) -> bool:
    s = symbol.upper().strip()
    if not s or len(s) > 8 or " " in s:
        return False

    # obvious non-common-equity patterns: warrants/rights/units
    if "/WS" in s or "/W" in s or "/R" in s or "/U" in s:
        return False
    if re.search(r"(^|[-.])W([A-Z0-9]*)$", s):
        return False
    if re.search(r"(^|[-.])WS([A-Z0-9]*)$", s):
        return False
    if re.search(r"[-.]R$", s) or re.search(r"[-.]U$", s):
        return False

    return True


def _classify_error(exc: Exception) -> tuple[str, float | None]:
    msg = str(exc).lower()

    transient_markers = [
        "invalid crumb",
        "http error 401",
        "http error 429",
        "too many requests",
        "timed out",
        "timeout",
        "connection",
        "reset",
        "temporar",
        "retryerror",
    ]
    if any(m in msg for m in transient_markers):
        return "transient", 6.0

    permanent_markers = [
        "period 'max' is invalid",
        "no data returned",
        "no price data",
        "possibly delisted",
        "not found",
    ]
    if any(m in msg for m in permanent_markers):
        return "permanent", None

    return "permanent", None


def ingest_universe_daily_yahoo(
    symbols: list[str],
    max_workers: int | None = None,
    failure_cache_path: str | None = None,
    failure_cooldown_days: int = 7,
    use_stooq_fallback: bool = True,
) -> int:
    """Ingest daily bars for a universe (concurrent)."""

    max_workers = int(max_workers or os.getenv("EH_TRADER_INGEST_WORKERS", "8"))
    failure_cache_path = failure_cache_path or f"{settings.data_dir}/ingest_failures_yahoo.json"

    failures_db = load_failures(failure_cache_path)

    todo: list[str] = []
    skipped_failure_cache = 0
    skipped_symbol_filter = 0

    for symbol in symbols:
        sym = symbol.upper().strip()
        if not _is_likely_supported_common_equity_symbol(sym):
            skipped_symbol_filter += 1
            continue
        if should_skip(failures_db, sym, cooldown_days=failure_cooldown_days):
            skipped_failure_cache += 1
            continue
        todo.append(sym)

    if skipped_failure_cache:
        print(f"[yellow]Skipping[/yellow] {skipped_failure_cache} symbols due to recent failures cache")
    if skipped_symbol_filter:
        print(f"[yellow]Skipping[/yellow] {skipped_symbol_filter} symbols due to symbol-quality filter")

    total = 0
    failures: list[str] = []
    fallback_successes = 0
    yahoo_successes = 0

    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futs = {ex.submit(_ingest_one, symbol): symbol for symbol in todo}

        for fut in tqdm(as_completed(futs), total=len(futs), desc=f"ingest (workers={max_workers})"):
            symbol = futs[fut]
            try:
                n = int(fut.result())
                total += n
                if n > 0:
                    yahoo_successes += 1
                    clear_failure(failures_db, symbol)
                else:
                    kind, cooldown_hours = "permanent", None
                    record_failure(
                        failures_db,
                        symbol,
                        "No data returned for ticker",
                        kind=kind,
                        cooldown_hours=cooldown_hours,
                    )
                    failures.append(symbol)
            except Exception as e:  # noqa: BLE001
                kind, cooldown_hours = _classify_error(e)
                record_failure(
                    failures_db,
                    symbol,
                    str(e),
                    kind=kind,
                    cooldown_hours=cooldown_hours,
                )

                # Optional fallback path for Yahoo failures.
                if use_stooq_fallback:
                    try:
                        n2 = int(ingest_stooq_daily(symbol))
                        if n2 > 0:
                            total += n2
                            fallback_successes += 1
                            clear_failure(failures_db, symbol)
                            continue
                    except Exception:
                        pass

                failures.append(symbol)
                print(f"[red]Failed {symbol}: {e}[/red]")

    save_failures(failure_cache_path, failures_db)

    if failures:
        print(f"[yellow]Failures ({len(failures)}): {', '.join(sorted(set(failures))[:20])}[/yellow]")

    attempted = len(todo)
    print(
        "[bold]Ingest summary[/bold] "
        f"attempted={attempted} yahoo_success={yahoo_successes} "
        f"fallback_success={fallback_successes} failed={len(failures)} "
        f"skipped_cache={skipped_failure_cache} skipped_filter={skipped_symbol_filter}"
    )
    print(f"[green]Total rows downloaded (raw): {total}[/green]")
    return total
