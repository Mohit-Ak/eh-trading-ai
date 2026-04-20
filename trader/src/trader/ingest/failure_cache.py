from __future__ import annotations

import datetime as dt
from pathlib import Path

import orjson


def _utcnow() -> dt.datetime:
    return dt.datetime.now(dt.timezone.utc)


def load_failures(path: str | Path) -> dict[str, dict]:
    p = Path(path)
    if not p.exists():
        return {}
    try:
        return orjson.loads(p.read_bytes())
    except Exception:  # noqa: BLE001
        return {}


def save_failures(path: str | Path, failures: dict[str, dict]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(orjson.dumps(failures, option=orjson.OPT_INDENT_2 | orjson.OPT_SORT_KEYS))


def should_skip(failures: dict[str, dict], symbol: str, cooldown_days: int = 7) -> bool:
    sym = symbol.upper()
    rec = failures.get(sym)
    if not rec:
        return False
    ts = rec.get("ts")
    if not ts:
        return False
    try:
        last = dt.datetime.fromisoformat(ts.replace("Z", "+00:00"))
    except Exception:  # noqa: BLE001
        return False

    cooldown_hours = rec.get("cooldown_hours")
    if cooldown_hours is not None:
        try:
            return (_utcnow() - last) < dt.timedelta(hours=float(cooldown_hours))
        except Exception:  # noqa: BLE001
            pass

    return (_utcnow() - last) < dt.timedelta(days=cooldown_days)


def record_failure(
    failures: dict[str, dict],
    symbol: str,
    error: str,
    *,
    kind: str = "permanent",
    cooldown_hours: float | None = None,
) -> None:
    rec = {
        "ts": _utcnow().isoformat().replace("+00:00", "Z"),
        "error": error[:5000],
        "kind": (kind or "permanent").lower(),
    }
    if cooldown_hours is not None:
        rec["cooldown_hours"] = float(cooldown_hours)
    failures[symbol.upper()] = rec


def clear_failure(failures: dict[str, dict], symbol: str) -> None:
    failures.pop(symbol.upper(), None)
