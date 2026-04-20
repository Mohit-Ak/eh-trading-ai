from __future__ import annotations

import datetime as dt
import time
from dataclasses import dataclass
from pathlib import Path

import feedparser
from rich import print

from trader.utils.storage import db


@dataclass(frozen=True)
class FeedSpec:
    url: str
    title: str | None = None
    category: str | None = None


def _load_feed_list_csv(path: str) -> list[FeedSpec]:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(path)

    lines = p.read_text(encoding="utf-8", errors="ignore").splitlines()
    if not lines:
        return []

    # supports either CSV with header url,title,category OR simple txt list of urls
    if lines[0].lower().startswith("url") and "," in lines[0]:
        specs = []
        for ln in lines[1:]:
            if not ln.strip():
                continue
            parts = [x.strip() for x in ln.split(",", 2)]
            url = parts[0]
            title = parts[1] if len(parts) > 1 else None
            cat = parts[2] if len(parts) > 2 else None
            if url:
                specs.append(FeedSpec(url=url, title=title, category=cat))
        return specs

    return [FeedSpec(url=ln.strip()) for ln in lines if ln.strip()]


def ingest_rss_from_list(
    list_path: str,
    source: str = "rss",
    limit_items_per_feed: int = 25,
    sleep_s: float = 0.25,
) -> int:
    """Poll RSS/Atom feeds and store items into text_events.

    Stores each entry as a text_event:
      - ts: published date if available else now
      - symbol: NULL (we'll link later via entity extraction)
      - source: e.g. rss|reddit_rss
      - url, title, body
      - raw_json: minimal metadata (feed title/category)

    This is ingestion-only. Feature extraction happens later.
    """

    specs = _load_feed_list_csv(list_path)
    if not specs:
        print(f"[yellow]No feeds in {list_path}[/yellow]")
        return 0

    con = db()
    n = 0

    for fs in specs:
        time.sleep(float(sleep_s))
        try:
            parsed = feedparser.parse(fs.url)
        except Exception as e:  # noqa: BLE001
            print(f"[yellow]Feed parse failed: {fs.url} ({e})[/yellow]")
            continue

        feed_title = getattr(parsed.feed, "title", None) or fs.title
        cat = fs.category

        entries = getattr(parsed, "entries", [])[: int(limit_items_per_feed)]
        for ent in entries:
            url = getattr(ent, "link", None) or getattr(ent, "id", None)
            title = getattr(ent, "title", None)
            summary = getattr(ent, "summary", None) or getattr(ent, "description", None)

            # published
            ts = None
            if getattr(ent, "published_parsed", None):
                ts = dt.datetime.fromtimestamp(time.mktime(ent.published_parsed), tz=dt.timezone.utc)
            elif getattr(ent, "updated_parsed", None):
                ts = dt.datetime.fromtimestamp(time.mktime(ent.updated_parsed), tz=dt.timezone.utc)
            else:
                ts = dt.datetime.now(tz=dt.timezone.utc)

            if not url:
                continue

            meta = {
                "feed_url": fs.url,
                "feed_title": feed_title,
                "category": cat,
            }

            con.execute(
                """
                insert into text_events (ts, symbol, source, url, title, body, raw_json)
                values (?, ?, ?, ?, ?, ?, ?)
                on conflict do nothing
                """,
                [
                    ts,
                    "__GLOBAL__",
                    source,
                    url,
                    title,
                    summary,
                    str(meta),
                ],
            )
            n += 1

    print(f"[green]RSS ingested[/green] {n} items from {len(specs)} feeds")
    return n
