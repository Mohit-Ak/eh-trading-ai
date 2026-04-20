from __future__ import annotations

import datetime as dt
import hashlib
import json
from typing import Any

import pandas as pd
from rich import print

from trader.configs import settings
from trader.text_features.schema import ExtractedFeature
from trader.utils.storage import db

PROMPT_VERSION = "v0.1"
EXTRACTOR_VERSION = "v0.1"


def _require_openai():
    try:
        from openai import OpenAI

        return OpenAI
    except Exception as e:  # noqa: BLE001
        raise RuntimeError("openai python package required. Install: pip install -e '.[llm]'") from e


def _event_id(ts: pd.Timestamp, source: str, url: str, title: str) -> str:
    h = hashlib.sha256(f"{ts.isoformat()}|{source}|{url}|{title}".encode("utf-8")).hexdigest()[:24]
    return f"tf_{h}"


def _default_prompt(text: str) -> str:
    # Minimal, strict JSON extractor. We will later replace this with PROMPTS.md-derived templates.
    return (
        "Extract structured trading-relevant event features from the following text. "
        "Return ONLY valid JSON with keys: "
        "tickers (list of {symbol, confidence}), event_type, polarity, expected_direction, "
        "horizon_days (list[int]), importance (0..1), novelty (0..1), "
        "sentiment_score (-1..1), key_points (list[str]), evidence (list of {quote, rationale}).\n\n"
        "Text:\n" + text
    )


def _call_llm_extract(text: str, model: str = "gpt-4o-mini") -> dict[str, Any]:
    if not settings.openai_api_key:
        raise RuntimeError("OPENAI_API_KEY missing in .env (openai_api_key).")

    OpenAI = _require_openai()
    client = OpenAI(api_key=settings.openai_api_key)

    prompt = _default_prompt(text)
    # Use Chat Completions with JSON mode for broad SDK compatibility.
    resp = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": "You are a strict information extraction system. Output ONLY JSON."},
            {"role": "user", "content": prompt},
        ],
        response_format={"type": "json_object"},
        temperature=0,
    )

    out = resp.choices[0].message.content
    return json.loads(out)


def extract_text_features(
    source: str | None = None,
    limit: int = 50,
    model: str = "gpt-4o-mini",
    include_globals: bool = True,
) -> int:
    """Read recent text_events and write extracted per-ticker + global features to text_features."""

    con = db()

    where = []
    params: list[Any] = []
    if source:
        where.append("source = ?")
        params.append(source)

    where_sql = ("where " + " and ".join(where)) if where else ""

    # Simple incremental approach: skip already-processed URLs
    q = f"""
      select ts, symbol, source, url, title, body
      from text_events
      {where_sql}
      and url not in (select distinct url from text_features)
      order by ts desc
      limit ?
    """
    params.append(int(limit))

    events = con.execute(q, params).df()
    if events.empty:
        print("[yellow]No new text_events to process[/yellow]")
        return 0

    created_at = pd.to_datetime(dt.datetime.utcnow(), utc=True)

    rows = []
    for r in events.itertuples(index=False):
        ts = pd.to_datetime(r.ts, utc=True)
        title = ("" if r.title is None else str(r.title)).strip()
        body = ("" if r.body is None or (isinstance(r.body, float) and pd.isna(r.body)) else str(r.body)).strip()
        text = (title + "\n\n" + body).strip()[:20000]
        if not text:
            continue

        try:
            j = _call_llm_extract(text=text, model=model)
        except Exception as e:  # noqa: BLE001
            # Fall back to a minimal, deterministic extraction so the pipeline keeps running.
            # This is intentionally conservative and will be replaced by LLM extraction once API key is valid.
            print(f"[yellow]LLM extract failed; using fallback[/yellow] {r.url}: {e}")
            j = {
                "tickers": [],
                "event_type": "unknown",
                "polarity": "unclear",
                "expected_direction": "unclear",
                "horizon_days": [1, 5],
                "importance": 0.3,
                "novelty": 0.3,
                "sentiment_score": 0.0,
                "key_points": [],
                "evidence": [],
                "fallback": True,
                "fallback_error": str(e)[:500],
            }

        tickers = j.get("tickers") or []
        if include_globals:
            # Always also write a GLOBAL feature row (macro indicator bucket)
            tickers = tickers + [{"symbol": "__GLOBAL__", "confidence": 1.0}]

        horizons = j.get("horizon_days") or [5]
        if isinstance(horizons, int):
            horizons = [horizons]

        for t in tickers:
            sym = str(t.get("symbol") or "").upper().strip()
            if not sym:
                continue

            for h in horizons:
                fid = _event_id(ts, r.source, r.url, f"{sym}|{h}|{title}")
                feat = ExtractedFeature(
                    feature_id=fid,
                    event_ts=ts.isoformat(),
                    symbol=sym,
                    source=r.source,
                    url=r.url,
                    title=title,
                    event_type=str(j.get("event_type") or "unknown"),
                    horizon_days=int(h),
                    polarity=str(j.get("polarity") or "unclear"),
                    expected_direction=str(j.get("expected_direction") or "unclear"),
                    confidence=float(t.get("confidence") or j.get("confidence") or 0.5),
                    novelty=float(j.get("novelty")) if j.get("novelty") is not None else None,
                    importance=float(j.get("importance")) if j.get("importance") is not None else None,
                    json_metrics={k: v for k, v in j.items() if k not in {"tickers", "evidence"}},
                    evidence=j.get("evidence") or [],
                    model=model,
                    prompt_version=PROMPT_VERSION,
                    extractor_version=EXTRACTOR_VERSION,
                )

                rows.append(
                    {
                        "feature_id": feat.feature_id,
                        "event_ts": pd.to_datetime(feat.event_ts),
                        "symbol": feat.symbol,
                        "source": feat.source,
                        "url": feat.url,
                        "title": feat.title,
                        "event_type": feat.event_type,
                        "horizon_days": feat.horizon_days,
                        "polarity": feat.polarity,
                        "expected_direction": feat.expected_direction,
                        "confidence": feat.confidence,
                        "novelty": feat.novelty,
                        "importance": feat.importance,
                        "json_metrics": feat.json_metrics_str(),
                        "evidence": feat.evidence_str(),
                        "model": feat.model,
                        "prompt_version": feat.prompt_version,
                        "extractor_version": feat.extractor_version,
                        "created_at": created_at,
                    }
                )

    if not rows:
        return 0

    df = pd.DataFrame(rows)
    con.register("_tf", df)
    con.execute(
        """
        insert into text_features
        select * from _tf
        on conflict (feature_id) do nothing
        """
    )

    print(f"[green]Extracted[/green] {len(df)} text_features")
    return int(len(df))
