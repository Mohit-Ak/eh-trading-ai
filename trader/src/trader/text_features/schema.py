from __future__ import annotations

import json
from dataclasses import dataclass


@dataclass
class ExtractedFeature:
    feature_id: str
    event_ts: str  # ISO
    symbol: str
    source: str
    url: str
    title: str
    event_type: str
    horizon_days: int
    polarity: str  # pos|neg|mixed|neutral|unclear
    expected_direction: str  # up|down|unclear
    confidence: float
    novelty: float | None
    importance: float | None
    json_metrics: dict
    evidence: list[dict]
    model: str
    prompt_version: str
    extractor_version: str

    def json_metrics_str(self) -> str:
        return json.dumps(self.json_metrics, ensure_ascii=False)

    def evidence_str(self) -> str:
        return json.dumps(self.evidence, ensure_ascii=False)
