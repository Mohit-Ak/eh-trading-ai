from __future__ import annotations

from trader.ingest.stooq import _stooq_url


def test_stooq_url_adds_us_suffix_and_lowercases():
    assert _stooq_url("AAPL") == "https://stooq.com/q/d/l/?s=aapl.us&i=d"


def test_stooq_url_normalizes_dot_to_dash_for_class_shares():
    assert _stooq_url("BRK.B") == "https://stooq.com/q/d/l/?s=brk-b.us&i=d"


def test_stooq_url_keeps_existing_suffix():
    assert _stooq_url("vow3.de") == "https://stooq.com/q/d/l/?s=vow3.de&i=d"
