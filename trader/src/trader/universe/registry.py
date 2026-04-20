from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import pandas as pd


@dataclass(frozen=True)
class UniverseResult:
    """Canonical representation of a universe snapshot."""

    name: str
    asof_date: pd.Timestamp
    df: pd.DataFrame  # must contain: symbol, stooq_symbol


Loader = Callable[[], UniverseResult]


_REGISTRY: dict[str, Loader] = {}


def register(name: str):
    def _wrap(fn: Loader) -> Loader:
        _REGISTRY[name] = fn
        return fn

    return _wrap


def list_universes() -> list[str]:
    return sorted(_REGISTRY.keys())


def load(name: str) -> UniverseResult:
    if name not in _REGISTRY:
        raise KeyError(f"Unknown universe '{name}'. Known: {', '.join(list_universes())}")
    return _REGISTRY[name]()
