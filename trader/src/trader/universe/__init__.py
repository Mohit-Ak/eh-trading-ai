from __future__ import annotations

# ruff: noqa: E402

"""Universe loaders.

We support multiple universes (sp500, EDGAR-derived, and thematic universes).

Importing this package registers built-in universes via side effects.
"""

# Side-effect imports register universes.
from trader.universe import sp500_registry as _sp500_registry  # noqa: F401
from trader.universe import edgar_recent as _edgar_recent  # noqa: F401
from trader.universe import themes as _themes  # noqa: F401
from trader.universe import keyword_screen as _keyword_screen  # noqa: F401

from trader.universe.sp500 import load_sp500_from_wikipedia

__all__ = ["load_sp500_from_wikipedia"]
