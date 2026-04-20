from __future__ import annotations

import numpy as np
import pandas as pd


def add_direction_confidence(df: pd.DataFrame, proba_col: str = "proba_up") -> pd.DataFrame:
    out = df.copy()
    p = out[proba_col].astype(float)
    out["direction"] = np.where(p >= 0.5, "UP", "DOWN")
    out["confidence"] = np.maximum(p, 1.0 - p)
    out["edge"] = p - 0.5
    out["edge_abs"] = np.abs(out["edge"])
    return out


def select_top_n(
    df: pd.DataFrame,
    top_n: int = 5,
    min_confidence: float = 0.5,
    long_short: bool = True,
) -> pd.DataFrame:
    """Select top-N predictions.

    - Ranks by |p-0.5| (confidence/edge).
    - If long_short=False, keeps only UP predictions.
    """

    if df.empty:
        return df

    x = add_direction_confidence(df)
    x = x[x["confidence"] >= float(min_confidence)]

    if not long_short:
        x = x[x["direction"] == "UP"]

    return x.sort_values(["edge_abs"], ascending=False).head(int(top_n))
