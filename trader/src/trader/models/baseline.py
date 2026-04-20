from __future__ import annotations

import numpy as np
import pandas as pd


FEATURE_COLS = [
    "ret_1d",
    "mom_5d",
    "mom_20d",
    "vol_20d",
    "sma20_rel",
    "sma50_rel",
    "rsi14",
]


def _require_sklearn():
    try:
        from sklearn.linear_model import LogisticRegression  # noqa: F401
        from sklearn.pipeline import Pipeline  # noqa: F401
        from sklearn.preprocessing import StandardScaler  # noqa: F401
    except Exception as e:  # noqa: BLE001
        raise RuntimeError(
            "scikit-learn is required. Install with: pip install -e '.[ml]'"
        ) from e


def make_logistic_pipeline(random_state: int = 42):
    _require_sklearn()
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    # class_weight='balanced' because up/down may be skewed by trend regimes.
    return Pipeline(
        steps=[
            ("scaler", StandardScaler(with_mean=True, with_std=True)),
            (
                "clf",
                LogisticRegression(
                    max_iter=2000,
                    solver="lbfgs",
                    class_weight="balanced",
                    random_state=random_state,
                ),
            ),
        ]
    )


def fit_predict_proba_up(
    train: pd.DataFrame,
    test: pd.DataFrame,
    horizon_days: int,
) -> np.ndarray:
    """Fit a simple logistic classifier and return P(up) for test rows."""

    ycol = f"y_{horizon_days}d_up"

    tr = train.dropna(subset=FEATURE_COLS + [ycol]).copy()
    te = test.dropna(subset=FEATURE_COLS).copy()

    if tr.empty or te.empty:
        return np.array([])

    Xtr = tr[FEATURE_COLS].astype(float)
    ytr = tr[ycol].astype(int)
    Xte = te[FEATURE_COLS].astype(float)

    model = make_logistic_pipeline()
    model.fit(Xtr, ytr)

    # predict_proba returns [P(down), P(up)] in class order; ensure class 1 corresponds to up.
    proba = model.predict_proba(Xte)
    # find index of class 1
    idx1 = int(np.where(model.named_steps["clf"].classes_ == 1)[0][0])
    return proba[:, idx1]
