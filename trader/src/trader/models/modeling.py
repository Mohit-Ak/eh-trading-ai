from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd

from trader.models.baseline import FEATURE_COLS


CalibrationMethod = Literal["none", "platt", "isotonic"]


@dataclass(frozen=True)
class ModelSpec:
    name: str
    calibration: CalibrationMethod = "none"
    random_state: int = 42


def _require_sklearn():
    try:
        import sklearn  # noqa: F401
    except Exception as e:  # noqa: BLE001
        raise RuntimeError("scikit-learn is required. Install with: pip install -e '.[ml]'") from e


def _make_base_estimator(model_name: str, random_state: int = 42):
    """Return an sklearn-compatible estimator (not calibrated)."""

    _require_sklearn()
    model_name = model_name.lower().strip()

    if model_name in {"logreg", "logistic", "baseline"}:
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import StandardScaler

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

    if model_name in {"xgb", "xgboost"}:
        try:
            from xgboost import XGBClassifier
        except Exception as e:  # noqa: BLE001
            raise RuntimeError(
                "xgboost is not installed. Install with: pip install -e '.[ml]'"
            ) from e

        # Conservative defaults; keep it fast and stable.
        return XGBClassifier(
            n_estimators=400,
            learning_rate=0.05,
            max_depth=4,
            subsample=0.9,
            colsample_bytree=0.9,
            reg_lambda=1.0,
            min_child_weight=1.0,
            objective="binary:logistic",
            eval_metric="logloss",
            n_jobs=0,
            random_state=random_state,
        )

    if model_name in {"lgbm", "lightgbm"}:
        try:
            from lightgbm import LGBMClassifier
        except Exception as e:  # noqa: BLE001
            raise RuntimeError(
                "lightgbm is not installed. Install with: pip install lightgbm"
            ) from e

        return LGBMClassifier(
            n_estimators=800,
            learning_rate=0.03,
            num_leaves=31,
            subsample=0.9,
            colsample_bytree=0.9,
            random_state=random_state,
        )

    raise ValueError(f"Unknown model: {model_name}. Try: logreg|xgboost|lightgbm")


def make_estimator(spec: ModelSpec):
    est = _make_base_estimator(spec.name, random_state=spec.random_state)

    if spec.calibration == "none":
        return est

    _require_sklearn()
    from sklearn.calibration import CalibratedClassifierCV

    method = "sigmoid" if spec.calibration == "platt" else "isotonic"

    # cv=3 keeps runtime manageable and uses only training data (no leakage across dates).
    return CalibratedClassifierCV(estimator=est, method=method, cv=3)


def fit_predict_proba_up(
    train: pd.DataFrame,
    test: pd.DataFrame,
    ycol: str,
    spec: ModelSpec,
) -> np.ndarray:
    """Fit estimator on train and return P(y=1) for test.

    Notes:
      - Callers should ensure train only includes rows with known labels.
      - Calibration (if enabled) is fitted only on train via CV.
    """

    tr = train.dropna(subset=FEATURE_COLS + [ycol]).copy()
    te = test.dropna(subset=FEATURE_COLS).copy()

    if tr.empty or te.empty:
        return np.array([])

    Xtr = tr[FEATURE_COLS].astype(float)
    ytr = tr[ycol].astype(int)
    Xte = te[FEATURE_COLS].astype(float)

    model = make_estimator(spec)
    model.fit(Xtr, ytr)

    if not hasattr(model, "predict_proba"):
        raise RuntimeError(f"Model {spec.name} does not support predict_proba")

    proba = model.predict_proba(Xte)

    # Ensure we return P(class=1).
    if hasattr(model, "classes_"):
        classes = model.classes_
    elif hasattr(model, "calibrated_classifiers_"):
        # CalibratedClassifierCV exposes classes_ too; fallback just in case.
        classes = model.calibrated_classifiers_[0].classes_
    else:
        classes = np.array([0, 1])

    idx1 = int(np.where(classes == 1)[0][0])
    return proba[:, idx1]
