"""Small prediction wrapper with explicit rejection behavior."""

from __future__ import annotations

import math

import numpy as np


def predict_one(
    estimator, features: np.ndarray, threshold: float | None = None, threshold_validated: bool = False
) -> dict:
    """Predict one vector and report a raw score without labeling it a probability."""
    values = np.asarray(features, dtype=np.float32)
    if values.shape != (63,) or not np.isfinite(values).all():
        return {"status": "invalid_features", "label": None, "score": None, "score_kind": None}
    if threshold is not None and not math.isfinite(threshold):
        raise ValueError("threshold must be finite")
    if threshold is not None and not threshold_validated:
        raise ValueError("A rejection threshold can be used only after it is validated on training-only validation data")
    label = estimator.predict(values.reshape(1, -1))[0]
    score = None
    score_kind = None
    if hasattr(estimator, "decision_function"):
        raw = np.asarray(estimator.decision_function(values.reshape(1, -1)))
        if hasattr(estimator, "classes_"):
            classes = list(estimator.classes_)
        elif hasattr(estimator, "named_steps") and "classifier" in estimator.named_steps:
            classes = list(estimator.named_steps["classifier"].classes_)
        else:
            classes = []
        if raw.ndim == 1 and len(classes) == 2:
            score = float(raw[0] if label == classes[1] else -raw[0])
        elif raw.ndim == 2 and len(classes) == raw.shape[1]:
            score = float(raw[0, classes.index(label)])
        else:
            score = float(np.max(raw))
        score_kind = "decision_function_score"
    elif hasattr(estimator, "predict_proba"):
        score = float(np.max(estimator.predict_proba(values.reshape(1, -1))[0]))
        score_kind = "uncalibrated_class_vote_fraction"
    if threshold is not None and (score is None or score < threshold):
        return {"status": "rejected", "label": None, "score": score, "score_kind": score_kind}
    return {"status": "ok", "label": str(label), "score": score, "score_kind": score_kind}
