"""Local model loading and prediction for RGB images/video/webcam frames."""

from __future__ import annotations

import time
from pathlib import Path

import joblib
import numpy as np

from src.data_pipeline.features import HandFeatureExtractor, read_rgb
from src.inference.predictor import predict_one


def load_model_bundle(path: str | Path, *, trusted_local: bool = False) -> dict:
    """Load a versioned Joblib bundle only after the caller marks it trusted and local."""
    source = Path(path)
    if not trusted_local:
        raise ValueError("Joblib can execute code; pass trusted_local=True only for a model you trust locally")
    if not source.is_file():
        raise FileNotFoundError(source)
    bundle = joblib.load(source)
    if not isinstance(bundle, dict) or bundle.get("format_version") != 1:
        raise ValueError("Unsupported or malformed model bundle")
    if (bundle.get("feature_count") != 63
            or bundle.get("feature_function") != "src.data_pipeline.features.normalize_landmarks"
            or not bundle.get("classes")
            or not hasattr(bundle.get("estimator"), "predict")):
        raise ValueError("Model bundle does not satisfy the LSM-Vision feature contract")
    return bundle


class InferenceEngine:
    def __init__(
        self,
        detector: HandFeatureExtractor,
        bundle: dict | None = None,
        *,
        rejection_threshold: float | None = None,
        threshold_validated: bool = False,
    ):
        if rejection_threshold is not None and not threshold_validated:
            raise ValueError("Rejection thresholds must be validated with training-only validation data")
        self.detector = detector
        self.bundle = bundle
        self.rejection_threshold = rejection_threshold
        self.threshold_validated = threshold_validated

    def predict_features(self, features: np.ndarray) -> dict:
        if self.bundle is None:
            return {"status": "classifier_unavailable", "label": None, "score": None, "score_kind": None}
        result = predict_one(
            self.bundle["estimator"], features,
            threshold=self.rejection_threshold,
            threshold_validated=self.threshold_validated,
        )
        return result

    def predict_rgb(self, rgb: np.ndarray) -> dict:
        started = time.perf_counter()
        try:
            detection = self.detector.detect(rgb)
        except Exception as exc:
            return {"status": "detector_error", "label": None, "score": None,
                    "score_kind": None, "error_type": type(exc).__name__,
                    "latency_ms": 1000 * (time.perf_counter() - started), "landmarks": None}
        if detection.status != "ok":
            return {"status": detection.status, "label": None, "score": None, "score_kind": None,
                    "handedness": detection.handedness,
                    "latency_ms": 1000 * (time.perf_counter() - started), "landmarks": detection.landmarks}
        try:
            prediction = self.predict_features(detection.features)
        except Exception as exc:
            return {"status": "prediction_error", "label": None, "score": None,
                    "score_kind": None, "error_type": type(exc).__name__,
                    "handedness": detection.handedness, "landmarks": detection.landmarks,
                    "latency_ms": 1000 * (time.perf_counter() - started)}
        prediction.update(
            handedness=detection.handedness,
            landmarks=detection.landmarks,
            latency_ms=1000 * (time.perf_counter() - started),
        )
        return prediction

    def predict_bgr_frame(self, frame: np.ndarray) -> dict:
        import cv2

        started = time.perf_counter()
        if frame is None or frame.ndim != 3 or frame.shape[2] != 3:
            return {"status": "invalid_image", "label": None, "score": None,
                    "score_kind": None, "landmarks": None, "latency_ms": 1000 * (time.perf_counter() - started)}
        return self.predict_rgb(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

    def predict_image(self, path: str | Path) -> dict:
        started = time.perf_counter()
        try:
            rgb = read_rgb(path)
        except Exception as exc:
            return {"status": "invalid_image", "label": None, "score": None,
                    "score_kind": None, "error_type": type(exc).__name__, "landmarks": None,
                    "latency_ms": 1000 * (time.perf_counter() - started)}
        result = self.predict_rgb(rgb)
        result["source"] = str(path)
        return result
