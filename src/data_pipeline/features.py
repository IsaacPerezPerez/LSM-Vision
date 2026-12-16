"""Shared MediaPipe landmark extraction and geometric normalization."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np


FEATURE_COUNT = 21 * 3
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)


@dataclass(frozen=True)
class HandDetection:
    status: str
    features: np.ndarray | None = None
    handedness: str = ""
    landmarks: np.ndarray | None = None  # normalized image x/y/z coordinates, for display


def normalize_landmarks(landmarks: Iterable[object]) -> np.ndarray:
    """Convert 21 MediaPipe (x,y,z) landmarks to a wrist-centered 63-vector."""
    values = np.asarray(
        [[float(point.x), float(point.y), float(point.z)] for point in landmarks],
        dtype=np.float32,
    )
    if values.shape != (21, 3) or not np.isfinite(values).all():
        raise ValueError("Expected exactly 21 finite (x, y, z) landmarks")
    values -= values[0].copy()
    scale = float(np.max(np.abs(values)))
    if not np.isfinite(scale) or scale <= np.finfo(np.float32).eps:
        raise ValueError("Landmarks have zero or invalid geometric scale")
    values /= scale
    return values.reshape(FEATURE_COUNT).astype(np.float32, copy=False)


def read_rgb(path: str | Path) -> np.ndarray:
    """Read an image with OpenCV and return contiguous RGB uint8 pixels."""
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"Could not read a color image: {path}")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


class HandFeatureExtractor:
    """CPU MediaPipe Tasks wrapper. Call close() when a batch completes."""

    def __init__(self, model_path: str | Path, confidence: float = 0.5):
        from mediapipe import Image, ImageFormat
        from mediapipe.tasks import python
        from mediapipe.tasks.python import vision

        options = vision.HandLandmarkerOptions(
            base_options=python.BaseOptions(model_asset_path=str(model_path)),
            running_mode=vision.RunningMode.IMAGE,
            num_hands=2,
            min_hand_detection_confidence=confidence,
            min_hand_presence_confidence=confidence,
            min_tracking_confidence=confidence,
        )
        self._landmarker = vision.HandLandmarker.create_from_options(options)
        self._image = Image
        self._image_format = ImageFormat

    def detect(self, rgb_image: np.ndarray) -> HandDetection:
        """Detect up to two hands and return shared features plus display coordinates."""
        if rgb_image.dtype != np.uint8 or rgb_image.ndim != 3 or rgb_image.shape[2] != 3:
            return HandDetection("invalid_image")
        image = self._image(image_format=self._image_format.SRGB, data=rgb_image)
        result = self._landmarker.detect(image)
        if not result.hand_landmarks:
            return HandDetection("no_hand")
        if len(result.hand_landmarks) > 1:
            return HandDetection("ambiguous_hands")
        try:
            points = np.asarray(
                [[point.x, point.y, point.z] for point in result.hand_landmarks[0]],
                dtype=np.float32,
            )
            features = normalize_landmarks(result.hand_landmarks[0])
        except (ValueError, TypeError, AttributeError):
            return HandDetection("invalid_landmarks")
        handedness = ""
        if result.handedness and result.handedness[0]:
            handedness = result.handedness[0][0].category_name
        return HandDetection("ok", features, handedness, points)

    def extract(self, rgb_image: np.ndarray) -> tuple[np.ndarray | None, str, str]:
        """Compatibility tuple API used by the batch feature extractor."""
        result = self.detect(rgb_image)
        return result.features, result.status, result.handedness

    def close(self) -> None:
        self._landmarker.close()
