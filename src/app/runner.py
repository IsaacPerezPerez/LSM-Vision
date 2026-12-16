"""Minimal OpenCV application and checked camera/video capture helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from src.inference.engine import InferenceEngine


class CaptureError(RuntimeError):
    pass


def window_should_close(window_name: str, key: int) -> bool:
    """Check keys and the native close button after pumping HighGUI events."""
    if key & 0xFF in {ord("q"), ord("Q"), 27}:
        return True
    try:
        return cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1
    except cv2.error:
        return True  # The native window has already been destroyed.


def close_windows() -> None:
    """Destroy windows and pump pending native events without masking cleanup."""
    try:
        cv2.destroyAllWindows()
        cv2.waitKey(1)
    except cv2.error:
        pass


def release_capture(capture) -> None:
    try:
        if capture is not None:
            capture.release()
    finally:
        close_windows()


def backend_code(name: str) -> int:
    choices = {"any": cv2.CAP_ANY, "dshow": cv2.CAP_DSHOW, "msmf": cv2.CAP_MSMF, "v4l2": getattr(cv2, "CAP_V4L2", cv2.CAP_ANY)}
    if name.lower() not in choices:
        raise ValueError(f"Unsupported OpenCV backend: {name}")
    return choices[name.lower()]


def capture_first_frame(
    source: int | str,
    backend: int = cv2.CAP_ANY,
    *,
    capture_factory: Callable = cv2.VideoCapture,
    read_attempts: int = 3,
):
    """Open a capture and return only after a valid non-empty BGR frame is read."""
    capture = capture_factory(source, backend)
    try:
        if not capture.isOpened():
            raise CaptureError(f"OpenCV could not open capture source {source!r} with backend {backend}")
        for _ in range(max(1, read_attempts)):
            ok, frame = capture.read()
            if ok and frame is not None and isinstance(frame, np.ndarray) and frame.ndim == 3 and frame.size:
                return capture, frame
        raise CaptureError(f"Source {source!r} opened but returned no valid frame")
    except BaseException:
        capture.release()
        raise


def process_frame(frame_bgr: np.ndarray, engine: InferenceEngine) -> tuple[np.ndarray, dict]:
    """Run the same shared detector/features as training and draw actual hand points."""
    frame = frame_bgr.copy()
    result = engine.predict_rgb(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
    points = result.get("landmarks")
    if points is not None:
        height, width = frame.shape[:2]
        for x, y, _ in points:
            px = int(np.clip(round(float(x) * width), 0, width - 1))
            py = int(np.clip(round(float(y) * height), 0, height - 1))
            cv2.circle(frame, (px, py), 4, (40, 220, 80), -1, lineType=cv2.LINE_AA)
    status = result.get("status", "error")
    if status == "ok":
        main_text = f"Clase: {result['label']}"
    elif status == "classifier_unavailable":
        main_text = "Clasificador no disponible"
    elif status == "no_hand":
        main_text = "No hay mano"
    elif status == "ambiguous_hands":
        main_text = "Varias manos: rechazo"
    elif status == "invalid_landmarks":
        main_text = "Landmarks invalidos"
    elif status == "invalid_image":
        main_text = "Imagen invalida"
    else:
        main_text = f"Estado: {status}"
    cv2.rectangle(frame, (0, 0), (frame.shape[1], 58), (20, 20, 20), -1)
    main_scale = 0.62
    max_text_width = max(40, frame.shape[1] - 24)
    (text_width, _), _ = cv2.getTextSize(main_text, cv2.FONT_HERSHEY_SIMPLEX, main_scale, 2)
    while text_width > max_text_width and main_scale > 0.38:
        main_scale = max(0.38, main_scale - 0.04)
        (text_width, _), _ = cv2.getTextSize(main_text, cv2.FONT_HERSHEY_SIMPLEX, main_scale, 2)
    while text_width > max_text_width and len(main_text) > 4:
        main_text = main_text[:-4] + "..."
        (text_width, _), _ = cv2.getTextSize(main_text, cv2.FONT_HERSHEY_SIMPLEX, main_scale, 2)
    cv2.putText(frame, main_text, (12, 24), cv2.FONT_HERSHEY_SIMPLEX, main_scale, (255, 255, 255), 2, cv2.LINE_AA)
    score = result.get("score")
    if score is not None:
        cv2.putText(frame, f"Raw score: {score:.3f}", (12, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (220, 220, 220), 1, cv2.LINE_AA)
    latency_text = f"{result.get('latency_ms', 0):.1f} ms"
    (latency_width, _), _ = cv2.getTextSize(latency_text, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)
    cv2.putText(frame, latency_text, (max(12, frame.shape[1] - latency_width - 12), 48), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (220, 220, 220), 1, cv2.LINE_AA)
    return frame, result


def run_app(
    engine: InferenceEngine,
    *,
    image: str | Path | None = None,
    video: str | Path | None = None,
    camera: int = 0,
    backend: str = "any",
    window_name: str = "LSM-Vision",
) -> int:
    """Process frames until X, Q or Esc; always release an acquired capture."""
    if sum(value is not None for value in (image, video)) > 1:
        raise ValueError("Choose either --image or --video")
    if image is not None:
        frame = cv2.imread(str(image), cv2.IMREAD_COLOR)
        if frame is None:
            raise FileNotFoundError(f"Could not read image: {image}")
        display, _ = process_frame(frame, engine)
        try:
            cv2.imshow(window_name, display)
            while not window_should_close(window_name, cv2.waitKey(20)):
                pass
        finally:
            close_windows()
        return 0

    source: int | str = str(video) if video is not None else camera
    backend_value = backend_code(backend) if video is None else cv2.CAP_ANY
    capture, first = capture_first_frame(source, backend_value)
    try:
        frame = first
        while True:
            display, _ = process_frame(frame, engine)
            cv2.imshow(window_name, display)
            key = cv2.waitKey(1 if video is None else 10)
            if window_should_close(window_name, key):
                break
            ok, frame = capture.read()
            if not ok or frame is None or not frame.size:
                if video is not None:
                    break
                raise CaptureError("Webcam stopped returning valid frames")
    finally:
        release_capture(capture)
    return 0
