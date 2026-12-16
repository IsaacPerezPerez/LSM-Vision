import numpy as np
import pytest

from src.app.runner import CaptureError, capture_first_frame, process_frame
from src.data_pipeline.features import HandDetection
from src.inference.engine import InferenceEngine


class FakeDetector:
    def __init__(self, status="no_hand"):
        self.status = status

    def detect(self, rgb):
        if self.status == "ok":
            points = np.zeros((21, 3), dtype=np.float32)
            points[:, :2] = 0.5
            return HandDetection("ok", np.zeros(63, dtype=np.float32), "Left", points)
        return HandDetection(self.status)


class FakeCapture:
    def __init__(self, opened, frames):
        self.opened = opened
        self.frames = list(frames)
        self.released = False

    def isOpened(self):
        return self.opened

    def read(self):
        return self.frames.pop(0) if self.frames else (False, None)

    def release(self):
        self.released = True


def test_engine_reports_no_hand_ambiguous_and_classifier_missing():
    frame = np.zeros((20, 20, 3), dtype=np.uint8)
    assert InferenceEngine(FakeDetector("no_hand")).predict_rgb(frame)["status"] == "no_hand"
    assert InferenceEngine(FakeDetector("ambiguous_hands")).predict_rgb(frame)["status"] == "ambiguous_hands"
    missing = InferenceEngine(FakeDetector("ok")).predict_rgb(frame)
    assert missing["status"] == "classifier_unavailable"
    assert missing["landmarks"].shape == (21, 3)
    assert missing["latency_ms"] >= 0


def test_invalid_image_and_frame_visualization(tmp_path):
    engine = InferenceEngine(FakeDetector("no_hand"))
    assert engine.predict_image(tmp_path / "absent.jpg")["status"] == "invalid_image"
    frame = np.zeros((80, 80, 3), dtype=np.uint8)
    output, result = process_frame(frame, InferenceEngine(FakeDetector("ok")))
    assert result["status"] == "classifier_unavailable"
    assert not np.array_equal(output, frame)


def test_capture_must_return_a_valid_frame_and_release_on_failure():
    fake = FakeCapture(False, [])
    with pytest.raises(CaptureError, match="could not open"):
        capture_first_frame(0, capture_factory=lambda *_: fake)
    assert fake.released

    fake = FakeCapture(True, [(False, None), (True, None)])
    with pytest.raises(CaptureError, match="no valid frame"):
        capture_first_frame(0, capture_factory=lambda *_: fake, read_attempts=2)
    assert fake.released


def test_capture_returns_only_a_valid_frame():
    frame = np.zeros((12, 16, 3), dtype=np.uint8)
    fake = FakeCapture(True, [(True, frame)])
    capture, result = capture_first_frame(1, capture_factory=lambda *_: fake)
    assert capture is fake
    assert result.shape == (12, 16, 3)
    capture.release()
