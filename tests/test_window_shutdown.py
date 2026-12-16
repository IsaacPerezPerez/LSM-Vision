"""Static application exit paths must release the camera and close windows."""
import cv2
import numpy as np
import pytest
import src.app.runner as runner


class ExclusiveCamera:
    busy = False

    def __init__(self):
        if type(self).busy:
            raise RuntimeError("Camera is still held by the previous session")
        type(self).busy = True
        self.released = False

    def release(self):
        self.released = True
        type(self).busy = False

    def read(self):
        raise AssertionError("An exit event must stop before reading another frame")


@pytest.fixture
def ui(monkeypatch):
    ExclusiveCamera.busy = False
    state = dict(key=-1, visible=1, cameras=[], windows_destroyed=0)
    frame = np.zeros((80, 120, 3), np.uint8)

    def acquire(*args, **kwargs):
        camera = ExclusiveCamera()
        state["cameras"].append(camera)
        return camera, frame

    def destroy():
        state["windows_destroyed"] += 1

    monkeypatch.setattr(runner, "capture_first_frame", acquire)
    monkeypatch.setattr(cv2, "imshow", lambda *a: None)
    monkeypatch.setattr(cv2, "waitKey", lambda *a: state["key"])
    monkeypatch.setattr(cv2, "getWindowProperty", lambda *a: state["visible"])
    monkeypatch.setattr(cv2, "destroyAllWindows", destroy)
    monkeypatch.setattr(runner, "process_frame", lambda f, e: (f, {"status": "no_hand"}))
    yield state
    assert not ExclusiveCamera.busy


@pytest.mark.parametrize("key,visible", [(ord("q"), 1), (ord("Q"), 1), (27, 1), (-1, 0)])
def test_static_exit_releases_camera_and_allows_reopen(ui, key, visible):
    ui.update(key=key, visible=visible)
    for _ in range(2):
        assert runner.run_app(None) == 0
        assert ui["cameras"][-1].released
    assert len(ui["cameras"]) == 2
    assert ui["windows_destroyed"] == 2


@pytest.mark.parametrize("error", [KeyboardInterrupt, RuntimeError])
def test_interruption_during_processing_releases_camera(ui, monkeypatch, error):
    def fail(*args):
        raise error()

    monkeypatch.setattr(runner, "process_frame", fail)
    with pytest.raises(error):
        runner.run_app(None)
    assert ui["cameras"][-1].released
    ui.update(key=27)
    monkeypatch.setattr(runner, "process_frame", lambda f, e: (f, {}))
    assert runner.run_app(None) == 0


def test_closed_native_window_error_is_an_exit(ui, monkeypatch):
    def missing(*args):
        raise cv2.error("Window already destroyed")

    monkeypatch.setattr(cv2, "getWindowProperty", missing)
    assert runner.run_app(None) == 0
    assert ui["cameras"][-1].released


def test_image_view_polls_close_button(ui, monkeypatch):
    ui.update(visible=0)
    monkeypatch.setattr(cv2, "imread", lambda *a: np.zeros((80, 120, 3), np.uint8))
    assert runner.run_app(None, image="fixture.jpg") == 0
    assert ui["windows_destroyed"] == 1
    assert not ui["cameras"]


def test_interrupt_during_first_read_releases_camera():
    class Interrupted(ExclusiveCamera):
        def isOpened(self):
            return True

        def read(self):
            raise KeyboardInterrupt()

    first = Interrupted()
    with pytest.raises(KeyboardInterrupt):
        runner.capture_first_frame(0, capture_factory=lambda *a: first)
    assert first.released
    assert not Interrupted.busy
