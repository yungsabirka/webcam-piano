import threading
import time

import cv2
import numpy as np
import pytest

from webcam_piano.camera import (
    Camera,
    CameraError,
    configure,
    measure_frame_rate,
    pixel_format_of,
    short_exposure,
)


class FakeCapture:
    """Hands out one frame each time the test allows it, then fails."""

    def __init__(self, frames: int):
        self.remaining = frames
        self.allowed = threading.Semaphore(0)
        self.released = False

    def read(self):
        self.allowed.acquire(timeout=5)
        if self.remaining == 0:
            return False, None
        self.remaining -= 1
        return True, np.full((2, 2, 3), self.remaining, np.uint8)

    def release(self):
        self.released = True


def test_returns_only_the_newest_frame():
    capture = FakeCapture(frames=3)
    with Camera(capture) as camera:
        capture.allowed.release(3)
        frame = camera.next_frame(after=2)
        assert frame.number == 3
        assert frame.image[0, 0, 0] == 0
        capture.allowed.release()
    assert capture.released


def test_reports_a_camera_that_stops():
    capture = FakeCapture(frames=1)
    with Camera(capture) as camera:
        capture.allowed.release(2)
        with pytest.raises(CameraError):
            camera.next_frame(after=1)


def test_reports_a_camera_that_hangs():
    capture = FakeCapture(frames=1)
    with Camera(capture) as camera:
        with pytest.raises(CameraError):
            camera.next_frame(timeout=0.05)
        capture.allowed.release()


@pytest.mark.parametrize("works", [True, False])
def test_opens_the_settings_while_the_camera_runs(works):
    capture = FakeCapture(frames=2)
    changes = []
    capture.set = lambda *change: changes.append(change) or works
    with Camera(capture) as camera:
        capture.allowed.release()
        assert camera.next_frame().number == 1
        assert camera.open_settings() == works
        capture.allowed.release()
        assert camera.next_frame(after=1).number == 2
        capture.allowed.release()
    assert changes == [(cv2.CAP_PROP_SETTINGS, 1)]


class SteadyCapture:
    """Sends a frame every 20 ms, in the given format."""

    def __init__(self, code: int = 0):
        self.code = code

    def read(self):
        time.sleep(0.02)
        return True, np.zeros((2, 2, 3), np.uint8)

    def get(self, prop):
        return float(self.code)


def test_measures_the_frame_rate():
    rate = measure_frame_rate(SteadyCapture(), seconds=0.3, warm_up=1)
    # Sleeping can take longer than asked on a busy computer, but never much less.
    assert 5 < rate < 55


def test_a_failing_camera_cannot_be_measured():
    capture = FakeCapture(frames=0)
    capture.allowed.release()
    with pytest.raises(CameraError):
        measure_frame_rate(capture)


def test_reads_the_pixel_format():
    assert pixel_format_of(SteadyCapture(cv2.VideoWriter.fourcc(*"MJPG"))) == "MJPG"
    assert pixel_format_of(SteadyCapture(0)) == "unknown"


class WindowsCapture:
    """Copies how OpenCV's DirectShow camera forgets the format when other settings change."""

    def __init__(self):
        self.settings = {}

    def set(self, prop, value):
        self.settings[prop] = value
        if prop in (cv2.CAP_PROP_FPS, cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT):
            self.settings.pop(cv2.CAP_PROP_FOURCC, None)


def test_keeps_the_pixel_format_on_windows():
    capture = WindowsCapture()
    configure(capture, 1280, 720, "MJPG")
    assert capture.settings[cv2.CAP_PROP_FOURCC] == cv2.VideoWriter.fourcc(*"MJPG")
    assert capture.settings[cv2.CAP_PROP_FRAME_WIDTH] == 1280
    assert capture.settings[cv2.CAP_PROP_FPS] == 30


def test_exposure_returns_to_automatic_after_an_error():
    capture = WindowsCapture()
    with pytest.raises(CameraError), short_exposure(capture):
        assert capture.settings[cv2.CAP_PROP_AUTO_EXPOSURE] == 0
        raise CameraError
    assert capture.settings[cv2.CAP_PROP_AUTO_EXPOSURE] == 1
