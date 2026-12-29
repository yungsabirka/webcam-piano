import threading

import numpy as np
import pytest

from webcam_piano.camera import Camera, CameraError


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
