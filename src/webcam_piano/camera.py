"""Reads the webcam in the background and keeps only the newest frame."""

import os
import sys
import threading
from contextlib import contextmanager
from dataclasses import dataclass
from time import perf_counter

# Without this, opening a webcam through Media Foundation can take a minute. OpenCV
# reads it when it loads, so it has to be set before the import.
os.environ.setdefault("OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS", "0")

import cv2  # noqa: E402
import numpy as np  # noqa: E402

# DirectShow comes first because it opens a camera much faster.
BACKENDS = (
    {"DirectShow": cv2.CAP_DSHOW, "MediaFoundation": cv2.CAP_MSMF}
    if sys.platform == "win32"
    else {"default": cv2.CAP_ANY}
)
DEFAULT_BACKEND = next(iter(BACKENDS))
HAS_SETTINGS = DEFAULT_BACKEND == "DirectShow"


class CameraError(Exception):
    """The webcam could not be opened, or it stopped sending images."""


@dataclass(frozen=True)
class Frame:
    image: np.ndarray  # BGR, as OpenCV delivers it
    time: float  # seconds, from time.perf_counter()
    number: int


def open_capture(
    index: int,
    width: int = 1280,
    height: int = 720,
    pixel_format: str = "MJPG",
    backend: str = DEFAULT_BACKEND,
) -> cv2.VideoCapture:
    capture = cv2.VideoCapture(index, BACKENDS[backend])
    if not capture.isOpened():
        capture.release()
        raise CameraError(
            f"Could not open camera {index}. Close other apps that use it, "
            "or choose another one with --camera 1."
        )
    configure(capture, width, height, pixel_format)
    return capture


def configure(capture, width: int, height: int, pixel_format: str) -> None:
    # Many webcams reach 30 frames per second at 1280x720 only with MJPG. The format
    # must come last: on Windows, OpenCV drops it when the size or rate changes.
    capture.set(cv2.CAP_PROP_FPS, 30)
    capture.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    capture.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    capture.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter.fourcc(*pixel_format))


@contextmanager
def short_exposure(capture):
    """Stop the camera from slowing down in the dark, then return it to automatic."""
    capture.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0)
    capture.set(cv2.CAP_PROP_EXPOSURE, -6)  # 2 to the power of -6, so 1/64 second
    try:
        yield
    finally:
        capture.set(cv2.CAP_PROP_AUTO_EXPOSURE, 1)


def pixel_format_of(capture) -> str:
    """The format the camera really uses, which can differ from the one asked for."""
    code = int(capture.get(cv2.CAP_PROP_FOURCC))
    text = "".join(chr((code >> shift) & 0xFF) for shift in (0, 8, 16, 24))
    return text if text.isascii() and text.isprintable() else "unknown"


def measure_frame_rate(capture, seconds: float = 2, warm_up: int = 10) -> float:
    """Read frames as fast as the camera sends them and return the frames per second."""
    for _ in range(warm_up):
        if not capture.read()[0]:
            raise CameraError("The camera stopped sending images.")
    frames = 0
    started = perf_counter()
    while (elapsed := perf_counter() - started) < seconds:
        if not capture.read()[0]:
            raise CameraError("The camera stopped sending images.")
        frames += 1
    return frames / elapsed


class Camera:
    """Use as a context manager. Takes any object with OpenCV's read() and release()."""

    def __init__(self, capture):
        self._capture = capture
        self._changed = threading.Condition()
        self._latest: Frame | None = None
        self._running = True
        self._wants_settings = False
        self._thread = threading.Thread(target=self._read_frames, daemon=True)

    def __enter__(self) -> "Camera":
        self._thread.start()
        return self

    def __exit__(self, *exc_info) -> None:
        self._running = False
        self._thread.join(timeout=2)
        # Releasing while a read is still stuck can crash OpenCV.
        if not self._thread.is_alive():
            self._capture.release()

    def next_frame(self, after: int = 0, timeout: float = 5) -> Frame:
        """Wait for a frame newer than number `after`. Older unread frames are skipped."""

        def ready() -> bool:
            return not self._running or (self._latest is not None and self._latest.number > after)

        with self._changed:
            arrived = self._changed.wait_for(ready, timeout)
            if not arrived or self._latest is None or self._latest.number <= after:
                raise CameraError("The camera stopped sending images.")
            return self._latest

    def open_settings(self) -> None:
        """Show the window with the camera's own settings. Only Windows has one."""
        self._wants_settings = True

    def _read_frames(self) -> None:
        number = 0
        while self._running:
            if self._wants_settings:
                self._wants_settings = False
                # Here, because OpenCV does not allow it during a read. It returns at once.
                self._capture.set(cv2.CAP_PROP_SETTINGS, 1)
            ok, image = self._capture.read()
            with self._changed:
                if ok:
                    number += 1
                    self._latest = Frame(image, perf_counter(), number)
                else:
                    self._running = False
                self._changed.notify_all()
