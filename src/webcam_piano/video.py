"""Saves what the window or the camera shows as a video, without slowing down the piano."""

from math import ceil
from pathlib import Path
from queue import Full, Queue
from threading import Thread

import cv2
import numpy as np

FRAME_RATE = 15
WIDTH = 960


class VideoSaver:
    """Use as a context manager. The video keeps the real speed when the camera's speed changes."""

    def __init__(self, path: Path, width: int = WIDTH, frame_rate: int = FRAME_RATE):
        self._path = path
        self._width = width
        self._frame_rate = frame_rate
        self._start: float | None = None
        self._count = 0
        self._last: np.ndarray | None = None
        self._queue: Queue = Queue(maxsize=30)
        self._thread = Thread(target=self._write, daemon=True)
        self.failed = False

    def __enter__(self) -> "VideoSaver":
        self._thread.start()
        return self

    def __exit__(self, *exc_info) -> None:
        if self._last is not None:
            self._queue.put((self._last, 1))
        self._queue.put(None)
        self._thread.join()

    def add(self, image: np.ndarray, time: float) -> None:
        """The image must not be changed afterwards."""
        if self._start is None:
            self._start = time
        # The image before stays until now, so that no image appears before its time.
        due = ceil((time - self._start) * self._frame_rate - 1e-6)
        if self._last is not None and due > self._count:
            try:
                self._queue.put_nowait((self._last, due - self._count))
                self._count = due
            except Full:
                pass  # the next image fills the gap
        self._last = image

    def _write(self) -> None:
        writer = None
        while (item := self._queue.get()) is not None:
            image, copies = item
            if writer is None:
                height = round(image.shape[0] * self._width / image.shape[1] / 2) * 2
                size = (self._width, height)
                code = cv2.VideoWriter.fourcc(*"mp4v")
                writer = cv2.VideoWriter(str(self._path), code, self._frame_rate, size)
                self.failed = not writer.isOpened()
            if not self.failed:
                if image.shape[1::-1] != size:
                    image = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
                for _ in range(copies):
                    writer.write(image)
        if writer is not None:
            writer.release()
