"""Saves what the window shows as a small video, without slowing down the piano."""

from pathlib import Path
from queue import Full, Queue
from threading import Thread

import cv2
import numpy as np

FRAME_RATE = 15
WIDTH = 960


class VideoSaver:
    """Use as a context manager. The video keeps the real speed when the camera's speed changes."""

    def __init__(self, path: Path):
        self._path = path
        self._start: float | None = None
        self._count = 0
        self._queue: Queue = Queue(maxsize=30)
        self._thread = Thread(target=self._write, daemon=True)
        self.failed = False

    def __enter__(self) -> "VideoSaver":
        self._thread.start()
        return self

    def __exit__(self, *exc_info) -> None:
        self._queue.put(None)
        self._thread.join()

    def add(self, image: np.ndarray, time: float) -> None:
        if self._start is None:
            self._start = time
        due = int((time - self._start) * FRAME_RATE) + 1
        copies = due - self._count
        if copies <= 0:
            return
        height = round(image.shape[0] * WIDTH / image.shape[1] / 2) * 2
        small = cv2.resize(image, (WIDTH, height), interpolation=cv2.INTER_AREA)
        try:
            self._queue.put_nowait((small, copies))
        except Full:
            return  # the next image fills the gap
        self._count = due

    def _write(self) -> None:
        writer = None
        while (item := self._queue.get()) is not None:
            image, copies = item
            if writer is None:
                size = (image.shape[1], image.shape[0])
                code = cv2.VideoWriter.fourcc(*"mp4v")
                writer = cv2.VideoWriter(str(self._path), code, FRAME_RATE, size)
                self.failed = not writer.isOpened()
            if not self.failed:
                for _ in range(copies):
                    writer.write(image)
        if writer is not None:
            writer.release()
