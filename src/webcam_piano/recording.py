"""Saves the movements of the hands to a file, as points only and never as video.

The first line holds the picture's size, and the time from time.perf_counter() at the start. Every
other line holds one image: its time in seconds, the 21 points of each hand, and what has changed
since the image before: the virtual keyboard's corners, the notes being played, and in a guided test
the step. All points are in pixels as the camera sees them, whichever way round the window shows
them.
"""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class Recording:
    size: tuple[int, int]
    corners: np.ndarray | None  # the last ones in pixels, or None without a virtual keyboard
    frames: list[tuple[float, list[np.ndarray]]]


class Recorder:
    """Use as a context manager. Refuses to replace a file, so that no recording gets lost."""

    def __init__(self, path: Path):
        self._file = path.open("x", encoding="utf-8")
        self._start: float | None = None
        self._last: dict = {"corners": None}

    def __enter__(self) -> "Recorder":
        return self

    def __exit__(self, *exc_info) -> None:
        self._file.close()

    def add(
        self,
        time: float,
        hands: list[np.ndarray],
        size: tuple[int, int],
        corners: np.ndarray | None = None,
        **details,
    ) -> None:
        if self._start is None:
            self._start = time
            self._write({"size": size, "clock": time})
        points = [hand.round(1).tolist() for hand in hands]
        line = {"time": round(time - self._start, 4), "hands": points}
        details["corners"] = None if corners is None else corners.round(1).tolist()
        for name, value in details.items():
            if name not in self._last or self._last[name] != value:
                self._last[name] = line[name] = value
        self._write(line)

    def _write(self, line: dict) -> None:
        self._file.write(json.dumps(line, separators=(",", ":")) + "\n")


def load_recording(path: Path) -> Recording:
    with path.open(encoding="utf-8") as file:
        first, *lines = map(json.loads, file)
    frames = [(line["time"], [np.array(hand) for hand in line["hands"]]) for line in lines]
    # Older recordings hold the corners in the first line.
    known = [line["corners"] for line in (first, *lines) if line.get("corners")]
    return Recording(tuple(first["size"]), np.array(known[-1]) if known else None, frames)
