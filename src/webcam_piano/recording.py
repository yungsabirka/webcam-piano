"""Saves the movements of the hands to a file, as points only and never as video.

The first line holds the picture's size and the virtual keyboard's corners. Every other line
holds one image: its time in seconds and the 21 points of each hand, in pixels as the camera
sees them, whichever way round the window shows them.
"""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class Recording:
    size: tuple[int, int]
    corners: np.ndarray | None  # in pixels, or None if the printed keyboard was used
    frames: list[tuple[float, list[np.ndarray]]]


class Recorder:
    """Use as a context manager. Refuses to replace a file, so that no recording gets lost."""

    def __init__(self, path: Path):
        self._file = path.open("x", encoding="utf-8")
        self._start: float | None = None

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
    ) -> None:
        if self._start is None:
            self._start = time
            corners = None if corners is None else corners.round(1).tolist()
            self._write({"size": size, "corners": corners})
        points = [hand.round(1).tolist() for hand in hands]
        self._write({"time": round(time - self._start, 4), "hands": points})

    def _write(self, line: dict) -> None:
        self._file.write(json.dumps(line, separators=(",", ":")) + "\n")


def load_recording(path: Path) -> Recording:
    with path.open(encoding="utf-8") as file:
        first = json.loads(next(file))
        frames = [
            (line["time"], [np.array(hand) for hand in line["hands"]])
            for line in map(json.loads, file)
        ]
    corners = first["corners"]
    return Recording(tuple(first["size"]), None if corners is None else np.array(corners), frames)
