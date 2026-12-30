"""A keyboard that the app draws on the table, and that the mouse can move and resize."""

import json
from pathlib import Path

import cv2
import numpy as np

from webcam_piano.calibration import Page
from webcam_piano.model import default_path as model_path

KEYBOARD_CORNERS = [(0, 0), (1, 0), (1, 1), (0, 1)]
# Where those corners start, as a share of the camera's picture. The webcam faces the player,
# so the black keys are at the bottom, the low notes on the right, and the far end is narrower.
DEFAULT_CORNERS = [(0.80, 0.87), (0.20, 0.87), (0.26, 0.50), (0.74, 0.50)]
GRIP = 0.03  # how close to a corner the mouse grabs it, as a share of the picture's width
SMALLEST_AREA = 0.01  # as a share of the picture


def default_path() -> Path:
    return model_path().with_name("virtual_keyboard.json")


class VirtualKeyboard:
    """Its place is kept as the camera sees it, so it stays put when the picture is turned."""

    def __init__(self, path: Path | None = None):
        self._path = path or default_path()
        self._corners = self._load()
        self._grabbed: int | str | None = None
        self._mouse = np.zeros(2)

    def corners(self, rotated: bool = False) -> np.ndarray:
        return 1 - self._corners if rotated else self._corners

    def page(self, width: int, height: int, rotated: bool = False) -> Page:
        return Page(KEYBOARD_CORNERS, self.corners(rotated) * (width, height))

    def grab(self, x: float, y: float) -> None:
        """Start dragging a corner or the whole keyboard. Takes a place in the camera's picture."""
        self._mouse = np.array([x, y])
        distances = np.linalg.norm(self._corners - self._mouse, axis=1)
        if distances.min() < GRIP:
            self._grabbed = int(distances.argmin())
        elif cv2.pointPolygonTest(self._corners.astype(np.float32), (x, y), False) >= 0:
            self._grabbed = "all"

    def drag(self, x: float, y: float) -> None:
        if self._grabbed is None:
            return
        change = np.array([x, y]) - self._mouse
        corners = self._corners.copy()
        if self._grabbed == "all":
            # Stop at the edge of the picture instead of squeezing the keyboard.
            change = np.clip(change, -corners.min(axis=0), 1 - corners.max(axis=0))
            corners += change
        else:
            corners[self._grabbed] += change
        if _is_usable(corners):
            self._corners = corners
            self._mouse = self._mouse + change

    def release(self) -> None:
        if self._grabbed is not None:
            self._grabbed = None
            self._save()

    def resize(self, factor: float) -> None:
        center = self._corners.mean(axis=0)
        corners = center + (self._corners - center) * factor
        if _is_usable(corners):
            self._corners = corners
            self._save()

    def reset(self) -> None:
        self._corners = np.array(DEFAULT_CORNERS)
        self._save()

    def _load(self) -> np.ndarray:
        try:
            corners = np.array(json.loads(self._path.read_text()), float)
        except (OSError, ValueError, TypeError):
            return np.array(DEFAULT_CORNERS)
        if corners.shape != (4, 2) or not _is_usable(corners):
            return np.array(DEFAULT_CORNERS)
        return corners

    def _save(self) -> None:
        try:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            self._path.write_text(json.dumps(self._corners.tolist()))
        except OSError:
            pass  # The keyboard still works. It only starts at its old place next time.


def _is_usable(corners: np.ndarray) -> bool:
    """Whether the corners are in the picture and form a shape that is not folded or flipped."""
    if not np.isfinite(corners).all() or corners.min() < 0 or corners.max() > 1:
        return False
    outline = corners.astype(np.float32)
    # The default corners run clockwise in the picture, which OpenCV counts as positive.
    area = cv2.contourArea(outline, oriented=True)
    return cv2.isContourConvex(outline) and area > SMALLEST_AREA
