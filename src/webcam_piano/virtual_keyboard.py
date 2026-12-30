"""A keyboard that the app draws on the table, and that the mouse can move and resize."""

import cv2
import numpy as np

from webcam_piano.calibration import Page

KEYBOARD_CORNERS = [(0, 0), (1, 0), (1, 1), (0, 1)]
# A place to use without a table, as shares of the camera's picture. The webcam faces the player,
# so the black keys are at the bottom, the low notes on the right, and the far end is narrower.
DEFAULT_CORNERS = [(0.80, 0.87), (0.20, 0.87), (0.26, 0.50), (0.74, 0.50)]
GRIP = 0.03  # how close to a corner the mouse grabs it, as a share of the picture's width
SMALLEST_AREA = 0.01  # as a share of the picture


class VirtualKeyboard:
    """Its place is kept as the camera sees it, so it stays put when the picture is turned."""

    def __init__(self):
        self._corners: np.ndarray | None = None
        self._grabbed: int | str | None = None
        self._mouse = np.zeros(2)
        self.is_held_in_place = False  # after the player has moved or resized it

    @property
    def is_placed(self) -> bool:
        return self._corners is not None

    def place(self, corners) -> None:
        """Put the keyboard somewhere, or take it away with None."""
        if corners is not None:
            corners = np.array(corners, float)
            if not _is_usable(corners):
                corners = None
        self._corners = corners
        self._grabbed = None

    def find_again(self) -> None:
        self.place(None)
        self.is_held_in_place = False

    def corners(self, rotated: bool = False) -> np.ndarray:
        return 1 - self._corners if rotated else self._corners

    def page(self, width: int, height: int, rotated: bool = False) -> Page | None:
        if not self.is_placed:
            return None
        return Page(KEYBOARD_CORNERS, self.corners(rotated) * (width, height))

    def grab(self, x: float, y: float) -> None:
        """Start dragging a corner or the whole keyboard. Takes a place in the camera's picture."""
        if not self.is_placed:
            return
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
            self.is_held_in_place = True

    def release(self) -> None:
        self._grabbed = None

    def resize(self, factor: float) -> None:
        if not self.is_placed:
            return
        center = self._corners.mean(axis=0)
        corners = center + (self._corners - center) * factor
        if _is_usable(corners):
            self._corners = corners
            self.is_held_in_place = True


def _is_usable(corners: np.ndarray) -> bool:
    """Whether the corners are in the picture and form a shape that is not folded or flipped."""
    if not np.isfinite(corners).all() or corners.min() < 0 or corners.max() > 1:
        return False
    outline = corners.astype(np.float32)
    # The default corners run clockwise in the picture, which OpenCV counts as positive.
    area = cv2.contourArea(outline, oriented=True)
    return cv2.isContourConvex(outline) and area > SMALLEST_AREA
