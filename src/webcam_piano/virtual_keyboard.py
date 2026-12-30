"""A keyboard that the player draws on the table with a pinch or the mouse, and can then move."""

import cv2
import numpy as np

from webcam_piano.calibration import Page

KEYBOARD_CORNERS = [(0, 0), (1, 0), (1, 1), (0, 1)]
# The webcam faces the player, so the black keys are at the bottom and the low notes on the right.
# Lines that run away from the camera on the table seem to meet at this point, as shares of the
# picture. The height is a guess that fits a laptop screen tilted toward the table.
VANISHING_POINT = (0.5, -0.7)
SHORTEST = 0.35  # the least length of the keys, as a share of the keyboard's width
# As shares of the picture's width.
NARROWEST = 0.3
SLIP = 0.05  # a shorter movement does not start a piano
HIGHEST = 0.55  # the near edge cannot go up farther, because the player sits there
GRIP = 0.03  # how close to a corner the mouse grabs it, as a share of the picture's width
SMALLEST_AREA = 0.01  # as a share of the picture


class VirtualKeyboard:
    """Its place is kept as the camera sees it, so it stays put when the picture is turned."""

    def __init__(self):
        self._corners: np.ndarray | None = None
        self._grabbed: int | str | None = None
        self._start = np.zeros(2)
        self._pointer = np.zeros(2)

    @property
    def is_placed(self) -> bool:
        return self._corners is not None

    @property
    def is_grabbed(self) -> bool:
        return self._grabbed is not None

    def remove(self) -> None:
        self._corners = None
        self._grabbed = None

    def corners(self, rotated: bool = False) -> np.ndarray:
        return 1 - self._corners if rotated else self._corners

    def page(self, width: int, height: int, rotated: bool = False) -> Page | None:
        if not self.is_placed:
            return None
        return Page(KEYBOARD_CORNERS, self.corners(rotated) * (width, height))

    def grab(self, x: float, y: float, corners_too: bool = True) -> None:
        """Take hold of the keyboard from anywhere, or start one if there is none.

        Takes a place in the camera's picture, as shares of its size. With `corners_too`, a place
        close to a corner takes only that corner.
        """
        self._start = self._pointer = np.array([x, y])
        if not self.is_placed:
            self._grabbed = "new"
            return
        self._grabbed = "all"
        distances = np.linalg.norm(self._corners - self._pointer, axis=1)
        if corners_too and distances.min() < GRIP:
            self._grabbed = int(distances.argmin())

    def drag(self, x: float, y: float, aspect: float = 16 / 9) -> None:
        """`aspect` is the picture's width divided by its height."""
        if self._grabbed is None:
            return
        if self._grabbed == "new":
            corners = corners_between(self._start, (x, y), aspect)
            if corners is not None and _is_usable(corners):
                self._corners = corners
            return
        pointer = np.array([x, y])
        if self._grabbed == "all":
            # At the edge of the picture, go as far as possible and slide along it.
            for directions in [(1, 1), (1, 0), (0, 1)]:
                change = (pointer - self._pointer) * directions
                for share in (1, 0.75, 0.5, 0.25):
                    target = self._pointer + share * change
                    corners = _slide(self._corners, self._pointer, target)
                    nearest, before = corners[:, 1].max(), self._corners[:, 1].max()
                    if _is_usable(corners) and nearest >= min(HIGHEST, before - 1e-6):
                        self._corners, self._pointer = corners, target
                        break
            return
        corners = self._corners.copy()
        corners[self._grabbed] += pointer - self._pointer
        if _is_usable(corners):
            self._corners = corners
            self._pointer = pointer

    def release(self) -> None:
        self._grabbed = None

    def resize(self, factor: float) -> None:
        if not self.is_placed:
            return
        center = self._corners.mean(axis=0)
        corners = center + (self._corners - center) * factor
        if _is_usable(corners):
            self._corners = corners


def corners_between(start, end, aspect: float) -> np.ndarray | None:
    """Return the keyboard with `start` and `end` in opposite corners, or None if both are close.

    It is a rectangle on the table, so its far end looks narrower in the picture. A movement that
    goes only sideways gives the width, and the keys then reach from there toward the camera.
    """
    (x1, y1), (x2, y2) = np.clip([start, end], 0, 1).tolist()
    center, horizon = VANISHING_POINT
    if abs(x2 - x1) < SLIP:
        return None
    if abs(x2 - x1) < NARROWEST:
        x2 = x1 + (NARROWEST if x2 > x1 else -NARROWEST)
        if not 0 <= x2 <= 1:  # there is only room on the other side
            x2 = 2 * x1 - x2
    top, bottom = min(y1, y2), max(y1, y2)
    length = SHORTEST * abs(x2 - x1) * aspect
    if bottom - top < length:
        bottom = min(top + length, 1)
        top = max(bottom - length, 0)
    # Each side is a line through the vanishing point. Keep its lower end in the picture.
    limit = (min(center, 1 - center) - 0.01) / (bottom - horizon)
    slopes = [(x1 - center) / (y1 - horizon), (x2 - center) / (y2 - horizon)]
    left, right = np.clip(sorted(slopes), -limit, limit).tolist()
    return np.array(
        [
            (center + slope * (y - horizon), y)
            for slope, y in [(right, bottom), (left, bottom), (left, top), (right, top)]
        ]
    )


def _slide(corners: np.ndarray, start: np.ndarray, end: np.ndarray) -> np.ndarray:
    """Move the keyboard on the table, so that it looks smaller farther from the camera."""

    def to_table(places: np.ndarray) -> np.ndarray:
        depth = 1 / np.maximum(places[..., 1:] - horizon, 0.1)
        return np.concatenate([(places[..., :1] - center) * depth, depth], axis=-1)

    center, horizon = VANISHING_POINT
    moved = to_table(corners) + to_table(end) - to_table(start)
    y = horizon + 1 / np.maximum(moved[:, 1], 1e-3)
    # Closer to the camera it looks wider. Shift it sideways rather than out of the picture.
    left, right = -center * moved[:, 1], (1 - center) * moved[:, 1]
    shift = np.maximum(left - moved[:, 0], 0).max() + np.minimum(right - moved[:, 0], 0).min()
    x = center + (moved[:, 0] + shift) / np.maximum(moved[:, 1], 1e-3)
    return np.stack([x, y], axis=1)


def _is_usable(corners: np.ndarray) -> bool:
    """Whether the corners are in the picture and form a shape that is not folded or flipped."""
    if not np.isfinite(corners).all() or corners.min() < -1e-9 or corners.max() > 1 + 1e-9:
        return False
    outline = corners.astype(np.float32)
    # The corners run clockwise in the picture, which OpenCV counts as positive.
    area = cv2.contourArea(outline, oriented=True)
    return cv2.isContourConvex(outline) and area > SMALLEST_AREA
