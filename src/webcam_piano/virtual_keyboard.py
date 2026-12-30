"""A keyboard on the table that the fingers or the mouse place, and that the mouse can change."""

import cv2
import numpy as np

from webcam_piano.calibration import Page

KEYBOARD_CORNERS = [(0, 0), (1, 0), (1, 1), (0, 1)]
# The webcam faces the player, so the black keys are at the bottom and the low notes on the right.
# Lines that run away from the camera on the table seem to meet at this point, as shares of the
# picture. The height is a guess that fits a laptop screen tilted toward the table.
VANISHING_POINT = (0.5, -0.7)
FOCAL_LENGTH = 1.4  # typical for a laptop webcam, compared to the picture's height
KEY_LENGTH = 0.8  # of a real piano, compared to the width of one octave
SHORTEST_KEYS = 0.45  # when there is no more room, in the same way
FINGERS_AT = 0.85  # where on the keys the fingers lie that place the piano, 1 is the near end
FINGERS_AT_LEAST = 0.4  # when there is no more room, in the same way
MOST_CUT = 0.45  # how much narrower it may get to fit, compared to the way between the fingers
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

    def place(self, corners: np.ndarray) -> None:
        self._corners = corners
        self._grabbed = None

    def corners(self, rotated: bool = False) -> np.ndarray:
        return 1 - self._corners if rotated else self._corners

    def page(self, width: int, height: int, rotated: bool = False) -> Page | None:
        if not self.is_placed:
            return None
        return Page(KEYBOARD_CORNERS, self.corners(rotated) * (width, height))

    def grab(self, x: float, y: float) -> None:
        """Take hold of a corner or the whole keyboard, or start one if there is none.

        Takes a place in the camera's picture, as shares of its size.
        """
        self._start = self._pointer = np.array([x, y])
        if not self.is_placed:
            self._grabbed = "new"
            return
        self._grabbed = "all"
        distances = np.linalg.norm(self._corners - self._pointer, axis=1)
        if distances.min() < GRIP:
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


def corners_from_ends(left, right, aspect: float) -> np.ndarray | None:
    """Return the keyboard whose sides are at two fingertips, or None if there is no room for it.

    It is a real rectangle on the table, so it also turns with the fingers. Where it would not fit
    in the picture, its keys get shorter, then it moves toward the player, and a side that sticks
    out moves inward.
    """
    ends = _to_plane(np.array([left, right], float), aspect)
    whole = ends[1] - ends[0]
    length, fingers_at, cut = KEY_LENGTH, FINGERS_AT, np.zeros(2)
    while cut.sum() < MOST_CUT:
        left, right = ends[0] + cut[0] * whole, ends[1] - cut[1] * whole
        width = right - left
        away = length * np.array([width[1], -width[0]])  # from the player toward the camera
        far, near = fingers_at * away, (fingers_at - 1) * away
        plane = np.array([right + far, left + far, left + near, right + near])
        is_in_front = (plane[:, 1] > 0.05).all()  # and not behind the camera
        if is_in_front:
            corners = _to_picture(plane, aspect)
            if _is_usable(corners):
                return corners
            cut += 0.02 * np.array([corners[:, 0].min() < 0, corners[:, 0].max() > 1])
        if not is_in_front or corners[:, 1].max() > 1:
            if length > SHORTEST_KEYS:
                length -= 0.05
            elif fingers_at > FINGERS_AT_LEAST:
                fingers_at -= 0.05
            else:
                return None
        elif corners[:, 0].min() >= 0 and corners[:, 0].max() <= 1:
            return None  # it fits, but has no sensible shape
    return None


def _tilt() -> tuple[float, float]:
    """The sine and cosine of the camera's angle below the horizon."""
    angle = np.arctan2(VANISHING_POINT[1] * -1 + 0.5, FOCAL_LENGTH)
    return np.sin(angle), np.cos(angle)


def _to_plane(places: np.ndarray, aspect: float) -> np.ndarray:
    """Turn places in the picture into places on the table.

    They are measured from below the camera, to the right and toward the player, and compared to
    the camera's height.
    """
    sin, cos = _tilt()
    x = (places[:, 0] - 0.5) * aspect / FOCAL_LENGTH
    y = (places[:, 1] - 0.5) / FOCAL_LENGTH
    down = y * cos + sin
    return np.stack([x / down, (cos - y * sin) / down], axis=1)


def _to_picture(plane: np.ndarray, aspect: float) -> np.ndarray:
    sin, cos = _tilt()
    depth = plane[:, 1] * cos + sin
    x = plane[:, 0] / depth
    y = (cos - plane[:, 1] * sin) / depth
    return np.stack([x * FOCAL_LENGTH / aspect + 0.5, y * FOCAL_LENGTH + 0.5], axis=1)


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
