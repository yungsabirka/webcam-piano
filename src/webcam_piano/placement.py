"""Keeps the virtual piano on an empty table."""

import threading

import cv2
import numpy as np

from webcam_piano.hands import hand_mask
from webcam_piano.surface import Surface, find_surface, place_piano
from webcam_piano.virtual_keyboard import VirtualKeyboard

SEARCH_SECONDS = 0.3  # between two pictures while there is no piano
CHECK_SECONDS = 1.5  # between two pictures while there is one
STILL_COVERED = 0.7  # how much of the piano must lie on the table
MISSES = 2  # so many failed checks in a row take the piano away


class TablePlacer:
    """Looks for the table in a background thread, because one picture takes a while."""

    def __init__(self, keyboard: VirtualKeyboard, estimate_depth):
        self._keyboard = keyboard
        self._estimate_depth = estimate_depth
        self._thread: threading.Thread | None = None
        self._result: tuple[Surface | None, np.ndarray] | None = None
        self._next = 0.0
        self._misses = 0

    def update(self, image: np.ndarray, hands: list[np.ndarray], time: float) -> None:
        """Takes the picture and the hands as the camera sees them."""
        if self._thread and not self._thread.is_alive():
            self._thread = None
            if self._result:
                self._use(*self._result)
            wait = CHECK_SECONDS if self._keyboard.is_placed else SEARCH_SECONDS
            self._next = time + wait
        # A piano that the player has put somewhere stays there.
        if self._thread is None and time >= self._next and not self._keyboard.is_held_in_place:
            self._result = None
            self._thread = threading.Thread(
                target=self._look, args=(image.copy(), list(hands)), daemon=True
            )
            self._thread.start()

    def close(self) -> None:
        # Ending the program while the network still runs can crash it.
        if self._thread:
            self._thread.join(timeout=5)

    def _look(self, image: np.ndarray, hands: list[np.ndarray]) -> None:
        depth = self._estimate_depth(image)
        mask = hand_mask(image.shape[:2], hands)
        size = (depth.shape[1], depth.shape[0])
        hidden = cv2.resize(mask, size, interpolation=cv2.INTER_NEAREST) > 0
        hidden = cv2.dilate(hidden.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        self._result = find_surface(depth, hidden), hidden

    def _use(self, surface: Surface | None, hidden: np.ndarray) -> None:
        if self._keyboard.is_held_in_place:
            return
        if self._keyboard.is_placed:
            share = _share_on_table(self._keyboard.corners(), surface, hidden)
            if share is None or share >= STILL_COVERED:
                self._misses = 0
                return
            self._misses += 1
            if self._misses < MISSES:
                return
        self._misses = 0
        self._keyboard.place(place_piano(surface) if surface else None)


def _share_on_table(
    corners: np.ndarray, surface: Surface | None, hidden: np.ndarray
) -> float | None:
    """Return how much of the visible piano lies on the table, or None if hands hide it."""
    area = np.zeros(hidden.shape, np.uint8)
    size = (hidden.shape[1], hidden.shape[0])
    cv2.fillConvexPoly(area, np.rint(corners * size).astype(np.int32), 1)
    visible = (area > 0) & ~hidden
    if visible.sum() < 0.3 * area.sum():
        return None
    return float(surface.mask[visible].mean()) if surface else 0.0
