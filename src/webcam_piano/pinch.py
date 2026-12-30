"""Notices when a thumb and an index finger touch, and follows them until they part."""

import numpy as np

from webcam_piano.hands import palm_width
from webcam_piano.tracker import INDEX_FINGERTIP

THUMB_TIP = 4
# Distances between the two fingertips, compared to the width of the palm. The gap between the
# numbers keeps a trembling hand from starting and ending again and again.
CLOSED = 0.3
OPEN = 0.5
# Seconds that the fingers have to be closed or open before it counts.
HOLD = 0.12
LOST = 0.7  # how long the hand may be out of sight
REACH = 3.0  # how far a hand may jump between two pictures, in palm widths


class Pinch:
    def __init__(self):
        self.point: np.ndarray | None = None  # where the fingers touch, while they do
        self._candidate: np.ndarray | None = None
        self._closed_since: float | None = None
        self._open_since: float | None = None
        self._last_seen = 0.0

    def update(self, hands: list[np.ndarray], time: float) -> str | None:
        """Return "start", "move" or "end" when that happens."""
        if self.point is None:
            return self._look_for_start(hands, time)
        hand = _nearest(hands, self.point)
        if hand is None:
            return self._end() if time - self._last_seen > LOST else None
        self._last_seen = time
        if _gap(hand) > OPEN:
            if self._open_since is None:
                self._open_since = time
            # The point stays where the fingers were before they parted.
            return self._end() if time - self._open_since >= HOLD else None
        self._open_since = None
        self.point = _middle(hand)
        return "move"

    def _look_for_start(self, hands: list[np.ndarray], time: float) -> str | None:
        closed = [hand for hand in hands if _gap(hand) < CLOSED]
        hand = closed[0] if self._candidate is None and closed else None
        if self._candidate is not None:
            hand = _nearest(closed, self._candidate)
        if hand is None:
            self._candidate = self._closed_since = None
            return None
        self._candidate = _middle(hand)
        if self._closed_since is None:
            self._closed_since = time
        if time - self._closed_since < HOLD:
            return None
        self.point, self._candidate = self._candidate, None
        self._closed_since = self._open_since = None
        self._last_seen = time
        return "start"

    def _end(self) -> str:
        self.point = None
        self._open_since = None
        return "end"


def _gap(hand: np.ndarray) -> float:
    return float(np.linalg.norm(hand[THUMB_TIP] - hand[INDEX_FINGERTIP])) / palm_width(hand)


def _middle(hand: np.ndarray) -> np.ndarray:
    return (hand[THUMB_TIP] + hand[INDEX_FINGERTIP]) / 2


def _nearest(hands: list[np.ndarray], point: np.ndarray) -> np.ndarray | None:
    if not hands:
        return None
    hand = min(hands, key=lambda hand: np.linalg.norm(_middle(hand) - point))
    near = np.linalg.norm(_middle(hand) - point) <= REACH * palm_width(hand)
    return hand if near else None
