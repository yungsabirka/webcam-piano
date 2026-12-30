"""Notices when a thumb and an index finger touch, and follows them until they part."""

from collections import deque

import numpy as np

from webcam_piano.hands import palm_width
from webcam_piano.tracker import INDEX_FINGERTIP

THUMB_TIP = 4
# Distances between the two fingertips, compared to the width of the palm. Between CLOSED and OPEN
# the fingers are parting or trembling, so the point waits.
CLOSED = 0.33
OPEN = 0.45
# Times in seconds.
HOLD = 0.18  # how long the fingers have to touch before it counts
PART = 0.1  # how long they have to be open before it ends
CLOSING = 1.0  # only a hand that was open this recently can start, so a resting fist does not
SETTLE = 0.15  # the fingertips already drift this long before they visibly part
STILL = 0.6  # another hand that moves can take over from one that has been still for this long
LOST = 0.7  # how long the hand may be out of sight
MOVED = 0.25  # a movement that is not just trembling, in palm widths
REACH = 3.0  # how far a hand may jump between two pictures, in palm widths


class _Hand:
    def __init__(self, place: np.ndarray, time: float):
        self.place = place
        self.seen = time
        self.open_at = -np.inf
        self.closed_since: float | None = None
        self.closed_at = place

    def update(self, points: np.ndarray, time: float) -> None:
        self.place, self.seen = _middle(points), time
        self.gap = _gap(points)
        self.palm = palm_width(points)
        if self.gap > OPEN:
            self.open_at = time
        if self.gap >= CLOSED:
            self.closed_since = None
        elif self.closed_since is None:
            self.closed_since, self.closed_at = time, self.place

    def has_moved(self) -> bool:
        """Whether it has moved since the fingers touched, which a resting hand does not."""
        return float(np.linalg.norm(self.place - self.closed_at)) > MOVED * self.palm

    def has_just_pinched(self, time: float) -> bool:
        if self.closed_since is None or time - self.closed_since < HOLD:
            return False
        return self.closed_since - self.open_at < CLOSING


class Pinch:
    def __init__(self):
        self.point: np.ndarray | None = None  # where the fingers touch, while they do
        self.end: np.ndarray | None = None  # where the last pinch ended
        self._hands: list[_Hand] = []
        self._active: _Hand | None = None
        self._path: deque[tuple[float, np.ndarray]] = deque()
        self._parting_since: float | None = None

    def update(self, hands: list[np.ndarray], time: float) -> str | None:
        """Return "start", "move" or "end" when that happens."""
        self._match(hands, time)
        if self._active is None or self._is_still(time):
            for hand in self._hands:
                if hand is self._active or hand.seen < time or not hand.has_just_pinched(time):
                    continue
                if self._active is None or hand.has_moved():
                    return self._start(hand, time)
        if self._active is None:
            return None
        hand = self._active
        if hand.seen < time:
            return self._finish() if hand not in self._hands else None
        if hand.gap < CLOSED:
            self._parting_since = None
            self.point = hand.place
            self._path.append((time, hand.place))
            while time - self._path[0][0] > 2 * STILL:
                self._path.popleft()
            return "move"
        if self._parting_since is None:
            self._parting_since = time
        if hand.gap > OPEN and time - self._parting_since >= PART:
            return self._finish()
        return None

    def _match(self, hands: list[np.ndarray], time: float) -> None:
        """Follow each hand, because MediaPipe may swap their order."""
        waiting = list(self._hands)
        for points in hands:
            place = _middle(points)
            near = [
                hand
                for hand in waiting
                if np.linalg.norm(hand.place - place) <= REACH * palm_width(points)
            ]
            if near:
                hand = min(near, key=lambda hand: np.linalg.norm(hand.place - place))
                waiting.remove(hand)
            else:
                hand = _Hand(place, time)
                self._hands.append(hand)
            hand.update(points, time)
        self._hands = [hand for hand in self._hands if time - hand.seen <= LOST]

    def _start(self, hand: _Hand, time: float) -> str:
        self._active = hand
        self.point = hand.place
        self._path = deque([(time, hand.place)])
        self._parting_since = None
        hand.open_at = -np.inf  # it has to open before it can start again
        return "start"

    def _is_still(self, time: float) -> bool:
        if time - self._path[0][0] < STILL:
            return False
        recent = [place for moment, place in self._path if time - moment <= STILL]
        return not recent or np.ptp(recent, axis=0).max() < MOVED * self._active.palm

    def _finish(self) -> str:
        self.end = self.point
        if self._parting_since is not None:
            settled = [place for time, place in self._path if time <= self._parting_since - SETTLE]
            self.end = settled[-1] if settled else self._path[0][1]
        self.point = self._active = None
        return "end"


def _gap(hand: np.ndarray) -> float:
    return float(np.linalg.norm(hand[THUMB_TIP] - hand[INDEX_FINGERTIP])) / palm_width(hand)


def _middle(hand: np.ndarray) -> np.ndarray:
    return (hand[THUMB_TIP] + hand[INDEX_FINGERTIP]) / 2
