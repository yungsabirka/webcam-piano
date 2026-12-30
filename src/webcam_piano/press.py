"""Decides from the movement of the index fingers when they press and lift.

One camera cannot measure how far a finger is above the table. But the webcam looks down at the
hands, so a falling fingertip moves down in its picture. A press is a quick fall that suddenly
stops. Many people move the whole hand when they tap, so the knuckle may fall as well.
"""

from dataclasses import dataclass
from math import pi

import numpy as np

from webcam_piano.tracker import INDEX_FINGERTIP

INDEX_KNUCKLE, LITTLE_KNUCKLE = 5, 17


@dataclass(frozen=True)
class PressSettings:
    """Distances are in palm widths (about 7 cm), so they fit any camera distance."""

    # Chosen with a recording of 39 real taps, so that gentle ones count too.
    fall: float = 0.19  # the shortest fall that counts as a press
    longest_fall: float = 1.0  # a longer one is a whole arm that moves
    speed: float = 1.2  # the lowest top speed of that fall, per second
    stop: float = 0.5  # the fall ends when the speed drops to this share of the top speed
    lift: float = 0.14  # how far the finger rises before the note ends
    knuckle: float = 0.0  # how much of the knuckle's own movement to leave out, from 0 to 1
    steep: float = 1.0  # how much the finger has to fall compared to its movement sideways
    settle: float = 0.5  # seconds that a new hand has to be seen before it can play
    lost: float = 0.25  # seconds until a hand that is not seen any more lets go


class OneEuroFilter:
    """Calms small jitter but follows quick movements (Casiez et al., 2012)."""

    def __init__(self, min_cutoff: float = 2.0, beta: float = 5.0, speed_cutoff: float = 10.0):
        self._min_cutoff = min_cutoff
        self._beta = beta
        self._speed_cutoff = speed_cutoff
        self._time: float | None = None
        self.value = 0.0
        self.speed = 0.0

    def update(self, value: float, time: float) -> None:
        if self._time is None:
            self._time, self.value = time, value
            return
        step = time - self._time
        if step <= 0:
            return
        self._time = time
        self.speed += _weight(self._speed_cutoff, step) * ((value - self.value) / step - self.speed)
        cutoff = self._min_cutoff + self._beta * abs(self.speed)
        self.value += _weight(cutoff, step) * (value - self.value)


def _weight(cutoff: float, step: float) -> float:
    return 1 / (1 + 1 / (2 * pi * cutoff * step))


class Finger:
    """The index finger of one hand."""

    def __init__(self, settings: PressSettings):
        self._settings = settings
        self._height = OneEuroFilter()  # grows as the fingertip falls
        self._first_seen = 0.0
        self._fallen = 0.0
        self._width = 0.0
        self._points = np.zeros((2, 2))
        self._start = 0.0  # where the current fall began
        self._start_x = 0.0
        self._top_speed = 0.0
        self._lowest = 0.0  # the lowest place since the press
        self.is_down = False
        self.palm = np.zeros(2)
        self.seen = 0.0

    def update(self, hand: np.ndarray, time: float, down: int) -> str | None:
        """Return "press", "lift" or None."""
        first = self.seen == 0.0
        self.palm = hand[INDEX_KNUCKLE]
        self.seen = time
        width = max(float(np.linalg.norm(hand[INDEX_KNUCKLE] - hand[LITTLE_KNUCKLE])), 1.0)
        points = hand[[INDEX_FINGERTIP, INDEX_KNUCKLE]]
        if first:
            self._first_seen = time
            self._width, self._points = width, points
        # Add up the movements, so that a trembling palm width does not look like one.
        self._width += 0.2 * (width - self._width)
        fingertip, knuckle = (points - self._points)[:, 1] * down / self._width
        self._fallen += float(fingertip - self._settings.knuckle * knuckle)
        self._points = points
        self._height.update(self._fallen, time)
        value, speed = self._height.value, self._height.speed
        x = float(points[0, 0])
        if first:
            self._start, self._start_x = value, x

        if self.is_down:
            self._lowest = max(self._lowest, value)
            if self._lowest - value > self._settings.lift:
                self.is_down = False
                self._start, self._start_x, self._top_speed = value, x, 0.0
                return "lift"
            return None

        if speed <= 0:
            stopped = self._is_tap(value, x)
            self._start, self._start_x, self._top_speed = value, x, 0.0
        else:
            self._top_speed = max(self._top_speed, speed)
            stopped = speed < self._settings.stop * self._top_speed and self._is_tap(value, x)
        if stopped:
            self.is_down = True
            self._lowest = value
            return "press"
        return None

    def _is_tap(self, value: float, x: float) -> bool:
        fall = value - self._start
        sideways = abs(x - self._start_x) / self._width
        return (
            self._settings.fall <= fall <= self._settings.longest_fall
            and self.seen - self._first_seen >= self._settings.settle
            and self._top_speed >= self._settings.speed
            and fall >= self._settings.steep * sideways
        )


@dataclass(frozen=True)
class Event:
    kind: str  # "press" or "lift"
    finger: Finger
    fingertip: np.ndarray | None  # None when the hand is not seen any more


class PressDetector:
    def __init__(self, settings: PressSettings | None = None):
        self._settings = settings or PressSettings()
        self._fingers: list[Finger] = []

    def update(self, hands: list[np.ndarray], time: float, down: int = 1) -> list[Event]:
        """`down` is 1 if a falling finger moves down in the picture, or -1 if it moves up."""
        events = []
        waiting = list(self._fingers)
        for hand in hands:
            finger = self._find(hand, waiting)
            if finger is None:
                finger = Finger(self._settings)
                self._fingers.append(finger)
            else:
                waiting.remove(finger)
            if kind := finger.update(hand, time, down):
                events.append(Event(kind, finger, hand[INDEX_FINGERTIP]))
        for finger in waiting:
            if time - finger.seen > self._settings.lost:
                self._fingers.remove(finger)
                if finger.is_down:
                    events.append(Event("lift", finger, None))
        return events

    def _find(self, hand: np.ndarray, fingers: list[Finger]) -> Finger | None:
        """MediaPipe may swap the hands' order, so match each one to the nearest known palm."""

        def distance(finger: Finger) -> float:
            return float(np.linalg.norm(finger.palm - hand[INDEX_KNUCKLE]))

        nearest = min(fingers, key=distance, default=None)
        reach = 1.5 * float(np.linalg.norm(hand[INDEX_KNUCKLE] - hand[LITTLE_KNUCKLE]))
        return nearest if nearest is not None and distance(nearest) < reach else None
