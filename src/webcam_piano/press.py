"""Decides from the movement of the fingertips when they press and lift.

One camera cannot measure how far a finger is above the table. But the webcam looks down at the
hands, so a falling fingertip moves down in its picture. A press is a quick fall that suddenly
stops. Many people move the whole hand when they tap, so all fingertips fall together. Then only
one of them plays. That is the index finger, unless another one clearly falls farther than the rest
of its hand.
"""

from collections import deque
from dataclasses import dataclass
from math import pi

import numpy as np

from webcam_piano.tracker import FINGERTIPS

INDEX = 1  # among the fingers of a hand, counted from the thumb
INDEX_KNUCKLE, MIDDLE_KNUCKLE, LITTLE_KNUCKLE = 5, 9, 17


@dataclass(frozen=True)
class PressSettings:
    """Distances are in palm widths (about 7 cm), so they fit any camera distance."""

    # Chosen with recordings of real taps, so that gentle ones count too.
    fall: float = 0.19  # the shortest fall that counts as a press
    fall_time: float = 0.35  # seconds, so that a slow approach before the tap does not count
    longest_fall: float = 1.0  # a longer one is a whole arm that moves
    speed: float = 1.2  # the lowest top speed of that fall, per second
    stop: float = 0.5  # the fall ends when the speed drops to this share of the top speed
    lift: float = 0.14  # how far the finger rises before the note ends
    lift_time: float = 0.6  # seconds that this may take
    lift_steep: float = 0.7  # how much it has to rise compared to its movement sideways
    steep: float = 1.0  # how much the finger has to fall compared to its movement sideways
    jump: float = 0.8  # a longer way between two images is a mistake of the tracking
    alone: float = 0.12  # seconds after a press in which no other finger of that hand plays
    index_bonus: float = 0.1  # added to the index finger's fall when fingers are compared
    apart: float = 0.3  # how much farther than the rest another finger has to fall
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


@dataclass(frozen=True)
class _Moment:
    time: float
    height: float  # grows as the fingertip falls
    x: float
    speed: float
    step: float  # the way since the image before


class Finger:
    """One fingertip. Its places and distances are in palm widths, unless they say otherwise."""

    def __init__(self, settings: PressSettings, tip: np.ndarray):
        self._settings = settings
        self._filter = OneEuroFilter()
        self._place = np.zeros(2)
        self._path: deque[_Moment] = deque([_Moment(-np.inf, 0.0, 0.0, 0.0, 0.0)])
        self.tip = tip  # in pixels
        self.can_slide = False
        self.is_down = False

    @property
    def fall(self) -> float:
        """How far it has just fallen. Only the last moments count, and not a slow approach."""
        return self._path[-1].height - self._highest().height

    def update(self, tip: np.ndarray, width: float, time: float, down: int) -> str | None:
        """Return "tap" when a fall stops, "lift" when a finger that is down rises, or None."""
        # Add up the movements, so that a trembling palm width does not look like one.
        step = (tip - self.tip) / width
        self.tip = tip
        self._place = self._place + step * (1, down)
        self._filter.update(float(self._place[1]), time)
        was_falling = self._path[-1].speed > 0
        now = _Moment(
            time,
            self._filter.value,
            float(self._place[0]),
            self._filter.speed,
            float(np.linalg.norm(step)),
        )
        self._path.append(now)
        window = self._settings.lift_time if self.is_down else self._settings.fall_time
        while len(self._path) > 2 and time - self._path[0].time > window:
            self._path.popleft()

        if self.is_down:
            if self._is_lifted():
                self.is_down = False
                self.start_again()
                return "lift"
            return None
        fell = self._since(self._highest())
        top_speed = max(moment.speed for moment in fell)
        if now.speed > 0 and now.speed >= self._settings.stop * top_speed:
            return None
        return "tap" if was_falling and self._is_tap(fell, top_speed) else None

    def start_again(self) -> None:
        self._path = deque([self._path[-1]])

    def press(self) -> None:
        self.is_down = True
        self.start_again()

    def _highest(self) -> _Moment:
        # The last one, so that resting before the tap does not count.
        return min(reversed(self._path), key=lambda moment: moment.height)

    def _since(self, start: _Moment) -> list[_Moment]:
        later = [moment for moment in self._path if moment.time > start.time]
        return later or [self._path[-1]]

    def _is_tap(self, fell: list[_Moment], top_speed: float) -> bool:
        sideways = abs(self._path[-1].x - self._highest().x)
        return (
            self._settings.fall <= self.fall <= self._settings.longest_fall
            and top_speed >= self._settings.speed
            and self.fall >= self._settings.steep * sideways
            and max(moment.step for moment in fell) <= self._settings.jump
        )

    def _is_lifted(self) -> bool:
        lowest = max(reversed(self._path), key=lambda moment: moment.height)
        rise = lowest.height - self._path[-1].height
        # A finger that slides also moves up or down in the picture, but more to the side.
        sideways = abs(self._path[-1].x - lowest.x)
        return rise > self._settings.lift and rise > self._settings.lift_steep * sideways


@dataclass(frozen=True)
class Event:
    kind: str  # "press" or "lift"
    finger: Finger


class Hand:
    def __init__(self, settings: PressSettings, points: np.ndarray, time: float):
        self._settings = settings
        self._width = _width(points)
        self._first_seen = self.seen = time
        self._pressed_at = -np.inf
        self.place = points[MIDDLE_KNUCKLE]
        self.fingers = [Finger(settings, points[tip]) for tip in FINGERTIPS]
        # The other fingers often lie on the keys and drift.
        self.fingers[INDEX].can_slide = True

    def update(self, points: np.ndarray, time: float, down: int) -> list[Event]:
        self.place, self.seen = points[MIDDLE_KNUCKLE], time
        self._width += 0.2 * (_width(points) - self._width)
        events, taps = [], []
        for finger, tip in zip(self.fingers, points[list(FINGERTIPS)], strict=True):
            kind = finger.update(tip, self._width, time, down)
            if kind == "lift":
                events.append(Event("lift", finger))
            elif kind == "tap":
                taps.append(finger)
        if taps:
            events += self._choose(taps, time)
        return events

    def _score(self, finger: Finger, free: list[Finger]) -> float:
        if finger is self.fingers[INDEX]:
            return finger.fall + self._settings.index_bonus
        rest = [other.fall for other in free if other is not finger]
        clear = not rest or finger.fall - np.median(rest) >= self._settings.apart
        return finger.fall if clear else -np.inf

    def _choose(self, taps: list[Finger], time: float) -> list[Event]:
        """When the whole hand falls, find the one finger that has tapped."""
        free = [finger for finger in self.fingers if not finger.is_down]
        scores = {finger: self._score(finger, free) for finger in free}
        leader = max(free, key=scores.get)
        if scores[leader] == -np.inf:
            for finger in taps:
                finger.start_again()
            return []
        may_play = (
            time - self._first_seen >= self._settings.settle
            and time - self._pressed_at >= self._settings.alone
        )
        if may_play and leader not in taps:
            for finger in taps:  # wait until the leader stops as well
                finger.start_again()
            return []
        for finger in self.fingers:
            if not finger.is_down and finger is not leader:
                finger.start_again()
        if not may_play:
            leader.start_again()
            return []
        leader.press()
        self._pressed_at = time
        return [Event("press", leader)]


class PressDetector:
    def __init__(self, settings: PressSettings | None = None):
        self._settings = settings or PressSettings()
        self._hands: list[Hand] = []

    def update(self, hands: list[np.ndarray], time: float, down: int = 1) -> list[Event]:
        """`down` is 1 if a falling finger moves down in the picture, or -1 if it moves up."""
        events = []
        waiting = list(self._hands)
        for points in hands:
            hand = _nearest(points, waiting)
            if hand is None:
                self._hands.append(Hand(self._settings, points, time))
                continue
            waiting.remove(hand)
            events += hand.update(points, time, down)
        for hand in waiting:
            if time - hand.seen > self._settings.lost:
                self._hands.remove(hand)
                events += [Event("lift", finger) for finger in hand.fingers if finger.is_down]
        return events


def _width(points: np.ndarray) -> float:
    return max(float(np.linalg.norm(points[INDEX_KNUCKLE] - points[LITTLE_KNUCKLE])), 1.0)


def _nearest(points: np.ndarray, hands: list[Hand]) -> Hand | None:
    """MediaPipe may swap the hands' order, so match each one to the nearest known one."""

    def distance(hand: Hand) -> float:
        return float(np.linalg.norm(hand.place - points[MIDDLE_KNUCKLE]))

    nearest = min(hands, key=distance, default=None)
    return nearest if nearest is not None and distance(nearest) < 1.5 * _width(points) else None
