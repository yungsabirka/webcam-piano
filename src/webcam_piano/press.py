"""Decides from the movement of the fingertips when they press and lift.

One camera cannot measure how far a finger is above the table. But the webcam looks down at the
hands, so a falling fingertip moves down in its picture. A press is a quick fall that suddenly
stops. Many people move the whole hand when they tap, so all fingertips fall together. Then only
one of them plays. That is the index finger, unless all fingers may play and another one clearly
falls farther than the rest of its hand.
"""

from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from math import pi

import numpy as np

from webcam_piano.tracker import FINGERTIPS

INDEX = 1  # among the fingers of a hand, counted from the thumb
# Takes the points of a hand and the number of a finger.
InTheAir = Callable[[np.ndarray, int], bool]
INDEX_KNUCKLE, MIDDLE_KNUCKLE, LITTLE_KNUCKLE = 5, 9, 17


@dataclass(frozen=True)
class PressSettings:
    """Distances are in palm widths (about 7 cm), so they fit any camera distance."""

    # The points of the other fingers jump more often, which would play wrong notes.
    all_fingers: bool = False
    # Chosen with recordings of real taps, so that gentle ones count too.
    fall: float = 0.19  # the shortest fall that counts as a press
    longest_fall: float = 1.0  # a longer one is a whole arm that moves
    speed: float = 1.2  # the lowest top speed of that fall, per second
    quick_fall: float = 0.14  # a shorter fall also counts when its top speed is quick_speed
    quick_speed: float = 2.0
    stop: float = 0.7  # the fall ends when the speed drops to this share of the top speed
    lift: float = 0.1  # how far the finger rises before the note ends
    lift_time: float = 0.6  # seconds that this may take
    slow_lift: float = 0.25  # how far it rises before the note ends, however long this takes
    lift_steep: float = 0.5  # how much it has to rise compared to its movement sideways
    slide: float = 0.2  # the way along the keys in that time that is not just drifting
    steep: float = 1.0  # how much the finger has to fall compared to its movement sideways
    jump: float = 0.8  # a longer way between two images is a mistake of the tracking
    hop: float = 0.3  # the same for the other fingers, which have to be clearer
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


class Finger:
    """One fingertip. Its places and distances are in palm widths, unless they say otherwise."""

    def __init__(self, settings: PressSettings, tip: np.ndarray):
        self._settings = settings
        self._filter = OneEuroFilter()
        self._place = np.zeros(2)
        self._path: deque[_Moment] = deque([_Moment(-np.inf, 0.0, 0.0)])
        self._start = self._path[0]  # where the current fall began
        self._top_speed = 0.0
        self._jumped = False
        self._lowest = self._path[0]  # since the press
        self.tip = tip  # in pixels
        self.can_slide = False
        self.is_down = False

    @property
    def fall(self) -> float:
        return self._path[-1].height - self._start.height

    @property
    def has_jumped(self) -> bool:
        """Whether the tracking has made a mistake during the current fall."""
        return self._jumped

    @property
    def is_sliding(self) -> bool:
        """Whether it moves along the keys on purpose, and does not just drift."""
        places = [moment.x for moment in self._path]
        return self.can_slide and max(places) - min(places) > self._settings.slide

    def update(
        self,
        tip: np.ndarray,
        width: float,
        time: float,
        down: int,
        jumped: bool = False,
        is_in_the_air: Callable[[], bool] | None = None,
    ) -> str | None:
        """Return "tap" when a fall stops, "lift" when a finger that is down rises, or None.

        `jumped` says that this step is a mistake of the tracking. `is_in_the_air` is only asked
        about a tap, and again in the next image as long as the finger still falls.
        """
        # Add up the movements, so that a trembling palm width does not look like one.
        step = (tip - self.tip) / width
        self.tip = tip
        self._jumped |= jumped or bool(np.linalg.norm(step) > self._settings.jump)
        self._place = self._place + step * (1, down)
        self._filter.update(float(self._place[1]), time)
        height, speed = self._filter.value, self._filter.speed
        self._path.append(_Moment(time, height, float(self._place[0])))
        while len(self._path) > 2 and time - self._path[0].time > self._settings.lift_time:
            self._path.popleft()

        if self.is_down:
            self._lowest = max(self._path[-1], self._lowest, key=lambda moment: moment.height)
            if self._is_lifted():
                self.is_down = False
                self.start_again()
                return "lift"
            return None
        self._top_speed = max(self._top_speed, speed)
        if speed > 0 and speed >= self._settings.stop * self._top_speed:
            return None
        if self._is_tap() and not (is_in_the_air and is_in_the_air()):
            return "tap"
        if speed <= 0:
            self.start_again()
        return None

    def start_again(self) -> None:
        self._start = self._path[-1]
        self._top_speed = 0.0
        self._jumped = False

    def press(self) -> None:
        self.is_down = True
        self._lowest = self._path[-1]
        self._path = deque([self._lowest])

    def _is_tap(self) -> bool:
        sideways = abs(self._path[-1].x - self._start.x)
        is_quick = self._top_speed >= self._settings.quick_speed
        least = self._settings.quick_fall if is_quick else self._settings.fall
        return (
            least <= self.fall <= self._settings.longest_fall
            and self._top_speed >= self._settings.speed
            and self.fall >= self._settings.steep * sideways
            and not self._jumped
        )

    def _is_lifted(self) -> bool:
        recent = max(reversed(self._path), key=lambda moment: moment.height)
        return self._has_risen(recent, self._settings.lift) or self._has_risen(
            self._lowest, self._settings.slow_lift
        )

    def _has_risen(self, start: _Moment, least: float) -> bool:
        rise = start.height - self._path[-1].height
        # A finger that slides also moves up or down in the picture, but more to the side. Its whole
        # way counts, because it comes back to the same place when it turns around.
        places = [start.x, *(moment.x for moment in self._path)]
        sideways = max(places) - min(places)
        return rise > least and rise > self._settings.lift_steep * sideways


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

    def update(
        self, points: np.ndarray, time: float, down: int, is_in_the_air: InTheAir | None
    ) -> list[Event]:
        self.place, self.seen = points[MIDDLE_KNUCKLE], time
        self._width += 0.2 * (_width(points) - self._width)
        events, taps = [], []
        before = np.array([finger.tip for finger in self.fingers])
        for number, tip in enumerate(points[list(FINGERTIPS)]):
            finger = self.fingers[number]
            hopped = number != INDEX and self._has_hopped(number, tip, before)
            check = partial(is_in_the_air, points, number) if is_in_the_air else None
            kind = finger.update(tip, self._width, time, down, hopped, check)
            if kind == "lift":
                events.append(Event("lift", finger))
            elif kind == "tap" and self._may_play(finger):
                taps.append(finger)
            elif kind == "tap":
                finger.start_again()
        if taps:
            events += self._choose(taps, time)
        return events

    def _may_play(self, finger: Finger) -> bool:
        return self._settings.all_fingers or finger is self.fingers[INDEX]

    def _has_hopped(self, number: int, tip: np.ndarray, before: np.ndarray) -> bool:
        """Whether the tracking has moved a fingertip on its own or took it for a neighbour's."""
        ways = np.linalg.norm(before - tip, axis=1) / self._width
        return bool(ways[number] > self._settings.hop or ways[number] > ways.min())

    def _score(self, finger: Finger, free: list[Finger]) -> float:
        if finger is self.fingers[INDEX]:
            return finger.fall + self._settings.index_bonus
        rest = [other.fall for other in free if other is not finger]
        clear = not rest or finger.fall - np.median(rest) >= self._settings.apart
        return finger.fall if clear else -np.inf

    def _choose(self, taps: list[Finger], time: float) -> list[Event]:
        """When the whole hand falls, find the one finger that has tapped."""
        free = [
            finger
            for finger in self.fingers
            if not finger.is_down
            and self._may_play(finger)
            and (finger is self.fingers[INDEX] or not finger.has_jumped)
        ]
        scores = {finger: self._score(finger, free) for finger in free}
        leader = max(free, key=scores.get, default=None)
        if leader is None or scores[leader] == -np.inf:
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

    def update(
        self,
        hands: list[np.ndarray],
        time: float,
        down: int = 1,
        is_in_the_air: InTheAir | None = None,
    ) -> list[Event]:
        """`down` is 1 if a falling finger moves down in the picture, or -1 if it moves up.

        `is_in_the_air` can say that a finger does not touch the table, which prevents a press.
        """
        events = []
        waiting = list(self._hands)
        for points in hands:
            hand = _nearest(points, waiting)
            if hand is None:
                self._hands.append(Hand(self._settings, points, time))
                continue
            waiting.remove(hand)
            events += hand.update(points, time, down, is_in_the_air)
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
