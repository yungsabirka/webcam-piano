"""Puts the piano between the tips of both index fingers, once they lie still on the table."""

from collections import Counter, deque
from dataclasses import dataclass

import numpy as np

from webcam_piano.hands import palm_width
from webcam_piano.tracker import INDEX_FINGERTIP
from webcam_piano.virtual_keyboard import NARROWEST, corners_from_ends

HOLD = 1.0  # seconds that both fingertips have to lie still
SEEN = 0.75  # share of the images in that time that must show both hands
STILL = 0.15  # how far a fingertip may move meanwhile, in palm widths
STEADY = 0.85  # share of the images in which it has to be that still
HIGHEST = 0.3  # fingertips above this share of the picture's height are not on the table

START = "Put both index fingers on the table, at the two ends of the piano"
ONE_HAND = "Show both hands. The camera sees only one"
TOO_CLOSE = "Move your index fingers farther apart"
TOO_FAR = "Move your hands closer to the screen"
NO_ROOM = "Move your hands a little away from the screen"
WAIT = "Now keep both index fingers still"


@dataclass(frozen=True)
class _Look:
    time: float
    ends: np.ndarray | None  # both fingertips from left to right, as shares of the picture
    pixels: np.ndarray | None
    palm: float
    hint: str  # what the player should do


class FingerPlacer:
    """Takes hands as the camera sees them."""

    def __init__(self):
        self._looks: deque[_Look] = deque()
        self.corners: np.ndarray | None = None  # where the piano would be now
        self.progress = 0.0  # from 0 to 1, when the piano is placed
        self.hint = START

    def update(self, hands: list[np.ndarray], size: tuple[int, int], time: float) -> bool:
        """Return True once the piano has found its place, which is then in `corners`."""
        look = _look(hands, size, time)
        self._looks.append(look)
        while time - self._looks[0].time > HOLD:
            self._looks.popleft()
        self.progress = 0.0
        # The most common one, because the camera often loses a hand for a moment.
        self.hint = Counter(look.hint for look in self._looks).most_common(1)[0][0]
        seen = [look for look in self._looks if look.ends is not None]
        if not seen:
            self.corners = None
            return False
        if look.ends is not None:
            self.corners = corners_from_ends(*look.ends, size[0] / size[1])
        if self.hint == WAIT and self.corners is None:
            self.hint = NO_ROOM

        still_since = self._still_since(seen)
        if self.corners is None or still_since is None:
            return False
        self.progress = min((time - still_since) / (0.95 * HOLD), 1.0)
        if self.progress < 1 or len(seen) < SEEN * len(self._looks):
            return False
        # The middle of all places is steadier than the last one.
        ends = np.median([look.ends for look in seen], axis=0)
        self.corners = corners_from_ends(*ends, size[0] / size[1])
        return self.corners is not None

    def _still_since(self, seen: list[_Look]) -> float | None:
        """When the fingertips came to where they are now."""
        last = seen[-1]
        if self._looks[-1].time - last.time > 0.3:
            return None
        recent = np.median([look.pixels for look in seen[-5:]], axis=0)
        near = [
            np.linalg.norm(look.pixels - recent, axis=1).max() <= STILL * last.palm for look in seen
        ]
        for start in range(len(seen)):
            if near[start] and np.mean(near[start:]) >= STEADY:
                return seen[start].time
        return None


def _look(hands: list[np.ndarray], size: tuple[int, int], time: float) -> _Look:
    def nothing(hint: str) -> _Look:
        return _Look(time, None, None, 0.0, hint)

    if len(hands) != 2:
        return nothing(ONE_HAND if hands else START)
    pixels = np.array(sorted(hand[INDEX_FINGERTIP].tolist() for hand in hands))
    ends = pixels / size
    if ends[:, 1].min() < HIGHEST:
        return nothing(TOO_FAR)
    if ends[1, 0] - ends[0, 0] < NARROWEST:
        return nothing(TOO_CLOSE)
    return _Look(time, ends, pixels, min(palm_width(hand) for hand in hands), WAIT)
