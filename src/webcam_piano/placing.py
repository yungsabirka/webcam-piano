"""Puts the piano between two places on the table where an index finger lies still.

Both index fingers can show the two ends together, or one finger shows them one after the other.
"""

from collections import Counter, deque
from dataclasses import dataclass

import numpy as np

from webcam_piano.hands import palm_width
from webcam_piano.tracker import INDEX_FINGERTIP
from webcam_piano.virtual_keyboard import NARROWEST, corners_from_ends

HOLD = 1.0  # seconds that both fingertips have to lie still
HOLD_ONE = 1.6  # the same for one on its own, because a resting hand often does so for a second
SEEN = 0.75  # share of the images in that time that must show as many hands
STILL = 0.15  # how far a fingertip may move meanwhile, in palm widths
STEADY = 0.85  # share of the images in which it has to be that still
HIGHEST = 0.3  # fingertips above this share of the picture's height are not on the table
FORGET = 5.0  # seconds without a hand after which the first end no longer counts

START = "Put one or both index fingers on the table, where the piano should end"
FIRST_END = "Keep your finger still at one end of the piano"
OTHER_END = "Now move your finger to the other end"
WAIT_ONE = "Now keep your finger still"
TOO_CLOSE = "Move your index fingers farther apart"
TOO_FAR = "Move your hands closer to the screen"
NO_ROOM = "Move your hands a little away from the screen"
WAIT = "Now keep both index fingers still"


@dataclass(frozen=True)
class _Look:
    time: float
    hint: str  # what the player should do
    tips: np.ndarray | None = None  # the fingertips that may lie still, from left to right
    palm: float = 0.0


class FingerPlacer:
    """Takes hands as the camera sees them."""

    def __init__(self):
        self._looks: deque[_Look] = deque()
        self._hand_seen = -np.inf
        self.first_end: np.ndarray | None = None  # as shares of the picture, once it is known
        self.corners: np.ndarray | None = None  # where the piano would be now
        self.finger: np.ndarray | None = None  # the fingertip that shows an end on its own
        self.progress = 0.0  # from 0 to 1, when the finger or the fingers have been still enough
        self.hint = START

    def update(self, hands: list[np.ndarray], size: tuple[int, int], time: float) -> bool:
        """Return True once the piano has found its place, which is then in `corners`."""
        if hands:
            self._hand_seen = time
        elif self.first_end is not None and time - self._hand_seen > FORGET:
            self.first_end = None
            self._looks.clear()
        look = self._look(hands, size, time)
        self._looks.append(look)
        while time - self._looks[0].time > HOLD_ONE:
            self._looks.popleft()
        self.progress = 0.0
        looks = [look for look in self._looks if time - look.time <= HOLD]
        # The most common one, because the camera often loses a hand for a moment.
        self.hint = Counter(look.hint for look in looks).most_common(1)[0][0]
        seen = [look for look in looks if look.tips is not None]
        if not seen:
            self.corners = self.finger = None
            return False
        # Go by what most images show, one finger or two.
        count = Counter(len(look.tips) for look in seen).most_common(1)[0][0]
        hold = HOLD
        if count == 1:
            hold, looks = HOLD_ONE, self._looks
        seen = [look for look in looks if look.tips is not None and len(look.tips) == count]
        tips = seen[-1].tips / size
        self.finger = tips[0] if count == 1 else None
        self.corners = self._corners(tips, size)
        if self.hint in (WAIT, WAIT_ONE) and self.corners is None:
            self.hint = NO_ROOM

        still_since = self._still_since(seen)
        is_first_end = count == 1 and not self._is_far(tips[0])
        if still_since is None or (self.corners is None and not is_first_end):
            return False
        self.progress = min((time - still_since) / (0.95 * hold), 1.0)
        if self.progress < 1 or len(seen) < SEEN * len(looks):
            return False
        # The middle of all places is steadier than the last one.
        tips = np.median([look.tips for look in seen], axis=0) / size
        if is_first_end:
            # A finger that lies still again near this place corrects it.
            self.first_end = tips[0]
            self._looks.clear()
            self.progress = 0.0
            self.hint = OTHER_END
            return False
        self.corners = self._corners(tips, size)
        return self.corners is not None

    def _corners(self, tips: np.ndarray, size: tuple[int, int]) -> np.ndarray | None:
        """The piano between two fingertips, or between the first end and one fingertip."""
        if len(tips) == 1:
            if not self._is_far(tips[0]):
                return None
            tips = np.array(sorted([self.first_end.tolist(), tips[0].tolist()]))
        if tips[1, 0] - tips[0, 0] < NARROWEST:
            return None
        return corners_from_ends(*tips, size[0] / size[1])

    def _is_far(self, tip: np.ndarray) -> bool:
        """Whether a piano has room between the first end and this fingertip."""
        return self.first_end is not None and abs(tip[0] - self.first_end[0]) >= NARROWEST

    def _still_since(self, seen: list[_Look]) -> float | None:
        """When the fingertips came to where they are now."""
        last = seen[-1]
        if self._looks[-1].time - last.time > 0.3:
            return None
        recent = np.median([look.tips for look in seen[-5:]], axis=0)
        near = [
            np.linalg.norm(look.tips - recent, axis=1).max() <= STILL * last.palm for look in seen
        ]
        for start in range(len(seen)):
            if near[start] and np.mean(near[start:]) >= STEADY:
                return seen[start].time
        return None

    def _look(self, hands: list[np.ndarray], size: tuple[int, int], time: float) -> _Look:
        if not hands:
            return _Look(time, START if self.first_end is None else OTHER_END)
        hands = [hand for hand in hands if hand[INDEX_FINGERTIP, 1] >= HIGHEST * size[1]]
        if not hands:
            return _Look(time, TOO_FAR)
        tips = np.array(sorted(hand[INDEX_FINGERTIP].tolist() for hand in hands))
        palm = min(palm_width(hand) for hand in hands)
        if len(hands) == 1:
            if self.first_end is None:
                hint = FIRST_END
            else:
                hint = WAIT_ONE if self._is_far(tips[0] / size) else OTHER_END
            return _Look(time, hint, tips, palm)
        if tips[-1, 0] - tips[0, 0] < NARROWEST * size[0]:
            return _Look(time, TOO_CLOSE)
        return _Look(time, WAIT, tips, palm)
