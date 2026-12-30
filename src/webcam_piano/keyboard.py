"""The notes and shape of the piano keyboard, one octave from C4 to C5."""

from dataclasses import dataclass

FIRST_NOTE = 60  # MIDI number of C4
LAST_NOTE = 72  # C5
NAMES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")

# Sizes as a share of the whole keyboard's width or height.
WHITE_KEYS = 8
BLACK_WIDTH = 0.6 / WHITE_KEYS
BLACK_HEIGHT = 0.62
TOLERANCE = 0.12 / WHITE_KEYS


@dataclass(frozen=True)
class Key:
    """A key and the rectangle it covers, where the keyboard spans 0 to 1 both ways.

    The top (0) is the far edge, where the black keys are.
    """

    note: int
    name: str
    is_black: bool
    left: float
    right: float
    bottom: float

    def contains(self, x: float, y: float) -> bool:
        return self.left <= x < self.right and 0 <= y < self.bottom


def _make_keys() -> tuple[Key, ...]:
    keys = []
    whites = 0
    for note in range(FIRST_NOTE, LAST_NOTE + 1):
        name = f"{NAMES[note % 12]}{note // 12 - 1}"
        edge = whites / WHITE_KEYS
        if "#" in name:
            keys.append(
                Key(note, name, True, edge - BLACK_WIDTH / 2, edge + BLACK_WIDTH / 2, BLACK_HEIGHT)
            )
        else:
            whites += 1
            keys.append(Key(note, name, False, edge, whites / WHITE_KEYS, 1.0))
    return tuple(keys)


KEYS = _make_keys()


def key_at(x: float, y: float) -> Key | None:
    # Black keys lie on top of the white ones, so they are checked first.
    for key in sorted(KEYS, key=lambda key: not key.is_black):
        if key.contains(x, y):
            return key
    return None


def key_near(x: float, y: float, held: Key | None = None) -> Key | None:
    """Like key_at, but forgiving near an edge.

    White keys win at the edge of a black one, because their part between two black keys is narrow.
    The key that is already held keeps a finger that is only a little beside it.
    """
    if held and (
        held.left - TOLERANCE <= x < held.right + TOLERANCE and -0.05 <= y < held.bottom + 0.05
    ):
        key = key_at(x, y)
        # A finger that really is on a black key has left the white one below it.
        if held.is_black or key is None or not key.is_black or _is_at_edge(key, x, y):
            return held
    key = key_at(x, y)
    if key and key.is_black and _is_at_edge(key, x, y):
        return next(key for key in KEYS if not key.is_black and key.contains(x, y))
    return key


def _is_at_edge(key: Key, x: float, y: float) -> bool:
    return min(x - key.left, key.right - x) < TOLERANCE or key.bottom - y < 0.05


def visible_outline(key: Key) -> list[tuple[float, float]]:
    """The corners of the part of a key that no black key covers."""
    left, right = [(key.left, 0)], [(key.right, 0)]
    for black in KEYS:
        if black.is_black and not key.is_black:
            if black.left < key.left < black.right:
                left = [(key.left, black.bottom), (black.right, black.bottom), (black.right, 0)]
            if black.left < key.right < black.right:
                right = [(black.left, 0), (black.left, black.bottom), (key.right, black.bottom)]
    return [*left, *right, (key.right, key.bottom), (key.left, key.bottom)]
