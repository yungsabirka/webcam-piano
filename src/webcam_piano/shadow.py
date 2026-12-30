"""Looks for the shadow of a finger, which meets the fingertip when it touches the table."""

import cv2
import numpy as np

# The points at the base and at the tip of each finger, from the thumb to the little one.
FINGERS = ((2, 4), (5, 8), (9, 12), (13, 16), (17, 20))
# Where to look, in palm widths from the point at the tip: along the finger and to its side.
ALONG = np.arange(-0.15, 0.75, 0.025)
ACROSS = np.arange(-0.45, 0.46, 0.025)
BEYOND = 0.55  # the picture farther than this from the tip shows the table
SKIN = 7  # how much the color differs from the table's
MIDDLE = 0.05  # half the width in which to look for the end of the finger
LONGEST = 0.3  # how far beyond the point it can be
ENOUGH = 40  # places that show the table near the tip
# Chosen before the recording on which it was tested first.
APART = 0.33  # a shadow farther away than this belongs to a finger in the air
DARK = 10  # how much darker than the table a shadow is at least, out of 255


def find_shadow(image: np.ndarray, hand: np.ndarray, finger: int) -> tuple[float, float] | None:
    """Return how far the darkest place near a fingertip is, and how much darker than the table.

    The distance is in palm widths, from the end of the finger. `image` must not have any drawings
    on it. The result is None if there is too little of the table to see.
    """
    base, tip = (hand[number] for number in FINGERS[finger])
    palm = np.linalg.norm(hand[5] - hand[17])
    length = np.linalg.norm(tip - base)
    if length < 0.3 * palm or length == 0:
        return None
    way = (tip - base) / length
    side = np.array([-way[1], way[0]])
    places = tip + (ALONG[:, None, None] * way + ACROSS[None, :, None] * side) * palm
    patch = cv2.remap(
        image, places.astype(np.float32), None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
    )
    colors = cv2.cvtColor(patch, cv2.COLOR_BGR2LAB).astype(float)
    colors -= np.median(colors[ALONG > BEYOND].reshape(-1, 3), axis=0)
    is_skin = np.hypot(colors[:, :, 1], colors[:, :, 2]) > SKIN

    in_the_way = is_skin[:, abs(ACROSS) < MIDDLE].any(axis=1)
    free = ALONG[~in_the_way & (ALONG > 0)]
    end = min(free[0], LONGEST) if len(free) else 0.0

    near = (ALONG[:, None] > -0.1) & (ALONG[:, None] < 0.4) & (abs(ACROSS) < 0.35)
    is_table = near & ~is_skin
    if is_table.sum() < ENOUGH:
        return None
    light = cv2.blur(np.where(is_table, colors[:, :, 0], 0).astype(np.float32), (3, 3))
    light[~is_table] = np.inf
    row, column = np.unravel_index(light.argmin(), light.shape)
    return float(np.hypot(ALONG[row] - end, ACROSS[column])), float(-light[row, column])


def is_in_the_air(image: np.ndarray, hand: np.ndarray, finger: int) -> bool:
    """Whether a shadow shows that this finger is above the table. Without a shadow, it may not."""
    shadow = find_shadow(image, hand, finger)
    return shadow is not None and shadow[0] > APART and shadow[1] >= DARK
