"""Works out which part of the picture the hands cover, from their 21 points."""

import cv2
import numpy as np

FINGERS = ((1, 2, 3, 4), (5, 6, 7, 8), (9, 10, 11, 12), (13, 14, 15, 16), (17, 18, 19, 20))
PALM = (0, 1, 5, 9, 13, 17)
# Compared to the width of the palm.
FINGER_WIDTH = 0.27
THUMB_WIDTH = 0.33
ARM_WIDTH = 0.8
ARM_LENGTH = 2.5


def palm_width(hand: np.ndarray) -> float:
    """Measured across and along the palm, because either one can look short at an angle."""
    across = np.linalg.norm(hand[5] - hand[17])
    along = np.linalg.norm(hand[0] - hand[9])
    return max(float(across), 0.75 * float(along), 1.0)


def drop_duplicates(hands: list[np.ndarray]) -> list[np.ndarray]:
    """MediaPipe sometimes finds the same hand twice. Keep the first one."""
    kept = []
    for hand in hands:
        if all(np.linalg.norm(hand[9] - other[9]) > 0.6 * palm_width(other) for other in kept):
            kept.append(hand)
    return kept


def hand_mask(shape: tuple[int, int], hands: list[np.ndarray], down: int = 1) -> np.ndarray:
    """Return 255 where hands and forearms are, with 0 elsewhere.

    `down` is 1 if the player is at the top of the picture, or -1 if at the bottom.
    """
    mask = np.zeros(shape, np.uint8)
    for hand in hands:
        palm = palm_width(hand)
        points = np.rint(hand).astype(np.int32)

        outline = cv2.convexHull(points[list(PALM)])
        cv2.fillConvexPoly(mask, outline, 255)
        cv2.polylines(mask, [outline], True, 255, _thickness(FINGER_WIDTH * palm))
        for finger in FINGERS:
            width = THUMB_WIDTH if finger[0] == 1 else FINGER_WIDTH
            joints = points[list(finger)]
            cv2.polylines(mask, [joints], False, 255, _thickness(width * palm))

        wrist, knuckles = hand[0], hand[[5, 9, 13, 17]].mean(axis=0)
        direction = wrist - knuckles
        length = max(float(np.linalg.norm(direction)), 1.0)
        # Arms come from the player. Another direction means that the points are not right.
        if direction[1] * down > 0 or length < 0.4 * palm:
            continue
        direction = direction / length
        end = np.rint(wrist + direction * ARM_LENGTH * palm).astype(int).tolist()
        cv2.line(mask, points[0].tolist(), end, 255, _thickness(ARM_WIDTH * palm))
    return mask


def _thickness(width: float) -> int:
    return min(max(round(width), 1), 1000)
