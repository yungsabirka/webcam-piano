"""The window that shows the webcam image with the hand points on it."""

from collections import deque
from time import perf_counter

import cv2
import numpy as np

from webcam_piano.calibration import Page, PageFinder
from webcam_piano.camera import Camera
from webcam_piano.keyboard import KEYS, Key, key_at, visible_outline
from webcam_piano.paper import MARKS
from webcam_piano.tracker import CONNECTIONS, FINGERTIPS, INDEX_FINGERTIP, HandTracker

WINDOW = "webcam-piano"
LINE_COLOR = (200, 200, 200)
POINT_COLOR = (80, 160, 255)
FINGERTIP_COLOR = (80, 230, 80)
KEY_COLOR = (255, 170, 60)
TOUCHED_COLOR = (60, 220, 255)
KEY_ESCAPE = 27


class FrameRate:
    """Average frames per second over the last few frames."""

    def __init__(self, window: int = 30):
        self._times: deque[float] = deque(maxlen=window + 1)

    def add(self, time: float) -> None:
        self._times.append(time)

    @property
    def value(self) -> float:
        if len(self._times) < 2 or self._times[-1] <= self._times[0]:
            return 0.0
        return (len(self._times) - 1) / (self._times[-1] - self._times[0])


def draw_hand(image: np.ndarray, points: np.ndarray) -> None:
    pixels = [(round(x), round(y)) for x, y in points.tolist()]
    for start, end in CONNECTIONS:
        cv2.line(image, pixels[start], pixels[end], LINE_COLOR, 2, cv2.LINE_AA)
    for index, pixel in enumerate(pixels):
        is_tip = index in FINGERTIPS
        color = FINGERTIP_COLOR if is_tip else POINT_COLOR
        cv2.circle(image, pixel, 7 if is_tip else 4, color, cv2.FILLED, cv2.LINE_AA)


def draw_keys(image: np.ndarray, page: Page, touched: list[Key]) -> None:
    # Touched keys come last, so that no other outline crosses theirs.
    for key in sorted(KEYS, key=lambda key: key in touched):
        outline = np.rint(page.to_image(visible_outline(key))).astype(np.int32)
        is_touched = key in touched
        color = TOUCHED_COLOR if is_touched else KEY_COLOR
        cv2.polylines(image, [outline], True, color, 4 if is_touched else 1, cv2.LINE_AA)


def keys_under_index_fingers(page: Page, hands: list[np.ndarray]) -> list[Key]:
    if not hands:
        return []
    positions = page.to_keyboard([hand[INDEX_FINGERTIP] for hand in hands])
    keys = {key_at(x, y) for x, y in positions.tolist()} - {None}
    return sorted(keys, key=lambda key: key.note)


def draw_status(image: np.ndarray, lines: list[str]) -> None:
    # A dark panel keeps the text readable on any background.
    panel = image[: 30 * len(lines) + 12, :380]
    panel[:] = panel // 4
    for row, line in enumerate(lines, start=1):
        cv2.putText(
            image,
            line,
            (12, 30 * row),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )


def run(camera: Camera, tracker: HandTracker, rotate: bool = False) -> None:
    """Show the camera until the user presses Q or Esc, or closes the window."""
    frame_rate = FrameRate()
    finder = PageFinder()
    number = 0
    try:
        while True:
            frame = camera.next_frame(after=number)
            number = frame.number
            # The webcam faces the player, so turning its picture around shows the table
            # as the player sees it.
            image = cv2.rotate(frame.image, cv2.ROTATE_180) if rotate else frame.image.copy()

            started = perf_counter()
            hands = tracker.find_hands(image, frame.time)
            tracking_ms = (perf_counter() - started) * 1000
            frame_rate.add(perf_counter())

            page = finder.update(image)
            if page is None:
                keyboard_status = f"Show the whole page: {finder.marks_seen} of {len(MARKS)} marks"
            else:
                touched = keys_under_index_fingers(page, hands)
                draw_keys(image, page, touched)
                names = ", ".join(key.name for key in touched)
                keyboard_status = f"Index finger on: {names or 'no key'}"
            for hand in hands:
                draw_hand(image, hand)
            height, width = image.shape[:2]
            draw_status(
                image,
                [
                    f"{frame_rate.value:.0f} FPS at {width}x{height}",
                    f"{tracker.device.upper()}: {tracking_ms:.0f} ms, hands: {len(hands)}",
                    keyboard_status,
                    "R: rotate   Q: quit",
                ],
            )
            cv2.imshow(WINDOW, image)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), KEY_ESCAPE):
                return
            if key in (ord("r"), ord("R")):
                rotate = not rotate
                finder.reset()
            if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                return
    finally:
        cv2.destroyAllWindows()
