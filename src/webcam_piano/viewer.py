"""The window that shows the webcam image with the hand points on it."""

from collections import deque
from collections.abc import Collection
from time import perf_counter

import cv2
import numpy as np

from webcam_piano.calibration import Page, PageFinder
from webcam_piano.camera import Camera
from webcam_piano.hands import hand_mask
from webcam_piano.keyboard import KEYS, Key, key_at, visible_outline
from webcam_piano.paper import MARKS
from webcam_piano.placement import TablePlacer
from webcam_piano.player import Player
from webcam_piano.recording import Recorder
from webcam_piano.tracker import CONNECTIONS, FINGERTIPS, INDEX_FINGERTIP, HandTracker
from webcam_piano.virtual_keyboard import DEFAULT_CORNERS, VirtualKeyboard

WINDOW = "webcam-piano"
LINE_COLOR = (200, 200, 200)
POINT_COLOR = (80, 160, 255)
FINGERTIP_COLOR = (80, 230, 80)
KEY_COLOR = (255, 170, 60)
TOUCHED_COLOR = (60, 220, 255)
PRESSED_COLOR = (80, 210, 80)
WHITE_KEY_COLOR = (255, 255, 255)
BLACK_KEY_COLOR = (25, 25, 25)
RIM_COLOR = (70, 70, 70)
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


def draw_keys(
    image: np.ndarray, page: Page, touched: list[Key], pressed: Collection[Key] = ()
) -> None:
    # Touched and pressed keys come last, so that no other outline crosses theirs.
    for key in sorted(KEYS, key=lambda key: (key in pressed, key in touched)):
        outline = np.rint(page.to_image(visible_outline(key))).astype(np.int32)
        color = highlight_of(key, touched, pressed)
        cv2.polylines(image, [outline], True, color or KEY_COLOR, 4 if color else 1, cv2.LINE_AA)


def highlight_of(key: Key, touched: Collection[Key], pressed: Collection[Key]) -> tuple | None:
    if key in pressed:
        return PRESSED_COLOR
    return TOUCHED_COLOR if key in touched else None


def draw_virtual_keys(
    image: np.ndarray,
    page: Page,
    touched: Collection[Key] = (),
    pressed: Collection[Key] = (),
) -> None:
    keys = image.copy()
    border = np.rint(page.to_image([(0, 0), (1, 0), (1, 1), (0, 1)])).astype(np.int32)
    # A dark rim, so that the piano seems to have some thickness.
    cv2.polylines(keys, [border], True, RIM_COLOR, 9, cv2.LINE_AA)
    for key in KEYS:
        outline = np.rint(page.to_image(visible_outline(key))).astype(np.int32)
        color = BLACK_KEY_COLOR if key.is_black else WHITE_KEY_COLOR
        cv2.fillPoly(keys, [outline], highlight_of(key, touched, pressed) or color, cv2.LINE_AA)
        cv2.polylines(keys, [outline], True, RIM_COLOR, 1, cv2.LINE_AA)
    # A little of the table shines through, which keeps its light and shadows.
    cv2.addWeighted(keys, 0.88, image, 0.12, 0, dst=image)

    for key in KEYS:
        middle, level = (key.left + key.right) / 2, key.bottom - 0.08
        # Small keys get small names, and tiny ones none.
        left, (x, y), right = page.to_image(
            [(key.left, level), (middle, level), (key.right, level)]
        )
        size = min(np.linalg.norm(right - left) / 90, 0.5)
        if size < 0.25:
            continue
        (width, height), _ = cv2.getTextSize(key.name, cv2.FONT_HERSHEY_SIMPLEX, size, 1)
        is_lit = highlight_of(key, touched, pressed) is not None
        color = WHITE_KEY_COLOR if key.is_black and not is_lit else BLACK_KEY_COLOR
        place = (round(x - width / 2), round(y + height / 2))
        cv2.putText(image, key.name, place, cv2.FONT_HERSHEY_SIMPLEX, size, color, 1, cv2.LINE_AA)


def put_hands_in_front(
    image: np.ndarray, before: np.ndarray, page: Page, hands: list[np.ndarray]
) -> None:
    """Copy the hands from `before`, the picture without the piano, over the piano."""
    if not hands:
        return
    corners = page.to_image([(0, 0), (1, 0), (1, 1), (0, 1)])
    height, width = image.shape[:2]
    left, top = np.clip(corners.min(axis=0) - 10, 0, (width, height)).astype(int).tolist()
    right, bottom = np.clip(corners.max(axis=0) + 10, 0, (width, height)).astype(int).tolist()
    if right <= left or bottom <= top:
        return
    mask = hand_mask((bottom - top, right - left), [hand - (left, top) for hand in hands])
    share = cv2.GaussianBlur(mask, (7, 7), 0).astype(np.float32) / 255
    area = np.s_[top:bottom, left:right]
    image[area] = cv2.blendLinear(before[area], image[area], share, 1 - share)


def keys_under_index_fingers(page: Page, hands: list[np.ndarray]) -> list[Key]:
    if not hands:
        return []
    positions = page.to_keyboard([hand[INDEX_FINGERTIP] for hand in hands])
    keys = {key_at(x, y) for x, y in positions.tolist()} - {None}
    return sorted(keys, key=lambda key: key.note)


def draw_status(image: np.ndarray, lines: list[str], at_bottom: bool = False) -> None:
    # A dark panel keeps the text readable on any background.
    height = 30 * len(lines) + 12
    panel = image[-height:, :400] if at_bottom else image[:height, :400]
    panel[:] = panel // 4
    for row, line in enumerate(lines, start=1):
        cv2.putText(
            panel,
            line,
            (12, 30 * row),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )


class Window:
    """The camera window, with either the virtual keyboard or the printed one."""

    def __init__(
        self, rotate: bool = False, use_paper: bool = False, synth=None, estimate_depth=None
    ):
        """Without `estimate_depth`, the piano floats in the picture instead of finding a table."""
        self.rotate = rotate
        self.finder = PageFinder() if use_paper else None
        self.keyboard = None if use_paper else VirtualKeyboard()
        self.placer = None
        if self.keyboard and estimate_depth:
            self.placer = TablePlacer(self.keyboard, estimate_depth)
        elif self.keyboard:
            self.keyboard.place(DEFAULT_CORNERS)
        self.show_points = False
        self.player = Player(synth)
        self._size = (1, 1)

    def draw(
        self, image: np.ndarray, hands: list[np.ndarray], status: list[str], time: float = 0
    ) -> None:
        """Play what the hands press, then draw everything on the turned image."""
        height, width = image.shape[:2]
        self._size = (width, height)
        if self.finder:
            page = self.finder.update(image)
        else:
            if self.placer:
                self._look_for_table(image, hands, time)
            page = self.keyboard.page(width, height, self.rotate)
        # First of all, so that drawing does not delay the sound.
        self.player.update(page, hands, time, down=-1 if self.rotate else 1)
        pressed = self.player.held

        help_lines = ["R: turn picture   H: hand points", "Esc: quit"]
        if page is None:
            playing = self._what_is_missing()
        else:
            touched = keys_under_index_fingers(page, hands)
            if self.finder:
                draw_keys(image, page, touched, pressed)
            else:
                before = image.copy()
                draw_virtual_keys(image, page, touched, pressed)
                put_hands_in_front(image, before, page, hands)
                help_lines.insert(0, "Mouse, + and -: move, size   0: reset")
            names = [key.name for key in KEYS if key in pressed]
            playing = [f"Playing: {', '.join(names) or 'nothing'}"]
        if self.show_points:
            for hand in hands:
                draw_hand(image, hand)
        # Keep the panel at the end where the hands and not the keys are.
        draw_status(image, [*status, *playing, *help_lines], at_bottom=self.rotate)

    def _look_for_table(self, image: np.ndarray, hands: list[np.ndarray], time: float) -> None:
        if self.rotate:
            size = (image.shape[1], image.shape[0])
            image = cv2.rotate(image, cv2.ROTATE_180)
            hands = [size - hand for hand in hands]
        self.placer.update(image, hands, time)

    def _what_is_missing(self) -> list[str]:
        if self.finder:
            return [f"Show the whole page: {self.finder.marks_seen} of {len(MARKS)} marks"]
        return ["Looking for an empty table.", "Tilt the screen down to show it."]

    def corners_in_camera(self, size: tuple[int, int]) -> np.ndarray | None:
        if self.keyboard and self.keyboard.is_placed:
            return self.keyboard.corners() * size
        return None

    def close(self) -> None:
        self.player.stop()
        if self.placer:
            self.placer.close()

    def on_mouse(self, event: int, x: int, y: int, flags: int, _=None) -> None:
        if self.keyboard is None:
            return
        place = np.array([x, y]) / self._size
        if self.rotate:
            place = 1 - place
        if event == cv2.EVENT_LBUTTONDOWN:
            self.keyboard.grab(*place.tolist())
        elif event == cv2.EVENT_MOUSEMOVE:
            # The button may have been let go outside the window.
            if flags & cv2.EVENT_FLAG_LBUTTON:
                self.keyboard.drag(*place.tolist())
            else:
                self.keyboard.release()
        elif event == cv2.EVENT_LBUTTONUP:
            self.keyboard.release()
        elif event == cv2.EVENT_MOUSEWHEEL:
            self.keyboard.resize(1.05 if flags > 0 else 1 / 1.05)

    def on_key(self, key: int) -> bool:
        """Return whether to go on."""
        if key in (ord("q"), ord("Q"), KEY_ESCAPE):
            return False
        if key in (ord("r"), ord("R")):
            self.rotate = not self.rotate
            self.player.stop()
            if self.finder:
                self.finder.reset()
        elif key in (ord("h"), ord("H")):
            self.show_points = not self.show_points
        elif self.keyboard:
            if key in (ord("+"), ord("=")):
                self.keyboard.resize(1.05)
            elif key == ord("-"):
                self.keyboard.resize(1 / 1.05)
            elif key == ord("0"):
                self.keyboard.find_again()
                if self.placer is None:
                    self.keyboard.place(DEFAULT_CORNERS)
        return True


def run(
    camera: Camera,
    tracker: HandTracker,
    rotate: bool = False,
    use_paper: bool = False,
    recorder: Recorder | None = None,
    synth=None,
    estimate_depth=None,
) -> None:
    """Show the camera until the user presses Q or Esc, or closes the window."""
    frame_rate = FrameRate()
    window = Window(rotate, use_paper, synth, estimate_depth)
    number = 0
    cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(WINDOW, window.on_mouse)
    try:
        while True:
            frame = camera.next_frame(after=number)
            number = frame.number
            # The webcam faces the player, so turning its picture around shows the table
            # as the player sees it.
            turned = window.rotate
            image = cv2.rotate(frame.image, cv2.ROTATE_180) if turned else frame.image.copy()

            started = perf_counter()
            hands = tracker.find_hands(image, frame.time)
            tracking_ms = (perf_counter() - started) * 1000
            frame_rate.add(perf_counter())

            height, width = image.shape[:2]
            size = (width, height)
            recording = ", recording" if recorder else ""
            if recorder:
                as_camera_sees = [size - hand if turned else hand for hand in hands]
                corners = window.corners_in_camera(size)
                recorder.add(frame.time, as_camera_sees, size, corners)
            window.draw(
                image,
                hands,
                [
                    f"{frame_rate.value:.0f} FPS at {width}x{height}{recording}",
                    f"{tracker.device.upper()}: {tracking_ms:.0f} ms, hands: {len(hands)}",
                ],
                frame.time,
            )
            cv2.imshow(WINDOW, image)
            if not window.on_key(cv2.waitKey(1) & 0xFF):
                return
            if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                return
    finally:
        window.close()
        cv2.destroyAllWindows()
