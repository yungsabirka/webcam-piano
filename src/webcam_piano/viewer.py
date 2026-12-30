"""The window that shows the webcam image with the hand points on it."""

from collections import deque
from collections.abc import Collection
from time import perf_counter

import cv2
import numpy as np

from webcam_piano.calibration import Page, PageFinder
from webcam_piano.camera import Camera
from webcam_piano.keyboard import KEYS, Key, key_at, visible_outline
from webcam_piano.paper import MARKS
from webcam_piano.player import Player
from webcam_piano.recording import Recorder
from webcam_piano.tracker import CONNECTIONS, FINGERTIPS, INDEX_FINGERTIP, HandTracker
from webcam_piano.virtual_keyboard import VirtualKeyboard

WINDOW = "webcam-piano"
LINE_COLOR = (200, 200, 200)
POINT_COLOR = (80, 160, 255)
FINGERTIP_COLOR = (80, 230, 80)
KEY_COLOR = (255, 170, 60)
TOUCHED_COLOR = (60, 220, 255)
PRESSED_COLOR = (80, 210, 80)
WHITE_KEY_COLOR = (255, 255, 255)
BLACK_KEY_COLOR = (20, 20, 20)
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


def highlight_of(key: Key, touched: list[Key], pressed: Collection[Key]) -> tuple | None:
    if key in pressed:
        return PRESSED_COLOR
    return TOUCHED_COLOR if key in touched else None


def draw_virtual_keys(
    image: np.ndarray,
    page: Page,
    touched: list[Key],
    corners: np.ndarray,
    pressed: Collection[Key] = (),
) -> None:
    """Draw see-through keys, their names, and a grip on each corner."""
    keys = image.copy()
    for key in KEYS:
        outline = np.rint(page.to_image(visible_outline(key))).astype(np.int32)
        color = BLACK_KEY_COLOR if key.is_black else WHITE_KEY_COLOR
        cv2.fillPoly(keys, [outline], highlight_of(key, touched, pressed) or color)
    cv2.addWeighted(keys, 0.55, image, 0.45, 0, dst=image)
    draw_keys(image, page, touched, pressed)

    for key in KEYS:
        x, y = page.to_image([((key.left + key.right) / 2, key.bottom - 0.08)])[0]
        (width, height), _ = cv2.getTextSize(key.name, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        is_lit = highlight_of(key, touched, pressed) is not None
        color = WHITE_KEY_COLOR if key.is_black and not is_lit else BLACK_KEY_COLOR
        place = (round(x - width / 2), round(y + height / 2))
        cv2.putText(image, key.name, place, cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
    for x, y in corners.tolist():
        cv2.circle(image, (round(x), round(y)), 9, KEY_COLOR, cv2.FILLED, cv2.LINE_AA)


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

    def __init__(self, rotate: bool = False, use_paper: bool = False, synth=None):
        self.rotate = rotate
        self.finder = PageFinder() if use_paper else None
        self.keyboard = None if use_paper else VirtualKeyboard()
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
            page = self.keyboard.page(width, height, self.rotate)
        # First of all, so that drawing does not delay the sound.
        self.player.update(page, hands, time, down=-1 if self.rotate else 1)
        pressed = self.player.held
        touched = keys_under_index_fingers(page, hands) if page else []

        if self.finder:
            if page:
                draw_keys(image, page, touched, pressed)
            help_lines = ["R: turn picture   Esc: quit"]
        else:
            corners = self.keyboard.corners(self.rotate) * (width, height)
            draw_virtual_keys(image, page, touched, corners, pressed)
            help_lines = ["Drag keys or corners. + - 0: size", "R: turn picture   Esc: quit"]
        for hand in hands:
            draw_hand(image, hand)

        if page is None:
            playing = f"Show the whole page: {self.finder.marks_seen} of {len(MARKS)} marks"
        else:
            names = [key.name for key in KEYS if key in pressed]
            playing = f"Playing: {', '.join(names) or 'nothing'}"
        # Keep the panel at the end where the hands and not the keys are.
        draw_status(image, [*status, playing, *help_lines], at_bottom=self.rotate)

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
        elif self.keyboard:
            if key in (ord("+"), ord("=")):
                self.keyboard.resize(1.05)
            elif key == ord("-"):
                self.keyboard.resize(1 / 1.05)
            elif key == ord("0"):
                self.keyboard.reset()
        return True


def run(
    camera: Camera,
    tracker: HandTracker,
    rotate: bool = False,
    use_paper: bool = False,
    recorder: Recorder | None = None,
    synth=None,
) -> None:
    """Show the camera until the user presses Q or Esc, or closes the window."""
    frame_rate = FrameRate()
    window = Window(rotate, use_paper, synth)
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
                corners = window.keyboard.corners() * size if window.keyboard else None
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
        window.player.stop()
        cv2.destroyAllWindows()
