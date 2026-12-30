"""The window that shows the webcam image with the hand points on it."""

import ctypes
import sys
from collections import deque
from collections.abc import Collection
from time import perf_counter

import cv2
import numpy as np

from webcam_piano.calibration import Page, PageFinder
from webcam_piano.camera import HAS_SETTINGS, Camera
from webcam_piano.guided_test import GuidedTest
from webcam_piano.hands import hand_mask
from webcam_piano.keyboard import KEYS, Key, key_at, visible_outline
from webcam_piano.microphone import SoundSaver
from webcam_piano.paper import MARKS
from webcam_piano.placing import FingerPlacer
from webcam_piano.player import Player
from webcam_piano.recording import Recorder
from webcam_piano.tracker import CONNECTIONS, FINGERTIPS, INDEX_FINGERTIP, HandTracker
from webcam_piano.video import VideoSaver
from webcam_piano.virtual_keyboard import FINGERS_AT, KEYBOARD_CORNERS, VirtualKeyboard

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
TABLE_EDGE = 0.42  # where the far edge of the table should be, as a share of the height
# A webcam gets slow when it needs a long exposure. Taps are hard to see with so few images.
SLOW_CAMERA = "Too dark: turn on a lamp"
SLOW_FRAME_RATE = 20
MUTE = "The microphone hears nothing"
PANEL_WIDTH = 400
LETTERS = "qrhcfs"
NO_KEY = 0xFF
KEY_ESCAPE = 27
KEY_ENTER = 13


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


def is_camera_slow(frame_rate: float, tracking_ms: float) -> bool:
    """Whether the camera, and not the computer, is the reason for few images per second."""
    return 0 < frame_rate < SLOW_FRAME_RATE and tracking_ms < 700 / SLOW_FRAME_RATE


def is_key_down(letter: str) -> bool:
    """Whether a key was down when the newest key message of Windows arrived."""
    # Its code for a key is the capital Latin letter, whichever layout is active.
    return bool(ctypes.windll.user32.GetKeyState(ord(letter.upper())) & 0x8000)


def letter_of(key: int) -> str:
    """The Latin letter on a key, in lower case, also while a Russian layout is active."""
    # Windows sends OpenCV a question mark or a code above 127 for a letter that is not Latin.
    if sys.platform == "win32" and (key == ord("?") or 127 < key < NO_KEY):
        return next((letter for letter in LETTERS if is_key_down(letter)), "")
    return chr(key).lower()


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
    image: np.ndarray,
    before: np.ndarray,
    page: Page,
    hands: list[np.ndarray],
    down: int = 1,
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
    mask = hand_mask((bottom - top, right - left), [hand - (left, top) for hand in hands], down)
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
    panel = image[-height:, :PANEL_WIDTH] if at_bottom else image[:height, :PANEL_WIDTH]
    panel[:] = panel // 4
    for row, line in enumerate(lines, start=1):
        cv2.putText(
            panel,
            line,
            (12, 30 * row),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            TOUCHED_COLOR if line in (SLOW_CAMERA, MUTE) else (255, 255, 255),
            1,
            cv2.LINE_AA,
        )


def draw_progress(image: np.ndarray, page: Page, share: float) -> None:
    """Show between the fingers how much longer they have to lie still."""
    start, end = page.to_image([(0.02, FINGERS_AT), (0.98, FINGERS_AT)])
    line = np.rint([start, start + share * (end - start)]).astype(int).tolist()
    cv2.line(image, line[0], line[1], BLACK_KEY_COLOR, 14, cv2.LINE_AA)
    cv2.line(image, line[0], line[1], PRESSED_COLOR, 8, cv2.LINE_AA)


def draw_end(image: np.ndarray, place: np.ndarray, share: float) -> None:
    """Show how much longer a finger has to lie still, and one end of the piano once it is full."""
    center = np.rint(place).astype(int).tolist()
    for color, thickness in ((BLACK_KEY_COLOR, 14), (PRESSED_COLOR, 8)):
        cv2.ellipse(image, center, (30, 30), -90, 0, 360 * share, color, thickness, cv2.LINE_AA)


def draw_guide(image: np.ndarray, rotated: bool = False) -> None:
    """Show how far the table should reach, because the piano needs that much room."""
    height, width = image.shape[:2]
    y = round(height * (1 - TABLE_EDGE if rotated else TABLE_EDGE))
    for color, thickness in ((BLACK_KEY_COLOR, 6), (TOUCHED_COLOR, 2)):  # readable anywhere
        cv2.line(image, (0, y), (width, y), color, thickness, cv2.LINE_AA)
    text = f"Tilt the screen until the table fills everything {'above' if rotated else 'below'}"
    (text_width, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
    place = ((width - text_width) // 2, y + 28 if not rotated else y - 14)
    for color, thickness in ((BLACK_KEY_COLOR, 6), (TOUCHED_COLOR, 2)):
        cv2.putText(
            image, text, place, cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, thickness, cv2.LINE_AA
        )


def draw_hint(image: np.ndarray, text: str, at_bottom: bool = False) -> None:
    """Say in large letters what to do next, beside the panel and so away from the keys."""
    font, size, line_height, margin = cv2.FONT_HERSHEY_SIMPLEX, 0.9, 36, 16
    area = image[:, PANEL_WIDTH:]
    lines = [""]
    for word in text.split():
        longer = f"{lines[-1]} {word}".strip()
        if cv2.getTextSize(longer, font, size, 2)[0][0] <= area.shape[1] - 2 * margin:
            lines[-1] = longer
        else:
            lines.append(word)
    height = line_height * len(lines) + margin
    strip = area[-height:] if at_bottom else area[:height]
    strip[:] = strip // 4
    for row, line in enumerate(lines, start=1):
        place = (margin, line_height * row - 4)
        cv2.putText(strip, line, place, font, size, (255, 255, 255), 2, cv2.LINE_AA)


class Window:
    """The camera window, with either the virtual keyboard or the printed one."""

    def __init__(self, rotate: bool = False, use_paper: bool = False, synth=None):
        self.rotate = rotate
        self.finder = PageFinder() if use_paper else None
        self.keyboard = None if use_paper else VirtualKeyboard()
        # The virtual keyboard is first drawn by the player, and fixed while playing.
        self.is_playing = use_paper
        self.show_points = True
        self.instruction: str | None = None  # shown instead of the usual hint
        self.player = Player(synth)
        # On the printed keyboard, the black keys look like shadows.
        self.looks_for_shadows = not use_paper
        self._placer = FingerPlacer()
        self._mouse_is_down = False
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
            if not self.keyboard.is_placed and not self.keyboard.is_grabbed:
                self._place_with_fingers(hands, time)
            page = self.keyboard.page(width, height, self.rotate)
        # First of all, so that drawing does not delay the sound.
        playable = page if self.is_playing else None
        clean = image if self.looks_for_shadows else None
        self.player.update(playable, hands, time, -1 if self.rotate else 1, clean)
        pressed = self.player.held

        if page is not None:
            touched = keys_under_index_fingers(page, hands) if self.is_playing else []
            if self.finder:
                draw_keys(image, page, touched, pressed)
            else:
                before = image.copy()
                draw_virtual_keys(image, page, touched, pressed)
                put_hands_in_front(image, before, page, hands, down=-1 if self.rotate else 1)
        elif self.keyboard and not self.keyboard.is_grabbed:
            self._draw_placing(image)
        if self.show_points:
            for hand in hands:
                draw_hand(image, hand)
        if hint := self._what_to_do():
            draw_hint(image, hint, at_bottom=self.rotate)
        # Keep the panel at the end where the hands and not the keys are.
        draw_status(image, [*status, *self._help(page, pressed)], at_bottom=self.rotate)

    def _place_with_fingers(self, hands: list[np.ndarray], time: float) -> None:
        if self._placer.update([self._turn(hand) for hand in hands], self._size, time):
            self.keyboard.place(self._placer.corners)
            self._placer = FingerPlacer()

    def _draw_placing(self, image: np.ndarray) -> None:
        placer = self._placer
        if placer.corners is not None:
            preview = Page(KEYBOARD_CORNERS, self._turn(placer.corners * self._size))
            draw_keys(image, preview, [])
            draw_progress(image, preview, placer.progress)
        else:
            draw_guide(image, self.rotate)
            if placer.finger is not None and placer.first_end is None:
                draw_end(image, self._turn(placer.finger * self._size), placer.progress)
        if placer.first_end is not None:
            draw_end(image, self._turn(placer.first_end * self._size), 1)

    def _turn(self, points: np.ndarray) -> np.ndarray:
        """Convert between the picture as shown and as the camera sees it."""
        return self._size - points if self.rotate else points

    def _what_to_do(self) -> str | None:
        if self.instruction:
            return self.instruction
        if self.is_playing:
            return None
        if self.keyboard.is_placed:
            return "Press Space to play, or 0 to place the piano again"
        return self._placer.hint

    def _help(self, page: Page | None, pressed: Collection[Key]) -> list[str]:
        lines = []
        if self.finder and page is None:
            lines = [f"Show the whole page: {self.finder.marks_seen} of {len(MARKS)} marks"]
        elif self.is_playing:
            names = [key.name for key in KEYS if key in pressed]
            lines = [f"Playing: {', '.join(names) or 'nothing'}"]
        if self.keyboard:
            lines.append(
                "Space: stop   0: new piano"
                if self.is_playing
                else "Mouse, + and -: change   0: new"
            )
        camera = "C: camera settings   " if HAS_SETTINGS else ""
        fingers = "index" if self.player.all_fingers else "all"
        shadows = "ignore" if self.looks_for_shadows else "check"
        return [
            *lines,
            f"F: {fingers} fingers" + (f"   S: {shadows} shadows" if self.keyboard else ""),
            "R: turn picture   H: hand points",
            f"{camera}Esc: quit",
        ]

    def corners_in_camera(self, size: tuple[int, int]) -> np.ndarray | None:
        if self.keyboard and self.keyboard.is_placed:
            return self.keyboard.corners() * size
        return None

    def close(self) -> None:
        self.player.stop()

    def on_mouse(self, event: int, x: int, y: int, flags: int, _=None) -> None:
        if self.is_playing:
            return
        width, height = self._size
        place = (self._turn(np.array([x, y])) / self._size).tolist()
        if event == cv2.EVENT_LBUTTONDOWN:
            self._mouse_is_down = True
            self.keyboard.grab(*place)
        elif event == cv2.EVENT_MOUSEMOVE and self._mouse_is_down:
            # The button may have been let go outside the window.
            if flags & cv2.EVENT_FLAG_LBUTTON:
                self.keyboard.drag(*place, width / height)
            else:
                self._let_go()
        elif event == cv2.EVENT_LBUTTONUP:
            self._let_go()
        elif event == cv2.EVENT_MOUSEWHEEL:
            self.keyboard.resize(1.05 if flags > 0 else 1 / 1.05)

    def _let_go(self) -> None:
        self.keyboard.release()
        self._placer = FingerPlacer()
        self._mouse_is_down = False

    def _switch_playing(self) -> None:
        if self.keyboard.is_placed:
            self._let_go()
            self.player.stop()
            self.is_playing = not self.is_playing

    def on_key(self, key: int) -> bool:
        """Return whether to go on."""
        letter = letter_of(key)
        if letter == "q" or key == KEY_ESCAPE:
            return False
        if letter == "r":
            self.rotate = not self.rotate
            self.player.stop()
            if self.finder:
                self.finder.reset()
        elif letter == "h":
            self.show_points = not self.show_points
        elif letter == "f":
            self.player.switch_fingers()
        elif letter == "s" and self.keyboard:
            self.looks_for_shadows = not self.looks_for_shadows
        elif self.keyboard:
            if key in (ord(" "), KEY_ENTER):
                self._switch_playing()
            elif key == ord("0"):
                self._let_go()
                self.player.stop()
                self.keyboard.remove()
                self.is_playing = False
            elif key in (ord("+"), ord("=")) and not self.is_playing:
                self.keyboard.resize(1.05)
            elif key == ord("-") and not self.is_playing:
                self.keyboard.resize(1 / 1.05)
        return True


def run(
    camera: Camera,
    tracker: HandTracker,
    rotate: bool = False,
    use_paper: bool = False,
    recorder: Recorder | None = None,
    synth=None,
    test: GuidedTest | None = None,
    video: VideoSaver | None = None,
    clean_video: VideoSaver | None = None,
    sound: SoundSaver | None = None,
) -> None:
    """Show the camera until the user presses Q or Esc, or closes the window."""
    frame_rate = FrameRate()
    window = Window(rotate, use_paper, synth)
    number = 0
    key = NO_KEY  # the last one pressed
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
            if test:
                window.instruction = test.update(frame.time, window.is_playing)
            status = [
                f"{frame_rate.value:.0f} FPS at {width}x{height}{recording}",
                f"{tracker.device.upper()}: {tracking_ms:.0f} ms, hands: {len(hands)}",
            ]
            if sound:
                status.append(MUTE if sound.is_silent else "The microphone is on")
            if is_camera_slow(frame_rate.value, tracking_ms):
                status.append(SLOW_CAMERA)
            window.draw(image, hands, status, frame.time)
            if recorder:
                as_camera_sees = [size - hand if turned else hand for hand in hands]
                corners = window.corners_in_camera(size)
                details = {"playing": [key.name for key in KEYS if key in window.player.held]}
                if test:
                    details |= {"step": test.step, "running": test.is_running}
                details |= {
                    "key": key,
                    "all_fingers": window.player.all_fingers,
                    "shadows": window.looks_for_shadows,
                }
                recorder.add(frame.time, as_camera_sees, size, corners, **details)
            if video:
                video.add(image, frame.time)
            if clean_video:
                clean_video.add(frame.image, frame.time)
            cv2.imshow(WINDOW, image)
            key = cv2.waitKey(1) & NO_KEY
            if test and key == KEY_ENTER:
                test.skip()
            elif HAS_SETTINGS and letter_of(key) == "c":
                if not camera.open_settings():
                    print("Windows could not open the settings of this camera.", file=sys.stderr)
            elif not window.on_key(key):
                return
            if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                return
    finally:
        window.close()
        cv2.destroyAllWindows()
