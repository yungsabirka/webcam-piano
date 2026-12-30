import cv2
import numpy as np
import pytest

from webcam_piano.keyboard import KEYS
from webcam_piano.viewer import Window
from webcam_piano.virtual_keyboard import VirtualKeyboard, corners_between

SIZE = (1280, 720)
START, END = (0.2, 0.5), (0.8, 0.9)
CORNERS = corners_between(START, END, 16 / 9)


def placed_keyboard():
    keyboard = VirtualKeyboard()
    keyboard.grab(*START)
    keyboard.drag(*END)
    keyboard.release()
    return keyboard


def playing_window(rotate=False, synth=None):
    window = Window(rotate, synth=synth)
    window.keyboard = placed_keyboard()
    window.on_key(ord(" "))
    assert window.is_playing
    return window


def hand_on(window, key):
    position = ((key.left + key.right) / 2, key.bottom - 0.1)
    hand = np.full((21, 2), -100.0)
    hand[8] = window.keyboard.page(*SIZE, window.rotate).to_image([position])[0]
    return hand


def pinching_hand(place, is_open=False):
    """A hand with thumb and index finger at a place given as a share of the picture."""
    x, y = np.array(place) * SIZE
    hand = np.tile([x, y - 90.0], (21, 1))
    hand[0] = (x, y - 200)
    hand[5], hand[17] = (x - 50, y - 90), (x + 50, y - 90)
    gap = 45 if is_open else 5
    hand[4], hand[8] = (x + gap, y), (x - gap, y)
    return hand


def show(window, hand, first, count):
    """Show the same hand, given as the camera sees it, for some pictures at 30 FPS."""
    for number in range(first, first + count):
        hands = [] if hand is None else [SIZE - hand if window.rotate else hand]
        window.draw(np.zeros((720, 1280, 3), np.uint8), hands, [], 1 + number / 30)


@pytest.mark.parametrize("rotate", [False, True], ids=["normal", "turned around"])
def test_a_pinch_draws_the_keyboard_and_then_moves_it(rotate):
    window = Window(rotate)
    show(window, pinching_hand(START, is_open=True), 0, 10)
    assert not window.keyboard.is_grabbed
    show(window, pinching_hand(START), 10, 10)
    show(window, pinching_hand((0.4, 0.6)), 20, 3)
    show(window, pinching_hand((0.6, 0.8)), 23, 3)
    show(window, pinching_hand(END), 26, 4)
    # Opening the fingers does not shift the end, and later movements do nothing.
    show(window, pinching_hand((0.85, 0.9), is_open=True), 30, 10)
    show(window, pinching_hand((0.3, 0.3), is_open=True), 40, 10)
    np.testing.assert_allclose(window.keyboard.corners(), CORNERS, atol=1e-6)

    show(window, pinching_hand((0.5, 0.7)), 50, 10)
    show(window, pinching_hand((0.55, 0.65)), 60, 5)
    show(window, None, 65, 40)  # the hand leaves the picture
    assert not window.keyboard.is_grabbed
    np.testing.assert_allclose(window.keyboard.corners(), CORNERS + (0.05, -0.05), atol=1e-6)
    window.on_key(ord(" "))
    assert window.is_playing


def test_a_short_touch_or_a_short_gap_does_not_count():
    window = Window()
    show(window, pinching_hand(START), 0, 2)
    show(window, pinching_hand(START, is_open=True), 2, 5)
    assert not window.keyboard.is_grabbed
    show(window, pinching_hand(START), 10, 10)
    show(window, pinching_hand(START, is_open=True), 20, 2)
    show(window, None, 22, 5)
    show(window, pinching_hand((0.4, 0.6)), 27, 2)
    show(window, pinching_hand((0.6, 0.8)), 29, 2)
    show(window, pinching_hand(END), 31, 5)
    assert window.keyboard.is_grabbed
    np.testing.assert_allclose(window.keyboard.corners(), CORNERS, atol=1e-6)


def test_starts_on_the_side_of_the_player():
    page = placed_keyboard().page(*SIZE)
    low, high = page.to_image([(0.05, 0.9), (0.95, 0.9)])
    far, near = page.to_image([(0.5, 0), (0.5, 1)])
    # The webcam faces the player, so it sees left and right swapped and the player at the top.
    assert low[0] > high[0]
    assert far[1] > near[1]
    turned = placed_keyboard().page(*SIZE, rotated=True)
    np.testing.assert_allclose(turned.to_image([(0.05, 0.9)])[0], SIZE - low, atol=1e-6)


@pytest.mark.parametrize("rotate", [False, True], ids=["normal", "turned around"])
@pytest.mark.parametrize("key", KEYS, ids=lambda key: key.name)
def test_lights_up_the_key_under_the_index_finger(key, rotate):
    window = playing_window(rotate)
    window.show_points = False
    image = np.full((720, 1280, 3), 100, np.uint8)
    window.draw(image, [hand_on(window, key)], ["30 FPS"])
    page = window.keyboard.page(*SIZE, rotate)
    for other in KEYS:
        # A place away from the finger, the name and the outlines.
        x, y = np.rint(page.to_image([((other.left + other.right) / 2, other.bottom - 0.25)])[0])
        blue, _, red = image[int(y), int(x)].astype(int)
        # Only the touched key's yellow has much more red than blue.
        assert (red - blue > 50) == (other == key)


def test_mouse_moves_the_keyboard():
    window = Window()
    window.keyboard = placed_keyboard()
    window.draw(np.zeros((720, 1280, 3), np.uint8), [], [])
    held = cv2.EVENT_FLAG_LBUTTON
    window.on_mouse(cv2.EVENT_LBUTTONDOWN, 640, 500, held)
    window.on_mouse(cv2.EVENT_MOUSEMOVE, 704, 464, held)
    window.on_mouse(cv2.EVENT_LBUTTONUP, 704, 464, 0)
    window.on_mouse(cv2.EVENT_MOUSEMOVE, 100, 100, 0)
    expected = CORNERS + (0.05, -0.05)
    np.testing.assert_allclose(window.keyboard.corners(), expected)


def test_mouse_moves_one_corner_in_the_turned_picture():
    window = Window(rotate=True)
    window.keyboard = placed_keyboard()
    window.draw(np.zeros((720, 1280, 3), np.uint8), [], [])
    x, y = np.rint((1 - np.array(CORNERS[0])) * SIZE).astype(int).tolist()
    held = cv2.EVENT_FLAG_LBUTTON
    window.on_mouse(cv2.EVENT_LBUTTONDOWN, x, y, held)
    window.on_mouse(cv2.EVENT_MOUSEMOVE, x - 64, y, held)
    window.on_mouse(cv2.EVENT_LBUTTONUP, x - 64, y, 0)
    np.testing.assert_allclose(window.keyboard.corners()[0], CORNERS[0] + (0.05, 0), atol=1e-3)
    np.testing.assert_allclose(window.keyboard.corners()[1:], CORNERS[1:])


def test_a_slip_beside_the_keyboard_does_not_replace_it():
    keyboard = placed_keyboard()
    keyboard.grab(0.05, 0.05)
    keyboard.drag(0.1, 0.3)
    keyboard.release()
    np.testing.assert_allclose(keyboard.corners(), CORNERS)


@pytest.mark.parametrize("start, end", [(START, END), (END, START), ((0.8, 0.5), (0.2, 0.9))])
def test_draws_between_two_corners_in_any_direction(start, end):
    right_bottom, left_bottom, left_top, right_top = corners_between(start, end, 16 / 9)
    for place in (start, end):
        distances = np.linalg.norm(
            np.array([right_bottom, left_bottom, left_top, right_top]) - place, axis=1
        )
        assert distances.min() < 1e-9
    assert left_bottom[0] < left_top[0] < right_top[0] < right_bottom[0]


@pytest.mark.parametrize("y", [0.4, 0.95])
def test_a_sideways_movement_still_gives_long_keys(y):
    corners = corners_between((0.2, y), (0.8, y), 16 / 9)
    height = np.ptp(corners[:, 1]) * 720
    assert height > 0.3 * 0.6 * 1280
    assert corners.min() >= 0 and corners.max() <= 1


def test_a_keyboard_at_the_edge_stays_in_the_picture():
    corners = corners_between((0, 0), (1, 1), 16 / 9)
    assert corners.min() >= -1e-9 and corners.max() <= 1 + 1e-9
    assert corners_between((0.4, 0.2), (0.5, 0.9), 16 / 9) is None


def test_keyboard_stays_in_the_picture_and_keeps_its_shape():
    keyboard = placed_keyboard()
    keyboard.grab(0.5, 0.7)
    keyboard.drag(5, 5)
    shape = CORNERS
    np.testing.assert_allclose(keyboard.corners().max(axis=0), (1, 1))
    np.testing.assert_allclose(
        keyboard.corners() - keyboard.corners()[0], shape - shape[0], atol=1e-9
    )


def test_a_corner_cannot_fold_the_keyboard():
    keyboard = placed_keyboard()
    keyboard.grab(*CORNERS[0])
    keyboard.drag(0.1, 0.1)
    np.testing.assert_allclose(keyboard.corners(), CORNERS)


def test_keys_change_the_size():
    window = Window()
    window.keyboard = placed_keyboard()
    width = np.ptp(window.keyboard.corners()[:, 0])
    assert window.on_key(ord("+"))
    assert np.ptp(window.keyboard.corners()[:, 0]) == pytest.approx(width * 1.05)
    for _ in range(100):
        window.on_key(ord("-"))
    assert np.ptp(window.keyboard.corners()[:, 0]) > 0.05
    window.on_key(ord("0"))
    assert not window.keyboard.is_placed
    assert not window.on_key(27)


def test_nothing_happens_without_a_keyboard():
    window = Window()
    window.on_key(ord(" "))
    window.on_key(ord("+"))
    assert not window.is_playing
    assert window.keyboard.page(*SIZE) is None


def test_the_keyboard_is_fixed_while_playing():
    window = playing_window()
    held = cv2.EVENT_FLAG_LBUTTON
    window.draw(np.zeros((720, 1280, 3), np.uint8), [], [])
    window.on_mouse(cv2.EVENT_LBUTTONDOWN, 640, 500, held)
    window.on_mouse(cv2.EVENT_MOUSEMOVE, 704, 464, held)
    window.on_mouse(cv2.EVENT_MOUSEWHEEL, 704, 464, 1)
    window.on_key(ord("+"))
    show(window, pinching_hand((0.5, 0.7)), 0, 10)
    show(window, pinching_hand((0.3, 0.7)), 10, 10)
    # Hands that cover the whole table, or no hands at all, change nothing either.
    show(window, None, 20, 100)
    np.testing.assert_allclose(window.keyboard.corners(), CORNERS)


def test_paper_mode_asks_for_the_page():
    window = Window(use_paper=True)
    image = np.zeros((720, 1280, 3), np.uint8)
    window.draw(image, [], ["30 FPS"])
    assert window.keyboard is None
    assert image[:, 400:].max() == 0
    window.on_mouse(cv2.EVENT_LBUTTONDOWN, 5, 5, 0)
    assert window.on_key(ord("+"))


@pytest.mark.parametrize("rotate", [False, True], ids=["normal", "turned around"])
def test_a_tap_plays_the_key_and_turns_it_green(rotate):
    class Synth:
        notes = []

        def press(self, note):
            self.notes.append(note)

        def release(self, note):
            self.notes.append(-note)

    window = playing_window(rotate, Synth())
    key = KEYS[0]
    landed = hand_on(window, key)
    side = -1 if rotate else 1  # which way a falling finger moves in the picture
    landed[5] = landed[8] - (0, side * 90)
    landed[17] = landed[5] + (120, 0)
    heights = [24] * 10 + [18, 8, 0] + [0] * 10
    Synth.notes.clear()
    for number, height in enumerate(heights):
        hand = landed.copy()
        hand[8] -= (0, side * height)
        image = np.full((720, 1280, 3), 100, np.uint8)
        window.draw(image, [hand], [], time=1 + number / 30)
    assert Synth.notes == [key.note]
    blue, green, red = image.astype(int).transpose(2, 0, 1)
    assert ((green > red + 40) & (green > blue + 40)).sum() > 1000
    window.on_key(ord("r"))
    assert Synth.notes == [key.note, -key.note]
