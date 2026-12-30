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
    show(window, pinching_hand(END), 26, 14)
    # Opening the fingers does not shift the end, and later movements do nothing.
    show(window, pinching_hand((0.85, 0.9), is_open=True), 40, 5)
    show(window, pinching_hand((0.3, 0.3), is_open=True), 45, 5)
    np.testing.assert_allclose(window.keyboard.corners(), CORNERS, atol=1e-6)

    show(window, pinching_hand((0.5, 0.7), is_open=True), 50, 5)
    show(window, pinching_hand((0.5, 0.7)), 55, 10)
    show(window, pinching_hand((0.55, 0.65)), 65, 5)
    show(window, None, 70, 40)  # the hand leaves the picture
    assert not window.keyboard.is_grabbed
    place = np.array([(0.5, 0.7), (0.55, 0.65)]) * SIZE
    before = placed_keyboard().page(*SIZE).to_keyboard(place[:1])
    after = window.keyboard.page(*SIZE).to_keyboard(place[1:])
    np.testing.assert_allclose(after, before, atol=1e-6)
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


def test_a_resting_fist_does_not_block_the_other_hand():
    window = Window()
    window.keyboard = placed_keyboard()

    def show_both(first, count, right):
        for number in range(first, first + count):
            hands = [pinching_hand((0.2, 0.4)), right]
            window.draw(np.zeros((720, 1280, 3), np.uint8), hands, [], 1 + number / 30)

    show_both(0, 30, pinching_hand((0.8, 0.6), is_open=True))
    assert not window.keyboard.is_grabbed  # the left hand was never open
    show_both(30, 10, pinching_hand((0.8, 0.6)))
    show_both(40, 5, pinching_hand((0.75, 0.6)))
    assert window.keyboard.is_grabbed
    assert (window.keyboard.corners()[:, 0] < CORNERS[:, 0] - 0.04).all()


def test_the_other_hand_takes_over_from_one_that_is_still():
    window = Window()
    window.keyboard = placed_keyboard()

    def show_both(first, count, *hands):
        for number in range(first, first + count):
            window.draw(np.zeros((720, 1280, 3), np.uint8), list(hands), [], 1 + number / 30)

    left, right = (0.2, 0.4), (0.8, 0.6)
    show_both(0, 5, pinching_hand(left, is_open=True), pinching_hand(right, is_open=True))
    show_both(5, 30, pinching_hand(left), pinching_hand(right, is_open=True))
    show_both(35, 10, pinching_hand(left), pinching_hand(right))
    np.testing.assert_allclose(window.keyboard.corners(), CORNERS)  # it has not moved yet
    for step in range(10):
        show_both(45 + step, 1, pinching_hand(left), pinching_hand((0.8 - step / 80, 0.6)))
    assert (window.keyboard.corners()[:, 0] < CORNERS[:, 0] - 0.04).all()


def test_opening_the_fingers_does_not_move_the_keyboard():
    window = Window()
    window.keyboard = placed_keyboard()
    show(window, pinching_hand((0.5, 0.7), is_open=True), 0, 5)
    show(window, pinching_hand((0.5, 0.7)), 5, 30)
    for number in range(4):  # the hand rises just before the fingers part
        show(window, pinching_hand((0.5, 0.7 - 0.02 * number)), 35 + number, 1)
    show(window, pinching_hand((0.5, 0.6), is_open=True), 39, 10)
    assert not window.keyboard.is_grabbed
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
    place = placed_keyboard().page(*SIZE).to_keyboard([(640, 500)])
    # The same part of the keyboard is still under the mouse.
    now = window.keyboard.page(*SIZE).to_keyboard([(704, 464)])
    np.testing.assert_allclose(now, place, atol=1e-6)
    assert np.ptp(window.keyboard.corners()[:2, 0]) < np.ptp(CORNERS[:2, 0])  # farther away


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


def test_moves_from_a_place_beside_it():
    keyboard = placed_keyboard()
    keyboard.grab(0.05, 0.3)
    keyboard.drag(0.1, 0.3)
    keyboard.release()
    moved = keyboard.corners() - CORNERS
    assert (moved[:, 0] > 0.04).all()
    np.testing.assert_allclose(moved[:, 1], 0, atol=1e-9)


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
    assert corners_between((0.4, 0.2), (0.43, 0.9), 16 / 9) is None


def test_keyboard_stays_in_the_picture_and_on_the_table():
    keyboard = placed_keyboard()
    keyboard.grab(0.5, 0.7)
    for step in range(1, 11):
        keyboard.drag(0.5 + step / 20, 0.7 + step / 20)
    corners = keyboard.corners()
    assert corners.min() >= 0
    np.testing.assert_allclose(corners.max(axis=0), (1, 1), atol=0.02)
    # Both sides still point at the vanishing point.
    for near, far in (corners[[0, 3]], corners[[1, 2]]):
        slopes = [(x - 0.5) / (y + 0.7) for x, y in (near, far)]
        assert slopes[0] == pytest.approx(slopes[1])


def test_keyboard_comes_back_from_the_far_corner():
    keyboard = placed_keyboard()
    keyboard.grab(0.5, 0.7)
    for step in range(1, 21):
        keyboard.drag(0.5 - step / 40, 0.7 - step / 30)
    keyboard.release()
    assert 0.55 <= keyboard.corners()[:, 1].max() < 0.7
    keyboard.grab(0.3, 0.4)
    for step in range(1, 11):
        keyboard.drag(0.3, 0.4 + step / 20)
    assert keyboard.corners()[:, 1].max() > 0.9
    assert keyboard.corners()[:, 0].min() >= -1e-6


def test_a_keyboard_drawn_high_up_can_be_moved():
    keyboard = VirtualKeyboard()
    keyboard.grab(0.3, 0.1)
    keyboard.drag(0.6, 0.35)
    keyboard.release()
    before = keyboard.corners()
    keyboard.grab(0.4, 0.3)
    for step in range(1, 31):
        keyboard.drag(0.4 + step / 100, 0.3)
    assert (keyboard.corners()[:, 0] > before[:, 0] + 0.2).all()
    for step in range(1, 31):
        keyboard.drag(0.7, 0.3 + step / 60)
    assert keyboard.corners()[:, 1].max() > 0.7


def test_a_new_keyboard_does_not_vanish_when_the_hand_comes_back():
    keyboard = VirtualKeyboard()
    keyboard.grab(0.9, 0.5)
    for x in (0.8, 0.7, 0.8, 0.88, 0.9, 0.95):
        keyboard.drag(x, 0.6)
        assert keyboard.is_placed
        assert np.ptp(keyboard.corners()[:, 0]) >= 0.27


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
    heights = [24] * 20 + [18, 8, 0] + [0] * 10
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
