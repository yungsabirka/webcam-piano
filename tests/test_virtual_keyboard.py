import cv2
import numpy as np
import pytest

from webcam_piano import placing
from webcam_piano.calibration import Page
from webcam_piano.keyboard import KEYS
from webcam_piano.viewer import Window
from webcam_piano.virtual_keyboard import (
    FINGERS_AT,
    KEYBOARD_CORNERS,
    VirtualKeyboard,
    corners_between,
    corners_from_ends,
)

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


def pointing_hand(place):
    """A hand whose index fingertip is at a place given as a share of the camera's picture."""
    x, y = np.array(place) * SIZE
    hand = np.tile([x, y - 120.0], (21, 1))
    hand[0] = (x, y - 230)
    hand[5], hand[17] = (x - 60, y - 120), (x + 60, y - 120)
    hand[8] = (x, y)
    return hand


def show(window, places, first, count, noise=0.0):
    """Show hands pointing at places in the camera's picture, for some images at 15 FPS."""
    random = np.random.default_rng(first)
    for number in range(first, first + count):
        hands = [pointing_hand(place) + random.normal(0, noise, (21, 2)) for place in places]
        hands = [SIZE - hand if window.rotate else hand for hand in hands]
        window.draw(np.zeros((720, 1280, 3), np.uint8), hands, [], 1 + number / 15)


ENDS = [(0.25, 0.5), (0.75, 0.5)]


@pytest.mark.parametrize("rotate", [False, True], ids=["normal", "turned around"])
def test_two_still_fingers_place_the_piano_between_them(rotate):
    window = Window(rotate)
    show(window, ENDS, 0, 10, noise=2)
    assert not window.keyboard.is_placed
    show(window, ENDS[::-1], 10, 8, noise=2)  # the order of the hands does not matter
    assert window.keyboard.is_placed
    page = window.keyboard.page(*SIZE)
    left, right = page.to_keyboard(np.array(ENDS) * SIZE)
    np.testing.assert_allclose(left, (1, FINGERS_AT), atol=0.01)  # the high notes
    np.testing.assert_allclose(right, (0, FINGERS_AT), atol=0.01)

    # The hands can now go anywhere, and the piano stays.
    corners = window.keyboard.corners()
    show(window, [(0.4, 0.6), (0.8, 0.7)], 20, 40)
    show(window, [], 60, 40)
    np.testing.assert_allclose(window.keyboard.corners(), corners)
    window.on_key(ord(" "))
    assert window.is_playing


def test_moving_fingers_do_not_place_the_piano():
    window = Window()
    for number in range(40):
        show(window, [(0.25, 0.4 + number / 200), (0.75, 0.5)], number, 1)
        assert not window.keyboard.is_placed
    show(window, [(0.25, 0.6), (0.75, 0.5)], 40, 18)
    assert window.keyboard.is_placed


def test_a_hand_that_is_lost_for_a_moment_does_not_matter():
    window = Window()
    show(window, ENDS, 0, 7)
    show(window, ENDS[:1], 7, 2)
    show(window, ENDS, 9, 9)
    assert window.keyboard.is_placed


@pytest.mark.parametrize("rotate", [False, True], ids=["normal", "turned around"])
@pytest.mark.parametrize("ends", [ENDS, ENDS[::-1]], ids=["rightward", "leftward"])
def test_one_finger_shows_both_ends(ends, rotate):
    window = Window(rotate)
    show(window, ends[:1], 0, 27, noise=2)
    show(window, [], 27, 30)  # the hand may leave the picture on its way
    (x, y), (end, _) = ends
    for number in range(60, 70):
        show(window, [(x + (end - x) * (number - 60) / 10, y)], number, 1)
    # A hand that rests for a second does not place it yet.
    show(window, ends[1:], 70, 20, noise=2)
    assert not window.keyboard.is_placed
    show(window, ends[1:], 90, 8, noise=2)
    assert window.keyboard.is_placed
    fingers = window.keyboard.page(*SIZE).to_keyboard(np.array(ENDS) * SIZE)
    np.testing.assert_allclose(fingers, [(1, FINGERS_AT), (0, FINGERS_AT)], atol=0.01)


def test_one_finger_has_to_reach_the_other_end():
    placer = placing.FingerPlacer()
    places = [(0.25, 0.5)] * 30 + [(0.4, 0.5)] * 40
    for number, place in enumerate(places):
        assert not placer.update([pointing_hand(place)], SIZE, number / 15)
    assert placer.hint == placing.OTHER_END
    assert placer.corners is None
    # Without a hand for a while, the first end is forgotten.
    for number in range(70, 150):
        placer.update([], SIZE, number / 15)
    assert placer.first_end is None
    assert placer.hint == placing.START


def test_the_first_end_moves_to_where_the_finger_lies_still_again():
    window = Window()
    show(window, [(0.4, 0.6)], 0, 30)
    show(window, ENDS[:1], 30, 30)
    assert not window.keyboard.is_placed
    show(window, ENDS[1:], 60, 28)
    fingers = window.keyboard.page(*SIZE).to_keyboard(np.array(ENDS) * SIZE)
    np.testing.assert_allclose(fingers[:, 0], (1, 0), atol=0.01)


def test_two_fingers_count_more_than_an_end_shown_before():
    window = Window()
    show(window, [(0.5, 0.6)], 0, 30)
    show(window, ENDS, 30, 25)
    fingers = window.keyboard.page(*SIZE).to_keyboard(np.array(ENDS) * SIZE)
    np.testing.assert_allclose(fingers[:, 0], (1, 0), atol=0.01)


def test_a_hand_that_is_not_on_the_table_does_not_matter():
    window = Window()
    lap = (0.5, 0.1)
    show(window, [ENDS[0], lap], 0, 30)
    show(window, [ENDS[1], lap], 30, 40)
    assert window.keyboard.is_placed


@pytest.mark.parametrize(
    "places, hint",
    [
        ([], placing.START),
        ([(0.25, 0.5)], placing.OTHER_END),
        ([(0.45, 0.5), (0.55, 0.5)], placing.TOO_CLOSE),
        ([(0.25, 0.1), (0.75, 0.1)], placing.TOO_FAR),  # in front of the body
        ([(0.2, 0.95), (0.8, 0.95)], placing.NO_ROOM),
    ],
)
def test_says_why_there_is_no_piano(places, hint):
    placer = placing.FingerPlacer()
    for number in range(60):
        assert not placer.update([pointing_hand(place) for place in places], SIZE, number / 15)
    assert placer.hint == hint


@pytest.mark.parametrize("y", [0.4, 0.55, 0.7])
@pytest.mark.parametrize("left, right", [(0.05, 0.95), (0.05, 0.5), (0.5, 0.95), (0.35, 0.65)])
@pytest.mark.parametrize("slant", [-0.05, 0, 0.05])
def test_the_piano_fits_wherever_the_fingers_are(left, right, y, slant):
    corners = corners_from_ends((left, y + slant), (right, y - slant), 16 / 9)
    assert corners.min() >= 0 and corners.max() <= 1
    page = Page(KEYBOARD_CORNERS, corners * SIZE)
    ends = page.to_keyboard(np.array([(left, y + slant), (right, y - slant)]) * SIZE)
    # The fingers are at the sides of the piano, or a little beside it.
    assert (abs(ends[:, 0] - (1, 0)) < 0.4).all()
    assert (ends[:, 1] > 0.3).all() and (ends[:, 1] < 1).all()


def test_the_piano_turns_with_the_fingers():
    straight = corners_from_ends((0.3, 0.45), (0.7, 0.45), 16 / 9)
    assert straight[0, 1] == pytest.approx(straight[1, 1])
    turned = corners_from_ends((0.3, 0.42), (0.7, 0.48), 16 / 9)
    assert turned[0, 1] > turned[1, 1] + 0.03
    # A piano farther from the camera looks smaller, with the same fingers it is as wide.
    assert np.ptp(straight[2:, 0]) < np.ptp(straight[:2, 0])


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
    # Hands that lie still, or no hands at all, change nothing either.
    show(window, ENDS, 0, 30)
    show(window, [], 30, 30)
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
