import cv2
import numpy as np
import pytest

from webcam_piano import virtual_keyboard
from webcam_piano.keyboard import KEYS
from webcam_piano.viewer import Window
from webcam_piano.virtual_keyboard import DEFAULT_CORNERS, VirtualKeyboard

SIZE = (1280, 720)


@pytest.fixture(autouse=True)
def saved_place(tmp_path, monkeypatch):
    """Keep the tests away from the place that the user saved."""
    path = tmp_path / "folder" / "virtual_keyboard.json"
    monkeypatch.setattr(virtual_keyboard, "default_path", lambda: path)
    return path


def hand_on(window, key):
    position = ((key.left + key.right) / 2, key.bottom - 0.1)
    hand = np.full((21, 2), -100.0)
    hand[8] = window.keyboard.page(*SIZE, window.rotate).to_image([position])[0]
    return hand


def test_starts_on_the_side_of_the_player():
    page = VirtualKeyboard().page(*SIZE)
    low, high = page.to_image([(0.05, 0.9), (0.95, 0.9)])
    far, near = page.to_image([(0.5, 0), (0.5, 1)])
    # The webcam faces the player, so it sees left and right swapped and the player at the top.
    assert low[0] > high[0]
    assert far[1] > near[1]
    turned = VirtualKeyboard().page(*SIZE, rotated=True)
    np.testing.assert_allclose(turned.to_image([(0.05, 0.9)])[0], SIZE - low, atol=1e-6)


@pytest.mark.parametrize("rotate", [False, True], ids=["normal", "turned around"])
@pytest.mark.parametrize("key", KEYS, ids=lambda key: key.name)
def test_lights_up_the_key_under_the_index_finger(key, rotate):
    window = Window(rotate)
    image = np.full((720, 1280, 3), 100, np.uint8)
    window.draw(image, [hand_on(window, key)], ["30 FPS"])
    page = window.keyboard.page(*SIZE, rotate)
    for other in KEYS:
        # A place away from the finger, the name and the outlines.
        x, y = np.rint(page.to_image([((other.left + other.right) / 2, other.bottom - 0.25)])[0])
        blue, _, red = image[int(y), int(x)].astype(int)
        # Only the touched key's yellow has much more red than blue.
        assert (red - blue > 50) == (other == key)


def test_mouse_moves_the_keyboard_and_the_place_is_kept():
    window = Window()
    window.draw(np.zeros((720, 1280, 3), np.uint8), [], [])
    held = cv2.EVENT_FLAG_LBUTTON
    window.on_mouse(cv2.EVENT_LBUTTONDOWN, 640, 500, held)
    window.on_mouse(cv2.EVENT_MOUSEMOVE, 704, 464, held)
    window.on_mouse(cv2.EVENT_LBUTTONUP, 704, 464, 0)
    window.on_mouse(cv2.EVENT_MOUSEMOVE, 100, 100, 0)
    expected = np.array(DEFAULT_CORNERS) + (0.05, -0.05)
    np.testing.assert_allclose(window.keyboard.corners(), expected)
    np.testing.assert_allclose(VirtualKeyboard().corners(), expected)


def test_mouse_moves_one_corner_in_the_turned_picture():
    window = Window(rotate=True)
    window.draw(np.zeros((720, 1280, 3), np.uint8), [], [])
    x, y = np.rint((1 - np.array(DEFAULT_CORNERS[0])) * SIZE).astype(int).tolist()
    held = cv2.EVENT_FLAG_LBUTTON
    window.on_mouse(cv2.EVENT_LBUTTONDOWN, x, y, held)
    window.on_mouse(cv2.EVENT_MOUSEMOVE, x - 64, y, held)
    window.on_mouse(cv2.EVENT_LBUTTONUP, x - 64, y, 0)
    np.testing.assert_allclose(window.keyboard.corners()[0], (0.85, 0.87), atol=1e-6)
    np.testing.assert_allclose(window.keyboard.corners()[1:], DEFAULT_CORNERS[1:])


def test_dragging_beside_the_keyboard_does_nothing():
    keyboard = VirtualKeyboard()
    keyboard.grab(0.05, 0.05)
    keyboard.drag(0.5, 0.5)
    np.testing.assert_allclose(keyboard.corners(), DEFAULT_CORNERS)


def test_keyboard_stays_in_the_picture_and_keeps_its_shape():
    keyboard = VirtualKeyboard()
    keyboard.grab(0.5, 0.7)
    keyboard.drag(5, 5)
    shape = np.array(DEFAULT_CORNERS)
    np.testing.assert_allclose(keyboard.corners().max(axis=0), (1, 1))
    np.testing.assert_allclose(
        keyboard.corners() - keyboard.corners()[0], shape - shape[0], atol=1e-9
    )


def test_a_corner_cannot_fold_the_keyboard():
    keyboard = VirtualKeyboard()
    keyboard.grab(*DEFAULT_CORNERS[0])
    keyboard.drag(0.1, 0.1)
    np.testing.assert_allclose(keyboard.corners(), DEFAULT_CORNERS)


def test_keys_change_the_size():
    window = Window()
    width = np.ptp(window.keyboard.corners()[:, 0])
    assert window.on_key(ord("+"))
    assert np.ptp(window.keyboard.corners()[:, 0]) == pytest.approx(width * 1.05)
    for _ in range(100):
        window.on_key(ord("-"))
    assert np.ptp(window.keyboard.corners()[:, 0]) > 0.05
    window.on_key(ord("0"))
    np.testing.assert_allclose(window.keyboard.corners(), DEFAULT_CORNERS)
    assert not window.on_key(27)


@pytest.mark.parametrize("text", ["", "{}", "[1, 2]", "[[0,0],[1,1],[0,1],[1,0]]", "[[null]]"])
def test_ignores_a_damaged_file(saved_place, text):
    saved_place.parent.mkdir()
    saved_place.write_text(text)
    np.testing.assert_allclose(VirtualKeyboard().corners(), DEFAULT_CORNERS)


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

    window = Window(rotate, synth=Synth())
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
    x, y = np.rint(window.keyboard.page(*SIZE, rotate).to_image([(0.03, 0.72)])[0]).astype(int)
    blue, green, red = image[y, x].astype(int)
    assert green > red + 40 and green > blue + 40
    window.on_key(ord("r"))
    assert Synth.notes == [key.note, -key.note]
