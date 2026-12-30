import numpy as np
import pytest

from webcam_piano.model import load_model
from webcam_piano.tracker import FINGERTIPS, POINTS_PER_HAND, HandTracker
from webcam_piano.viewer import FINGERTIP_COLOR, FrameRate, draw_hand, is_camera_slow, letter_of


def test_frame_rate():
    rate = FrameRate(window=10)
    assert rate.value == 0
    for i in range(50):
        rate.add(i / 25)
    assert rate.value == pytest.approx(25)


def test_warns_only_when_the_camera_is_the_reason():
    assert is_camera_slow(10, tracking_ms=12)
    assert not is_camera_slow(30, tracking_ms=12)
    assert not is_camera_slow(12, tracking_ms=80)  # a slow computer
    assert not is_camera_slow(0, tracking_ms=12)  # nothing measured yet


@pytest.mark.parametrize("letters", ["qrhc", "QRHC", "йкрс", "ЙКРС"])
def test_letters_work_on_a_russian_keyboard(letters):
    assert "".join(letter_of(key) for key in letters.encode("cp1251")) == "qrhc"


def test_knows_every_key_code():
    # 0xFF means that no key was pressed.
    assert not {letter_of(key) for key in (0xFF, 0, 13, 27, 32, 0x98)} & set("qrhc")


def test_draws_fingertips_and_allows_points_outside_the_image():
    image = np.zeros((100, 300, 3), np.uint8)
    points = np.array([(10.0 * i, 50.0) for i in range(POINTS_PER_HAND)])
    points[0] = (-20, 500)
    draw_hand(image, points)
    for tip in FINGERTIPS:
        assert tuple(image[50, 10 * tip]) == FINGERTIP_COLOR


def test_tracker_finds_no_hands_in_an_empty_image():
    image = np.zeros((480, 640, 3), np.uint8)
    with HandTracker(load_model()) as tracker:
        # The same time twice must not upset MediaPipe.
        assert tracker.find_hands(image, 1.0) == []
        assert tracker.find_hands(image, 1.0) == []
