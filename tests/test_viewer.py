import sys

import numpy as np
import pytest

from webcam_piano import viewer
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


def test_reads_latin_letters():
    assert "".join(letter_of(ord(letter)) for letter in "qrhcQRHC") == "qrhcqrhc"


@pytest.mark.parametrize("code", [ord("?"), 0xEA], ids=["UTF-8", "Cyrillic"])
def test_letters_work_on_a_russian_keyboard(monkeypatch, code):
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(viewer, "is_key_down", lambda letter: letter == "r")
    assert letter_of(code) == "r"
    # A key that is still down must not count again.
    assert letter_of(viewer.NO_KEY) != "r"
    monkeypatch.setattr(viewer, "is_key_down", lambda letter: False)
    assert letter_of(code) == ""


@pytest.mark.skipif(sys.platform != "win32", reason="asks Windows")
def test_no_letter_is_down():
    assert not any(map(viewer.is_key_down, viewer.LETTERS))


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
