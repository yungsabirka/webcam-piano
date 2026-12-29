import numpy as np
import pytest

from webcam_piano.model import load_model
from webcam_piano.tracker import FINGERTIPS, POINTS_PER_HAND, HandTracker
from webcam_piano.viewer import FINGERTIP_COLOR, FrameRate, draw_hand


def test_frame_rate():
    rate = FrameRate(window=10)
    assert rate.value == 0
    for i in range(50):
        rate.add(i / 25)
    assert rate.value == pytest.approx(25)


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
