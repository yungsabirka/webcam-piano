import cv2
import numpy as np
import pytest

from webcam_piano.keyboard import KEYS, key_at, key_near, visible_outline


def test_one_octave_from_c4_to_c5():
    names = [key.name for key in KEYS]
    assert names == "C4 C#4 D4 D#4 E4 F4 F#4 G4 G#4 A4 A#4 B4 C5".split()
    assert [key.note for key in KEYS] == list(range(60, 73))


@pytest.mark.parametrize("key", KEYS, ids=lambda key: key.name)
def test_finds_each_key_near_its_lower_edge(key):
    assert key_at((key.left + key.right) / 2, key.bottom - 0.01) == key


def test_black_keys_lie_on_top_of_white_ones():
    assert key_at(1 / 8, 0.1).name == "C#4"
    assert key_at(1 / 8, 0.9).name == "D4"
    assert key_at(3 / 8, 0.1).name == "F4"  # There is no black key between E and F.


@pytest.mark.parametrize("point", [(-0.01, 0.5), (1.0, 0.5), (0.5, -0.01), (0.5, 1.0)])
def test_finds_nothing_outside(point):
    assert key_at(*point) is None


def test_outline_of_a_white_key_goes_around_black_ones():
    keys = {key.name: key for key in KEYS}
    assert len(visible_outline(keys["C5"])) == 4
    assert len(visible_outline(keys["C#4"])) == 4
    assert len(visible_outline(keys["C4"])) == 6
    assert len(visible_outline(keys["D4"])) == 8


@pytest.mark.parametrize("key", KEYS, ids=lambda key: key.name)
def test_outline_surrounds_exactly_the_places_that_play_the_key(key):
    outline = np.float32(visible_outline(key))
    for x in np.linspace(0.003, 0.997, 90):
        for y in np.linspace(0.01, 0.99, 12):
            distance = cv2.pointPolygonTest(outline, (float(x), float(y)), True)
            if abs(distance) > 0.001:
                assert (distance > 0) == (key_at(x, y) == key)


def test_white_keys_win_at_the_edge_of_a_black_one():
    assert key_near(1 / 8, 0.1).name == "C#4"
    assert key_near(1 / 8 - 0.035, 0.1).name == "C4"
    assert key_near(1 / 8 + 0.035, 0.1).name == "D4"
    assert key_near(1.1, 0.5) is None


def test_a_held_key_keeps_a_finger_beside_it():
    c, d = key_at(0.05, 0.9), key_at(0.2, 0.9)
    assert key_near(1 / 8 + 0.01, 0.9, c) == c
    assert key_near(1 / 8 + 0.03, 0.9, c) == d
    assert key_near(1 / 8, 0.1, c).name == "C#4"
