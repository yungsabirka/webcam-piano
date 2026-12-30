"""Tests with drawn fingers. They cannot show how well real shadows are recognized."""

import cv2
import numpy as np
import pytest
from test_virtual_keyboard import SIZE, playing_window

from webcam_piano.shadow import find_shadow, is_in_the_air

PALM = 120
TABLE, SKIN, SHADOW = (200, 200, 200), (140, 165, 215), (110, 110, 110)
CLOSE, FAR = (0.05, 0), (0.28, 0.33)


def draw_finger(end, gap=None, table=TABLE):
    """A finger that points down in the picture.

    `gap` is the way from its end to its shadow, downward and to the side, in palm widths.
    """
    image = np.full((SIZE[1], SIZE[0], 3), table, np.uint8)
    x, y = (round(value) for value in end)
    if gap is not None:
        below, aside = (round(way * PALM) for way in gap)
        cv2.circle(image, (x + aside, y + below), 10, SHADOW, cv2.FILLED)
    cv2.rectangle(image, (x - 18, y - 200), (x + 18, y - 18), SKIN, cv2.FILLED)
    cv2.circle(image, (x, y - 18), 18, SKIN, cv2.FILLED)
    hand = np.tile([x, y - 140.0], (21, 1))
    hand[8] = (x, y - 8)
    hand[17] = (x + PALM, y - 140)
    return image, hand


@pytest.mark.parametrize("turned", [False, True], ids=["normal", "turned around"])
@pytest.mark.parametrize(
    "gap, distance", [((0, 0), 0.04), ((0.1, 0), 0.06), ((0.3, 0), 0.25), ((0.25, 0.32), 0.38)]
)
def test_measures_how_far_the_shadow_is(gap, distance, turned):
    image, hand = draw_finger((640, 360), gap)
    if turned:
        image, hand = cv2.rotate(image, cv2.ROTATE_180), np.array(SIZE) - 1 - hand
    found, depth = find_shadow(image, hand, 1)
    assert found == pytest.approx(distance, abs=0.01)
    assert depth > 80


def test_a_far_shadow_means_that_the_finger_is_in_the_air():
    assert is_in_the_air(*draw_finger((640, 360), FAR), 1)
    assert not is_in_the_air(*draw_finger((640, 360), CLOSE), 1)


@pytest.mark.parametrize("table", [TABLE, (25, 25, 25)], ids=["light table", "dark table"])
def test_does_not_decide_without_a_shadow(table):
    image, hand = draw_finger((640, 360), table=table)
    noise = np.random.default_rng(1).normal(0, 4, image.shape)
    image = np.clip(image + noise, 0, 255).astype(np.uint8)
    assert not is_in_the_air(image, hand, 1)
    # Nor at the edge of the picture, or when the points make no sense.
    assert not is_in_the_air(*draw_finger((640, 719), table=table), 1)
    assert not is_in_the_air(image, np.zeros((21, 2)), 1)


def tap(window, gap):
    """Let a finger fall onto a key at 30 FPS. Return whether it has played."""
    x, y = window.keyboard.page(*SIZE).to_image([(0.5, 0.8)])[0]
    for number in range(40):
        height = 40 * np.clip((25 - number) / 3, 0, 1)
        image, hand = draw_finger((x, y - height), gap)
        window.draw(image, [hand], [], number / 30)
    return bool(window.player.held)


def test_only_a_finger_that_meets_its_shadow_plays():
    assert tap(playing_window(), gap=CLOSE)
    assert tap(playing_window(), gap=None)
    assert not tap(playing_window(), gap=FAR)
    window = playing_window()
    window.on_key(ord("s"))
    assert tap(window, gap=FAR)
