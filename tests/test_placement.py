import time

import cv2
import numpy as np
import pytest

from webcam_piano.hands import hand_mask
from webcam_piano.placement import TablePlacer
from webcam_piano.surface import _rays, find_surface, place_piano
from webcam_piano.viewer import Window
from webcam_piano.virtual_keyboard import VirtualKeyboard

SHAPE = (280, 504)


def scene(tilt=40.0, height=0.25, wall=0.9, noise=0.01, objects=()):
    """The distances that a webcam sees which looks down at a table by `tilt` degrees.

    Behind the table is a wall. `objects` are areas (top, bottom, left, right) from 0 to 1
    that stand 6 cm above the table.
    """
    rays = _rays(*SHAPE)
    angle = np.radians(tilt)
    down = rays @ (0, np.cos(angle), np.sin(angle))
    ahead = rays @ (0, -np.sin(angle), np.cos(angle))
    to_wall = np.where(ahead > 0.01, wall / np.maximum(ahead, 0.01), 10)

    def surface_at(level):
        return np.where(down > 0.01, level / np.maximum(down, 0.01), 10)

    depth = np.minimum(surface_at(height), to_wall)
    for top, bottom, left, right in objects:
        area = np.s_[
            int(top * SHAPE[0]) : int(bottom * SHAPE[0]),
            int(left * SHAPE[1]) : int(right * SHAPE[1]),
        ]
        depth[area] = np.minimum(surface_at(height - 0.06), to_wall)[area]
    return depth * np.random.default_rng(0).normal(1, noise, SHAPE)


@pytest.mark.parametrize("tilt", [25, 40, 60])
def test_finds_the_table(tilt):
    surface = find_surface(scene(tilt))
    angle = np.radians(tilt)
    assert surface.height == pytest.approx(0.25, rel=0.05)
    assert surface.normal @ (0, np.cos(angle), np.sin(angle)) > np.cos(np.radians(3))


def test_piano_lies_level_on_the_table_with_the_low_notes_on_the_players_left():
    corners = place_piano(find_surface(scene()))
    low_far, high_far, high_near, low_near = corners
    # The player sits at the top of the picture and sees it mirrored.
    assert low_far[0] > high_far[0] and low_near[0] > high_near[0]
    assert low_far[1] > low_near[1]
    assert low_far[1] == pytest.approx(high_far[1], abs=0.02)
    # What is farther away looks narrower.
    assert low_near[0] - high_near[0] < low_far[0] - high_far[0]
    assert low_far[0] - high_far[0] > 0.4


def test_piano_avoids_objects():
    mug = (0.45, 0.75, 0.4, 0.6)
    surface = find_surface(scene(objects=[mug]))
    corners = place_piano(surface)
    assert corners is not None
    area = np.zeros(SHAPE, np.uint8)
    cv2.fillConvexPoly(area, np.rint(corners * SHAPE[::-1]).astype(np.int32), 1)
    top, bottom, left, right = mug
    covered = area[int(0.48 * SHAPE[0]) : int(0.72 * SHAPE[0]), int(0.42 * 504) : int(0.58 * 504)]
    assert covered.mean() < 0.1


def test_finds_no_table_on_a_wall_or_in_a_messy_picture():
    assert find_surface(np.full(SHAPE, 0.8)) is None
    rough = np.random.default_rng(0).uniform(0.3, 2, SHAPE)
    assert find_surface(rough) is None
    assert find_surface(scene(), hidden=np.ones(SHAPE, bool)) is None


def wait_and_update(placer, now, times=1):
    for _ in range(times):
        now += 5
        placer.update(np.zeros((720, 1280, 3), np.uint8), [], now)
        placer.close()
        now += 5
        placer.update(np.zeros((720, 1280, 3), np.uint8), [], now)
        placer.close()
    return now


def test_piano_appears_with_the_table_and_goes_away_with_it():
    keyboard = VirtualKeyboard()
    seen = {"depth": np.full(SHAPE, 0.8)}
    placer = TablePlacer(keyboard, lambda image: seen["depth"])
    now = wait_and_update(placer, 0.0)
    assert not keyboard.is_placed

    seen["depth"] = scene()
    now = wait_and_update(placer, now)
    assert keyboard.is_placed
    place = keyboard.corners().copy()
    now = wait_and_update(placer, now, 3)
    np.testing.assert_array_equal(keyboard.corners(), place)

    seen["depth"] = np.full(SHAPE, 0.8)
    wait_and_update(placer, now, 3)
    assert not keyboard.is_placed


def test_a_piano_that_the_player_moved_stays_until_reset():
    keyboard = VirtualKeyboard()
    seen = {"depth": scene()}
    placer = TablePlacer(keyboard, lambda image: seen["depth"])
    now = wait_and_update(placer, 0.0)
    keyboard.resize(0.9)
    seen["depth"] = np.full(SHAPE, 0.8)
    now = wait_and_update(placer, now, 3)
    assert keyboard.is_placed
    keyboard.find_again()
    wait_and_update(placer, now)
    assert not keyboard.is_placed


def test_window_does_not_wait_for_the_network():
    def slow(image):
        time.sleep(0.3)
        return scene()

    window = Window(estimate_depth=slow)
    image = np.full((720, 1280, 3), 100, np.uint8)
    window.draw(image, [], [], time=1.0)
    started = time.perf_counter()
    window.draw(image, [], [], time=1.03)
    assert time.perf_counter() - started < 0.2
    assert not window.keyboard.is_placed
    window.close()
    window.draw(image, [], [], time=2.0)
    assert window.keyboard.is_placed
    window.close()


def make_hand(x, y, palm=100.0):
    """An open hand that reaches down in the picture from (x, y), its wrist."""
    hand = np.zeros((21, 2))
    hand[0] = (0, 0)
    hand[1:5] = [(-0.4, 0.3), (-0.7, 0.6), (-0.9, 0.9), (-1.0, 1.2)]
    for finger, offset in enumerate((-0.5, -0.17, 0.17, 0.5)):
        for joint in range(4):
            hand[5 + finger * 4 + joint] = (offset, 1.1 + 0.35 * joint)
    return hand * palm + (x, y)


def test_mask_covers_hand_and_arm_but_not_the_gaps():
    hand = make_hand(400, 300)
    mask = hand_mask((720, 1280), [hand])
    for x, y in hand.astype(int):
        assert mask[y, x] == 255
    assert mask[150, 400] == 255  # the forearm
    tip, next_tip = hand[8], hand[12]
    x, y = ((tip + next_tip) / 2).astype(int)
    assert mask[y, x] == 0
    assert mask[400, 900] == 0


@pytest.mark.parametrize("rotate", [False, True], ids=["normal", "turned around"])
def test_hand_is_shown_in_front_of_the_piano(rotate):
    skin = (120, 150, 210)
    window = Window(rotate)
    image = np.full((720, 1280, 3), 60, np.uint8)
    hand = make_hand(620, 230)
    if rotate:
        hand = (1280, 720) - hand
    image[hand_mask(image.shape[:2], [hand]) > 0] = skin
    bare = image.copy()
    window.draw(image, [hand], [])
    for x, y in hand[[7, 11, 15]].astype(int):
        assert np.abs(image[y, x].astype(int) - skin).max() <= 2
    x, y = ((hand[7] + hand[11]) / 2).astype(int)
    assert np.abs(image[y, x].astype(int) - bare[y, x]).max() > 50
