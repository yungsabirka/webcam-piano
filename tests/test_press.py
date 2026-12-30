"""Tests with simulated hands. They cannot show how well real hands are recognized."""

import numpy as np
import pytest

from webcam_piano.calibration import Page
from webcam_piano.player import Player
from webcam_piano.press import PressDetector, PressSettings
from webcam_piano.tracker import FINGERTIPS
from webcam_piano.viewer import Window

FRAME = 1 / 30
PALM = 120  # pixels, about 7 cm
PIXELS_PER_MM = 1.2  # for height above the table, which the webcam sees at an angle


def make_hand(palm_x, palm_y, height_mm, down=1):
    """A hand whose index finger points toward the laptop, height_mm above the table."""
    hand = np.tile([float(palm_x), float(palm_y)], (21, 1))
    hand[17] = (palm_x + PALM, palm_y)
    hand[8] = (palm_x, palm_y + down * (90 - height_mm * PIXELS_PER_MM))
    return hand


def tap(time, start, height=20, fall=0.08, hold=0.25, rise=0.1):
    """The fingertip's height during one tap that begins at `start`."""
    since = time - start
    if since < 0 or since > fall + hold + rise:
        return height
    if since < fall:
        return height * (1 - (since / fall) ** 2)
    if since < fall + hold:
        return 0
    return height * (since - fall - hold) / rise


def play(hands_at, seconds, noise=0.8, down=1, seed=0):
    """Return (time, kind) of every event."""
    random = np.random.default_rng(seed)
    detector = PressDetector()
    events = []
    for number in range(int(seconds / FRAME)):
        time = 10 + number * FRAME
        hands = [hand + random.normal(0, noise, hand.shape) for hand in hands_at(time - 10)]
        events += [(time - 10, event.kind) for event in detector.update(hands, time, down)]
    return events


@pytest.mark.parametrize("down", [1, -1], ids=["normal", "turned around"])
@pytest.mark.parametrize("fall", [0.06, 0.1, 0.14])
def test_plays_at_least_18_of_20_taps(fall, down):
    # Taps start at different moments between two images.
    starts = [0.5 + i * 0.71 for i in range(20)]

    def hands_at(time):
        height = min(tap(time, start, fall=fall) for start in starts)
        return [make_hand(400, 300, height, down)]

    events = play(hands_at, 16, down=down)
    presses = [time for time, kind in events if kind == "press"]
    lifts = [time for time, kind in events if kind == "lift"]
    hits = [start for start in starts if any(0 < t - start - fall / 2 < 0.2 for t in presses)]
    assert len(hits) >= 18
    assert len(presses) <= 21
    assert abs(len(lifts) - len(presses)) <= 1


def test_starts_the_note_soon_after_the_finger_lands():
    delays = []
    for i in range(30):
        start = 1 + i * 0.0037
        events = play(lambda t, s=start: [make_hand(400, 300, tap(t, s))], 1.4, seed=i)
        landed = start + 0.08
        delays += [time - landed for time, kind in events if kind == "press"]
    assert len(delays) >= 27
    assert np.median(delays) < 0.07


def test_hovering_for_30_seconds_plays_at_most_one_note():
    def hands_at(time):
        # Both hands wander over the keys while the fingers slowly move up and down. A whole hand
        # that drops quickly looks like a tap, so they stay at about the same height.
        x = 400 + 150 * np.sin(time * 1.3)
        y = 300 + 15 * np.sin(time * 2.1)
        height = 18 + 6 * np.sin(time * 4)
        return [make_hand(x, y, height), make_hand(x + 400, y, height)]

    assert sum(kind == "press" for _, kind in play(hands_at, 30)) <= 1


@pytest.mark.parametrize("fall, plays", [(0.08, True), (0.25, False)])
def test_a_small_fall_plays_only_when_it_is_quick(fall, plays):
    def hands_at(time):
        return [make_hand(400, 300, tap(time, 0.7, height=16, fall=fall))]  # 0.16 palm widths

    assert ("press" in [kind for _, kind in play(hands_at, 1.6)]) == plays


def test_a_tap_with_the_whole_hand():
    def hands_at(time):
        fallen = 20 - min(tap(time, 0.6 + i, height=20, fall=0.3) for i in range(5))
        return [make_hand(400, 300 + 2 * fallen, 20)]

    presses = [time for time, kind in play(hands_at, 5.5) if kind == "press"]
    assert len(presses) == 5


def test_a_hand_that_comes_into_the_picture_does_not_play():
    def hands_at(time):
        return [make_hand(400, 300 + min(time * 900, 150), 20)] if time > 0.05 else []

    assert play(hands_at, 1) == []


def test_a_hand_that_disappears_lets_go():
    def hands_at(time):
        return [make_hand(400, 300, tap(time, 0.5, hold=9))] if time < 1 else []

    assert [kind for _, kind in play(hands_at, 2, noise=0)] == ["press", "lift"]


def test_a_finger_that_rises_slowly_ends_its_note():
    def hands_at(time):
        since = time - 0.8
        return [make_hand(400, 300, tap(time, 0.5) if since < 0 else 10 * since)]

    assert [kind for _, kind in play(hands_at, 4, noise=0)] == ["press", "lift"]


def test_keeps_hands_apart_when_their_order_changes():
    def hands_at(time):
        hands = [make_hand(300, 300, tap(time, 0.5)), make_hand(800, 300, 20)]
        return hands if int(time / FRAME) % 2 else hands[::-1]

    assert [kind for _, kind in play(hands_at, 1.5, noise=0)] == ["press", "lift"]


class FakeSynth:
    def __init__(self):
        self.calls = []

    def press(self, note):
        self.calls.append(("press", note))

    def release(self, note):
        self.calls.append(("release", note))


# A keyboard as the webcam sees it: low notes on the right, black keys at the bottom.
PAGE = Page([(0, 0), (1, 0), (1, 1), (0, 1)], [(1000, 500), (200, 500), (200, 300), (1000, 300)])


def play_notes(hands_at, seconds, page=PAGE, all_fingers=False):
    synth = FakeSynth()
    player = Player(synth)
    if all_fingers:
        player.switch_fingers()
    for number in range(int(seconds / FRAME)):
        time = number * FRAME
        player.update(page, hands_at(time), 5 + time, 1)
    return player, synth.calls


def test_plays_the_key_under_the_finger():
    # x 950 is on the lowest white key, and y 330 is on its near part.
    _, calls = play_notes(lambda t: [make_hand(950, 240, tap(t, 0.7))], 2)
    assert calls == [("press", 60), ("release", 60)]


def test_stays_silent_beside_the_keyboard():
    assert play_notes(lambda t: [make_hand(100, 240, tap(t, 0.7))], 2)[1] == []
    assert play_notes(lambda t: [make_hand(950, 240, tap(t, 0.7))], 2, page=None)[1] == []


def test_stop_ends_held_notes():
    player, calls = play_notes(lambda t: [make_hand(950, 240, tap(t, 0.7, hold=9))], 1.5)
    assert [key.name for key in player.held] == ["C4"]
    player.stop()
    assert calls[-1] == ("release", 60)
    assert not player.held


def test_a_key_held_by_both_hands_sounds_until_both_lift():
    def hands_at(time):
        return [
            make_hand(985, 240, tap(time, 0.7, hold=0.3)),
            make_hand(915, 240, tap(time, 0.7, hold=0.8)),
        ]

    _, calls = play_notes(hands_at, 2)
    assert calls == [("press", 60), ("press", 60), ("release", 60)]


def spread_hand(palm_y, heights, palm_x=400, tips=(0.5, 0.2, 0.0, -0.2, -0.5)):
    """A hand with the fingertips beside each other, at these heights in mm."""
    hand = np.tile([float(palm_x), float(palm_y)], (21, 1))
    hand[5], hand[17] = (palm_x + PALM / 2, palm_y), (palm_x - PALM / 2, palm_y)
    for point, x, height in zip(FINGERTIPS, tips, heights, strict=True):
        hand[point] = (palm_x + 2 * x * PALM, palm_y + 90 - height * PIXELS_PER_MM)
    return hand


def pressed_fingers(hands_at, seconds, all_fingers=True):
    detector = PressDetector(PressSettings(all_fingers=all_fingers))
    fingers = []
    for number in range(int(seconds / FRAME)):
        for event in detector.update(hands_at(number * FRAME), 5 + number * FRAME):
            if event.kind == "press":
                fingers.append(detector._hands[0].fingers.index(event.finger))
    return fingers


@pytest.mark.parametrize("number", range(5))
def test_every_finger_can_play(number):
    def hands_at(time):
        heights = [40.0] * 5
        heights[number] = tap(time, 0.7, height=40)
        return [spread_hand(200, heights)]

    assert pressed_fingers(hands_at, 1.5) == [number]
    assert pressed_fingers(hands_at, 1.5, all_fingers=False) == [1] * (number == 1)


def test_only_the_leading_finger_plays_when_the_whole_hand_falls():
    def hands_at(time):
        height = tap(time, 0.7, fall=0.2)
        # The index finger stretches a little while the hand comes down.
        heights = [20, 10 + height / 2, 20, 20, 20]
        return [spread_hand(200 + 3 * (20 - height), heights)]

    assert pressed_fingers(hands_at, 1.5) == [1]


def test_a_jump_of_the_tracking_does_not_play():
    def hands_at(time):
        return [make_hand(400, 300 + (110 if time > 0.8 else 0), 20)]

    assert play(hands_at, 1.5, noise=0) == []


@pytest.mark.parametrize("index_taps", [True, False])
def test_a_finger_that_is_taken_for_its_neighbour_does_not_play(index_taps):
    def hands_at(time):
        index = tap(time, 0.7, height=30, fall=0.12) if index_taps else 30
        hand = spread_hand(200, [60, index, 60, 0, 70], tips=(0.5, 0.2, 0.0, -0.2, -0.3))
        if time > 0.75:
            hand[FINGERTIPS[4]] = hand[FINGERTIPS[3]]  # the little finger's point hops
        return [hand]

    # And it does not keep the index finger from playing.
    assert pressed_fingers(hands_at, 1.5) == [1] * index_taps


def test_f_switches_between_the_index_fingers_and_all():
    window = Window()
    assert not window.player.all_fingers
    window.on_key(ord("f"))
    assert window.player.all_fingers
    window.on_key(ord("f"))
    assert not window.player.all_fingers


def test_sliding_plays_the_next_keys():
    def hands_at(time):
        x = 950 - np.clip(time - 1, 0, 1) * 200  # two keys further
        return [make_hand(x, 240, tap(time, 0.7, hold=2))]

    _, calls = play_notes(hands_at, 3.5)
    assert calls == [
        ("press", 60),
        ("release", 60),
        ("press", 62),
        ("release", 62),
        ("press", 64),
        ("release", 64),
    ]


def test_a_finger_that_trembles_at_an_edge_keeps_its_key():
    def hands_at(time):
        x = 902 + (5 if int(time / FRAME / 3) % 2 else -5)  # the edge is at 900
        return [make_hand(x, 240, tap(time, 0.7, hold=2))]

    _, calls = play_notes(hands_at, 3.5)
    assert len(calls) == 2


def test_the_index_finger_plays_when_the_middle_one_falls_just_a_little_farther():
    def hands_at(time):
        height = tap(time, 0.7, fall=0.2)
        heights = [20, 12 + height * 0.4, 10 + height / 2, 20, 20]
        return [spread_hand(200 + 3 * (20 - height), heights)]

    assert pressed_fingers(hands_at, 1.5) == [1]


def test_a_resting_middle_finger_does_not_slide():
    def hands_at(time):
        x = 950 - np.clip(time - 1, 0, 1) * 200
        heights = [40, 40, tap(time, 0.7, height=40, hold=2), 40, 40]
        return [spread_hand(240, heights, palm_x=x)]

    _, calls = play_notes(hands_at, 3.5, all_fingers=True)
    assert calls == [("press", 60), ("release", 60)]


def test_sliding_back_and_up_a_little_does_not_end_the_slide():
    def hands_at(time):
        way = np.interp(time, [1, 2, 3], [0, 1, 0])
        return [make_hand(950 - 300 * way, 240 + 25 * way, tap(time, 0.7, hold=2.6))]

    _, calls = play_notes(hands_at, 4)
    assert [note for kind, note in calls if kind == "press"] == [60, 62, 64, 65, 64, 62, 60]


def test_turning_around_does_not_end_the_slide():
    def hands_at(time):
        x = np.interp(time, [1, 1.3, 1.5], [0, 55, 5])
        rise = np.interp(time, [1, 1.5], [0, 16])
        return [make_hand(400 + x, 300 - rise, tap(time, 0.5, hold=9))]

    assert [kind for _, kind in play(hands_at, 3, noise=0)] == ["press"]
