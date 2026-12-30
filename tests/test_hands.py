import numpy as np

from webcam_piano.hands import drop_duplicates


def test_drops_a_hand_that_was_found_twice():
    hand = np.random.default_rng(0).uniform(0, 60, (21, 2))
    hand[5], hand[17], hand[9] = (0, 0), (100, 0), (40, 0)
    kept = drop_duplicates([hand, hand + 20, hand + 200])
    assert len(kept) == 2
    assert kept[0] is hand
