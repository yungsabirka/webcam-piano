import pytest

from webcam_piano.keyboard import KEYS, key_at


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
