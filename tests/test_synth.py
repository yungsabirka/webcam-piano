import numpy as np
import pytest

from webcam_piano.keyboard import KEYS
from webcam_piano.synth import Synth

RATE = 48000


@pytest.fixture(scope="module")
def loaded():
    return Synth(RATE)


@pytest.fixture
def synth(loaded):
    loaded._voices.clear()
    return loaded


def loudness(sound):
    return float(np.sqrt(np.mean(sound**2)))


@pytest.mark.parametrize("key", KEYS, ids=lambda key: key.name)
def test_every_key_plays_its_pitch(synth, key):
    synth.press(key.note)
    sound = synth.render(RATE)[:, 0]
    spectrum = np.abs(np.fft.rfft(sound * np.hanning(RATE), 8 * RATE))
    frequencies = np.arange(len(spectrum)) / 8
    expected = 440 * 2 ** ((key.note - 69) / 12)
    # Looks one semitone to each side, so a neighboring note would be noticed.
    nearby = np.abs(12 * np.log2(np.maximum(frequencies, 1) / expected)) < 1.2
    found = frequencies[nearby][np.argmax(spectrum[nearby])]
    assert abs(1200 * np.log2(found / expected)) < 15  # hundredths of a semitone


def test_starts_at_once_and_stops_after_release(synth):
    assert loudness(synth.render(480)) == 0
    synth.press(60)
    assert loudness(synth.render(480)) > 0.01  # within 10 ms
    synth.render(4800)
    synth.release(60)
    synth.render(RATE // 4)
    assert loudness(synth.render(480)) == 0
    assert not synth._voices


def test_release_leaves_other_notes(synth):
    synth.press(60)
    synth.press(64)
    synth.render(4800)
    synth.release(60)
    synth.render(RATE // 4)
    assert [voice.note for voice in synth._voices] == [64]


def test_all_keys_at_once_stay_within_limits(synth):
    for key in KEYS:
        synth.press(key.note)
    assert np.abs(synth.render(RATE)).max() <= 1


def test_does_not_depend_on_how_the_sound_is_split(synth):
    synth.press(60)
    whole = synth.render(3000)
    synth._voices.clear()
    synth.press(60)
    pieces = np.concatenate([synth.render(size) for size in (1, 999, 2000)])
    np.testing.assert_array_equal(whole, pieces)


def test_releasing_a_silent_note_is_harmless(synth):
    synth.release(60)
    assert loudness(synth.render(100)) == 0
