import json
import wave
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import pytest
import sounddevice as sd

from webcam_piano import microphone_test
from webcam_piano.__main__ import open_microphone
from webcam_piano.microphone import RAW, SoundSaver, microphone_settings
from webcam_piano.microphone_test import NOTES, find_taps
from webcam_piano.synth import Synth

RATE = 48000


class FakeStream:
    """Hears three pieces of 10 ms on two channels as soon as it starts."""

    delay = 0.03

    def __init__(self, callback, **settings):
        assert (settings["samplerate"], settings["channels"]) == (RATE, 2)
        self._callback = callback

    def start(self):
        time = SimpleNamespace(currentTime=7.0, inputBufferAdcTime=7.0 - self.delay)
        for number in range(3):
            status = SimpleNamespace(input_overflow=number == 1)
            self._callback(np.full((480, 2), number, np.int16), 480, time, status)

    def close(self):
        pass


@pytest.fixture
def microphone(monkeypatch):
    monkeypatch.setattr(sd, "query_hostapis", lambda: [])
    device = {"default_samplerate": 48000.0, "max_input_channels": 4}
    monkeypatch.setattr(sd, "query_devices", lambda *args: device)
    monkeypatch.setattr(sd, "InputStream", FakeStream)


@pytest.mark.parametrize("delay, expected", [(0.03, 0.03), (0.0, 0.01), (7.0, 0.01)])
def test_saves_the_sound_and_when_it_started(tmp_path, monkeypatch, microphone, delay, expected):
    monkeypatch.setattr(FakeStream, "delay", delay)
    now = perf_counter()
    saver = SoundSaver(tmp_path / "sound.wav")
    assert saver.is_silent
    with saver:
        assert not saver.is_silent
    with wave.open(str(tmp_path / "sound.wav")) as file:
        assert (file.getframerate(), file.getnchannels()) == (RATE, 2)
        sound = np.frombuffer(file.readframes(file.getnframes()), "<i2")
    np.testing.assert_array_equal(sound, np.repeat([0, 1, 2], 960))
    details = json.loads((tmp_path / "sound.json").read_text())
    assert details["started"] == pytest.approx(now - expected, abs=0.05)
    assert (details["rate"], details["gaps"]) == (RATE, 1)


def test_records_without_sound_if_there_is_no_microphone(tmp_path, monkeypatch, microphone, capsys):
    def refuse(**settings):
        raise sd.PortAudioError("no permission")

    monkeypatch.setattr(sd, "InputStream", refuse)
    assert open_microphone(tmp_path / "sound.wav") is None
    assert "Recording without sound" in capsys.readouterr().err
    assert not (tmp_path / "sound.wav").exists()


def test_asks_windows_for_the_plain_sound(monkeypatch, microphone):
    monkeypatch.setattr(
        "webcam_piano.microphone.windows_device", lambda kind: (3, sd.WasapiSettings())
    )
    plain, filtered = microphone_settings(), microphone_settings(is_plain=False)
    assert plain["device"] == 3
    assert plain["extra_settings"]._streaminfo.streamOption == RAW
    assert filtered["extra_settings"]._streaminfo.streamOption == 0


def background(seconds):
    return np.random.default_rng(1).normal(0, 20, int(seconds * RATE))


def with_taps(sound, times, loudness):
    time = np.arange(RATE // 5) / RATE
    tap = loudness * np.exp(-time / 0.008) * np.sin(2 * np.pi * 900 * time)
    for start in times:
        sound[int(start * RATE) :][: len(tap)] += tap
    return sound.astype(np.int16)


def piano(volume):
    synth, parts = Synth(RATE), [np.zeros(RATE)]
    for note in NOTES:
        synth.press(note)
        parts.append(synth.render(int(0.7 * RATE))[:, 0] * volume)
        synth.release(note)
    return np.concatenate(parts)


@pytest.mark.parametrize("loudness", [300, 8000])
def test_finds_taps(loudness):
    times = [1.5, 2.1, 3.0, 3.3, 5.2]
    found = find_taps(with_taps(background(7), times, loudness), RATE)
    assert [time for time, _ in found] == pytest.approx(times, abs=0.01)


@pytest.mark.parametrize("volume", [500, 20000])
def test_piano_notes_are_no_taps(volume):
    notes = piano(volume)
    assert find_taps((notes + background(len(notes) / RATE)).astype(np.int16), RATE) == []


def test_silence_has_no_taps():
    assert find_taps(np.zeros(RATE, np.int16), RATE) == []
    assert find_taps(background(60).astype(np.int16), RATE) == []


def test_reports_what_the_microphone_hears(tmp_path, monkeypatch, capsys):
    sounds = iter(
        [
            with_taps(background(7), [2, 3, 4, 5, 6], 3000),
            with_taps(background(7), [2, 3], 400),
            piano(3000).astype(np.int16),
            background(7).astype(np.int16),
        ]
    )
    monkeypatch.setattr(microphone_test, "QUIET", 0)
    monkeypatch.setattr(microphone_test, "sleep", lambda seconds: None)
    monkeypatch.setattr(
        microphone_test,
        "record",
        lambda seconds, is_plain, during: (during(), next(sounds), RATE)[1:],
    )
    assert microphone_test.run_test(tmp_path / "test", Synth(RATE))
    text = capsys.readouterr().out
    assert [line.split("  ")[0] for line in text.splitlines() if " of " in line] == [
        "normal taps",
        "gentle taps",
        "piano",
        "filtered by Windows",
    ]
    assert "5 of 5" in text and "2 of 5" in text and "0 of 0" in text and "0 of 5" in text
    assert len(list((tmp_path / "test").glob("*.wav"))) == 4
