import json
import wave
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import pytest
import sounddevice as sd

from webcam_piano.__main__ import open_microphone
from webcam_piano.microphone import SoundSaver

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
