"""Plays piano notes from recorded samples."""

import sys
import wave
from collections import deque
from importlib.resources import files

import numpy as np
import sounddevice as sd

from webcam_piano.keyboard import FIRST_NOTE, LAST_NOTE

# MIDI number of each recording. The notes in between are made by playing the nearest
# recording slightly faster or slower.
RECORDED_NOTES = (59, 63, 66, 69, 71, 72)
VOLUME = 0.4  # leaves room for several notes at once
RELEASE_SECONDS = 0.15


def load_notes(rate: int) -> dict[int, np.ndarray]:
    """Return the sound of every key as (frames, 2) arrays at the given sample rate."""
    recordings = {note: _read_recording(note) for note in RECORDED_NOTES}
    notes = {}
    for note in range(FIRST_NOTE, LAST_NOTE + 1):
        nearest = min(RECORDED_NOTES, key=lambda recorded: abs(recorded - note))
        sound, recorded_rate = recordings[nearest]
        step = 2 ** ((note - nearest) / 12) * recorded_rate / rate
        positions = np.arange(0, len(sound) - 1, step)
        source = np.arange(len(sound))
        channels = [np.interp(positions, source, channel) for channel in sound.T]
        notes[note] = np.stack(channels, axis=1).astype(np.float32)
    return notes


def _read_recording(note: int) -> tuple[np.ndarray, int]:
    with (files("webcam_piano") / "sounds" / f"{note}.wav").open("rb") as file:
        with wave.open(file) as recording:
            data = recording.readframes(recording.getnframes())
            rate = recording.getframerate()
    return np.frombuffer(data, "<i2").reshape(-1, 2) / 32768, rate


class _Voice:
    """One sounding note."""

    def __init__(self, note: int, sound: np.ndarray, release_frames: int):
        self.note = note
        self.released = False
        self._sound = sound
        self._position = 0
        self._release_frames = release_frames
        self._level = 1.0

    def add_to(self, output: np.ndarray) -> None:
        part = self._sound[self._position : self._position + len(output)]
        self._position += len(part)
        if self.released:
            steps = np.arange(1, len(part) + 1, dtype=np.float32) / self._release_frames
            levels = np.maximum(self._level - steps, 0)
            self._level = float(levels[-1]) if len(levels) else 0.0
            part = part * levels[:, None]
        output[: len(part)] += part

    @property
    def finished(self) -> bool:
        return self._position >= len(self._sound) or self._level <= 0


class Synth:
    """Mixes the sounding notes. `press` and `release` may be called from any thread."""

    def __init__(self, rate: int):
        self._notes = load_notes(rate)
        self._release_frames = int(RELEASE_SECONDS * rate)
        self._events: deque[tuple[str, int]] = deque()
        self._voices: list[_Voice] = []

    def press(self, note: int) -> None:
        self._events.append(("press", note))

    def release(self, note: int) -> None:
        self._events.append(("release", note))

    def render(self, frames: int) -> np.ndarray:
        """Return the next piece of sound as a (frames, 2) array."""
        while self._events:
            action, note = self._events.popleft()
            # Pressing a key again also ends its previous sound, as on a real piano.
            for voice in self._voices:
                if voice.note == note:
                    voice.released = True
            if action == "press":
                self._voices.append(_Voice(note, self._notes[note], self._release_frames))

        output = np.zeros((frames, 2), np.float32)
        for voice in self._voices:
            voice.add_to(output)
        self._voices = [voice for voice in self._voices if not voice.finished]
        # Bends very loud peaks instead of cutting them off, which would crackle.
        return np.tanh(output * VOLUME)


class Speaker:
    """Sends a synth's sound to the speakers. Use as a context manager."""

    def __init__(self):
        device, settings = windows_device("output")
        rate = int(sd.query_devices(device, "output")["default_samplerate"])
        self.synth = Synth(rate)
        self._stream = sd.OutputStream(
            samplerate=rate,
            device=device,
            channels=2,
            dtype="float32",
            latency="low",
            callback=self._fill,
            extra_settings=settings,
        )

    def __enter__(self) -> "Speaker":
        self._stream.start()
        return self

    def __exit__(self, *exc_info) -> None:
        self._stream.close()

    @property
    def delay_ms(self) -> float:
        """The delay that the sound system reports, in milliseconds."""
        return self._stream.latency * 1000

    def _fill(self, output, frames, time, status) -> None:
        output[:] = self.synth.render(frames)


def windows_device(kind: str):
    """Pick WASAPI on Windows, because the default there (MME) has a long delay.

    `kind` is "input" or "output". Returns the device and its settings for a stream.
    """
    if sys.platform == "win32":
        for system in sd.query_hostapis():
            device = system[f"default_{kind}_device"]
            if system["name"] == "Windows WASAPI" and device >= 0:
                return device, sd.WasapiSettings(auto_convert=True)
    return None, None
