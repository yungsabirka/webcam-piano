"""Saves what the microphone hears, to find out whether it can tell when a finger taps."""

import json
import wave
from pathlib import Path
from time import perf_counter

import sounddevice as sd

from webcam_piano.synth import windows_device

RAW = 1  # PortAudio's name for it is eStreamOptionRaw


def microphone_settings(is_plain: bool = True) -> dict:
    """The settings of a sounddevice stream for the usual microphone.

    With `is_plain`, Windows does not clean the sound for calls. Otherwise it takes taps on the
    table for noise and removes them, together with the piano from the loudspeaker.
    """
    device, settings = windows_device("input")
    if is_plain and settings is not None:
        # sounddevice has no option for this. A device that cannot do it ignores it.
        settings._streaminfo.streamOption = RAW
    microphone = sd.query_devices(device, "input")
    return {
        "device": device,
        "samplerate": int(microphone["default_samplerate"]),
        # Two of them may also tell on which side a tap was.
        "channels": min(microphone["max_input_channels"], 2),
        "extra_settings": settings,
    }


class SoundSaver:
    """Use as a context manager. Writes `path`, and beside it a JSON file with the start time.

    That time is from time.perf_counter(), like the camera's, so that sound and images can be
    compared.
    """

    def __init__(self, path: Path):
        settings = microphone_settings()
        self._path = path
        self._rate = settings["samplerate"]
        self._started: float | None = None
        self._gaps = 0
        self.is_silent = True  # which can mean that Windows does not allow it
        self._stream = sd.InputStream(
            dtype="int16",
            latency="high",  # being late does not matter here, but gaps do
            callback=self._save,
            **settings,
        )
        self._file = wave.open(str(path), "wb")
        self._file.setnchannels(settings["channels"])
        self._file.setsampwidth(2)
        self._file.setframerate(self._rate)

    def __enter__(self) -> "SoundSaver":
        self._stream.start()
        return self

    def __exit__(self, *exc_info) -> None:
        self._stream.close()
        self._file.close()
        details = {"started": self._started, "rate": self._rate, "gaps": self._gaps}
        self._path.with_suffix(".json").write_text(json.dumps(details), encoding="utf-8")

    def _save(self, sound, frames, time, status) -> None:
        if self._started is None:
            length = frames / self._rate
            delay = time.currentTime - time.inputBufferAdcTime
            # Some sound systems do not say when the sound was heard.
            self._started = perf_counter() - (delay if length <= delay < 1 else length)
        if sound.any():
            self.is_silent = False
        self._gaps += bool(status.input_overflow)
        self._file.writeframes(sound.tobytes())
