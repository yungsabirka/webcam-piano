"""Finds out whether the microphone can hear a finger that taps the table."""

import wave
from collections.abc import Callable
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path
from time import sleep

import numpy as np
import sounddevice as sd

from webcam_piano.microphone import microphone_settings

QUIET, LISTEN = 1.5, 6.0  # seconds before the taps and for them
TAPS = 5
NOTES = (60, 64, 67, 72, 62)
STEP, PIECE = 0.005, 0.01  # seconds between the pieces of sound to look at, and their length
BANDS = (100, 250, 500, 1000, 2000, 4000, 8000)  # borders in Hz
LOUDEST = 3  # as many bands count, because a tap can be dull or sharp
BEFORE = 0.3  # seconds whose usual loudness counts as background
LOUDER = 8.0  # dB above the background that make a tap
SHORT = 0.06  # seconds after which a tap is over, but not a piano note or a voice
FADED = 0.5  # the most that may be left of it then
APART = 0.12  # seconds between two taps


@dataclass(frozen=True)
class Round:
    name: str
    text: str
    is_plain: bool = True
    plays_notes: bool = False


ROUNDS = (
    Round("normal taps", f"Tap the table {TAPS} times with one finger, as you play"),
    Round("gentle taps", f"Tap the table {TAPS} times, as gently as you can"),
    Round("piano", "Do not touch the table. The app plays some notes", plays_notes=True),
    Round("filtered by Windows", f"Tap {TAPS} times again, as in the first round", is_plain=False),
)


def loudness(sound: np.ndarray, rate: int) -> np.ndarray:
    """The loudness of each short piece in dB, with one column for each band."""
    step, length = round(STEP * rate), round(PIECE * rate)
    pieces = np.lib.stride_tricks.sliding_window_view(sound.astype(float), length)[::step]
    powers = np.abs(np.fft.rfft(pieces * np.hanning(length), axis=1)) ** 2 / length
    pitches = np.fft.rfftfreq(length, 1 / rate)
    columns = [
        powers[:, (pitches >= low) & (pitches < high)].mean(axis=1) for low, high in pairwise(BANDS)
    ]
    return 10 * np.log10(np.stack(columns, axis=1) + 0.1)  # digital silence is not endless


def find_taps(sound: np.ndarray, rate: int) -> list[tuple[float, float]]:
    """Return the time of each short, sudden noise and its dB above the background."""

    def rise(levels: np.ndarray) -> np.ndarray:
        return np.sort(levels - background, axis=-1)[..., -LOUDEST:].mean(axis=-1)

    levels = loudness(sound, rate)
    before, short, apart = (round(seconds / STEP) for seconds in (BEFORE, SHORT, APART))
    taps, number = [], before
    while number < len(levels) - short:
        background = np.median(levels[number - before : number], axis=0)
        rises = rise(levels[number : number + short])
        if rises[0] < LOUDER:
            number += 1
            continue
        top = rises[: short // 3].max()
        if rises[short // 2 :].mean() <= FADED * top:
            taps.append((number * STEP, float(top)))
        number += apart
    return taps


def record(seconds: float, is_plain: bool, during: Callable[[], None]) -> tuple[np.ndarray, int]:
    """Record one channel while `during` runs."""
    settings = microphone_settings(is_plain)
    rate = settings["samplerate"]
    sound = sd.rec(int(seconds * rate), dtype="int16", **settings)
    during()
    sd.wait()
    return sound[:, 0], rate


def run_test(folder: Path, synth=None) -> bool:
    """Print what the microphone hears and save the sound. Return whether it hears taps."""
    folder.mkdir(parents=True)
    results = []
    for number, step in enumerate(ROUNDS, start=1):
        if step.plays_notes and synth is None:
            continue
        print(f"\n{number}. {step.text}.")
        print("   Wait...", flush=True)

        def during(step=step):
            sleep(QUIET)
            print("   Now!", flush=True)
            if step.plays_notes:
                for note in NOTES:
                    synth.press(note)
                    sleep(0.7)
                    synth.release(note)

        sound, rate = record(QUIET + LISTEN, step.is_plain, during)
        name = step.name.replace(" ", "-")
        with wave.open(str(folder / f"{name}.wav"), "wb") as file:
            file.setnchannels(1)
            file.setsampwidth(2)
            file.setframerate(rate)
            file.writeframes(sound.tobytes())
        results.append((step, find_taps(sound, rate), sound.any()))

    print(f"\n{'Round':<22}{'Taps heard':<14}Louder than the background")
    for step, taps, _ in results:
        heard = f"{len(taps)} of {0 if step.plays_notes else TAPS}"
        height = f"{np.median([height for _, height in taps]):.0f} dB" if taps else "-"
        print(f"{step.name:<22}{heard:<14}{height}")
    if not any(is_sound for *_, is_sound in results):
        print("The microphone heard nothing at all.")
    print(f"Saved the sound in {folder}")
    return len(results[0][1]) >= TAPS - 1
