"""Turns finger presses on the keyboard into notes."""

import numpy as np

from webcam_piano.calibration import Page
from webcam_piano.keyboard import Key, key_at
from webcam_piano.press import Finger, PressDetector


class Player:
    def __init__(self, synth=None):
        """`synth` needs press(note) and release(note). Without one, playing stays silent."""
        self._synth = synth
        self._detector = PressDetector()
        self._held: dict[Finger, Key] = {}

    @property
    def held(self) -> set[Key]:
        return set(self._held.values())

    def update(self, page: Page | None, hands: list[np.ndarray], time: float, down: int) -> None:
        for event in self._detector.update(hands, time, down):
            if event.kind == "lift":
                self._let_go(event.finger)
            elif page is not None:
                x, y = page.to_keyboard([event.fingertip])[0].tolist()
                if key := key_at(x, y):
                    self._held[event.finger] = key
                    if self._synth:
                        self._synth.press(key.note)

    def stop(self) -> None:
        """End all notes and forget the hands."""
        for finger in list(self._held):
            self._let_go(finger)
        self._detector = PressDetector()

    def _let_go(self, finger: Finger) -> None:
        key = self._held.pop(finger, None)
        # The other hand may still hold the same key.
        if key and key not in self._held.values() and self._synth:
            self._synth.release(key.note)
