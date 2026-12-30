"""Turns finger presses and slides on the keyboard into notes."""

from functools import partial

import numpy as np

from webcam_piano.calibration import Page
from webcam_piano.keyboard import Key, key_near
from webcam_piano.press import Finger, PressDetector, PressSettings
from webcam_piano.shadow import is_in_the_air


class Player:
    def __init__(self, synth=None):
        """`synth` needs press(note) and release(note). Without one, playing stays silent."""
        self._synth = synth
        self.all_fingers = False  # or only the index fingers
        self._detector = self._new_detector()
        self._held: dict[Finger, Key] = {}
        self._next: dict[Finger, Key] = {}  # keys that fingers have just reached

    @property
    def held(self) -> set[Key]:
        return set(self._held.values())

    def update(
        self,
        page: Page | None,
        hands: list[np.ndarray],
        time: float,
        down: int,
        image: np.ndarray | None = None,
    ) -> None:
        """With `image`, a finger does not play while its shadow shows that it is in the air."""
        check = None if image is None or page is None else partial(is_in_the_air, image)
        for event in self._detector.update(hands, time, down, check):
            if event.kind == "lift":
                self._let_go(event.finger)
            elif page is not None and (key := self._key_under(event.finger, page)):
                self._play(event.finger, key)
        if page is not None:
            self._slide(page)

    def _slide(self, page: Page) -> None:
        """End the note of a finger that has left its key. An index finger then plays the next."""
        for finger, key in list(self._held.items()):
            now = self._key_under(finger, page, key)
            if now == key or now is None:
                self._next.pop(finger, None)
            elif self._next.get(finger) != now:
                self._next[finger] = now  # it counts if the next image shows the same
            else:
                self._let_go(finger)
                if finger.is_sliding:
                    self._play(finger, now)

    def _key_under(self, finger: Finger, page: Page, held: Key | None = None) -> Key | None:
        x, y = page.to_keyboard([finger.tip])[0].tolist()
        return key_near(x, y, held)

    def _play(self, finger: Finger, key: Key) -> None:
        self._held[finger] = key
        if self._synth:
            self._synth.press(key.note)

    def stop(self) -> None:
        """End all notes and forget the hands."""
        for finger in list(self._held):
            self._let_go(finger)
        self._detector = self._new_detector()

    def switch_fingers(self) -> None:
        """Change between the index fingers and all fingers."""
        self.all_fingers = not self.all_fingers
        self.stop()

    def _new_detector(self) -> PressDetector:
        return PressDetector(PressSettings(all_fingers=self.all_fingers))

    def _let_go(self, finger: Finger) -> None:
        key = self._held.pop(finger, None)
        self._next.pop(finger, None)
        # The other hand may still hold the same key.
        if key and key not in self._held.values() and self._synth:
            self._synth.release(key.note)
