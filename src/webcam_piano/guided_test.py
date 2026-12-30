"""Asks the player to do some things in order, so that a recording shows what works and what not."""

from dataclasses import dataclass

GET_READY = 3.0  # seconds to read what comes next


@dataclass(frozen=True)
class Step:
    name: str
    text: str
    seconds: float


STEPS = (
    Step("hover", "Hold your hands above the piano. Do not touch it", 8),
    Step("tap one key", "Tap one white key 10 times, slowly, with one index finger", 20),
    Step("tap gently", "Tap one white key 8 times, as gently as you can", 16),
    Step("tap all keys", "Tap each white key once, from one side to the other", 20),
    Step("tap each finger", "Tap twice with each finger, from the thumb to the little one", 24),
    Step("slide", "Press one key and slide your index finger along the others", 12),
    Step("rest", "Rest your fingers on the piano without playing", 8),
)
CREATE = "create the piano"
SHOW = "show the problems"
SHOW_TEXT = "Now show me the problems. Press Esc when you are done"


class GuidedTest:
    def __init__(self):
        self._number = -1  # creating the piano comes before the first step
        self._started: float | None = None
        self._elapsed = 0.0

    @property
    def step(self) -> str:
        if self._number < 0:
            return CREATE
        return STEPS[self._number].name if self._number < len(STEPS) else SHOW

    @property
    def is_running(self) -> bool:
        """Whether the step's time counts, and not the time to get ready before it."""
        return self._elapsed >= 0

    def update(self, time: float, is_playing: bool) -> str | None:
        """Return what to tell the player, or None while a piano has to be created or changed."""
        self._elapsed = 0.0
        if self._number < 0 and is_playing:
            self._go_on()
        if self._number >= len(STEPS):
            return SHOW_TEXT
        if not is_playing:
            self._started = None  # the step begins again afterwards
            return None
        if self._started is None:
            self._started = time
        step = STEPS[self._number]
        self._elapsed = time - self._started - GET_READY
        if self._elapsed >= step.seconds:
            self._go_on()
            return self.update(time, is_playing)
        if self._elapsed < 0:
            return f"Get ready: {step.text}"
        return f"{step.text} ({step.seconds - self._elapsed:.0f})"

    def skip(self) -> None:
        # Without a piano, only the last step is possible.
        if self._number < 0:
            self._number = len(STEPS)
        elif self._number < len(STEPS):
            self._go_on()

    def _go_on(self) -> None:
        self._number += 1
        self._started = None
