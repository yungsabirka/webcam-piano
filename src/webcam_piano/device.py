"""Finds out whether hand tracking runs faster on the GPU or on the CPU.

The GPU is tried in a separate process first. A graphics driver problem can crash the
whole process instead of raising an error, and this way only the trial is lost.
"""

import subprocess
import sys
import tempfile
from dataclasses import dataclass
from time import perf_counter, sleep

import cv2
import numpy as np

from webcam_piano.model import load_model
from webcam_piano.tracker import HandTracker

TRIAL_TIMEOUT = 60  # seconds; the first GPU start can be slow
RESULT_PREFIX = "milliseconds per frame:"


@dataclass(frozen=True)
class Trial:
    device: str
    milliseconds: float | None = None
    error: str | None = None


def choose_device(model: bytes) -> str:
    """Return "gpu" if it works and is faster, otherwise "cpu"."""
    gpu = try_in_process("gpu")
    if gpu.milliseconds is None:
        return "cpu"
    return "gpu" if gpu.milliseconds < measure(model, "cpu") else "cpu"


def try_in_process(device: str, frames: int = 30, while_running=None) -> Trial:
    """Time `device` in a separate process. Calls `while_running` repeatedly until it ends."""
    command = [sys.executable, "-m", "webcam_piano.device", device, str(frames)]
    # A file rather than a pipe, because a full pipe would block the trial.
    with tempfile.TemporaryFile() as log:
        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
        deadline = perf_counter() + TRIAL_TIMEOUT
        while process.poll() is None:
            if perf_counter() > deadline:
                process.kill()
                process.wait()
                return Trial(device, error=f"no answer within {TRIAL_TIMEOUT} seconds")
            if while_running is not None:
                while_running()
            sleep(0.1)
        log.seek(0)
        output = log.read().decode(errors="replace")

    lines = output.strip().splitlines()
    for line in lines:
        if line.startswith(RESULT_PREFIX):
            return Trial(device, milliseconds=float(line.removeprefix(RESULT_PREFIX)))
    return Trial(device, error=lines[-1] if lines else f"stopped with code {process.returncode}")


def measure(model: bytes, device: str, frames: int = 30, warm_up: int = 10) -> float:
    """Return the typical time in milliseconds to find the hands in one image."""
    image = drawn_hand()
    times = []
    with HandTracker(model, device=device) as tracker:
        for number in range(warm_up + frames):
            started = perf_counter()
            hands = tracker.find_hands(image, number / 30)
            times.append(perf_counter() - started)
    if not hands:
        raise RuntimeError("The hand in the test image was not found.")
    return float(np.median(times[warm_up:])) * 1000


def drawn_hand() -> np.ndarray:
    """A simple drawing that the model accepts as a hand.

    Without a hand in the image, half of the model does not run and the time is too good.
    """
    image = np.full((720, 1280, 3), 60, np.uint8)
    skin, edge = (140, 170, 215), (95, 120, 165)
    cv2.rectangle(image, (595, 470), (685, 710), skin, cv2.FILLED)
    cv2.ellipse(image, (640, 410), (78, 98), 0, 0, 360, skin, cv2.FILLED)
    fingers = [
        ((583, 358), (547, 222), 30),
        ((619, 335), (607, 170), 33),
        ((658, 335), (664, 178), 33),
        ((692, 350), (715, 222), 28),
        ((580, 448), (482, 365), 36),
    ]
    for start, end, width in fingers:
        cv2.line(image, start, end, edge, width + 6, cv2.LINE_AA)
        cv2.line(image, start, end, skin, width, cv2.LINE_AA)
    cv2.ellipse(image, (640, 410), (72, 90), 0, 0, 360, skin, cv2.FILLED)
    return cv2.GaussianBlur(image, (5, 5), 0)


class NvidiaMonitor:
    """Asks the NVIDIA driver how busy the card is, to see which graphics chip does the work."""

    def __init__(self):
        self.name: str | None = None
        self.busiest = 0

    def sample(self) -> None:
        command = [
            "nvidia-smi",
            "--query-gpu=name,utilization.gpu",
            "--format=csv,noheader,nounits",
        ]
        try:
            result = subprocess.run(command, capture_output=True, text=True, timeout=10)
            name, busy = result.stdout.splitlines()[0].rsplit(",", 1)
            self.busiest = max(self.busiest, int(busy))
            self.name = name.strip()
        except (OSError, subprocess.TimeoutExpired, IndexError, ValueError):
            return  # No NVIDIA card or driver.


def main() -> None:
    device, frames = sys.argv[1], int(sys.argv[2])
    print(RESULT_PREFIX, measure(load_model(), device, frames), flush=True)


if __name__ == "__main__":
    main()
