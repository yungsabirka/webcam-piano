"""Compares press settings on a recorded test.

    python tools/tune_presses.py recordings/<test>/hands.jsonl taps.json

taps.json holds the real taps of each step, in seconds: {"tap one key": [50.3, 50.9], ...}.
Steps that are missing from it, such as "hover" and "rest", should have no press at all.
"""

import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np

from webcam_piano.hands import drop_duplicates
from webcam_piano.press import PressDetector, PressSettings
from webcam_piano.tracker import FINGERTIPS

GRID = {
    "fall": (0.19, 0.23),
    "speed": (0.8, 1.2),
    "stop": (0.5,),
    "lift": (0.1, 0.14),
    "jump": (0.5, 0.8),
    "index_bonus": (0.05, 0.1, 0.2),
    "apart": (0.1, 0.15, 0.2, 0.3),
    "steep": (1.0, 1.4),
}
QUIET_STEPS = ("hover", "rest")
EARLY, LATE = 0.25, 0.25  # how far a press may be from the tap


def load(path: Path) -> list[tuple[float, list[np.ndarray], str]]:
    """Return the time, hands and step of each image. The step is empty while it does not count."""
    frames, step, running = [], "", False
    with path.open(encoding="utf-8") as file:
        next(file)
        for line in map(json.loads, file):
            step, running = line.get("step", step), line.get("running", running)
            hands = drop_duplicates([np.array(hand) for hand in line["hands"]])
            frames.append((line["time"], hands, step if running else ""))
    return frames


def presses(frames, settings: PressSettings) -> list[tuple[float, str, int]]:
    detector = PressDetector(settings)
    found = []
    for time, hands, step in frames:
        for event in detector.update(hands, time):
            if event.kind == "press":
                # Which finger it was, from 0 (thumb) to 4 (little finger).
                fingers = [
                    number
                    for hand in hands
                    for number, tip in enumerate(FINGERTIPS)
                    if np.array_equal(hand[tip], event.finger.tip)
                ]
                found.append((time, step, fingers[0]))
    return found


def score(found: list[tuple[float, str, int]], taps: dict[str, list[float]]) -> dict:
    result = {"hits": 0, "extra": 0, "quiet": 0, "index": 0, "delays": []}
    for step, times in taps.items():
        left = {time: finger for time, name, finger in found if name == step}
        for tap in times:
            near = [time for time in left if -EARLY <= time - tap <= LATE]
            if near:
                best = min(near, key=lambda time: abs(time - tap))
                result["index"] += left.pop(best) == 1
                result["hits"] += 1
                result["delays"].append(best - tap)
        result["extra"] += len(left)
    result["quiet"] = sum(step in QUIET_STEPS for _, step, _ in found)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("recording", type=Path)
    parser.add_argument("taps", type=Path)
    parser.add_argument("--top", type=int, default=20)
    args = parser.parse_args()
    frames = load(args.recording)
    taps = json.loads(args.taps.read_text(encoding="utf-8"))
    total = sum(map(len, taps.values()))

    results = []
    for values in product(*GRID.values()):
        settings = PressSettings(**dict(zip(GRID, values, strict=True)))
        results.append((score(presses(frames, settings), taps), values))
    current = PressSettings()
    results.sort(key=lambda item: item[0]["extra"] + 2 * item[0]["quiet"] - item[0]["hits"])

    print(f"{total} taps. Extra: other presses in those steps. Quiet: presses in {QUIET_STEPS}.")
    print("Index: hits by an index finger.")
    print("hits index extra quiet delay_ms  " + " ".join(GRID))
    rows = [(score(presses(frames, current), taps), [getattr(current, n) for n in GRID])]
    for result, values in rows + results[: args.top]:
        delay = 1000 * np.median(result["delays"]) if result["delays"] else float("nan")
        print(
            f"{result['hits']:4} {result['index']:5} {result['extra']:5} {result['quiet']:5} "
            f"{delay:8.0f}  "
            + " ".join(f"{value:{len(name)}}" for name, value in zip(GRID, values, strict=True))
        )


if __name__ == "__main__":
    main()
