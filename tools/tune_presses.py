"""Compares press settings on recorded tests.

    python tools/tune_presses.py recordings/<test> [recordings/<test> ...]

Each folder needs hands.jsonl and taps.json, which holds the real taps of each step:
{"tap one key": [{"time": 50.3, "finger": "index"}, ...], ...}. A plain time instead of an object
means an index finger. Steps that are missing are not judged, except "hover" and "rest", which
should have no press at all.
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import product
from pathlib import Path

import numpy as np

from webcam_piano.hands import drop_duplicates
from webcam_piano.press import PressDetector, PressSettings
from webcam_piano.tracker import FINGERTIPS

GRID = {
    "fall": (0.15, 0.19),
    "longest_fall": (1.0, 1.4),
    "tap_time": (0.2, 0.35, 0.6),
    "speed": (1.0, 1.2),
    "stop": (0.5, 0.7),
    "steep": (0.7, 1.0, 1.4),
    "index_bonus": (0.0, 0.1),
    "apart": (0.2, 0.3),
}
FINGERS = ("thumb", "index", "middle", "ring", "little")
QUIET_STEPS = ("hover", "rest")
EARLY, LATE = 0.25, 0.3  # how far a press may be from the tap


def load(folder: Path) -> tuple[list[tuple[float, list[np.ndarray], str]], dict]:
    """Return the time, hands and step of each image, and the taps.

    The step is empty while it does not count.
    """
    frames, step, running = [], "", False
    with (folder / "hands.jsonl").open(encoding="utf-8") as file:
        next(file)
        for line in map(json.loads, file):
            step, running = line.get("step", step), line.get("running", running)
            hands = drop_duplicates([np.array(hand) for hand in line["hands"]])
            frames.append((line["time"], hands, step if running else ""))
    taps = json.loads((folder / "taps.json").read_text(encoding="utf-8"))
    for step, items in taps.items():
        taps[step] = [
            (item["time"], item["finger"]) if isinstance(item, dict) else (item, "index")
            for item in items
        ]
    return frames, taps


def presses(frames, settings: PressSettings) -> list[tuple[float, str, str]]:
    """Return the time, step and finger of each press."""
    detector = PressDetector(settings)
    found = []
    for time, hands, step in frames:
        for event in detector.update(hands, time):
            if event.kind == "press":
                number = next(
                    number
                    for hand in hands
                    for number, tip in enumerate(FINGERTIPS)
                    if np.array_equal(hand[tip], event.finger.tip)
                )
                found.append((time, step, FINGERS[number]))
    return found


def score(found, taps) -> dict:
    result = {"hits": 0, "right": 0, "extra": 0, "delays": []}
    for step, items in taps.items():
        left = {time: finger for time, name, finger in found if name == step}
        for tap, finger in items:
            near = [time for time in left if -EARLY <= time - tap <= LATE]
            if near:
                best = min(near, key=lambda time: abs(time - tap))
                result["hits"] += 1
                result["right"] += left.pop(best) == finger
                result["delays"].append(best - tap)
        result["extra"] += len(left)
    result["quiet"] = sum(step in QUIET_STEPS for _, step, _ in found)
    return result


def judge(recordings, values) -> list[dict]:
    settings = PressSettings(**dict(zip(GRID, values, strict=True)))
    return [score(presses(frames, settings), taps) for frames, taps in recordings]


def loss(results: list[dict]) -> float:
    return sum(r["extra"] + 2 * r["quiet"] - r["hits"] - r["right"] for r in results)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("recordings", type=Path, nargs="+")
    parser.add_argument("--top", type=int, default=20)
    args = parser.parse_args()
    recordings = [load(folder) for folder in args.recordings]
    for folder, (_, taps) in zip(args.recordings, recordings, strict=True):
        print(f"{folder.name}: {sum(map(len, taps.values()))} taps")
    print("hits, those by the right finger, extra presses, presses while quiet, median delay in ms")
    print(" ".join(GRID))

    default = [getattr(PressSettings(), name) for name in GRID]
    choices = list(product(*GRID.values()))
    with ProcessPoolExecutor() as pool:
        results = list(pool.map(partial(judge, recordings), choices, chunksize=8))
    rows = sorted(zip(results, choices, strict=True), key=lambda row: loss(row[0]))
    for result, values in [(judge(recordings, default), default), *rows[: args.top]]:
        cells = [
            "{hits:3}{right:4}{extra:4}{quiet:3}".format(**r)
            + f"{1000 * np.median(r['delays']) if r['delays'] else np.nan:5.0f}"
            for r in result
        ]
        settings = " ".join(
            f"{value:{len(name)}}" for name, value in zip(GRID, values, strict=True)
        )
        print(" | ".join([*cells, f"{loss(result):5.0f}", settings]))


if __name__ == "__main__":
    main()
