"""Downloads the hand tracking model once and keeps a copy on this computer."""

import hashlib
import os
import urllib.request
from pathlib import Path

URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)
SHA256 = "fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1"


def default_path() -> Path:
    base = os.environ.get("LOCALAPPDATA") or Path.home() / ".cache"
    return Path(base) / "webcam-piano" / "hand_landmarker.task"


def load_model(path: Path | None = None) -> bytes:
    """Return the model file's contents, downloading it if there is no good copy yet."""
    path = path or default_path()
    if path.exists():
        data = path.read_bytes()
        if _is_expected(data):
            return data

    print("Downloading the hand tracking model (8 MB)...")
    with urllib.request.urlopen(URL, timeout=30) as response:
        data = response.read()
    if not _is_expected(data):
        raise OSError("The downloaded hand tracking model is damaged. Please try again.")

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return data


def _is_expected(data: bytes) -> bool:
    return hashlib.sha256(data).hexdigest() == SHA256
