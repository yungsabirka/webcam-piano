"""Downloads the neural networks once and keeps a copy on this computer."""

import hashlib
import os
import urllib.request
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Model:
    name: str
    file: str
    url: str
    sha256: str
    megabytes: int


HANDS = Model(
    "hand tracking",
    "hand_landmarker.task",
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task",
    "fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1",
    8,
)
# Depth Anything V2 Small for indoor pictures, under the Apache 2.0 license.
DEPTH = Model(
    "table finding",
    "depth_anything_v2_vits_indoor_dynamic.onnx",
    "https://github.com/fabio-sim/Depth-Anything-ONNX/releases/download/v2.0.0/"
    "depth_anything_v2_vits_indoor_dynamic.onnx",
    "2e25a3f332b34d885a1b3059cab471f7916a36099325810821b2d6e0471f74ad",
    99,
)


def default_path(model: Model = HANDS) -> Path:
    base = os.environ.get("LOCALAPPDATA") or Path.home() / ".cache"
    return Path(base) / "webcam-piano" / model.file


def load_model(path: Path | None = None, model: Model = HANDS) -> bytes:
    """Return the model file's contents, downloading it if there is no good copy yet."""
    path = path or default_path(model)
    if path.exists():
        data = path.read_bytes()
        if _is_expected(data, model):
            return data

    print(f"Downloading the {model.name} model ({model.megabytes} MB)...")
    with urllib.request.urlopen(model.url, timeout=30) as response:
        data = response.read()
    if not _is_expected(data, model):
        raise OSError(f"The downloaded {model.name} model is damaged. Please try again.")

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return data


def _is_expected(data: bytes, model: Model) -> bool:
    return hashlib.sha256(data).hexdigest() == model.sha256
