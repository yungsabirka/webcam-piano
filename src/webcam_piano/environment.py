"""Checks that the libraries the app depends on can be loaded."""

import importlib
from dataclasses import dataclass
from importlib.metadata import version

# Package name on PyPI -> name used to import it.
REQUIRED = {
    "mediapipe": "mediapipe",
    "opencv-contrib-python": "cv2",
    "numpy": "numpy",
    "onnxruntime": "onnxruntime",
    "sounddevice": "sounddevice",
}


@dataclass(frozen=True)
class LibraryStatus:
    name: str
    version: str | None = None
    error: str | None = None

    @property
    def ok(self) -> bool:
        return self.error is None


def check_library(name: str, module: str) -> LibraryStatus:
    # A missing system file raises OSError rather than ImportError, for example
    # when a DLL that the library needs is not installed.
    try:
        importlib.import_module(module)
        return LibraryStatus(name, version=version(name))
    except (ImportError, OSError) as error:
        return LibraryStatus(name, error=str(error))


def check_libraries() -> list[LibraryStatus]:
    return [check_library(name, module) for name, module in REQUIRED.items()]
