"""Command line entry point."""

import argparse
import platform
import sys

from webcam_piano import __version__
from webcam_piano.environment import check_libraries


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="webcam-piano",
        description="Play a printed piano keyboard on a table, tracked by a laptop webcam.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument(
        "--check", action="store_true", help="only check that everything is installed"
    )
    parser.add_argument(
        "--camera", type=int, default=0, metavar="N", help="camera number (default: 0)"
    )
    parser.add_argument(
        "--no-rotate", action="store_true", help="show the picture as the camera sees it"
    )
    args = parser.parse_args(argv)
    if args.check:
        return check()
    return show_camera(args.camera, rotate=not args.no_rotate)


def check() -> int:
    print(f"webcam-piano {__version__} on Python {platform.python_version()}, {platform.system()}")
    statuses = check_libraries()
    for status in statuses:
        print(f"  {status.name}: {status.version if status.ok else f'FAILED ({status.error})'}")

    if not all(status.ok for status in statuses):
        print("Some libraries could not be loaded. See the readme for help.")
        return 1
    print("Everything is installed.")
    return 0


def show_camera(index: int, rotate: bool) -> int:
    # Imported here so that --check can still report a library that fails to load.
    from webcam_piano import viewer
    from webcam_piano.camera import Camera, CameraError, open_capture
    from webcam_piano.model import load_model
    from webcam_piano.tracker import HandTracker

    try:
        model = load_model()
        with Camera(open_capture(index)) as camera, HandTracker(model) as tracker:
            viewer.run(camera, tracker, rotate=rotate)
    except (CameraError, OSError) as error:
        print(error, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
