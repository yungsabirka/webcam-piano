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
    parser.add_argument(
        "--camera-test", action="store_true", help="measure the camera's speed in several modes"
    )
    args = parser.parse_args(argv)
    if args.check:
        return check()
    if args.camera_test:
        return test_camera(args.camera)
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


def test_camera(index: int) -> int:
    from webcam_piano.camera import (
        CameraError,
        measure_frame_rate,
        open_capture,
        pixel_format_of,
    )

    print("Testing the camera, this takes about 20 seconds...")
    print("Asked for           Got                 Frames per second")
    worked = False
    for width, height in ((1280, 720), (640, 480)):
        for pixel_format in ("MJPG", "YUY2"):
            asked = f"{width}x{height} {pixel_format}"
            try:
                capture = open_capture(index, width, height, pixel_format)
                try:
                    rate = measure_frame_rate(capture)
                    got_height, got_width = capture.read()[1].shape[:2]
                    got = f"{got_width}x{got_height} {pixel_format_of(capture)}"
                finally:
                    capture.release()
            except CameraError as error:
                print(f"{asked:<20}{error}")
                continue
            print(f"{asked:<20}{got:<20}{rate:.1f}")
            worked = True
    return 0 if worked else 1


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
