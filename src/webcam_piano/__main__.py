"""Command line entry point."""

import argparse
import platform
import sys
from contextlib import nullcontext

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
        "--rotate", action="store_true", help="start with the picture turned upside down"
    )
    parser.add_argument(
        "--camera-test", action="store_true", help="measure the camera's speed in several modes"
    )
    args = parser.parse_args(argv)
    if args.check:
        return check()
    if args.camera_test:
        return test_camera(args.camera)
    return show_camera(args.camera, rotate=args.rotate)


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
        BACKENDS,
        CameraError,
        measure_frame_rate,
        open_capture,
        pixel_format_of,
        short_exposure,
    )

    modes = [
        (1280, 720, "MJPG", False),
        (1280, 720, "MJPG", True),
        (640, 480, "YUY2", False),
    ]
    row = "{:<17}{:<15}{:<11}{:<15}{:<6}{}"
    print("Testing the camera, this can take a minute...")
    print(row.format("Windows system", "Asked for", "Exposure", "Got", "FPS", "Brightness (0-255)"))
    worked = False
    for backend in BACKENDS:
        for width, height, pixel_format, short in modes:
            asked = f"{width}x{height} {pixel_format}"
            exposure = "short" if short else "automatic"
            try:
                capture = open_capture(index, width, height, pixel_format, backend)
                try:
                    with short_exposure(capture) if short else nullcontext():
                        rate = measure_frame_rate(capture)
                        ok, image = capture.read()
                        if not ok:
                            raise CameraError("The camera stopped sending images.")
                    got = f"{image.shape[1]}x{image.shape[0]} {pixel_format_of(capture)}"
                finally:
                    capture.release()
            except CameraError as error:
                print(f"{backend:<17}{asked:<15}{exposure:<11}{error}")
                continue
            brightness = f"{image.mean():.0f}"
            print(row.format(backend, asked, exposure, got, f"{rate:.1f}", brightness))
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
