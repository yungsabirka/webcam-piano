"""Command line entry point."""

import argparse
import platform

from webcam_piano import __version__
from webcam_piano.environment import check_libraries


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="webcam-piano",
        description="Play a printed piano keyboard on a table, tracked by a laptop webcam.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.parse_args(argv)

    print(f"webcam-piano {__version__} on Python {platform.python_version()}, {platform.system()}")
    statuses = check_libraries()
    for status in statuses:
        print(f"  {status.name}: {status.version if status.ok else f'FAILED ({status.error})'}")

    if not all(status.ok for status in statuses):
        print("Some libraries could not be loaded. See the readme for help.")
        return 1
    print("Everything is installed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
