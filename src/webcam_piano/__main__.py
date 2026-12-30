"""Command line entry point."""

import argparse
import platform
import sys
from contextlib import nullcontext
from datetime import datetime
from pathlib import Path

from webcam_piano import __version__
from webcam_piano.environment import check_libraries


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="webcam-piano",
        description="Play a virtual piano keyboard on a table, tracked by a laptop webcam.",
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
    parser.add_argument(
        "--device",
        choices=("auto", "gpu", "cpu"),
        default="auto",
        help="where hand tracking runs (default: auto, which picks the faster one)",
    )
    parser.add_argument(
        "--piano", action="store_true", help="play with the mouse and keyboard, without a camera"
    )
    parser.add_argument(
        "--paper", action="store_true", help="use the printed keyboard instead of the virtual one"
    )
    parser.add_argument(
        "--record",
        metavar="FILE",
        help="save the movements of the hands, as points and not as video",
    )
    parser.add_argument(
        "--record-test",
        action="store_true",
        help="ask for some movements and save a video of the window, to show what goes wrong",
    )
    parser.add_argument(
        "--microphone",
        action="store_true",
        help="with --record-test: also save the sound, to find out whether taps can be heard",
    )
    parser.add_argument(
        "--microphone-test",
        action="store_true",
        help="find out in half a minute whether the microphone hears taps on the table",
    )
    parser.add_argument(
        "--print-keyboard",
        nargs="?",
        const="keyboard.pdf",
        metavar="FILE",
        help="save the keyboard to print as a PDF (default: keyboard.pdf)",
    )
    parser.add_argument(
        "--device-test", action="store_true", help="compare hand tracking on the GPU and the CPU"
    )
    args = parser.parse_args(argv)
    if args.record_test and (args.paper or args.record):
        parser.error("--record-test cannot be combined with --paper or --record")
    if args.microphone and not args.record_test:
        parser.error("--microphone only works together with --record-test")
    if args.check:
        return check()
    if args.camera_test:
        return test_camera(args.camera)
    if args.microphone_test:
        return test_microphone()
    if args.piano:
        return show_piano()
    if args.print_keyboard:
        return save_keyboard(Path(args.print_keyboard))
    if args.device_test:
        return test_devices()
    return show_camera(
        args.camera,
        args.rotate,
        args.device,
        args.paper,
        args.record,
        args.record_test,
        args.microphone,
    )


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


def test_microphone() -> int:
    import sounddevice as sd

    from webcam_piano.microphone_test import run_test

    speaker = open_speaker()
    try:
        with speaker or nullcontext():
            hears_taps = run_test(new_folder("microphone_"), speaker.synth if speaker else None)
    except sd.PortAudioError as error:
        print(f"Could not use the microphone: {error}", file=sys.stderr)
        return 1
    return 0 if hears_taps else 1


def new_folder(prefix: str = "") -> Path:
    """The place for a recording that starts now."""
    name = prefix + datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    return Path("recordings", name).resolve()


def test_devices() -> int:
    from webcam_piano.device import NvidiaMonitor, try_in_process

    print("Testing hand tracking on the GPU and the CPU, this can take a minute...")
    monitor = NvidiaMonitor()
    monitor.sample()
    before = monitor.busiest
    # Enough frames for the driver to notice the load.
    gpu = try_in_process("gpu", frames=300, while_running=monitor.sample)
    cpu = try_in_process("cpu", frames=100)
    for trial in (gpu, cpu):
        if trial.milliseconds is None:
            print(f"  {trial.device.upper()}: does not work ({trial.error})")
        else:
            print(f"  {trial.device.upper()}: {trial.milliseconds:.1f} ms per frame")
    if monitor.name is None:
        print("  No NVIDIA card found.")
    else:
        print(f"  {monitor.name}: {before}% busy before, up to {monitor.busiest}% in the GPU test")
    return 0 if cpu.milliseconds is not None else 1


def show_piano() -> int:
    import sounddevice as sd

    from webcam_piano.piano_window import PianoWindow
    from webcam_piano.synth import Speaker

    try:
        with Speaker() as speaker:
            PianoWindow(speaker.synth, f"Sound delay: {speaker.delay_ms:.0f} ms").run()
    except sd.PortAudioError as error:
        print(f"Could not play sound: {error}", file=sys.stderr)
        return 1
    return 0


def save_keyboard(path: Path) -> int:
    from webcam_piano.paper import make_pdf

    try:
        path.write_bytes(make_pdf())
    except OSError as error:
        print(f"Could not save the keyboard: {error}", file=sys.stderr)
        return 1
    print(f"Saved {path.resolve()}")
    print("Print it on A4 paper at 100% (actual size).")
    return 0


def open_speaker():
    """Return a Speaker, or None if this computer has no sound output."""
    import sounddevice as sd

    from webcam_piano.synth import Speaker

    try:
        return Speaker()
    except sd.PortAudioError as error:
        print(f"Playing without sound: {error}", file=sys.stderr)
        return None


def open_microphone(path: Path):
    """Return a SoundSaver, or None if there is no microphone or Windows does not allow it."""
    import sounddevice as sd

    from webcam_piano.microphone import SoundSaver

    try:
        return SoundSaver(path)
    except sd.PortAudioError as error:
        print(f"Recording without sound: {error}", file=sys.stderr)
        return None


def show_camera(
    index: int,
    rotate: bool,
    device: str,
    use_paper: bool,
    record_to: str | None,
    record_test: bool = False,
    use_microphone: bool = False,
) -> int:
    # Imported here so that --check can still report a library that fails to load.
    from webcam_piano import viewer
    from webcam_piano.camera import Camera, CameraError, open_capture
    from webcam_piano.device import choose_device
    from webcam_piano.guided_test import GuidedTest
    from webcam_piano.model import load_model
    from webcam_piano.recording import Recorder
    from webcam_piano.tracker import HandTracker
    from webcam_piano.video import VideoSaver

    if record_to and Path(record_to).exists():
        print(f"{record_to} already exists. Choose another name.", file=sys.stderr)
        return 1
    try:
        model = load_model()
        if device == "auto":
            print("Checking whether the GPU is faster...")
            device = choose_device(model)
        print(f"Hand tracking runs on the {device.upper()}.")
        speaker = open_speaker()
        test = video = clean_video = sound = None
        if record_test:
            folder = new_folder()
            folder.mkdir(parents=True)
            record_to = folder / "hands.jsonl"
            test, video = GuidedTest(), VideoSaver(folder / "video.mp4")
            clean_video = VideoSaver(folder / "camera.mp4", frame_rate=30)
            sound = open_microphone(folder / "sound.wav") if use_microphone else None
        recorder = Recorder(Path(record_to)) if record_to else None
        with (
            speaker or nullcontext(),
            recorder or nullcontext(),
            video or nullcontext(),
            clean_video or nullcontext(),
            sound or nullcontext(),
            Camera(open_capture(index)) as camera,
            HandTracker(model, device) as tracker,
        ):
            synth = speaker.synth if speaker else None
            viewer.run(
                camera,
                tracker,
                rotate,
                use_paper,
                recorder,
                synth,
                test,
                video,
                clean_video,
                sound,
            )
        if video and video.failed:
            print("The video could not be saved, only the points on the hands.", file=sys.stderr)
        if sound and sound.is_silent:
            print(
                "The microphone heard nothing. Allow desktop apps to use it in the Windows "
                "settings, under Privacy & security > Microphone.",
                file=sys.stderr,
            )
        if test:
            print(f"Saved the test in {folder}")
    except (CameraError, OSError, RuntimeError) as error:
        print(error, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
