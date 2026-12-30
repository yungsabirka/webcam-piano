import cv2
import numpy as np
import pytest

from webcam_piano import viewer
from webcam_piano.__main__ import main
from webcam_piano.camera import Frame
from webcam_piano.recording import Recorder, load_recording
from webcam_piano.virtual_keyboard import VirtualKeyboard


def test_saves_and_loads_the_points(tmp_path):
    path = tmp_path / "hands.jsonl"
    hand = np.arange(42.0).reshape(21, 2) + 0.25
    corners = np.array([[4.0, 3], [1, 3], [1, 1], [4, 1]])
    with Recorder(path) as recorder:
        recorder.add(100.0, [], (1280, 720), None)
        recorder.add(100.5, [hand, hand + 100], (1280, 720), corners)
    recording = load_recording(path)
    assert recording.size == (1280, 720)
    np.testing.assert_allclose(recording.corners, corners)
    assert [time for time, _ in recording.frames] == [0, 0.5]
    assert recording.frames[0][1] == []
    np.testing.assert_allclose(recording.frames[1][1][1], hand + 100, atol=0.051)


def test_loads_a_recording_with_the_corners_in_the_first_line(tmp_path):
    path = tmp_path / "hands.jsonl"
    path.write_text('{"size":[4,3],"corners":[[1,2]]}\n{"time":0,"hands":[]}\n')
    recording = load_recording(path)
    np.testing.assert_allclose(recording.corners, [[1, 2]])
    assert recording.frames == [(0, [])]


def test_does_not_replace_a_recording(tmp_path, capsys):
    path = tmp_path / "hands.jsonl"
    path.write_text("old")
    with pytest.raises(FileExistsError):
        Recorder(path)
    assert main(["--record", str(path)]) == 1
    assert "already exists" in capsys.readouterr().err
    assert path.read_text() == "old"


@pytest.mark.parametrize("rotate", [False, True], ids=["normal", "turned around"])
def test_window_records_what_the_camera_sees(tmp_path, monkeypatch, rotate):
    seen = np.full((21, 2), (300.0, 200.0))

    class Camera:
        def next_frame(self, after):
            return Frame(np.zeros((720, 1280, 3), np.uint8), after / 30, after + 1)

    class Tracker:
        device = "cpu"

        def find_hands(self, image, time):
            return [(1280, 720) - seen if rotate else seen]

    keyboard = VirtualKeyboard()
    keyboard.grab(0.2, 0.5)
    keyboard.drag(0.8, 0.9)
    monkeypatch.setattr(viewer, "VirtualKeyboard", lambda: keyboard)
    # Press Esc after the third image, without opening a window.
    keys = iter([255, 255, 27])
    for name in ("namedWindow", "setMouseCallback", "imshow", "destroyAllWindows"):
        monkeypatch.setattr(cv2, name, lambda *args: None)
    monkeypatch.setattr(cv2, "waitKey", lambda delay: next(keys))
    monkeypatch.setattr(cv2, "getWindowProperty", lambda *args: 1)
    with Recorder(tmp_path / "hands.jsonl") as recorder:
        viewer.run(Camera(), Tracker(), rotate, recorder=recorder)

    recording = load_recording(tmp_path / "hands.jsonl")
    assert len(recording.frames) == 3
    np.testing.assert_allclose(recording.frames[0][1][0], seen)
    np.testing.assert_allclose(recording.corners[0], (1280 * 0.8, 720 * 0.9), atol=0.1)
