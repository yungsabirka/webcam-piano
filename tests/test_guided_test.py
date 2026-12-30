import json

import cv2
import numpy as np
import pytest

from webcam_piano import viewer
from webcam_piano.__main__ import main
from webcam_piano.camera import Frame
from webcam_piano.guided_test import CREATE, GET_READY, SHOW, SHOW_TEXT, STEPS, GuidedTest
from webcam_piano.recording import Recorder
from webcam_piano.video import FRAME_RATE, VideoSaver


def test_goes_through_all_steps():
    test = GuidedTest()
    assert test.update(0, False) is None
    assert test.step == CREATE
    time = 1.0
    for step in STEPS:
        assert test.update(time, True) == f"Get ready: {step.text}"
        assert not test.is_running
        assert test.update(time + GET_READY + 0.1, True).startswith(step.text)
        assert test.is_running and test.step == step.name
        time += GET_READY + step.seconds + 0.01
    assert test.update(time, True) == SHOW_TEXT
    assert test.step == SHOW


def test_a_step_starts_again_after_changing_the_piano():
    test = GuidedTest()
    test.update(0, True)
    test.update(8, True)
    assert test.update(9, False) is None
    assert test.update(100, True).startswith("Get ready")
    assert test.step == STEPS[0].name


def test_skipping():
    test = GuidedTest()
    test.skip()
    assert test.update(0, False) == SHOW_TEXT  # there is no piano to play on
    test = GuidedTest()
    test.update(0, True)
    test.skip()
    test.update(1, True)
    assert test.step == STEPS[1].name


def test_all_instructions_fit_in_the_window():
    for text in [SHOW_TEXT, *(f"Get ready: {step.text}" for step in STEPS)]:
        assert cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.9, 2)[0][0] < 1260


@pytest.mark.parametrize("rate", [10, 30])
def test_video_keeps_the_real_speed(tmp_path, rate):
    with VideoSaver(tmp_path / "video.mp4") as video:
        for number in range(2 * rate + 1):
            image = np.full((720, 1280, 3), 200 if number >= rate else 0, np.uint8)
            video.add(image, 5 + number / rate)
    assert not video.failed
    capture = cv2.VideoCapture(str(tmp_path / "video.mp4"))
    levels = []
    while (result := capture.read())[0]:
        levels.append(result[1].mean())
    assert len(levels) == pytest.approx(2 * FRAME_RATE + 1, abs=1)
    assert sum(level > 100 for level in levels) == pytest.approx(FRAME_RATE, abs=2)


def test_no_image_appears_before_its_time(tmp_path):
    with VideoSaver(tmp_path / "video.mp4", frame_rate=30) as video:
        for number in range(11):  # 10 images per second, each brighter than the last one
            video.add(np.full((720, 1280, 3), 20 * number, np.uint8), 5 + number / 10)
    capture = cv2.VideoCapture(str(tmp_path / "video.mp4"))
    numbers = []
    while (result := capture.read())[0]:
        numbers.append(round(result[1].mean() / 20))
    assert numbers == [number for number in range(10) for _ in range(3)] + [10]


def test_window_records_the_steps(tmp_path, monkeypatch):
    class Camera:
        def next_frame(self, after):
            return Frame(np.zeros((720, 1280, 3), np.uint8), after / 30, after + 1)

    class Tracker:
        device = "cpu"

        def find_hands(self, image, time):
            return []

    keys = iter([255, 13, 255, 27])
    for name in ("namedWindow", "setMouseCallback", "imshow", "destroyAllWindows"):
        monkeypatch.setattr(cv2, name, lambda *args: None)
    monkeypatch.setattr(cv2, "waitKey", lambda delay: next(keys))
    monkeypatch.setattr(cv2, "getWindowProperty", lambda *args: 1)
    path = tmp_path / "hands.jsonl"
    with Recorder(path) as recorder, VideoSaver(tmp_path / "video.mp4") as video:
        viewer.run(Camera(), Tracker(), recorder=recorder, test=GuidedTest(), video=video)
    lines = [json.loads(line) for line in path.read_text().splitlines()]
    assert [line["step"] for line in lines if "step" in line] == [CREATE, SHOW]
    assert (tmp_path / "video.mp4").stat().st_size > 0


def test_cannot_be_combined_with_paper():
    with pytest.raises(SystemExit):
        main(["--record-test", "--paper"])


def test_the_microphone_is_only_for_a_test():
    with pytest.raises(SystemExit):
        main(["--microphone"])
