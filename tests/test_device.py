import subprocess
import sys

import pytest

from webcam_piano import device
from webcam_piano.device import NvidiaMonitor, Trial, choose_device, try_in_process


def test_times_the_cpu_in_a_separate_process():
    trial = try_in_process("cpu", frames=3)
    assert trial.error is None
    assert trial.milliseconds > 0


@pytest.mark.parametrize(
    ("gpu", "expected"),
    [
        (Trial("gpu", milliseconds=5), "gpu"),
        (Trial("gpu", milliseconds=50), "cpu"),
        (Trial("gpu", error="crashed"), "cpu"),
    ],
)
def test_chooses_the_faster_working_device(monkeypatch, gpu, expected):
    monkeypatch.setattr(device, "try_in_process", lambda name: gpu)
    monkeypatch.setattr(device, "measure", lambda model, name: 20)
    assert choose_device(b"") == expected


@pytest.mark.parametrize(
    ("code", "timeout", "error"),
    [
        ("import os; os._exit(3)", 30, "stopped with code 3"),
        ("raise RuntimeError('no GPU')", 30, "RuntimeError: no GPU"),
        ("import time; time.sleep(30)", 1, "no answer within 1 seconds"),
    ],
)
def test_reports_a_trial_that_fails(monkeypatch, code, timeout, error):
    real_popen = subprocess.Popen
    monkeypatch.setattr(device, "TRIAL_TIMEOUT", timeout)
    monkeypatch.setattr(
        device.subprocess,
        "Popen",
        lambda command, **options: real_popen([sys.executable, "-c", code], **options),
    )
    assert try_in_process("gpu") == Trial("gpu", error=error)


def test_works_without_an_nvidia_card(monkeypatch):
    def not_installed(*args, **options):
        raise FileNotFoundError

    monkeypatch.setattr(device.subprocess, "run", not_installed)
    monitor = NvidiaMonitor()
    monitor.sample()
    assert monitor.name is None
