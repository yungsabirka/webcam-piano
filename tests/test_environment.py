import pytest

from webcam_piano import __version__
from webcam_piano.__main__ import main
from webcam_piano.environment import REQUIRED, LibraryStatus, check_library


@pytest.mark.parametrize(("name", "module"), REQUIRED.items())
def test_required_library_loads(name, module):
    status = check_library(name, module)
    assert status.ok, status.error
    assert status.version


def test_missing_library_is_reported():
    status = check_library("not-a-library", "not_a_library")
    assert not status.ok
    assert "not_a_library" in status.error


def test_check_passes(capsys):
    assert main(["--check"]) == 0
    output = capsys.readouterr().out
    assert __version__ in output
    assert "Everything is installed." in output


def test_check_fails_when_a_library_is_broken(monkeypatch, capsys):
    broken = [LibraryStatus("mediapipe", error="DLL load failed")]
    monkeypatch.setattr("webcam_piano.__main__.check_libraries", lambda: broken)
    assert main(["--check"]) == 1
    assert "mediapipe: FAILED (DLL load failed)" in capsys.readouterr().out
