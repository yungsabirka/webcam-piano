import hashlib
import io

import pytest

from webcam_piano import model


@pytest.fixture
def download(monkeypatch):
    """Replaces the download with fixed contents and counts how often it is used."""
    calls = []

    def fake_urlopen(url, timeout):
        calls.append(url)
        return io.BytesIO(b"model")

    monkeypatch.setattr(model.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(model, "SHA256", hashlib.sha256(b"model").hexdigest())
    return calls


def test_downloads_once(download, tmp_path):
    path = tmp_path / "new folder" / "model.task"
    assert model.load_model(path) == b"model"
    assert model.load_model(path) == b"model"
    assert len(download) == 1


def test_replaces_a_damaged_copy(download, tmp_path):
    path = tmp_path / "model.task"
    path.write_bytes(b"half a mod")
    assert model.load_model(path) == b"model"
    assert path.read_bytes() == b"model"


def test_rejects_a_damaged_download(download, tmp_path, monkeypatch):
    monkeypatch.setattr(model, "SHA256", "something else")
    path = tmp_path / "model.task"
    with pytest.raises(OSError, match="damaged"):
        model.load_model(path)
    assert not path.exists()
