import cv2
import numpy as np
import pypdfium2
import pytest

from webcam_piano import paper
from webcam_piano.__main__ import main
from webcam_piano.keyboard import KEYS

PIXELS_PER_MM = 8


@pytest.fixture(scope="module")
def page():
    """The PDF as a printer would see it, in gray."""
    document = pypdfium2.PdfDocument(paper.make_pdf())
    assert len(document) == 1
    image = document[0].render(scale=PIXELS_PER_MM / paper.POINTS_PER_MM, grayscale=True).to_numpy()
    return image.reshape(image.shape[:2])


def find_marks(image):
    detector = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(paper.MARK_DICTIONARY))
    corners, ids, _ = detector.detectMarkers(image)
    if ids is None:
        return {}
    return {int(id): c.reshape(4, 2) for id, c in zip(ids.flatten(), corners, strict=True)}


def test_page_is_a4_on_its_side(page):
    assert page.shape == pytest.approx((210 * PIXELS_PER_MM, 297 * PIXELS_PER_MM), abs=1)


def test_marks_are_printed_where_the_app_expects_them(page):
    found = find_marks(page)
    assert set(found) == {0, 1, 2, 3}
    for mark in paper.MARKS:
        np.testing.assert_allclose(found[mark.id] / PIXELS_PER_MM, mark.corners, atol=0.3)


@pytest.mark.parametrize("key", KEYS, ids=lambda key: key.name)
def test_keys_are_printed_where_the_app_expects_them(page, key):
    # Just inside the lower corners, where no black key covers a white one.
    y = paper.KEYBOARD_TOP + key.bottom * paper.KEYBOARD_HEIGHT - 1
    for x in (key.left * paper.KEYBOARD_WIDTH + 1, key.right * paper.KEYBOARD_WIDTH - 1):
        shade = page[int(y * PIXELS_PER_MM), int((paper.KEYBOARD_LEFT + x) * PIXELS_PER_MM)]
        assert (shade < 60) == key.is_black


def test_nothing_reaches_the_edge_that_printers_cut_off(page):
    border = 10 * PIXELS_PER_MM
    inside = page[border:-border, border:-border]
    assert (page < 250).sum() == (inside < 250).sum()


def test_finds_the_marks_from_the_laptop_camera(page):
    # The laptop stands behind the page, so the camera sees it upside down,
    # flattened, and narrower at the end near the player.
    height, width = page.shape
    corners = np.float32([[0, 0], [width, 0], [width, height], [0, height]])
    seen = np.float32([[1040, 560], [240, 560], [380, 260], [900, 260]])
    view = cv2.warpPerspective(
        page, cv2.getPerspectiveTransform(corners, seen), (1280, 720), borderValue=120
    )
    view = cv2.GaussianBlur(view, (3, 3), 0)
    assert set(find_marks(view)) == {0, 1, 2, 3}


def test_command_saves_the_file(tmp_path, capsys):
    path = tmp_path / "keyboard.pdf"
    assert main(["--print-keyboard", str(path)]) == 0
    assert path.read_bytes().startswith(b"%PDF")
    assert str(path) in capsys.readouterr().out


def test_command_reports_a_file_that_cannot_be_saved(tmp_path, capsys):
    assert main(["--print-keyboard", str(tmp_path / "missing" / "keyboard.pdf")]) == 1
    assert "Could not save" in capsys.readouterr().err
