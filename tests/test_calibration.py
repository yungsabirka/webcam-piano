import cv2
import numpy as np
import pypdfium2
import pytest

from webcam_piano import paper
from webcam_piano.calibration import PageFinder
from webcam_piano.keyboard import KEYS, key_at
from webcam_piano.viewer import TOUCHED_COLOR, draw_keys, keys_under_index_fingers

SCALE = 6  # pixels per millimetre in the flat page


@pytest.fixture(scope="module")
def flat_page():
    document = pypdfium2.PdfDocument(paper.make_pdf())
    return document[0].render(scale=SCALE / paper.POINTS_PER_MM).to_numpy()[:, :, :3].copy()


class Scene:
    """A webcam above the far edge of the page, looking down at it and toward the player."""

    def __init__(self, flat_page, shift=0.0, height=260.0, distance=60.0, tilt=50.0):
        angle = np.radians(tilt)
        # The camera's axes, in page millimetres with z pointing up from the table.
        right = np.array([-1.0, 0, 0])
        forward = np.array([0, np.cos(angle), -np.sin(angle)])
        down = np.array([0, -np.sin(angle), -np.cos(angle)])
        position = np.array([paper.PAGE_WIDTH / 2 + shift, -distance, height])
        self._view = np.stack([right, down, forward])
        self._position = position
        self._lens = np.array([[900.0, 0, 640], [0, 900, 360], [0, 0, 1]])
        page = self._lens @ self._view
        self._matrix = np.column_stack([page[:, 0], page[:, 1], -page @ position])
        noise = np.random.default_rng(1).normal(0, 4, (720, 1280, 3))
        flat = self._matrix @ np.diag([1 / SCALE, 1 / SCALE, 1])
        image = cv2.warpPerspective(
            flat_page, flat, (1280, 720), flags=cv2.INTER_AREA, borderValue=(90, 110, 130)
        )
        self.image = np.clip(cv2.GaussianBlur(image, (3, 3), 0) + noise, 0, 255).astype(np.uint8)

    def pixel(self, x, y):
        """Where a keyboard position is truly seen."""
        x = paper.KEYBOARD_LEFT + x * paper.KEYBOARD_WIDTH
        y = paper.KEYBOARD_TOP + y * paper.KEYBOARD_HEIGHT
        point = self._matrix @ (x, y, 1)
        return point[:2] / point[2]

    def cover(self, id):
        """The image with a hand-colored patch over one mark."""
        image = self.image.copy()
        mark = next(mark for mark in paper.MARKS if mark.id == id)
        corners = np.array([(*corner, 1) for corner in mark.corners]) @ self._matrix.T
        cv2.fillConvexPoly(
            image, np.rint(corners[:, :2] / corners[:, 2:]).astype(np.int32), (120, 150, 200)
        )
        return image


@pytest.fixture(scope="module")
def scene(flat_page):
    return Scene(flat_page)


def test_the_whole_page_is_in_the_simulated_view(scene):
    for corner in ((-0.2, 0), (1.2, 0), (1.2, 1), (-0.2, 1)):
        x, y = scene.pixel(*corner)
        assert 0 <= x < 1280 and 0 <= y < 720


@pytest.mark.parametrize("turned", [False, True], ids=["normal", "turned around"])
def test_finds_positions_within_one_millimetre(scene, turned):
    image = cv2.rotate(scene.image, cv2.ROTATE_180) if turned else scene.image
    page = PageFinder().update(image)
    assert page is not None
    for x in (0, 0.5, 1):
        for y in (0, 0.5, 1):
            pixel = scene.pixel(x, y)
            if turned:
                pixel = (1279, 719) - pixel
            error = (page.to_keyboard([pixel])[0] - (x, y)) * (
                paper.KEYBOARD_WIDTH,
                paper.KEYBOARD_HEIGHT,
            )
            assert np.linalg.norm(error) < 1
            np.testing.assert_allclose(page.to_image([(x, y)])[0], pixel, atol=1.5)


def test_finds_each_key_under_the_index_finger(scene):
    page = PageFinder().update(scene.image)
    for key in KEYS:
        hand = np.full((21, 2), -100.0)
        hand[8] = scene.pixel((key.left + key.right) / 2, key.bottom - 0.1)
        assert keys_under_index_fingers(page, [hand]) == [key]
    assert keys_under_index_fingers(page, []) == []
    assert keys_under_index_fingers(page, [np.full((21, 2), -100.0)]) == []


def test_needs_all_marks_at_first_but_not_later(scene):
    finder = PageFinder(check_every=1)
    assert finder.update(scene.cover(2)) is None
    assert finder.marks_seen == 3
    assert finder.update(scene.image) is not None
    assert finder.update(scene.cover(2)) is not None
    assert finder.update(np.zeros_like(scene.image)) is not None


def test_follows_a_page_that_moved(flat_page, scene):
    moved = Scene(flat_page, shift=15)
    finder = PageFinder(check_every=1)
    for _ in range(20):
        finder.update(scene.image)
    # With a mark covered, the old place is wrong and the new one is not known yet.
    assert finder.update(moved.cover(0)) is None
    page = finder.update(moved.image)
    np.testing.assert_allclose(page.to_keyboard([moved.pixel(0.5, 0.5)])[0], (0.5, 0.5), atol=0.01)


def test_draws_the_touched_key_on_its_printed_place(scene):
    page = PageFinder().update(scene.image)
    image = scene.image.copy()
    draw_keys(image, page, [key_at(0.05, 0.9)])
    x, y = np.rint(scene.pixel(0, 0.9)).astype(int)
    assert tuple(image[y, x]) == TOUCHED_COLOR
