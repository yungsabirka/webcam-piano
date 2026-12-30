"""Finds the printed page in the camera image and turns pixels into keyboard positions."""

import cv2
import numpy as np

from webcam_piano import paper

# The marks' corners, as positions on the keyboard.
MARK_POSITIONS = {
    mark.id: (np.array(mark.corners) - (paper.KEYBOARD_LEFT, paper.KEYBOARD_TOP))
    / (paper.KEYBOARD_WIDTH, paper.KEYBOARD_HEIGHT)
    for mark in paper.MARKS
}
# Marks that are off by more pixels than this mean that the page or the laptop moved.
MOVED_PIXELS = 4.0


class Page:
    """Where the keyboard lies in the image. Its positions run from 0 to 1, as in KEYS."""

    def __init__(self, positions, pixels):
        """Takes at least four points on the keyboard and where the image shows them."""
        self._to_image, _ = cv2.findHomography(
            np.asarray(positions, float), np.asarray(pixels, float)
        )
        self._to_keyboard = np.linalg.inv(self._to_image)

    def to_keyboard(self, pixels) -> np.ndarray:
        return _transform(pixels, self._to_keyboard)

    def to_image(self, positions) -> np.ndarray:
        return _transform(positions, self._to_image)


def _transform(points, matrix: np.ndarray) -> np.ndarray:
    return cv2.perspectiveTransform(np.asarray(points, float).reshape(-1, 1, 2), matrix)[:, 0]


class PageFinder:
    """Follows the page. Hands may cover marks once all four have been seen."""

    def __init__(self, check_every: int = 5, average_over: int = 10):
        parameters = cv2.aruco.DetectorParameters()
        parameters.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        self._detector = cv2.aruco.ArucoDetector(
            cv2.aruco.getPredefinedDictionary(paper.MARK_DICTIONARY), parameters
        )
        self._check_every = check_every
        self._average_over = average_over
        self.reset()

    def reset(self) -> None:
        self.page: Page | None = None
        self.marks_seen = 0
        self._marks: dict[int, np.ndarray] = {}
        self._samples = 0
        self._frames = 0

    def update(self, image: np.ndarray) -> Page | None:
        self._frames += 1
        # Finding marks takes a few milliseconds, so a page that lies still is checked less often.
        if self.page is not None and self._frames % self._check_every:
            return self.page

        found = self._find_marks(image)
        self.marks_seen = len(found)
        if self.page is not None and self._has_moved(found):
            self.page = None
            self._samples = 0
        if len(found) == len(MARK_POSITIONS):
            self._add(found)
        return self.page

    def _find_marks(self, image: np.ndarray) -> dict[int, np.ndarray]:
        corners, ids, _ = self._detector.detectMarkers(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY))
        if ids is None:
            return {}
        return {
            int(id): mark.reshape(4, 2).astype(float)
            for id, mark in zip(ids.flatten(), corners, strict=True)
            if int(id) in MARK_POSITIONS
        }

    def _has_moved(self, found: dict[int, np.ndarray]) -> bool:
        # The median ignores a single corner that a finger or its shadow disturbs.
        return any(
            np.median(np.linalg.norm(mark - self._marks[id], axis=1)) > MOVED_PIXELS
            for id, mark in found.items()
        )

    def _add(self, found: dict[int, np.ndarray]) -> None:
        """Average the marks over several images, to calm the camera's noise."""
        self._samples = min(self._samples + 1, self._average_over)
        if self._samples == 1:
            self._marks = found
        else:
            for id, mark in found.items():
                self._marks[id] = self._marks[id] + (mark - self._marks[id]) / self._samples
        self.page = Page(
            np.concatenate(list(MARK_POSITIONS.values())),
            np.concatenate([self._marks[id] for id in MARK_POSITIONS]),
        )
