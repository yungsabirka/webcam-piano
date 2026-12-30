"""The printed keyboard: an A4 page with one octave and a mark in each corner."""

from dataclasses import dataclass

import cv2

from webcam_piano.keyboard import KEYS, WHITE_KEYS

# Everything here is in millimetres from the top left corner of the page.
PAGE_WIDTH, PAGE_HEIGHT = 297.0, 210.0  # A4 on its side

# White keys are as wide as on a real piano.
KEYBOARD_WIDTH, KEYBOARD_HEIGHT = WHITE_KEYS * 23.5, 140.0
KEYBOARD_LEFT = (PAGE_WIDTH - KEYBOARD_WIDTH) / 2
KEYBOARD_TOP = 32.0

# The marks stand beside the keys, where playing hands rarely cover them.
MARK_SIZE = 34.0
MARK_MARGIN = 12.0
MARK_CELLS = 6  # 4x4 pattern cells and a black border
MARK_DICTIONARY = cv2.aruco.DICT_4X4_50

POINTS_PER_MM = 72 / 25.4
# Helvetica's letter widths as a share of the font size, to center the key names.
LETTER_WIDTHS = {"A": 0.667, "B": 0.667, "C": 0.722, "D": 0.722, "E": 0.667, "F": 0.611, "G": 0.778}
OTHER_WIDTH = 0.556  # digits and #


@dataclass(frozen=True)
class Mark:
    id: int
    left: float
    top: float

    @property
    def corners(self) -> tuple[tuple[float, float], ...]:
        """Clockwise from the top left, the order in which OpenCV reports them."""
        right, bottom = self.left + MARK_SIZE, self.top + MARK_SIZE
        return (self.left, self.top), (right, self.top), (right, bottom), (self.left, bottom)


_RIGHT = PAGE_WIDTH - MARK_MARGIN - MARK_SIZE
_LOWER = KEYBOARD_TOP + KEYBOARD_HEIGHT - MARK_SIZE
MARKS = (
    Mark(0, MARK_MARGIN, KEYBOARD_TOP),
    Mark(1, _RIGHT, KEYBOARD_TOP),
    Mark(2, _RIGHT, _LOWER),
    Mark(3, MARK_MARGIN, _LOWER),
)


class _Drawing:
    """Collects PDF drawing commands. PDF measures in points from the bottom left."""

    def __init__(self):
        self.commands: list[str] = []

    def rectangle(self, left, top, width, height, fill: float, outline: bool = False) -> None:
        x, y = left * POINTS_PER_MM, (PAGE_HEIGHT - top - height) * POINTS_PER_MM
        width, height = width * POINTS_PER_MM, height * POINTS_PER_MM
        self.commands.append(
            f"{fill} g {x:.3f} {y:.3f} {width:.3f} {height:.3f} re {'B' if outline else 'f'}"
        )

    def text(self, x, baseline, text: str, size: float, gray: float = 0) -> None:
        x, y = x * POINTS_PER_MM, (PAGE_HEIGHT - baseline) * POINTS_PER_MM
        self.commands.append(f"BT {gray} g /F1 {size} Tf {x:.3f} {y:.3f} Td ({text}) Tj ET")

    def centered_text(self, x, baseline, text: str, size: float, gray: float = 0) -> None:
        width = sum(LETTER_WIDTHS.get(letter, OTHER_WIDTH) for letter in text) * size
        self.text(x - width / 2 / POINTS_PER_MM, baseline, text, size, gray)


def make_pdf() -> bytes:
    drawing = _Drawing()
    drawing.text(KEYBOARD_LEFT, 22, "This edge goes toward the laptop. Keep the page flat.", 11)
    for key in sorted(KEYS, key=lambda key: key.is_black):
        left = KEYBOARD_LEFT + key.left * KEYBOARD_WIDTH
        width = (key.right - key.left) * KEYBOARD_WIDTH
        height = key.bottom * KEYBOARD_HEIGHT
        drawing.rectangle(left, KEYBOARD_TOP, width, height, 0.15 if key.is_black else 1, True)
        drawing.centered_text(
            left + width / 2, KEYBOARD_TOP + height - 5, key.name, 11, 1 if key.is_black else 0
        )

    dictionary = cv2.aruco.getPredefinedDictionary(MARK_DICTIONARY)
    cell = MARK_SIZE / MARK_CELLS
    for mark in MARKS:
        # White cells on a black square, so that no thin gaps show between black cells.
        drawing.rectangle(mark.left, mark.top, MARK_SIZE, MARK_SIZE, 0)
        pattern = cv2.aruco.generateImageMarker(dictionary, mark.id, MARK_CELLS)
        for row, column in zip(*pattern.nonzero(), strict=True):
            drawing.rectangle(mark.left + column * cell, mark.top + row * cell, cell, cell, 1)

    drawing.rectangle(KEYBOARD_LEFT, 185, 100, 0.4, 0)
    for end in (0, 99.6):
        drawing.rectangle(KEYBOARD_LEFT + end, 183, 0.4, 4.4, 0)
    drawing.text(KEYBOARD_LEFT + 104, 186.4, "10 cm when printed at 100% (actual size)", 11)
    return _write_pdf("\n".join(drawing.commands).encode("ascii"))


def _write_pdf(content: bytes) -> bytes:
    size = f"{PAGE_WIDTH * POINTS_PER_MM:.3f} {PAGE_HEIGHT * POINTS_PER_MM:.3f}"
    objects = [
        # Ask the viewer not to shrink the page when printing.
        b"<< /Type /Catalog /Pages 2 0 R /ViewerPreferences << /PrintScaling /None >> >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {size}] /Contents 4 0 R "
        "/Resources << /Font << /F1 5 0 R >> >> >>".encode(),
        b"<< /Length %d >>\nstream\n%s\nendstream" % (len(content), content),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    pdf = b"%PDF-1.6\n"
    offsets = []
    for number, body in enumerate(objects, start=1):
        offsets.append(len(pdf))
        pdf += b"%d 0 obj\n%s\nendobj\n" % (number, body)
    table = len(pdf)
    pdf += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objects) + 1)
    pdf += b"".join(b"%010d 00000 n \n" % offset for offset in offsets)
    pdf += b"trailer\n<< /Size %d /Root 1 0 R >>\n" % (len(objects) + 1)
    return pdf + b"startxref\n%d\n%%%%EOF\n" % table
