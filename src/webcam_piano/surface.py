"""Finds an empty, flat, level surface in the camera picture and a place for the piano on it.

A neural network estimates how far away every part of the picture is. A flat surface follows
from that: one over the distance changes evenly across the picture, so a plane can be fitted.
"""

from dataclasses import dataclass

import cv2
import numpy as np

# The angle that a typical laptop webcam sees from left to right.
VIEW_ANGLE = 65.0
# The piano's width compared to the camera's height above the surface. The largest one that
# fits is used. The network often misjudges the scale of a picture, so metres would not be
# reliable. A laptop's webcam is about 25 cm above the table, where 0.75 gives real piano keys.
WIDTHS = (1.2, 1.0, 0.85, 0.75, 0.65, 0.55)
NARROWEST = 0.25  # the least that the piano may take of the picture's width
HEIGHT_SHARE = 140 / 188  # depth of the keyboard compared to its width

HEIGHTS = (0.08, 1.5)  # metres from the camera down to the surface, as the network sees it
FLATNESS = 0.04  # how far the distance may be off, as a share of it
STEEPEST = 0.35  # the least that the surface must face up, which leaves out walls
MOST_SIDEWAYS = 0.35  # the most that it may lean to a side
SMALLEST_SHARE = 0.08  # of the picture


@dataclass(frozen=True)
class Surface:
    normal: np.ndarray  # from the camera into the surface, with x right, y down and z ahead
    height: float  # metres between the camera and the surface
    mask: np.ndarray  # True where the picture shows the empty surface


def _lens(width: int) -> float:
    return width / 2 / np.tan(np.radians(VIEW_ANGLE / 2))


def _rays(height: int, width: int) -> np.ndarray:
    """The direction in which each pixel looks, one metre ahead."""
    y, x = np.mgrid[0.5:height, 0.5:width]
    lens = _lens(width)
    return np.stack([(x - width / 2) / lens, (y - height / 2) / lens, np.ones_like(x)], axis=-1)


def find_surface(depth: np.ndarray, hidden: np.ndarray | None = None) -> Surface | None:
    """`depth` holds metres. `hidden` is True where hands cover the picture."""
    rays = _rays(*depth.shape)
    closeness = 1 / np.maximum(depth, 0.01)
    usable = np.ones(depth.shape, bool) if hidden is None else ~hidden
    if usable.mean() < SMALLEST_SHARE:
        return None

    random = np.random.default_rng(0)
    points, values = rays[usable], closeness[usable]
    sample = random.choice(len(points), min(1500, len(points)), replace=False)
    points, values = points[sample], values[sample]

    # Try planes through three random points each, and keep the one that most points agree with.
    trios = random.integers(len(points), size=(400, 3))
    corners = points[trios]
    corners, trios = _drop_flat(corners, trios)
    planes = np.linalg.solve(corners, values[trios][..., None])[..., 0]
    planes = planes[[_is_table(plane) for plane in planes]]
    if len(planes) == 0:
        return None
    agreeing = np.abs(planes @ points.T / values - 1) < FLATNESS
    best = agreeing.sum(axis=1).argmax()
    plane, chosen = planes[best], agreeing[best]
    for _ in range(3):
        if chosen.sum() < 10:
            return None
        weights = 1 / values[chosen, None]
        plane = np.linalg.lstsq(points[chosen] * weights, np.ones(chosen.sum()), rcond=None)[0]
        chosen = np.abs(points @ plane / values - 1) < FLATNESS
    if not _is_table(plane):
        return None

    flat = usable & (np.abs(rays @ plane / closeness - 1) < FLATNESS)
    mask = _largest_part(flat)
    if mask.mean() < SMALLEST_SHARE:
        return None
    size = np.linalg.norm(plane)
    return Surface(plane / size, 1 / size, mask)


def _drop_flat(corners: np.ndarray, trios: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    good = np.abs(np.linalg.det(corners)) > 1e-3
    return corners[good], trios[good]


def _is_table(plane: np.ndarray) -> bool:
    size = float(np.linalg.norm(plane))
    if size == 0 or not HEIGHTS[0] <= 1 / size <= HEIGHTS[1]:
        return False
    sideways, down, _ = plane / size
    return down >= STEEPEST and abs(sideways) <= MOST_SIDEWAYS


def _largest_part(flat: np.ndarray) -> np.ndarray:
    # Remove thin bridges and specks before looking for the largest connected part.
    cleaned = cv2.morphologyEx(flat.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(cleaned)
    if count < 2:
        return np.zeros_like(flat)
    largest = 1 + int(stats[1:, cv2.CC_STAT_AREA].argmax())
    part = (labels == largest).astype(np.uint8)
    # Fill pinholes. An object that lies on the surface is larger than that.
    return cv2.morphologyEx(part, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)) > 0


def place_piano(surface: Surface) -> np.ndarray | None:
    """Return the corners of the largest piano that fits, as shares of the picture's size.

    They are in the order of KEYBOARD_CORNERS: low notes and black keys first, then clockwise.
    """
    rows, columns = surface.mask.shape
    size = np.array([columns, rows])
    lens = _lens(columns)
    normal = surface.normal
    # Two directions along the surface: to the right in the picture, and toward the player.
    right = np.array([1.0, 0, 0]) - normal[0] * normal
    right /= np.linalg.norm(right)
    near = np.cross(right, normal)
    if near[2] < 0:
        near = -near
    foot = normal * surface.height  # the point of the surface right below the camera

    across, along = np.meshgrid(np.linspace(-1.5, 1.5, 41), np.linspace(-0.5, 3.5, 56))
    across, along = across * surface.height, along * surface.height
    centers = foot + across[..., None] * right + along[..., None] * near
    centers = centers.reshape(-1, 3)
    steps = np.stack(np.meshgrid(np.linspace(-0.5, 0.5, 9), np.linspace(-0.5, 0.5, 7)), -1)
    steps = steps.reshape(-1, 2)
    # The webcam faces the player, whose left side with the low notes is on the picture's right.
    corner_steps = np.array([(0.5, -0.5), (-0.5, -0.5), (-0.5, 0.5), (0.5, 0.5)])

    def project(width: float, places: np.ndarray, around: np.ndarray) -> np.ndarray:
        offsets = places[:, :1] * width * right + places[:, 1:] * width * HEIGHT_SHARE * near
        points = around[:, None] + offsets
        ahead = np.maximum(points[..., 2:], 1e-6)
        pixels = points[..., :2] / ahead * lens + size / 2
        return np.where(points[..., 2:] > 0.02, pixels, -1)

    for share in WIDTHS:
        width = share * surface.height
        pixels = project(width, steps, centers)
        inside = ((pixels >= 1) & (pixels < size - 1)).all(axis=-1)
        x, y = np.where(inside[..., None], pixels, 0).astype(int).transpose(2, 0, 1)
        fits = (inside & surface.mask[y, x]).mean(axis=1) >= 0.97
        fits &= inside.all(axis=1)
        fits &= np.ptp(pixels[..., 0], axis=1) >= NARROWEST * columns
        if fits.any():
            middles = pixels.mean(axis=1) / size
            off_center = np.linalg.norm(middles - (0.5, 0.55), axis=1)
            best = np.where(fits, off_center, np.inf).argmin()
            return project(width, corner_steps, centers[best : best + 1])[0] / size
    return None
