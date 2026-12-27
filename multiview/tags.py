"""Find the AprilTags on the field and align them to a fraction of a pixel.

In the small views a tag is only a dozen or so pixels wide, and ordinary corner detection is about 0.5-1 px off. Here
the known pattern is matched to the image: the four corners are adjusted until the warped pattern is as close as
possible to the actual brightness. That uses every pixel of the tag and gets the error down to 0.1-0.3 px. Corners are
in the same order as in field.load_tags(): top left, top right, bottom right, bottom left.
"""
from __future__ import annotations

from functools import lru_cache

import cv2
import numpy as np

from ._jit import njit

_DICTIONARY = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
_LAST_TAG = 32
_ENOUGH = 4                # enough to locate the camera, which then predicts the rest
_FINE = 6                  # samples per cell of the pattern, each way
_CELLS = 8                 # the black square is 8 cells wide, with a ring of white around it
_SAMPLES = (_CELLS + 2) * _FINE
_BLUR = 0.75               # blur of the video itself (px, standard deviation)
_STEP = 0.1                # derivative step (px); the image is interpolated, so a smaller step only measures noise
_STIFFNESS = 3.6           # keeps single corners from moving far on their own, so noise can't warp the tag
# Quads the ordinary decoder can't read are compared with every pattern.
_SIDE = (6, 90)                                          # plausible side lengths (px)
_ROUGHLY, _AHEAD = 0.6, 0.06                             # lowest likeness before aligning, and lead over the next best
_TINY = 7.5                                              # px; smaller quads in the background often look like tags
_ALIKE, _ALIKE_TINY = 0.80, 0.88                         # lowest likeness after aligning


def find(gray: np.ndarray, rect: tuple[int, int, int, int]) -> dict[int, np.ndarray]:
    """Find tags inside rect: {number: corners (4, 2)}, in full-frame pixels.

    Seen from a camera mounted very high, each cell of a tag is less than two pixels wide and ordinary decoding mostly
    fails. Those quads are then compared with the known patterns.
    """
    x, y, w, h = rect
    view = np.clip(gray[y:y + h, x:x + w], 0, 255).astype(np.uint8)
    parameters = cv2.aruco.DetectorParameters()
    parameters.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    parameters.adaptiveThreshWinSizeMin = 11
    parameters.adaptiveThreshWinSizeMax = 71
    parameters.adaptiveThreshWinSizeStep = 15
    parameters.minMarkerPerimeterRate = 0.008
    detector = cv2.aruco.ArucoDetector(_DICTIONARY, parameters)
    seen: dict[int, list[np.ndarray]] = {}
    for scale in (3, 4):
        if len(seen) >= _ENOUGH:
            break
        large = cv2.resize(view, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        large = cv2.addWeighted(large, 2.2, cv2.GaussianBlur(large, (0, 0), scale * 1.2), -1.2, 0)
        corners, numbers, unread = detector.detectMarkers(large)
        # Back to coordinates before scaling. Pixel centers are at whole numbers, so add half a pixel first.
        corners, unread = ([(corner[0] + 0.5) / scale - 0.5 for corner in each] for each in (corners, unread))
        for corner, number in zip(corners, [] if numbers is None else numbers.ravel()):
            if 1 <= number <= _LAST_TAG:
                # OpenCV starts at another corner of the pattern, two places away.
                seen.setdefault(int(number), []).append(np.roll(corner, 2, axis=0))
        if len(seen) < _ENOUGH:
            for number, placed in _recognise(view.astype(np.float32), unread):
                seen.setdefault(number, []).append(placed)
    return {number: np.mean(found, axis=0) + (x, y) for number, found in seen.items()}


def _recognise(gray: np.ndarray, quads: list[np.ndarray]) -> list[tuple[int, np.ndarray]]:
    """Which tag each quad is, leaving out those that look like none or can't be told apart.

    A tag seen at an angle is a diamond on screen and doesn't show which corner is the top left, so each of the four is
    tried.
    """
    found = []
    for quad in quads:
        turned = [np.roll(quad, turn, axis=0).astype(float) for turn in range(4)]
        likeness = np.full((4, _LAST_TAG), -1.0)
        for turn, corners in enumerate(turned):
            wide, tall = sides(corners)
            if _SIDE[0] < min(wide, tall) and max(wide, tall) < _SIDE[1]:
                seen = _sample(gray, corners)
                likeness[turn] = [_likeness(seen, _blurred(number, round(wide), round(tall))) for number in range(1, _LAST_TAG + 1)]
        second, first = np.sort(likeness.max(axis=0))[-2:]
        if first < max(_ROUGHLY, second + _AHEAD):
            continue
        turn, column = np.unravel_index(likeness.argmax(), likeness.shape)
        number = int(column) + 1
        placed, alike = align(gray, turned[turn], number, 1)
        if alike > (_ALIKE if min(sides(turned[turn])) >= _TINY else _ALIKE_TINY):
            found.append((number, placed))
    return found


def sides(corners: np.ndarray) -> tuple[float, float]:
    """Average width and height of a quad (px)."""
    return (float(np.linalg.norm(corners[[1, 2]] - corners[[0, 3]], axis=1).mean()),
            float(np.linalg.norm(corners[[3, 2]] - corners[[0, 1]], axis=1).mean()))


@lru_cache(maxsize=None)
def _pattern(number: int) -> np.ndarray:
    image = cv2.aruco.generateImageMarker(_DICTIONARY, number, _CELLS * _FINE, borderBits=1)
    image = cv2.rotate(image, cv2.ROTATE_180)
    return cv2.copyMakeBorder(image, _FINE, _FINE, _FINE, _FINE, cv2.BORDER_CONSTANT, value=255).astype(np.float32) / 255


@lru_cache(maxsize=4096)
def _blurred(number: int, wide: float, tall: float) -> np.ndarray:
    """The pattern blurred about as much as the image, with mean 0 and length 1.

    A tag seen at an angle is blurred differently across and down.
    """
    blur_x, blur_y = (max(0.6, _BLUR * _CELLS * _FINE / side) for side in (wide, tall))
    pattern = cv2.GaussianBlur(_pattern(number), (0, 0), blur_x, sigmaY=blur_y).ravel().astype(float)
    pattern -= pattern.mean()
    return pattern / np.linalg.norm(pattern)


@njit(cache=True, fastmath=True)
def _sample(gray: np.ndarray, corners: np.ndarray) -> np.ndarray:
    """The tag between these corners, flattened (square-to-quad projection, bilinear interpolation)."""
    x0, y0, x1, y1 = corners[0, 0], corners[0, 1], corners[1, 0], corners[1, 1]
    x2, y2, x3, y3 = corners[2, 0], corners[2, 1], corners[3, 0], corners[3, 1]
    ax, ay, bx, by = x1 - x2, y1 - y2, x3 - x2, y3 - y2
    sx, sy = x0 - x1 + x2 - x3, y0 - y1 + y2 - y3
    area = ax * by - bx * ay
    g, h = (sx * by - bx * sy) / area, (ax * sy - sx * ay) / area
    height, width = gray.shape
    out = np.empty(_SAMPLES * _SAMPLES)
    for i in range(_SAMPLES):
        v = ((i + 0.5) / _FINE - 1) / _CELLS
        for j in range(_SAMPLES):
            u = ((j + 0.5) / _FINE - 1) / _CELLS
            w = g * u + h * v + 1
            x = ((x1 - x0 + g * x1) * u + (x3 - x0 + h * x3) * v + x0) / w
            y = ((y1 - y0 + g * y1) * u + (y3 - y0 + h * y3) * v + y0) / w
            x, y = min(max(x, 0.0), width - 1.001), min(max(y, 0.0), height - 1.001)
            c, r = int(x), int(y)
            x, y = x - c, y - r
            out[i * _SAMPLES + j] = ((gray[r, c] * (1 - x) + gray[r, c + 1] * x) * (1 - y)
                                     + (gray[r + 1, c] * (1 - x) + gray[r + 1, c + 1] * x) * y)
    return out


@njit(cache=True, fastmath=True)
def _likeness(seen: np.ndarray, unit: np.ndarray) -> float:
    """Correlation between the image and the pattern; unit is the pattern with mean 0 and length 1."""
    mean = seen.mean()
    return (seen @ unit) / np.sqrt(((seen - mean) ** 2).sum() + 1e-6)


@njit(cache=True, fastmath=True)
def _place(start: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Move the corners by q: the first two numbers shift the whole tag, the other eight each corner."""
    corners = start.copy()
    for axis in range(2):
        mean = (q[2 + axis] + q[4 + axis] + q[6 + axis] + q[8 + axis]) / 4
        for k in range(4):
            corners[k, axis] += q[axis] + q[2 + 2 * k + axis] - mean
    return corners


@njit(cache=True, fastmath=True)
def _residual(gray: np.ndarray, start: np.ndarray, q: np.ndarray, unit: np.ndarray) -> np.ndarray:
    """What is left after subtracting pattern * contrast + brightness, so any contrast and brightness will do."""
    seen = _sample(gray, _place(start, q))
    seen -= seen.mean()
    contrast = seen @ unit
    spread = max(np.sqrt((seen**2).mean()), 4.0)
    out = np.empty(len(seen) + 8)
    out[:len(seen)] = (seen - contrast * unit) / spread
    out[len(seen):] = _STIFFNESS * q[2:]
    return out


@njit(cache=True, fastmath=True)
def _align(gray: np.ndarray, corners: np.ndarray, unit: np.ndarray, reach: int) -> tuple[np.ndarray, float]:
    """Shift the whole tag to the best match nearby, then fine-tune the corners with Levenberg-Marquardt."""
    best, start = -2.0, corners
    for dx in range(-reach, reach + 1):
        for dy in range(-reach, reach + 1):
            moved = corners.copy()
            moved[:, 0] += dx
            moved[:, 1] += dy
            likeness = _likeness(_sample(gray, moved), unit)
            if likeness > best:
                best, start = likeness, moved
    q = np.zeros(10)
    error, damping = _residual(gray, start, q, unit), 1e-3
    slope = np.empty((len(error), 10))
    for _ in range(30):
        for k in range(10):
            ahead, behind = q.copy(), q.copy()
            ahead[k] += _STEP
            behind[k] -= _STEP
            slope[:, k] = (_residual(gray, start, ahead, unit) - _residual(gray, start, behind, unit)) / (2 * _STEP)
        normal = slope.T @ slope
        for k in range(10):
            normal[k, k] += damping * (normal[k, k] + 1e-9)
        change = -np.linalg.solve(normal, slope.T @ error)
        trial = _residual(gray, start, q + change, unit)
        if trial @ trial < error @ error:
            q, error, damping = q + change, trial, damping * 0.3
        else:
            damping *= 5
        if np.abs(change).max() < 2e-3 or damping > 1e6:
            break
    placed = _place(start, q)
    return placed, _likeness(_sample(gray, placed), unit)


def align(gray: np.ndarray, corners: np.ndarray, number: int, reach: int) -> tuple[np.ndarray, float]:
    """Align a tag's pattern with the image, starting from a rough place (at most reach pixels off).

    gray is float32. Returns (corners, likeness). A likeness of 1 is identical; 0.75 or more can be trusted if the place
    was already known well.
    """
    corners = np.asarray(corners, dtype=float)
    return _align(gray, corners, _blurred(number, *sides(corners)), reach)
