"""Fisheye camera model, and the cameras of the three views together.

This is the Kannala-Brandt model with two coefficients: a ray at angle t from the optical axis lands f * t * (1 + k1 *
t^2 + k2 * t^4) pixels from the principal point. The small views are very wide and their AprilTags sit near the middle
of the picture, and this model extrapolates to the edges more reliably than ordinary radial distortion.
"""
from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from functools import cached_property

import cv2
import numpy as np

from ._jit import njit

VIEWS = ("main", "left", "right")
VIEW_NAMES = {"main": "main view", "left": "left view", "right": "right view"}
FRAME_SIZE = (1920, 1080)
# Where each view is in the broadcast frame: x, y, width, height.
VIEW_RECTS = {
    "main": (0, 120, 1920, 580),
    "left": (0, 748, 938, 332),
    "right": (982, 748, 938, 332),
}
_TINY = 1e-12


@dataclass(frozen=True)
class Camera:
    """One camera. rvec and tvec turn field coordinates into camera coordinates: X_cam = R * X + t.

    The sensor is exposed row by row from top to bottom (rolling shutter), so lower rows of a frame are captured later.
    roll is how much later, in 1/60 s per 1000 rows, counted from the row of the principal point.
    """

    f: float
    cx: float
    cy: float
    k1: float
    k2: float
    rvec: tuple[float, float, float]
    tvec: tuple[float, float, float]
    roll: float = 0.0

    @classmethod
    def from_params(cls, params: Iterable[float], roll: float = 0.0) -> Camera:
        """Build a camera from 11 numbers: f, cx, cy, k1, k2, rvec(3), tvec(3)."""
        p = [float(value) for value in params]
        if len(p) != 11:
            raise ValueError(f"a camera needs 11 parameters, got {len(p)}")
        return cls(*p[:5], tuple(p[5:8]), tuple(p[8:11]), roll)

    @property
    def params(self) -> np.ndarray:
        return np.array([self.f, self.cx, self.cy, self.k1, self.k2, *self.rvec, *self.tvec])

    @cached_property
    def rotation(self) -> np.ndarray:
        return cv2.Rodrigues(np.array(self.rvec, dtype=float))[0]

    @cached_property
    def translation(self) -> np.ndarray:
        return np.array(self.tvec, dtype=float)

    @cached_property
    def center(self) -> np.ndarray:
        """Where the camera is on the field (m)."""
        return -self.rotation.T @ self.translation

    def lag(self, row: np.ndarray) -> np.ndarray:
        """How much later this row is exposed than the row of the principal point, in 1/60 s."""
        return self.roll * (np.asarray(row, dtype=float) - self.cy) / 1000

    def _radius(self, theta: np.ndarray) -> np.ndarray:
        return theta * (1 + self.k1 * theta**2 + self.k2 * theta**4)

    def _radius_slope(self, theta: np.ndarray) -> np.ndarray:
        return 1 + 3 * self.k1 * theta**2 + 5 * self.k2 * theta**4

    def project(self, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Field points -> (pixels, depth). A negative depth is behind the camera, where the pixels mean nothing."""
        local = np.asarray(points, dtype=float) @ self.rotation.T + self.translation
        x, y, z = local[..., 0], local[..., 1], local[..., 2]
        r = np.hypot(x, y)
        scale = self.f * self._radius(np.arctan2(r, z)) / np.maximum(r, _TINY)
        return np.stack([self.cx + scale * x, self.cy + scale * y], axis=-1), z

    def inside(self, points: np.ndarray) -> np.ndarray:
        """Whether each point is within the angle where the model works.

        Further out, the distance from the principal point no longer grows with the angle and the result can't be
        trusted.
        """
        local = np.asarray(points, dtype=float) @ self.rotation.T + self.translation
        theta = np.arctan2(np.hypot(local[..., 0], local[..., 1]), local[..., 2])
        return self._radius_slope(theta) > 0.05

    def covers(self, points: np.ndarray) -> bool:
        return bool(self.inside(points).all())

    def rays(self, uv: np.ndarray) -> np.ndarray:
        """Pixels -> unit directions from the camera, in field coordinates."""
        q = (np.asarray(uv, dtype=float)[..., :2] - (self.cx, self.cy)) / self.f
        radius = np.hypot(q[..., 0], q[..., 1])
        theta = radius.copy()
        for _ in range(12):  # invert radius(theta) with Newton's method
            theta -= (self._radius(theta) - radius) / self._radius_slope(theta)
        side = np.sin(theta) / np.maximum(radius, _TINY)
        local = np.stack([q[..., 0] * side, q[..., 1] * side, np.cos(theta)], axis=-1)
        return local @ self.rotation

    def pixels_per_radian(self, rays: np.ndarray) -> np.ndarray:
        """How many pixels one radian covers in each direction (geometric mean of radial and tangential)."""
        cosine = np.clip(np.asarray(rays, dtype=float) @ self.rotation[2], -1, 1)
        theta = np.maximum(np.arccos(cosine), 1e-6)
        area = self._radius_slope(theta) * self._radius(theta) / np.sin(theta)
        return self.f * np.sqrt(np.maximum(area, _TINY))          # area is negative beyond the model's range

    @cached_property
    def packed(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The parameters project_one takes: intrinsics with roll, rotation, translation."""
        return np.append(self.params[:5], self.roll), np.ascontiguousarray(self.rotation), self.translation


@njit(cache=True)
def project_one(intrinsics, rotation, translation, x, y, z):
    """Compiled project and pixels_per_radian for a single point: (u, v, depth, pixels per radian, distance)."""
    f, cx, cy, k1, k2, _ = intrinsics
    a = rotation[0, 0] * x + rotation[0, 1] * y + rotation[0, 2] * z + translation[0]
    b = rotation[1, 0] * x + rotation[1, 1] * y + rotation[1, 2] * z + translation[1]
    c = rotation[2, 0] * x + rotation[2, 1] * y + rotation[2, 2] * z + translation[2]
    side = np.sqrt(a * a + b * b)
    theta = np.arctan2(side, c)
    square = theta * theta
    radius = theta * (1 + k1 * square + k2 * square * square)
    slope = 1 + 3 * k1 * square + 5 * k2 * square * square
    scale = f * radius / max(side, _TINY)
    area = slope * radius / max(np.sin(theta), _TINY) if theta > 1e-6 else 1.0
    return cx + scale * a, cy + scale * b, c, f * np.sqrt(max(area, _TINY)), np.sqrt(side * side + c * c)


@dataclass(frozen=True)
class Rig:
    """The cameras of all views in one match."""

    cameras: dict[str, Camera]
    boxes: np.ndarray = field(default_factory=lambda: np.zeros((0, 4)))        # graphics that hide balls (sight.py)
