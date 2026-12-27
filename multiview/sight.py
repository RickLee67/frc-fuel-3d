"""Where a ball can be seen.

The broadcast draws the scoreboard, the event name and a few other boxes over the picture, and a border with a stone
pattern separates the three views. A ball behind any of these can't be seen. When only part of it shows, the measured
center moves toward the visible side, by 4 to 5 pixels when half of it is covered, so detections that touch a box aren't
used. And when a ball hasn't been seen for a while, check whether it is behind a box or outside the picture before
deciding that it has left its path.

FIRST broadcasts have a fixed layout, and in 2026 the boxes are in the same place at every event. The boxes with the
arrows and the period number are sometimes not shown, but balls are rarely there, so they always count as present.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from itertools import count

import numpy as np

from ._jit import njit
from .camera import Camera
from .field import BALL_RADIUS, above_hub

# Area of each view that the network gets: x, y, width, height (both sizes must be multiples of 4). The main
# view starts at the very top, because high shots reach the height of the scoreboard and can still be seen to
# its left and right.
REGIONS = {"main": (0, 0, 1920, 700), "left": (0, 748, 940, 332), "right": (980, 748, 940, 332)}
NOTHING = np.zeros((0, 4))
# The stone border: a bar below the main view and a pillar between the two small views. The top of the pillar
# has a curved bracket on each side that covers the inner upper corner of the small view. _CORBEL has the left
# and right edge of the brackets, one row every _STEP pixels from _TOP down (the pixels that never change in 33
# videos). Their shadow makes another _SHADE pixels around them hard to see.
_TOP, _STEP, _SHADE = 756, 8, 6
_CORBEL = ((837, 1057), (868, 1045), (892, 1039), (901, 1035), (903, 1026), (914, 1024), (921, 1013), (928, 1009), (928, 1007),
           (934, 996), (936, 992), (936, 992), (936, 991))
_STONE = [(0, 702, 1920, 755), (934, 748, 984, 1080),
          *((left - _SHADE, top, right + _SHADE, top + _STEP) for top, (left, right) in zip(count(_TOP, _STEP), _CORBEL))]
# Left, top, right, bottom of each box: scoreboard, both ball counts, both arrows, period number.
_BOARD = np.array([(449, 14, 1471, 128), (35, 67, 231, 114), (1690, 67, 1886, 114),
                   (302, 67, 348, 114), (1573, 67, 1619, 114), (899, 128, 1021, 166)], dtype=float)
BOXES = np.array([*_BOARD, *_STONE], dtype=float)
# In playoffs, two more rows of team numbers are below the scoreboard.
_TEAM_ROWS = np.array([(449, 128, 781, 166), (1142, 128, 1471, 166)], dtype=float)
_VIVID = 60                          # least red-blue difference in those rows; the stands or carpet stay under 35
# Event name, over the lower half of the small views: at regular events, and in the Championship divisions.
_NAME_BARS = np.array([(622, 1013, 1297, 1065), (510, 982, 1410, 1057)], dtype=float)
_DARK, _PLAIN = 60, 6                # name bars are plain and dark: max mean brightness and SD above and below the text
_COVERED = 0.7                       # within this many radii of a box, a tenth or more is hidden and the center shifts


def boxes(image: np.ndarray, stone: bool = True) -> np.ndarray:
    """The boxes in this picture (n, 4).

    stone says whether the stone border is there. After the match the broadcast often switches to the main camera in
    full screen, without it.
    """
    found = [BOXES if stone else _BOARD]
    colors = [image[160:163, int(left) + 3:int(right) - 3].mean(axis=(0, 1)) for left, _, right, _ in _TEAM_ROWS]
    if all(abs(color[0] - color[2]) > _VIVID for color in colors):
        found.append(_TEAM_ROWS)
    for bar in _NAME_BARS:
        left, top, right, bottom = bar.astype(int)
        edges = image[np.r_[top + 3:top + 7, bottom - 7:bottom - 3], left + 4:right - 4]
        if edges.mean() < _DARK and edges.std(axis=(0, 1)).max() < _PLAIN:
            found.append(bar[None])
    return np.concatenate(found)


def usual(seen: Sequence[np.ndarray]) -> np.ndarray:
    """Keep the boxes that are there in most of the frames; the scoreboard may be missing at the start and end."""
    every, times = np.unique(np.concatenate(seen), axis=0, return_counts=True)
    return every[2 * times > len(seen)]


@njit(cache=True)
def hides(boxes, x, y, radius):
    """Whether a box covers part of a ball with this radius and its center at (x, y)."""
    for k in range(len(boxes)):
        beside, above = max(boxes[k, 0] - x, x - boxes[k, 2], 0.0), max(boxes[k, 1] - y, y - boxes[k, 3], 0.0)
        if beside * beside + above * above < (_COVERED * radius) ** 2:
            return True
    return False


@njit(cache=True)
def covered(boxes, xy, radius):
    result = np.zeros(len(xy), np.bool_)
    for i in range(len(xy)):
        result[i] = hides(boxes, xy[i, 0], xy[i, 1], radius[i])
    return result


def visible(camera: Camera, view: str, boxes: np.ndarray, position: np.ndarray) -> np.ndarray:
    """Whether this view should be able to see a ball at each of these positions."""
    uv, depth = camera.project(position)
    radius = camera.f * BALL_RADIUS / np.maximum(depth, 0.1)
    x, y, width, height = REGIONS[view]
    middle, half = (x + width / 2, y + height / 2), np.array([width / 2, height / 2])
    inside = (depth > 0.3) & (np.abs(uv - middle) < half - radius[:, None]).all(axis=1)
    return inside & ~covered(boxes, uv, radius)


def hidden(cameras: Mapping[str, Camera], boxes: np.ndarray, alliance: str) -> float:
    """Share of the space above this alliance's HUB opening that no view can see (behind graphics or off screen)."""
    places = above_hub(alliance)
    return 1 - float(np.any([visible(camera, view, boxes, places) for view, camera in cameras.items()], axis=0).mean())
