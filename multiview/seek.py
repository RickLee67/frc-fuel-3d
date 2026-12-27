"""Find a ball in the views that missed it.

A single view can't measure depth well, so the predicted position can be tens of pixels off in another view, too far to
claim the detections there (see extend.py). But the error is mostly in one direction (along the line of sight of that
camera), so this scans along it. Every position is a complete route, and only the right one stays on top of detections
all the way.

Tested on 1,139 flights that two views saw, by hiding one of the views: this found 56% of them again, with less than 2%
of those wrong. With that view's time shifted by half a second there should be nothing to find, and 0.6% were found.
"""
from __future__ import annotations

import numpy as np

from . import flight
from ._jit import njit
from .camera import project_one
from .field import BALL_RADIUS
from .sight import hides

_WIDE = 4.0                # how many standard deviations to scan to each side
_STEP = 2.0                # pixels to move per step
_MOST_STEPS = 60
_LANE = 14.0               # only look at detections this close to a possible route (px)
_AROUND = 80.0             # clutter density comes from confident detections within this distance (px)
_CONFIDENT = 0.3
_MATCH = 4.0               # most standard deviations between a detection and the route
_SLACK = 1.0               # extra error allowed on top of the detection noise (px)
_BLUR = 15.0               # cap on the error outside the scan direction (px)
_SEEN = 0.5                # probability of detecting the ball in a frame when it is in the picture
_MISSING = 0.5             # misses often come in a row (something is in the way), so each counts only this much
_MOST = 6.0                # most log-odds one detection can add, so that a few can't decide the result
LEAST = 4                  # fewest detections a route has to cover


@njit(cache=True)
def _seen(params, q, intrinsics, rotation, translation):
    """x, y and radius (px) of the route at each time, with rolling shutter; nan if behind the camera."""
    position, velocity, _ = flight._evaluate(params, q)
    out = np.full((len(q), 3), np.nan)
    for i in range(len(q)):
        x, y, z = position[i]
        u, v, depth, ppr, distance = project_one(intrinsics, rotation, translation, x, y, z)
        if depth < 0.3:
            continue
        late = intrinsics[5] * (v - intrinsics[2]) / 1000 / flight.FPS
        u, v, depth, ppr, distance = project_one(intrinsics, rotation, translation, x + late * velocity[i, 0],
                                                 y + late * velocity[i, 1], z + late * velocity[i, 2])
        out[i] = u, v, ppr * BALL_RADIUS / distance
    return out


@njit(cache=True)
def _within(place, rect):
    """Whether place is inside rect (x, y, width, height)."""
    return rect[0] < place[0] < rect[0] + rect[2] and rect[1] < place[1] < rect[1] + rect[3]


@njit(cache=True)
def _across(params, q, rotation, translation):
    """How the ball's position across the line of sight depends on each unknown, and its distance.

    At each time: meters to the side and up or down per unit of each unknown (n, 2, 10), and the distance to the camera.
    """
    position, _, slope = flight._evaluate(params, q)
    count = len(q)
    ray, distance = np.empty((count, 3)), np.empty(count)
    centre = rotation.T @ translation                       # minus the camera position
    for i in range(count):
        away = position[i] + centre
        distance[i] = np.sqrt((away**2).sum())
        ray[i] = away / distance[i]
    side = flight._side_vectors(ray)
    change = np.zeros((count, 2, flight._UNKNOWNS))
    for i in range(count):
        for k in range(2):
            for j in range(3):
                change[i, k, j] = side[i, k, j]
                for m in range(5):
                    change[i, k, 3 + m] += side[i, k, j] * slope[i, j, m]
    return change, distance


@njit(cache=True)
def _softest(change, cov):
    """How much each unknown changes for one standard deviation along the least certain direction in the picture."""
    spread = change @ cov @ change.T
    _, axes = np.linalg.eigh(spread)
    worst = np.ascontiguousarray(axes[:, 1])
    return cov @ change.T @ worst / np.sqrt(max(worst @ spread @ worst, 1e-12))


@njit(cache=True)
def _to_lane(x, y, lanes):
    """Distance from a point to a polyline.

    lanes are the projections of the different scan positions at the same time, joined by straight lines.
    """
    nearest = np.inf
    for k in range(len(lanes) - 1):
        ax, ay, bx, by = lanes[k, 0], lanes[k, 1], lanes[k + 1, 0], lanes[k + 1, 1]
        if np.isnan(ax) or np.isnan(bx):
            continue
        dx, dy = bx - ax, by - ay
        along = min(max(((x - ax) * dx + (y - ay) * dy) / max(dx * dx + dy * dy, 1e-9), 0.0), 1.0)
        nearest = min(nearest, np.hypot(x - ax - along * dx, y - ay - along * dy))
    return nearest


@njit(cache=True)
def route(params, cov, q, intrinsics, rotation, translation, rect, boxes, sigma, first, xy, radius, score, doubt, rough, free):
    """Find the route that looks most like this ball.

    Returns the log-odds (that the detections on it are this ball, not clutter that happens to be there) and which
    detections it covers.

    q is the time of each frame relative to the reference time of the flight (s), and frame i has detections
    first[i]:first[i + 1]. rect is the area of this view and boxes are the broadcast graphics over it; not finding the
    ball behind one of them doesn't count against the route. doubt is the log-odds that a detection is a real ball,
    based on its confidence, and at most 0. rough is the extra error of unclear detections (px). free marks the
    detections that may be taken.
    """
    nothing = -np.inf, np.zeros(0, np.int64)
    count = len(q)
    change, distance = _across(params, q, rotation, translation)
    middle, along, lanes = count // 2, np.zeros(flight._UNKNOWNS), np.empty((count, 5, 3))
    low, high = 0, count
    for _ in range(2):                                      # then again from the middle of its time in the picture
        along = _softest(change[middle], cov)
        inside = np.zeros(count, np.bool_)
        for k in range(5):
            lanes[:, k] = _seen(params + (k - 2) * _WIDE / 2 * along, q, intrinsics, rotation, translation)
            for i in range(count):
                inside[i] |= _within(lanes[i, k], rect)
        visible = np.flatnonzero(inside)
        if len(visible) < LEAST:
            return nothing
        low, middle, high = visible[0], visible[len(visible) // 2], visible[-1] + 1

    # The most pixels the scan moves the ball per standard deviation, and the detections near possible routes.
    # The list gets a 0 and is cleared again, so that the compiler knows it holds integers.
    moves, near, cut, crowd = 0.0, [0], np.zeros(count + 1, np.int64), np.zeros(count)
    near.clear()
    for i in range(low, high):
        for k in range(4):
            hop = np.hypot(lanes[i, k + 1, 0] - lanes[i, k, 0], lanes[i, k + 1, 1] - lanes[i, k, 1])
            if np.isfinite(hop):
                moves = max(moves, hop / (_WIDE / 2))
        for j in range(first[i], first[i + 1]):
            if free[j]:
                apart = _to_lane(xy[j, 0], xy[j, 1], lanes[i])
                crowd[i] += apart < _AROUND and score[j] > _CONFIDENT
                if apart < _LANE:
                    near.append(j)
        cut[i + 1] = len(near)
    if len(near) < LEAST or moves <= 0:
        return nothing

    rest = cov - np.outer(along, along)
    steps = min(max(int(np.ceil(_WIDE * moves / _STEP)), 1), _MOST_STEPS)
    pace = _WIDE * moves / steps
    area = 2 * _AROUND * 2 * _WIDE * moves + np.pi * _AROUND**2
    # Error of each frame that the scan doesn't cover, and how dense the clutter is there.
    blur, clutter = np.zeros(count), np.zeros(count)
    for i in range(low, high):
        spread = change[i] @ rest @ change[i].T
        wide = (spread[0, 0] + spread[1, 1]) / 2 + np.hypot((spread[0, 0] - spread[1, 1]) / 2, spread[0, 1])
        x, y, z = flight._evaluate(params, q[i:i + 1])[0][0]
        ppr = project_one(intrinsics, rotation, translation, x, y, z)[3]
        blur[i] = min(np.sqrt(max(wide, 0.0)) * ppr / distance[i], _BLUR)
        clutter[i] = np.log(max(crowd[i], 0.3) / area)
    absent = np.log(1 - _SEEN) * _MISSING

    best, chosen = nothing
    for step in range(-steps, steps + 1):
        off = step * _WIDE / steps
        path = _seen(params + off * along, q[low:high], intrinsics, rotation, translation)
        total, taken = -off * off / 2, [0]
        taken.clear()
        for i in range(low, high):
            x, y, size = path[i - low]
            if not _within(path[i - low], rect) or hides(boxes, x, y, size):
                continue
            gain, which = -np.inf, -1
            for j in near[cut[i]:cut[i + 1]]:
                square = (xy[j, 0] - x) ** 2 + (xy[j, 1] - y) ** 2
                spread = sigma**2 + _SLACK**2 + blur[i] ** 2 + (pace / 2) ** 2 + rough[j] ** 2
                if square > _MATCH**2 * spread:
                    continue
                odd = np.log(radius[j] / size) ** 2 / (flight._SIZE_BIAS**2 + flight._SIZE_JITTER**2 + (flight._SIZE_PIXELS / size) ** 2)
                fits = -np.log(2 * np.pi * spread) - square / spread / 2 - 2.5 * np.log(1 + odd / 4) + doubt[j]
                if fits > gain:
                    gain, which = fits, j
            gain = min(gain - clutter[i] + np.log(_SEEN), _MOST)
            if gain > absent:
                total += gain
                taken.append(which)
            else:
                total += absent
        if total > best:
            best, chosen = total, np.array(taken, dtype=np.int64)
    return best, chosen
