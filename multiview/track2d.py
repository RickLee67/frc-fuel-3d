"""2D tracks in one view: link the balls detected in each frame into pieces of motion.

Each track predicts its next position from its last few points and only accepts a detection that is nearby and about the
same size; the closest goes first. A new track has to find points that fit projectile motion in four of five frames in a
row, which keeps it from linking the wrong balls in a dense stream. A broken track is better than a wrong one here,
because the physics model joins the pieces later.

How far the ball is from the camera isn't known yet, but gravity can already help. A ball farther away looks smaller and
falls more slowly in the image, both by the same factor, so its downward acceleration is always the same multiple of its
radius.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import numpy as np

from ._jit import njit
from .field import BALL_RADIUS
from .flight import GRAVITY
from .sight import NOTHING, hides

_HISTORY = 8
_CAPACITY = 512        # most tracks followed at once
_SEED_SPAN = 8.0       # the frames checked to start a track may span at most this long (1/60 s)
_MIN_TRAVEL = 12.0     # a track whose ends are closer than this (px) counts as not flying
_MIN_SPEED = 1.0       # a ball must move at least this fast to start a track (px per 1/60 s)
_PULL = -GRAVITY[2] / BALL_RADIUS / 60**2          # downward acceleration in radii per (1/60 s)^2
_LOOSE = 0.5           # how far off (as a ratio) the real one can be: drag, and moving toward or away from the camera
_JITTER = 0.6          # error of a ball center (px)
_BEHIND = 16.0         # longest wait for a ball to come out from behind the graphics (1/60 s)
_FADES = 0.5           # predictions fade while waiting: a wait as long as it was seen widens the gate by this share


@dataclass(frozen=True)
class TrackParams:
    max_speed: float     # px per 1/60 s
    gate: float          # most px between a prediction and a detection
    max_gap: int         # a track ends after missing more frames in a row than this
    min_length: int


# The small view cameras are close to the balls, so balls move faster and jitter more there.
DEFAULTS = {
    "main": TrackParams(max_speed=25.0, gate=2.5, max_gap=2, min_length=5),
    "left": TrackParams(max_speed=60.0, gate=5.0, max_gap=2, min_length=5),
    "right": TrackParams(max_speed=60.0, gate=5.0, max_gap=2, min_length=5),
}


@dataclass(frozen=True)
class Tracklet:
    """One 2D track. index is where its detections are in the input arrays."""

    time: np.ndarray
    xy: np.ndarray
    radius: np.ndarray
    index: np.ndarray
    score: np.ndarray

    def __len__(self) -> int:
        return len(self.time)

    def part(self, begin: int, end: int) -> Tracklet:
        return Tracklet(*(getattr(self, name)[begin:end] for name in self.__dataclass_fields__))


@njit(cache=True)
def turns(time, xy, radius):
    """How much the velocity changes at each point, in sigmas.

    The nearest few points on each side are fitted with the same acceleration but separate velocities. The value is
    large where the ball bounced off something or the track switched to another ball.
    """
    result = np.zeros(len(time))
    row = np.empty(4)
    for c in range(3, len(time) - 2):
        begin, end = max(0, c - _HISTORY), min(len(time), c + _HISTORY)
        middle, pull = (time[c - 1] + time[c]) / 2, _PULL * radius[begin:end].mean()
        normal, right = np.zeros((4, 4)), np.zeros((4, 2))         # unknowns: position, both velocities, acceleration/2
        for i in range(begin, end):
            q = time[i] - middle
            row[:] = 1.0, min(q, 0.0), max(q, 0.0), q * q
            for j in range(4):
                normal[j] += row[j] * row
                right[j] += row[j] * (xy[i] - xy[c])
        belief = (2 * _JITTER / (_LOOSE * pull)) ** 2
        normal[3, 3] += belief
        right[3, 1] += belief * pull / 2
        inverse = np.linalg.inv(normal)
        solved = inverse @ right
        squares = 0.0
        for i in range(begin, end):
            q = time[i] - middle
            squares += ((xy[i] - xy[c] - solved[0] - min(q, 0.0) * solved[1] - max(q, 0.0) * solved[2] - q * q * solved[3]) ** 2).sum()
        noise = max(_JITTER**2, squares / (2 * (end - begin) - 7)) if end - begin > 4 else _JITTER**2
        unsure = noise * (inverse[1, 1] + inverse[2, 2] - 2 * inverse[1, 2])
        result[c] = np.sqrt(((solved[2] - solved[1]) ** 2).sum() / unsure)
    return result


@njit(cache=True)
def _predict(times, points, count, now, pull):
    """Extrapolate the latest points by least squares, with constant acceleration in each direction. Returns (x, y).

    The acceleration has a prior: pull downward and 0 sideways. It matters with few points; with more, the data decide.
    """
    last = times[count - 1]
    s1 = s2 = s3 = s4 = 0.0
    x0 = x1 = x2 = y0 = y1 = y2 = 0.0
    for i in range(count):
        q = times[i] - last
        x, y = points[i, 0], points[i, 1]
        s1 += q
        s2 += q * q
        s3 += q * q * q
        s4 += q * q * q * q
        x0 += x
        x1 += q * x
        x2 += q * q * x
        y0 += y
        y1 += q * y
        y2 += q * q * y
    belief = (2 * _JITTER / (_LOOSE * pull)) ** 2
    s4 += belief
    y2 += belief * pull / 2
    # The inverse of the normal equations times (1, q, q^2) gives three weights.
    q = now - last
    c00, c01, c02 = s2 * s4 - s3 * s3, s2 * s3 - s1 * s4, s1 * s3 - s2 * s2
    c11, c12, c22 = count * s4 - s2 * s2, s1 * s2 - count * s3, count * s2 - s1 * s1
    scale = 1.0 / (count * c00 + s1 * c01 + s2 * c02)
    a = (c00 + c01 * q + c02 * q * q) * scale
    b = (c01 + c11 * q + c12 * q * q) * scale
    c = (c02 + c12 * q + c22 * q * q) * scale
    return a * x0 + b * x1 + c * x2, a * y0 + b * y1 + c * y2


@njit(cache=True)
def _nearest(xy, begin, end, x, y):
    """The detection from begin to end - 1 nearest to (x, y): distance and index, or infinity and -1 if none."""
    best, found = np.inf, -1
    for i in range(begin, end):
        dx, dy = xy[i, 0] - x, xy[i, 1] - y
        squared = dx * dx + dy * dy
        if squared < best:
            best, found = squared, i
    return np.sqrt(best), found


class Slots(NamedTuple):
    """Tracks in progress. Each slot keeps the last points of one track (up to _HISTORY)."""

    times: np.ndarray
    points: np.ndarray
    count: np.ndarray
    size: np.ndarray             # smoothed radius
    missed: np.ndarray
    name: np.ndarray             # track number, -1 if the slot is free


def new_slots() -> Slots:
    return Slots(np.zeros((_CAPACITY, _HISTORY)), np.zeros((_CAPACITY, _HISTORY, 2)), np.zeros(_CAPACITY, np.int64),
                 np.zeros(_CAPACITY), np.zeros(_CAPACITY, np.int64), np.full(_CAPACITY, -1))


@njit(cache=True)
def _advance(slots, label, xy, radius, begin, end, now, gate, max_gap, boxes):
    """Link detections begin to end - 1 to the existing tracks, closest first."""
    pairs = []
    hidden, taken = np.zeros(_CAPACITY, np.bool_), np.zeros(_CAPACITY, np.bool_)
    for slot in range(_CAPACITY):
        if slots.name[slot] < 0:
            continue
        count = slots.count[slot]
        gap = now - slots.times[slot, count - 1]
        x, y = _predict(slots.times[slot], slots.points[slot], count, now, _PULL * slots.size[slot])
        hidden[slot] = gap < _BEHIND and hides(boxes, x, y, slots.size[slot])
        limit = gate * max(1.0, 0.7 + 0.3 * gap) * (1.4 if count < 6 else 1.0)
        for i in range(begin, end):
            dx, dy = xy[i, 0] - x, xy[i, 1] - y
            squared = dx * dx + dy * dy
            if squared <= limit * limit and 0.55 < radius[i] / slots.size[slot] < 1.8:
                pairs.append((squared, slot, i))
    pairs.sort()
    for _, slot, i in pairs:
        if taken[slot] or label[i] >= 0:
            continue
        taken[slot] = True
        label[i] = slots.name[slot]
        if slots.count[slot] == _HISTORY:
            slots.times[slot, :-1] = slots.times[slot, 1:].copy()
            slots.points[slot, :-1] = slots.points[slot, 1:].copy()
            slots.count[slot] -= 1
        slots.times[slot, slots.count[slot]] = now
        slots.points[slot, slots.count[slot]] = xy[i]
        slots.count[slot] += 1
        slots.size[slot] = 0.8 * slots.size[slot] + 0.2 * radius[i]
    for slot in range(_CAPACITY):
        if taken[slot]:
            slots.missed[slot] = 0
        elif not hidden[slot]:                       # behind the graphics, not being seen is expected
            slots.missed[slot] += 1
        if slots.missed[slot] > max_gap:
            slots.name[slot] = -1


@njit(cache=True)
def _begin(slots, label, xy, radius, start, moments, k, max_speed, gate, names, boxes):
    """Start a track at an unlinked detection if four of five frames, its own included, fit projectile motion.

    Frames where the ball should be behind the graphics don't count toward the five. Returns how many track numbers have
    been given out.
    """
    slot = 0
    now = moments[k]
    last = k + 1
    while last + 1 < len(moments) and last < k + 4 and moments[last + 1] - now <= _SEED_SPAN:
        last += 1
    for i in range(start[k], start[k + 1]):
        if label[i] >= 0:
            continue
        half = 0.5 * _PULL * radius[i]
        best, best_vx, best_vy = 0.0, 0.0, 0.0
        for second in range(k + 1, min(k + 3, last)):
            for j in range(start[second], start[second + 1]):
                gap = moments[second] - now
                vx, vy = (xy[j, 0] - xy[i, 0]) / gap, (xy[j, 1] - xy[i, 1]) / gap - half * gap
                squared = vx * vx + vy * vy
                if not _MIN_SPEED**2 < squared < max_speed**2 or not 0.6 < radius[j] / radius[i] < 1.7:
                    continue
                score, hits, looks, unseen, known = 0.0, 0, last - second, 0.0, gap
                for later in range(second + 1, len(moments)):
                    gap = moments[later] - now
                    if looks == 0 or gap - unseen > _SEED_SPAN or unseen > _BEHIND:
                        break
                    x, y = xy[i, 0] + vx * gap, xy[i, 1] + (vy + half * gap) * gap
                    if hides(boxes, x, y, radius[i]):
                        unseen += moments[later] - moments[later - 1]
                        continue
                    looks -= 1
                    wide = gate * (1 + _FADES * unseen / known)
                    error, m = _nearest(xy, start[later], start[later + 1], x, y)
                    if error > wide:
                        continue
                    known = gap
                    hits += 1
                    score += gate * (2 - error / wide)       # one more point usually beats a closer fit
                    vx, vy = (xy[m, 0] - xy[i, 0]) / gap, (xy[m, 1] - xy[i, 1]) / gap - half * gap
                if hits >= 2 and score > best:
                    best, best_vx, best_vy = score, vx, vy
        if best == 0.0:
            continue
        while slot < _CAPACITY and slots.name[slot] >= 0:
            slot += 1
        if slot == _CAPACITY:
            break
        # Add a made-up previous point, so the next step can already predict.
        step = moments[k + 1] - now
        slots.times[slot, 0], slots.times[slot, 1] = now - step, now
        slots.points[slot, 0, 0], slots.points[slot, 0, 1] = xy[i, 0] - best_vx * step, xy[i, 1] - (best_vy - half * step) * step
        slots.points[slot, 1] = xy[i]
        slots.count[slot], slots.size[slot], slots.missed[slot], slots.name[slot] = 2, radius[i], 0, names
        label[i] = names
        names += 1
    return names


@njit(cache=True)
def _link(slots, time, xy, radius, start, max_speed, gate, max_gap, boxes):
    """The track number of each detection, -1 if none. start[k] is the first detection at moment k."""
    label = np.full(len(time), -1)
    names = 0
    moments = time[start[:-1]]
    for k in range(len(moments)):
        _advance(slots, label, xy, radius, start[k], start[k + 1], moments[k], gate, max_gap, boxes)
        if k + 3 < len(moments) and moments[k + 3] - moments[k] <= _SEED_SPAN:
            names = _begin(slots, label, xy, radius, start, moments, k, max_speed, gate, names, boxes)
    return label


def build(time: np.ndarray, xy: np.ndarray, radius: np.ndarray, params: TrackParams, score: np.ndarray | None = None,
          boxes: np.ndarray = NOTHING) -> list[Tracklet]:
    """Link the detections of one view into tracks.

    time is in 1/60 s (fractions are fine) and must be sorted. Without score, every detection counts as certain. boxes
    are the broadcast graphics on top of the frame; a ball that flies behind them and comes out again is still the same
    track.
    """
    time = np.asarray(time, dtype=float)
    if len(time) == 0:
        return []
    if (np.diff(time) < 0).any():
        raise ValueError("detections must be sorted by time")
    xy = np.ascontiguousarray(xy, dtype=float)
    radius = np.maximum(np.asarray(radius, dtype=float), 1e-3)
    score = np.ones(len(time)) if score is None else score
    start = np.concatenate([[0], np.flatnonzero(np.diff(time)) + 1, [len(time)]])
    label = _link(new_slots(), time, xy, radius, start, params.max_speed, params.gate, params.max_gap, boxes)

    order = np.argsort(label, kind="stable")
    order = order[label[order] >= 0]
    tracks = []
    for index in np.split(order, np.flatnonzero(np.diff(label[order])) + 1):
        if len(index) < params.min_length:
            continue
        if np.linalg.norm(xy[index[-1]] - xy[index[0]]) < _MIN_TRAVEL:
            continue
        tracks.append(Tracklet(time[index], xy[index], radius[index], index, score[index]))
    return tracks
