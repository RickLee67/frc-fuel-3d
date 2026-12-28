"""How far each small view lags behind the main view, and how that changes over time.

The small views reach the broadcast desk over a network. Now and then a frame is lost or repeated, and the lag stays
different by that much afterwards. At some events the small cameras run at 60 fps and the broadcast at 59.94 fps, so the
lag drifts steadily and jumps back once it adds up to a whole frame. Two kinds of evidence are used:

- Where the same ball is in the main view and in a small view, turned into a time difference. This gives the lag itself,
  but every ball has its own error (motion blur, camera calibration).
- All balls in a small view moving a bit too far or not far enough at the same moment. This only gives how much the lag
  changed, but it tells exactly at which frame.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace

import numpy as np

from ._jit import njit
from .track2d import Tracklet

_RANGE = 4.0                # the delay normally stays this close to its median (1/60 s)
_BEYOND = 5                 # widen the range only when at least this many balls lie further away
_GRID = 0.05
_CREEP = 1.5                # cost of the lag creeping by one step of _GRID
_JUMP, _BROKEN, _SMALL = 8.0, 2.0, 12.0      # cost of a jump: whole frames, extra if not whole, under half a frame
_STRAY = 0.05               # probability that a pair of balls is mismatched, so its lag could be anything
UNSTEADY = (0.1, 0.35)      # scatter of a ball's lag beyond its fit error, estimated from the data within these limits

# The camera and the broadcast either run at the same rate, or one runs at 60 Hz and the other at 59.94 Hz.
# Keys: how much the lag grows per 1/60 s. Values: how much better the score must be than at equal rates. In 40
# matches the lag kept shrinking in 18 and kept growing in only 1.
_DRIFTS = {0.0: 0.0, -1 / 1001: 3.0, 1 / 1001: 6.0}

_HALF, _LEAST = 6, 3        # frames to look at on each side of a step, and the fewest needed
_BRISK = 1.5                # a ball must move at least this many px per 1/60 s for a slip to show
_JITTER = 0.35              # the position in each frame is off by at least this much (px)
_LAPSE, _LAPSE_SPREAD = 0.1, 1.5             # probability that a track has the wrong ball, and the SD of its slip then


@dataclass(frozen=True)
class ViewClock:
    """How far one small view lags behind the main view over time."""

    time: np.ndarray
    level: np.ndarray            # lag at each time (both in 1/60 s, one entry per 1/60 s)
    pairs: int
    unsteady: float = UNSTEADY[0]                  # SD of each ball's lag around the curve; motion blur raises it

    def at(self, time: float | np.ndarray) -> np.ndarray:
        """Lag of this view at these times; both are in 1/60 s."""
        nearest = np.rint(np.asarray(time, dtype=float) - self.time[0]).astype(int)
        return self.level[np.clip(nearest, 0, len(self.level) - 1)]


def constant(delay: float) -> ViewClock:
    return ViewClock(np.zeros(1), np.full(1, delay), 0)


SYNCHRONOUS = constant(0.0)


def step_sizes(tracks: Sequence[Tracklet]) -> np.ndarray:
    """Measure at every frame whether each track moved a bit too far or not far enough.

    Returns (n, 3): time of the later frame, the slip in 1/60 s (positive means it moved too little, so everything from
    this frame on is older), and its SD.
    """
    tracks = [track for track in tracks if len(track) >= 2 * _LEAST]
    if not tracks:
        return np.zeros((0, 3))
    last = np.cumsum([len(track) for track in tracks])
    return np.array(_steps(np.concatenate([track.time for track in tracks]), np.concatenate([track.xy for track in tracks]),
                           np.append(0, last[:-1]), last)).reshape(-1, 3)


@njit(cache=True)
def _steps(time, xy, first, last):
    """Run _slip at every frame of each track (points first[i] to last[i] - 1), skipping those it can't measure."""
    rows = []
    for begin, end in zip(first, last):
        for k in range(begin + _LEAST, end - _LEAST + 1):
            a, b = max(k - _HALF, begin), min(k + _HALF, end)
            if time[b - 1] - time[a] > 4 * _HALF + 6 or time[k] - time[k - 1] > 4.5:       # the track has a gap
                continue
            slip, sigma = _slip(time[a:b], xy[a:b], k - a)
            if sigma < np.inf:
                rows.append((time[k], slip, sigma))
    return rows


@njit(cache=True)
def _slip(time, xy, middle):
    """Fit one parabola to these frames, together with a time slip that starts at frame middle.

    Returns the slip in 1/60 s and its SD, which is infinite if the ball moves too slowly to tell.
    """
    s = (time - time[middle]) / 10
    basis = np.empty((len(s), 3))                          # orthonormal basis of 1, s, s^2
    for i in range(3):
        column = s**i
        for j in range(i):
            column = column - (column @ basis[:, j]) * basis[:, j]
        basis[:, i] = column / np.sqrt(column @ column)
    rest = _unexplained(xy, basis)
    slip, shape = 0.0, np.zeros(xy.shape)                  # shape: how far each point moves per 1/60 s of slip
    for _ in range(3):                                     # speed needs the path without the slip, hence a few rounds
        straight = xy - slip * shape
        for c in range(2):
            path = np.zeros(len(s))
            for i in range(3):
                path += (straight[:, c] @ basis[:, i]) * basis[:, i]
            shape[:, c] = np.where(s >= 0, -_speed(time, path), 0.0)
        free = _unexplained(shape, basis)
        top, bottom = 0.0, 0.0
        for c in range(2):
            top += rest[:, c] @ free[:, c]
            bottom += free[:, c] @ free[:, c]
        if bottom < 1e-9:
            return 0.0, np.inf
        slip = top / bottom
    if shape[middle, 0] ** 2 + shape[middle, 1] ** 2 < _BRISK**2:
        return 0.0, np.inf
    left = 0.0
    for c in range(2):
        left += ((rest[:, c] - slip * free[:, c]) ** 2).sum()
    noise = np.sqrt(left / max(2 * len(s) - 7, 1))
    return slip, max(noise, _JITTER) / np.sqrt(bottom)


@njit(cache=True)
def _unexplained(xy, basis):
    """The part of xy that a parabola can't explain."""
    rest = xy.copy()
    for c in range(2):
        for i in range(3):
            rest[:, c] -= (rest[:, c] @ basis[:, i]) * basis[:, i]
    return rest


@njit(cache=True)
def _speed(time, path):
    """Speed along the path in px per 1/60 s, from the points before and after."""
    speed = np.empty(len(time))
    for i in range(len(time)):
        lo, hi = max(i - 1, 0), min(i + 1, len(time) - 1)
        speed[i] = (path[hi] - path[lo]) / (time[hi] - time[lo])
    return speed


def joined(parts: Sequence[np.ndarray]) -> np.ndarray:
    """Join the ball pairs measured in different parts of the video.

    Every part numbers its pairs from 0, so the numbers are shifted to keep different balls apart.
    """
    before = np.cumsum([0] + [len(rows) for rows in parts[:-1]])                       # never more pairs than rows
    return np.concatenate([rows + [0.0, 0.0, 0.0, count] for rows, count in zip(parts, before)])


def each_ball(rows: np.ndarray) -> np.ndarray:
    """Mean (time, lag, SD) of each ball pair; rows come from associate.measure_delays."""
    if not len(rows):
        return np.zeros((0, 3))
    _, pair = np.unique(rows[:, 3], return_inverse=True)
    weight = rows[:, 2]**-2.0
    total = np.bincount(pair, weight)
    return np.stack([*(np.bincount(pair, weight * rows[:, k]) / total for k in (0, 1)), total**-0.5], axis=1)


def follow(measured: dict[str, np.ndarray], steps: dict[str, np.ndarray]) -> dict[str, ViewClock]:
    """Work out each view's clock for the whole match from the lag of every ball pair and from every step.

    measured comes from associate.measure_delays and steps from step_sizes. A view with fewer than three pairs counts as
    in sync. Both small views of a match use the same kind of camera, so all balls together decide whether the frame
    rate differs from the broadcast, but each view decides for itself when it jumps.
    """
    balls = {view: rows for view, points in measured.items() if len(rows := each_ball(points)) >= 3}
    centre = {view: float(np.median(rows[:, 1])) for view, rows in balls.items()}
    # The curve isn't known yet, so compare each pair with the next one. Both have errors, so the SD of the
    # difference is sqrt(2) times that of one pair.
    noise = {view: _spread(np.diff(rows[np.argsort(rows[:, 0]), 1]) / np.sqrt(2)) for view, rows in balls.items()}
    best, clocks = -np.inf, {}
    for drift, rare in _DRIFTS.items():
        paths = {view: _path(measured[view], steps.get(view, np.zeros((0, 3))), centre[view], noise[view], drift) for view in balls}
        score = sum(one for one, _ in paths.values()) - rare
        if score > best:
            best, clocks = score, {view: clock for view, (_, clock) in paths.items()}
    found = dict.fromkeys(measured, SYNCHRONOUS)
    for view, clock in clocks.items():
        time, delay, _ = balls[view].T
        found[view] = replace(clock, unsteady=_spread(delay - clock.at(time)))
    return found


def _spread(away: np.ndarray) -> float:
    """SD of balls that are this far from the curve; based on the median, so mismatched pairs don't matter."""
    return float(np.clip(1.483 * np.median(np.abs(away)), *UNSTEADY))


@njit(cache=True)
def _agreement(away, sigma):
    """Score of one measurement: how much better a right match explains it than a mismatch.

    away is its distance from the curve and sigma its SD. If mismatched, any lag is equally likely.
    """
    odds = (1 - _STRAY) / _STRAY * 2 * _RANGE / (np.sqrt(2 * np.pi) * sigma)
    return np.log1p(odds * np.exp(-0.5 * (away / sigma) ** 2))


def _path(rows: np.ndarray, steps: np.ndarray, centre: float, noise: float, drift: float) -> tuple[float, ViewClock]:
    """Find the most likely lag over time with dynamic programming; returns its score and the clock.

    The lag changes by drift every 1/60 s, can slowly creep away from that, and now and then jumps. centre is the rough
    lag, and noise is the scatter of a ball's lag beyond its fit error. Errors along one ball are related, so all its
    points together count as one measurement.
    """
    time, delay, sigma, pair = rows.T
    start = np.floor(time.min())
    cell = np.rint(time - start).astype(np.int64)
    apart = np.sort(np.abs(each_ball(rows)[:, 1] - centre))
    reach = _RANGE
    if len(apart) >= _BEYOND and apart[-_BEYOND] > _RANGE:
        reach = np.ceil(apart[-_BEYOND]) + 1
    levels = np.arange(-reach, reach + _GRID / 2, _GRID)
    _, ball, points = np.unique(pair, return_inverse=True, return_counts=True)
    away = levels - (delay - centre)[:, None]
    reward = np.zeros((cell.max() + 1, len(levels)))
    np.add.at(reward, cell, _agreement(away, np.hypot(sigma, noise)[:, None]) / points[ball][:, None])
    change = np.arange(1 - len(levels), len(levels)) * _GRID
    evidence = _evidence(np.rint(steps[:, 0] - start).astype(np.int64), steps[:, 1], steps[:, 2], change, len(reward))
    natural = np.diff(np.rint(np.arange(len(reward)) * drift / _GRID), prepend=0.0).astype(np.int64)
    score, path = _smoothest(reward, _habit(change), evidence, natural)
    return score, ViewClock(start + np.arange(len(path)), centre + levels[path], len(points))


def _habit(change: np.ndarray) -> np.ndarray:
    """Penalty (as a negative score) for the lag changing this much in 1/60 s.

    Usually it stays put or creeps a little. Sudden jumps are rare, and nearly always by whole frames.
    """
    size = np.abs(change)
    broken = np.minimum(((size - np.rint(size)) / 0.15) ** 2, 1.0)
    return -np.select([size < 0.5 * _GRID, size < 1.5 * _GRID, size < 0.5], [0.0, _CREEP, _SMALL], _JUMP + _BROKEN * broken)


@njit(cache=True)
def _evidence(cell, slip, sigma, change, count):
    """Evidence at each 1/60 s that the lag jumped by each of change, compared with no change.

    slip is how much too far or not far enough each ball moved at that moment, and sigma its SD.
    """
    score = np.zeros((count, len(change)))
    for i in range(len(cell)):
        if not 0 < cell[i] < count:
            continue
        wrong = _LAPSE / _LAPSE_SPREAD * np.exp(-0.5 * (slip[i] / _LAPSE_SPREAD) ** 2) + 1e-300
        still = (1 - _LAPSE) / sigma[i] * np.exp(-0.5 * (slip[i] / sigma[i]) ** 2) + wrong
        for j in range(len(change)):
            if abs(change[j]) < 0.5:                          # a slow creep is too small to see in a single step
                continue
            moved = (1 - _LAPSE) / sigma[i] * np.exp(-0.5 * ((slip[i] - change[j]) / sigma[i]) ** 2) + wrong
            score[cell[i], j] += np.log(moved / still)
    return score


@njit(cache=True)
def _smoothest(reward, habit, evidence, natural):
    """Pick a level at every step so that the total score is highest; returns the total and the levels.

    reward is the score of each level. Going from level a to level b also adds entry b - a + levels - 1 of evidence at
    that step, and the habit score for how far it moved beyond natural[k] levels.
    """
    steps, levels = reward.shape
    back = np.zeros((steps, levels), np.int64)
    score = reward[0].copy()
    for k in range(1, steps):
        move = evidence[k].copy()
        for j in range(len(move)):
            move[j] += habit[min(max(j - natural[k], 0), len(habit) - 1)]
        fresh = np.empty(levels)
        for b in range(levels):
            best, pick = -np.inf, b
            for a in range(levels):
                value = score[a] + move[b - a + levels - 1]
                if value > best:
                    best, pick = value, a
            back[k, b], fresh[b] = pick, best + reward[k, b]
        score = fresh
    path = np.empty(steps, np.int64)
    path[-1] = np.argmax(score)
    for k in range(steps - 1, 0, -1):
        path[k - 1] = back[k, path[k]]
    return score.max(), path
