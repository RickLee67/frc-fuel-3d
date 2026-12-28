"""Find balls dropping out of the four HUB exits directly in the detections.

Normally detections are linked into flights first, and then the flights that start at an exit are picked out. But a ball
from an exit hits the floor in under half a second and is often hidden by robots and piles of balls, and two or three
frames are not enough to link. This works the other way around. The exits don't move and balls come out at about the
same speed, so for any exit and moment it can compute where a dropping ball would appear in every view, and then check
whether there really is one.

Every moment, exit lane and speed is tried, and each detection votes for every guess it fits. The guess with the most
votes is taken first, its detections can't be used again, and then the search goes on for the next ball.
"""
from __future__ import annotations

from collections.abc import Collection
from dataclasses import dataclass, replace
from typing import NamedTuple

import numpy as np
from scipy.special import ndtri
from scipy.stats import qmc

from . import sight
from ._jit import njit
from .camera import VIEWS, Camera
from .extend import ViewPoints
from .field import ALLIANCES, BALL_RADIUS, HUB_HALF_WIDTH, HUB_X, behind_hub, from_hub
from .flight import FPS
from .reconstruct import Reconstruction
from .timebase import TimeBase

# Where a ball is and how fast it moves as it leaves the HUB face (HUB coordinates, m and m/s), measured from
# 6,894 clearly seen balls.
FACE, HEIGHT = -0.597, 0.858
LANES = np.array([-0.436, -0.149, 0.125, 0.42])
SPEED = np.array([-2.02, -0.09, -0.61])                     # out of the exit (negative x), sideways, up
SPREAD = np.array([0.36, 0.33, 0.42])
_TOGETHER = 0.65                                             # correlation: balls that come out faster also fall faster
GRAVITY = 9.66
# a ball's center crosses that face on average this much (s) after the first detection linked into its
# flight
LATE = 0.05

_GUESSES = 200                 # number of velocities to try
_STEP = 1 / 60
_FIRST = -3
_WATCH = np.arange(_FIRST, 26) * _STEP       # from just before the ball comes out until most have hit the floor (s)
_AFLOAT = 0.04                 # a ball whose center is lower than this is on the floor (m)

_NEAR, _BLUR = 0.75, 1.5       # a detection fits within this many radii plus this many pixels of the expected spot
_SIZE = (0.5, 1.8)             # allowed apparent size, as a multiple of the expected one
_UNSEEN = 0.45                 # votes taken off for every frame that should show the ball, seen or not
_ODD = 0.25                    # the more unusual the velocity, the more votes are taken off
_LEAST, _ENOUGH = -2.0, 1.0    # lowest score and fewest votes to accept
# a ball in one place in 60% of new frames (at least 4) within this many either side is on the floor
_WHILE, _MOST, _FEWEST = 8, 0.6, 4
_STILL, _JITTER = 0.15, 1.2                  # "same place" is within this many radii, but at least this many pixels
_MARGIN = 0.6                  # extra time before and after the video (s)
_FILMED = 0.5                  # the exits count as filmed if at least this share of a usual ball's path is visible
_CELL = 12.0                   # cell size (px); each cell lists the guesses near it, so not all have to be compared


@dataclass(frozen=True)
class Drops:
    """Balls found directly at the exits, in the order they were found for each HUB (best first)."""

    alliance: np.ndarray
    time: np.ndarray           # when it left the HUB (s)
    lane: np.ndarray
    velocity: np.ndarray       # (n, 3), HUB coordinates (m/s)
    score: np.ndarray          # votes minus what was taken off
    hits: np.ndarray           # (n, views): frames in which it was seen
    wants: np.ndarray          # (n, views): frames in which it should be visible
    early: np.ndarray          # frames in which it was seen within 0.12 s of coming out
    first: np.ndarray          # first and last time it was seen, relative to coming out (s)
    last: np.ndarray
    off: np.ndarray            # mean squared distance from the expected spot: 0 is dead on, 1 just fits
    uses: np.ndarray           # (m, 3): [drop, flight whose detections it used, how many]

    def __len__(self) -> int:
        return len(self.time)


class _Seen(NamedTuple):
    """All detections near the exits of one HUB, sorted by view, then by time."""

    time: np.ndarray
    xy: np.ndarray
    radius: np.ndarray
    view: np.ndarray
    frame: np.ndarray
    camera: np.ndarray         # index of the camera set, see _Expected
    ball: np.ndarray           # index of its flight, or -1


class _Expected(NamedTuple):
    """What each guess would look like on screen.

    The first three are indexed by camera set (one view while its camera stays put), guess and time step.
    """

    path: np.ndarray
    move: np.ndarray           # pixels moved per time step
    size: np.ndarray           # apparent radius; 0 if not visible
    corner: np.ndarray         # where the grid of cells starts for each camera set
    shape: np.ndarray          # columns and rows of that grid
    behind: np.ndarray         # index in start of the first cell of each camera set
    start: np.ndarray          # index in near where each cell's guesses begin
    near: np.ndarray           # one long list of (guess, time step)


def find(base: TimeBase, found: Reconstruction, first: int = 0, others: Collection[int] = ()) -> Drops:
    """Find the balls that dropped out of either HUB.

    first is the video frame where the analysis starts. others are flights known not to come from an exit; their
    detections are left out.
    """
    owner = {view: np.full(len(points), -1) for view, points in found.points.items()}
    for k, ball in enumerate(found.balls):
        for view, index in ball.points.items():
            owner[view][index] = k
    away = np.array(sorted(others), dtype=int)
    one, other = (_one_hub(base, found, first, alliance, owner, away) for alliance in ALLIANCES)
    other = replace(other, uses=other.uses + (len(one), 0, 0))          # it goes second, so shift its drop numbers
    return Drops(*(np.concatenate([getattr(one, name), getattr(other, name)]) for name in Drops.__dataclass_fields__))


def unfilmed(base: TimeBase, found: Reconstruction, first: int = 0, until: float = np.inf) -> tuple[tuple[str, float, float], ...]:
    """Spans when no view showed an alliance's exits, as (alliance, begin, end) in seconds.

    This includes the time before and after the video, and the broadcast often cuts away as soon as the match ends.
    Everything after until also counts as not filmed: if the video is cut there, later frames don't show what happened
    right after.
    """
    clock, spans = base.time[:, 0] / FPS, []
    for alliance in ALLIANCES:
        place = _paths(alliance, SPEED[None])
        seen = np.zeros((len(clock), len(place)), dtype=bool)
        for view, periods in found.calibration.periods.items():
            for period in periods:
                _, size = _appearance(period.camera, view, found.captions(period), place)
                seen[max(period.start - first, 0):max(period.stop - first, 0)] |= size.ravel() > 0
        filmed = np.flatnonzero((seen.mean(axis=1) >= _FILMED) & (clock < until))
        moments = np.concatenate([[-np.inf], clock[filmed], [np.inf]])
        gaps = np.flatnonzero(np.diff(filmed, prepend=-np.inf, append=np.inf) > 1)
        spans += [(alliance, begin, end) for begin, end in zip(moments[gaps].tolist(), moments[gaps + 1].tolist())]
    return tuple(spans)


def _speeds() -> tuple[np.ndarray, np.ndarray]:
    """Velocities to try and the votes each one costs. A low-discrepancy sequence covers the range evenly."""
    unit = ndtri(np.clip(qmc.Sobol(3, seed=1).random(256)[:_GUESSES], 0.01, 0.99))
    fall = _TOGETHER * unit[:, 0] + np.sqrt(1 - _TOGETHER**2) * unit[:, 2]
    return SPEED + SPREAD * np.stack([unit[:, 0], unit[:, 1], fall], axis=1), _ODD * 0.5 * (unit**2).sum(axis=1)


def _one_hub(base: TimeBase, found: Reconstruction, first: int, alliance: str, owner: dict[str, np.ndarray], away: np.ndarray) -> Drops:
    begin = base.time[0, 0] / FPS - _MARGIN
    moments = int((base.time[-1, 0] / FPS + _MARGIN - begin) / _STEP) + 1
    speeds, odd = _speeds()
    place = _paths(alliance, speeds)
    wants = np.zeros((len(VIEWS), moments, len(LANES) * _GUESSES), np.float32)
    paths, sizes, seen = [], [], []
    for i, view in enumerate(VIEWS):
        points = found.points.get(view)
        if points is None:
            continue
        fresh = np.flatnonzero(base.fresh[:, i])
        for period in found.calibration.periods.get(view, ()):
            path, size = _appearance(period.camera, view, found.captions(period), place)
            shown = size > 0
            if not shown.any():
                continue
            during = fresh[(fresh + first >= period.start) & (fresh + first < period.stop)]
            tick = np.rint((found.seconds(view, base.time[during, i]) - begin) / _STEP).astype(int)
            when = np.bincount(np.clip(tick, 0, moments - 1), minlength=moments)
            _expect(shown[:, _WATCH >= 0], when, wants[i])           # inside the HUB it may be hidden, so no deduction
            low, high = path[shown].min(axis=0) - 25, path[shown].max(axis=0) + 25
            near = np.flatnonzero((points.frame >= period.start) & (points.frame < period.stop)
                                  & (points.xy >= low).all(axis=1) & (points.xy <= high).all(axis=1) & ~np.isin(owner[view], away))
            near = near[~_resting(points.take(near), during + first)]
            some = points.take(near)
            seen.append(_Seen(found.seconds(view, some.time), some.xy, some.radius, np.full(len(near), i), some.frame,
                              np.full(len(near), len(paths)), owner[view][near]))
            paths.append(path)
            sizes.append(size)
    if not paths:
        return _none()
    every = _Seen(*map(np.concatenate, zip(*seen)))
    chosen, moment, score, mine, apart = _search(every._replace(time=every.time - begin), _expected(np.array(paths), np.array(sizes)), wants, odd)
    return _described(alliance, every, begin, speeds, wants, chosen, moment, score, mine, apart)


def _paths(alliance: str, speeds: np.ndarray) -> np.ndarray:
    """Where the ball is at every time step for each lane and velocity (field coordinates).

    Flattened in the order lane, velocity, time.
    """
    lane, speed, time = np.meshgrid(LANES, np.arange(len(speeds)), _WATCH, indexing="ij")
    place = np.stack([FACE + speeds[speed, 0] * time, lane + speeds[speed, 1] * time,
                      HEIGHT + speeds[speed, 2] * time - 0.5 * GRAVITY * time**2], axis=-1).reshape(-1, 3)
    return from_hub(place, alliance)


def _appearance(camera: Camera, view: str, boxes: np.ndarray, place: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Screen position and apparent radius for each guess and time step; the radius is 0 where the ball is hidden."""
    uv, _ = camera.project(place)
    # The small views look from the alliance wall side, so the exits are on the far side of the HUB and a ball
    # only shows once it is past the edge. For a ball still inside the HUB, check whether the exit in front of
    # it is hidden.
    out = np.column_stack([np.clip(place[:, 0], HUB_HALF_WIDTH - HUB_X, HUB_X - HUB_HALF_WIDTH), place[:, 1:]])
    shown = sight.visible(camera, view, boxes, place) & ~behind_hub(camera.center, out) & (place[:, 2] > _AFLOAT)
    distance = np.maximum(np.linalg.norm(place - camera.center, axis=1), 0.1)
    size = np.where(shown, camera.pixels_per_radian(camera.rays(uv)) * BALL_RADIUS / distance, 0)
    return uv.reshape(-1, len(_WATCH), 2), size.reshape(-1, len(_WATCH))


def _resting(points: ViewPoints, fresh: np.ndarray) -> np.ndarray:
    """Which detections are balls lying on the floor: most new frames within _WHILE have a ball in the same place.

    fresh lists the frames with a new image.
    """
    order = np.argsort(points.frame, kind="stable")
    frame = points.frame[order]
    times = np.empty(len(order), dtype=np.int64)
    times[order] = _again(frame, points.xy[order], np.maximum(_STILL * points.radius[order], _JITTER))
    whole = np.searchsorted(fresh, points.frame + _WHILE, side="right") - np.searchsorted(fresh, points.frame - _WHILE)
    return times >= np.maximum(_MOST * whole, _FEWEST)


def _expected(path: np.ndarray, size: np.ndarray) -> _Expected:
    """Split the picture of each camera set into cells and list the guesses that pass near each cell."""
    seen = [one[here > 0] for one, here in zip(path, size)]
    corner = np.array([one.min(axis=0) - 3 * _CELL for one in seen])
    shape = np.array([np.ceil((one.max(axis=0) + 3 * _CELL - low) / _CELL) for one, low in zip(seen, corner)], dtype=int)
    behind = np.concatenate([[0], np.cumsum(shape.prod(axis=1))])
    start, near = _file(path, size, corner, shape, behind)
    return _Expected(path, np.gradient(path, axis=2), size, corner, shape, behind, start, near)


def _none() -> Drops:
    return Drops(np.empty(0, "<U4"), np.zeros(0), np.zeros(0, dtype=int), np.zeros((0, 3)), np.zeros(0), *np.zeros((2, 0, len(VIEWS))), *np.zeros((4, 0)),
                 np.zeros((0, 3), dtype=int))


def _described(alliance: str, seen: _Seen, begin: float, speeds: np.ndarray, wants: np.ndarray, chosen: np.ndarray, moment: np.ndarray,
               score: np.ndarray, mine: np.ndarray, apart: np.ndarray) -> Drops:
    """Put the balls that were found into a Drops.

    mine is the ball each detection went to, or -1. apart is how far it was from the expected spot.
    """
    n = len(chosen)
    if not n:
        return _none()
    used = mine >= 0
    ball, apart, seen = mine[used], apart[used], _Seen(*(each[used] for each in seen))
    time = begin + moment * _STEP
    late = seen.time - time[ball]
    hits = np.zeros((n, len(VIEWS)))
    np.add.at(hits, (ball, seen.view), 1)
    first, last = np.full(n, np.inf), np.full(n, -np.inf)
    np.minimum.at(first, ball, late)
    np.maximum.at(last, ball, late)
    pairs, times = np.unique(np.stack([ball, seen.ball], axis=1)[seen.ball >= 0], axis=0, return_counts=True)
    return Drops(np.full(n, alliance), time, chosen // _GUESSES, speeds[chosen % _GUESSES], score, hits,
                 wants[:, moment, chosen].T.astype(float), np.bincount(ball, late < 0.12, n), first, last,
                 np.bincount(ball, apart, n) / hits.sum(axis=1), np.column_stack([pairs, times]))


@njit(cache=True)
def _again(frame, xy, reach):
    """For each detection, how many frames within _WHILE also have one within reach, including its own.

    frame must be in increasing order.
    """
    times, begin = np.zeros(len(frame), np.int64), 0
    for i in range(len(frame)):
        while frame[begin] < frame[i] - _WHILE:
            begin += 1
        last = -1
        for j in range(begin, len(frame)):
            if frame[j] > frame[i] + _WHILE:
                break
            if frame[j] != last and (xy[j, 0] - xy[i, 0]) ** 2 + (xy[j, 1] - xy[i, 1]) ** 2 <= reach[i] ** 2:
                times[i] += 1
                last = frame[j]
    return times


@njit(cache=True)
def _expect(shown, when, wants):
    """Add to wants how many frames should show the ball, for every moment and guess.

    when is the number of new frames at each time step.
    """
    for moment in range(len(wants)):
        for k in range(min(shown.shape[1], len(when) - moment)):
            if when[moment + k]:
                for guess in range(len(shown)):
                    if shown[guess, k]:
                        wants[moment, guess] += when[moment + k]


@njit(cache=True)
def _tick(time):
    """Nearest time step for a time (s), and the fraction left over.

    Small-view times don't fall exactly on a step, so the rest is interpolated.
    """
    tick = int(round(time / _STEP))
    return tick, time / _STEP - tick


@njit(cache=True)
def _apart(dx, dy, radius, expected):
    """How well a detection (dx, dy) pixels off fits: 0 is dead on, 1 is the limit, infinite means no fit."""
    if expected <= 0 or not _SIZE[0] * expected <= radius <= _SIZE[1] * expected:
        return np.inf
    reach = _NEAR * expected + _BLUR
    apart = (dx * dx + dy * dy) / (reach * reach)
    return apart if apart <= 1 else np.inf


@njit(cache=True)
def _file(path, size, corner, shape, behind):
    """List the guesses that pass near each cell. The first round counts them, the second fills them in."""
    start = np.zeros(behind[-1] + 1, np.int64)
    near = np.zeros((0, 2), np.int64)
    for turn in range(2):
        at = start.copy()
        for one in range(len(path)):
            for guess in range(path.shape[1]):
                for k in range(path.shape[2]):
                    if size[one, guess, k] <= 0:
                        continue
                    before, after = max(k - 1, 0), min(k + 1, path.shape[2] - 1)
                    reach = _NEAR * size[one, guess, k] + _BLUR
                    x, y = path[one, guess, k]
                    # interpolation can move it this far at most
                    wide = reach + 0.5 * abs(path[one, guess, after, 0] - path[one, guess, before, 0])
                    tall = reach + 0.5 * abs(path[one, guess, after, 1] - path[one, guess, before, 1])
                    left, right = int((x - wide - corner[one, 0]) // _CELL), int((x + wide - corner[one, 0]) // _CELL)
                    top, bottom = int((y - tall - corner[one, 1]) // _CELL), int((y + tall - corner[one, 1]) // _CELL)
                    for column in range(max(left, 0), min(right, shape[one, 0] - 1) + 1):
                        for row in range(max(top, 0), min(bottom, shape[one, 1] - 1) + 1):
                            cell = behind[one] + column * shape[one, 1] + row
                            if turn:
                                near[at[cell]] = guess, k
                                at[cell] += 1
                            else:
                                start[cell + 1] += 1
        if not turn:
            start = np.cumsum(start)
            near = np.zeros((start[-1], 2), np.int64)
    return start, near


@njit(cache=True)
def _vote(sign, i, seen, expected, votes):
    """Add (or take back) the vote of detection i for every guess it fits. Returns the range of moments changed.

    The farther it is from the expected spot, the smaller the vote.
    """
    one, moments = seen.camera[i], len(votes)
    low, high = moments, -1
    column, row = int((seen.xy[i, 0] - expected.corner[one, 0]) // _CELL), int((seen.xy[i, 1] - expected.corner[one, 1]) // _CELL)
    if not (0 <= column < expected.shape[one, 0] and 0 <= row < expected.shape[one, 1]):
        return low, high
    path, move, size = expected.path[one], expected.move[one], expected.size[one]
    tick, rest = _tick(seen.time[i])
    cell = expected.behind[one] + column * expected.shape[one, 1] + row
    for n in range(expected.start[cell], expected.start[cell + 1]):
        guess, k = expected.near[n]
        apart = _apart(seen.xy[i, 0] - path[guess, k, 0] - rest * move[guess, k, 0], seen.xy[i, 1] - path[guess, k, 1] - rest * move[guess, k, 1],
                       seen.radius[i], size[guess, k])
        moment = tick - k - _FIRST
        if apart <= 1 and 0 <= moment < moments:
            votes[moment, guess] += sign * (1 - 0.5 * apart)
            low, high = min(low, moment), max(high, moment)
    return low, high


@njit(cache=True)
def _best(votes, cost, moment):
    top, best = -np.inf, 0
    for guess in range(votes.shape[1]):
        if votes[moment, guess] >= _ENOUGH and votes[moment, guess] - cost[moment, guess] > top:
            top, best = votes[moment, guess] - cost[moment, guess], guess
    return top, best


@njit(cache=True)
def _order(seen):
    """Time step of every detection, and where each increasing run starts.

    Within a run the steps never go down, so _around can use binary search. Detections of one view are sorted by time,
    but when the lag of a small view suddenly grows, the converted times jump back a few steps, and that starts a new
    run.
    """
    n, starts = len(seen.time), [0]
    ticks = np.empty(n, np.int64)
    for i in range(n):
        ticks[i] = _tick(seen.time[i])[0]
        if i and ticks[i] < ticks[i - 1]:
            starts.append(i)
    starts.append(n)
    return ticks, np.array(starts)


@njit(cache=True)
def _around(moment, ticks, starts):
    """Detections during the time a ball dropping at moment would be visible.

    A match has tens of thousands, too many to go through again for every ball.
    """
    near = []
    for begin, end in zip(starts[:-1], starts[1:]):
        low = begin + np.searchsorted(ticks[begin:end], moment + _FIRST)
        high = begin + np.searchsorted(ticks[begin:end], moment + _FIRST + len(_WATCH))
        for i in range(low, high):
            near.append(i)
    return near


@njit(cache=True)
def _search(seen, expected, wants, odd):
    """Find the balls one at a time.

    Returns the guess (lane and velocity), moment and score of each ball, then for every detection the ball it went to
    and how far off it was.
    """
    n, moments, guesses = len(seen.time), wants.shape[1], wants.shape[2]
    votes, cost = np.zeros((moments, guesses), np.float32), np.empty((moments, guesses), np.float32)
    for moment in range(moments):
        for guess in range(guesses):
            cost[moment, guess] = odd[guess % len(odd)]
            for one in range(len(wants)):
                cost[moment, guess] += _UNSEEN * wants[one, moment, guess]
    for i in range(n):
        _vote(1.0, i, seen, expected, votes)
    tops, bests = np.empty(moments), np.empty(moments, np.int64)
    for moment in range(moments):
        tops[moment], bests[moment] = _best(votes, cost, moment)
    chosen, when, score = [], [], []
    mine, gone, apart = np.full(n, -1), np.zeros(n, np.bool_), np.zeros(n)
    ticks, starts = _order(seen)
    while tops.max() >= _LEAST:
        moment = int(np.argmax(tops))
        guess = bests[moment]
        close, kept, total = [], [], 0.0           # only the closest detection per frame counts, but all are used up
        for i in _around(moment, ticks, starts):
            tick, rest = _tick(seen.time[i])
            k, one = tick - moment - _FIRST, seen.camera[i]
            if gone[i]:
                continue
            path, move = expected.path[one, guess, k], expected.move[one, guess, k]
            apart[i] = _apart(seen.xy[i, 0] - path[0] - rest * move[0], seen.xy[i, 1] - path[1] - rest * move[1], seen.radius[i],
                              expected.size[one, guess, k])
            if apart[i] > 1:
                continue
            close.append(i)
            if kept and seen.camera[kept[-1]] == one and seen.frame[kept[-1]] == seen.frame[i]:
                if apart[i] < apart[kept[-1]]:
                    total += 0.5 * (apart[kept[-1]] - apart[i])
                    kept[-1] = i
            else:
                total = total + 1 - 0.5 * apart[i]
                kept.append(i)
        true = total - cost[moment, guess]
        if len(kept) < 2 or true < tops[moment] - 1e-3:              # a frame counted twice: correct it and try again
            votes[moment, guess] = total if len(kept) > 1 else 0.0
            tops[moment], bests[moment] = _best(votes, cost, moment)
            continue
        for i in kept:
            mine[i] = len(chosen)
        chosen.append(guess)
        when.append(moment)
        score.append(true)
        low, high = moments, -1
        for i in close:
            gone[i] = True
            a, b = _vote(-1.0, i, seen, expected, votes)
            low, high = min(low, a), max(high, b)
        for at in range(low, high + 1):
            tops[at], bests[at] = _best(votes, cost, at)
    return np.array(chosen, np.int64), np.array(when, np.int64), np.array(score, np.float64), mine, apart
