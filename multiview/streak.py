"""Merge the two ends of a motion streak back into one ball.

With a slow shutter a flying ball turns into a streak, and the detection network often marks one ball at its head and
one at its tail.

The head is ahead of the tail by the time the shutter is open, and that is fixed for a camera. So nearby tracks are
compared in pairs. In a view with streaks, a large group of pairs is the same time apart (mostly 1/60 s). In a view
without streaks the times are spread evenly, and nothing is merged.

Once the shutter time is known, a head and tail give the speed by themselves: the length of the streak divided by the
shutter time. That tells where they should be in the next frame, and only pairs that are really there get merged. How
far apart two different balls are has nothing to do with how fast they fly, so they fail this check.
"""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from scipy import sparse
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse.csgraph import connected_components

from . import track2d
from ._jit import njit
from .extend import CONFIDENT, ViewPoints
from .sight import NOTHING
from .track2d import Tracklet

_REACH = 8.0           # ends farther apart than this many radii can't be one streak
_FAST = 1.5            # a ball slower than this (px per 1/60 s) has too short a streak to look like two
# Shutter time (1/60 s). Below this range the two ends can't be told apart. These cameras take 60
# frames per second, so the shutter can't be open longer than 1/60 s, plus a little for measurement
# error.
_SHORTEST, _LONGEST = 0.5, 1.15
_ALIKE = 0.25          # times apart this close to each other are one group (1/60 s)
_ASIDE, _STEADY = 0.3, 0.35            # most sideways offset (radii), and most the time apart may vary (1/60 s)
_TOGETHER, _MOSTLY = 3, 0.4            # fewest frames seen together, and least share of the shorter track
_STRANGERS = 1.8, 4.8  # tracks this far apart (1/60 s) must be two balls; tells how many pairs to expect by chance
_UNLIKELY = 4.0        # this many sigmas above chance means there are streaks
_GAP = 6.5             # longest time to the next pair of ends (1/60 s)
_LONG = 3.0            # most radii between head and tail
_LEAST = 3
_SURE = 5
_OFF = 1.2             # most px (RMS) the ends in three frames in a row may be off one parabola
_ONTO = 0.5            # detections this close to a merged center (radii) are the same streak
_CLOSE_ENOUGH = 0.05   # this share off the best choice is fine; the exact best can take tens of minutes in a big tangle
_MANY = 250            # chains compared at once: at most three seconds, while 1826 weren't done in two and a half hours


@njit(cache=True)
def _abreast(start, xy, velocity, radius, owner):
    """Tracks a and b that are close together in the same frame.

    Rows of (a, b, how far b is ahead of a in time, sideways offset in radii, speed). start[k] is the first point of
    frame k, with the total at the end.
    """
    rows = []
    for k in range(len(start) - 1):
        for i in range(start[k], start[k + 1]):
            for j in range(i + 1, start[k + 1]):
                dx, dy = xy[j, 0] - xy[i, 0], xy[j, 1] - xy[i, 1]
                size = (radius[i] + radius[j]) / 2
                if dx * dx + dy * dy > (_REACH * size) ** 2:
                    continue
                vx, vy = (velocity[i, 0] + velocity[j, 0]) / 2, (velocity[i, 1] + velocity[j, 1]) / 2
                squared = vx * vx + vy * vy
                if squared == 0.0:
                    continue
                speed = np.sqrt(squared)
                early, aside = (dx * vx + dy * vy) / squared, (dx * vy - dy * vx) / speed / size
                a, b = owner[i], owner[j]
                rows.append((float(a), float(b), early, aside, speed) if a < b else (float(b), float(a), -early, aside, speed))
    return rows


def _frames(time: np.ndarray) -> np.ndarray:
    """Index of the first point of each frame, with the total at the end. time must be sorted."""
    return np.append(np.flatnonzero(np.diff(time, prepend=-np.inf)), len(time))


def _beside(tracks: Sequence[Tracklet], mostly: float) -> np.ndarray:
    """Pairs of tracks seen together, hardly offset sideways, and always the same time apart.

    Rows of (frames together, a, b, how far b is ahead of a in time). mostly is the least share of the shorter track
    they must be together for.
    """
    count = np.array([len(one) for one in tracks])
    time, xy, radius = (np.concatenate([getattr(one, name) for one in tracks]) for name in ("time", "xy", "radius"))
    velocity = np.concatenate([np.gradient(one.xy, one.time, axis=0) for one in tracks])
    order = np.argsort(time, kind="stable")
    rows = np.array(_abreast(_frames(time[order]), xy[order], velocity[order], radius[order],
                             np.repeat(np.arange(len(tracks)), count)[order])).reshape(-1, 5)
    rows = rows[np.lexsort((rows[:, 1], rows[:, 0]))]
    found = []
    for part in np.split(rows, np.flatnonzero(np.diff(rows[:, :2], axis=0).any(axis=1)) + 1):
        if len(part) < _TOGETHER or len(part) < mostly * count[part[0, :2].astype(int)].min() or np.median(part[:, 4]) < _FAST:
            continue
        early = np.median(part[:, 2])
        if np.sqrt((part[:, 3] ** 2).mean()) < _ASIDE and 1.48 * np.median(np.abs(part[:, 2] - early)) < _STEADY:
            found.append((len(part), *part[0, :2], early))
    return np.array(found).reshape(-1, 4)


def shutter(tracks: Sequence[Tracklet]) -> float:
    """How long the shutter is open (1/60 s); 0 if there is no sign of streaks.

    It can't be open longer than the time between two frames. Tracks exactly one frame apart are a row of balls rolling
    along, where each one lands on its neighbor's old place in the next frame.
    """
    if len(tracks) < 2:
        return 0.0
    interval = np.median(np.concatenate([np.diff(one.time) for one in tracks]))
    centres = np.arange(_SHORTEST, min(_LONGEST, 0.95 * interval - _ALIKE), 0.05)
    if len(centres) == 0:
        return 0.0
    apart = np.abs(_beside(tracks, _MOSTLY)[:, 3])
    crowd = (np.abs(apart[:, None] - centres) < _ALIKE).sum(axis=0)
    low, high = _STRANGERS
    chance = np.count_nonzero((apart > low) & (apart < high)) * 2 * _ALIKE / (high - low)
    if crowd.max() < chance + _UNLIKELY * np.sqrt(chance + 1):
        return 0.0
    return float(np.median(apart[np.abs(apart - centres[crowd.argmax()]) < _ALIKE]))


@njit(cache=True)
def _still(start, xy, radius):
    """Detections of balls that are lying still.

    At least four of the six frames around (three before, three after) have a ball in the same place. With only one or
    two frames, balls shot exactly one frame apart would also land on the same spot.
    """
    still, last = np.zeros(len(xy), np.bool_), len(start) - 1
    for k in range(last):
        for i in range(start[k], start[k + 1]):
            again = 0
            for other in range(max(k - 3, 0), min(k + 4, last)):
                if other == k:
                    continue
                for j in range(start[other], start[other + 1]):
                    if (xy[i, 0] - xy[j, 0]) ** 2 + (xy[i, 1] - xy[j, 1]) ** 2 < (0.2 * radius[i]) ** 2:
                        again += 1
                        break
            still[i] = again >= 4
    return still


@njit(cache=True)
def _ends(start, xy, radius, delay):
    """Possible ends of a streak in each frame: (frame, x of the middle, head, tail).

    It isn't known yet which end is the head, so both ways are listed.
    """
    pairs = []
    for k in range(len(start) - 1):
        for i in range(start[k], start[k + 1]):
            for j in range(start[k], start[k + 1]):
                if i == j:
                    continue
                length = np.hypot(xy[i, 0] - xy[j, 0], xy[i, 1] - xy[j, 1])
                if _FAST * delay < length < _LONG * (radius[i] + radius[j]) / 2:
                    pairs.append((float(k), (xy[i, 0] + xy[j, 0]) / 2, float(i), float(j)))
    return pairs


@njit(cache=True)
def _next(first, time, middle, velocity):
    """The next pair of ends after each one, or -1 if there is none.

    It must be where the speed of the streak takes it, and about as fast. Pairs of one frame are sorted by the x of
    their middle.
    """
    count = len(middle)
    after, before = np.full(count, -1), np.full(count, -1)
    cost_after, cost_before = np.full(count, 4.0), np.full(count, 4.0)
    for k in range(len(time)):
        for p in range(first[k], first[k + 1]):
            pace = np.hypot(velocity[p, 0], velocity[p, 1])
            for later in range(k + 1, len(time)):
                passed = time[later] - time[k]
                if passed > _GAP or after[p] >= 0:
                    break
                here = middle[p, 0] + velocity[p, 0] * passed
                wide = 0.6 * pace * passed + 6.0                              # covers the tolerance below in practice
                begin, end = first[later], first[later + 1]
                for q in range(begin + np.searchsorted(middle[begin:end, 0], here - wide), end):
                    if middle[q, 0] > here + wide:
                        break
                    ux, uy = (velocity[p, 0] + velocity[q, 0]) / 2, (velocity[p, 1] + velocity[q, 1]) / 2
                    speed = np.hypot(ux, uy)
                    if speed < _FAST:
                        continue
                    ux, uy = ux / speed, uy / speed
                    mx, my = middle[q, 0] - middle[p, 0], middle[q, 1] - middle[p, 1]
                    cx, cy = velocity[q, 0] - velocity[p, 0], velocity[q, 1] - velocity[p, 1]
                    far = speed * passed
                    cost = (((mx * ux + my * uy - far) / (0.15 * far + 2.0)) ** 2 + ((mx * uy - my * ux) / (0.06 * far + 1.5)) ** 2
                            + ((cx * ux + cy * uy) / (0.2 * speed + 1.0)) ** 2 + ((cx * uy - cy * ux) / (0.1 * speed + 1.0)) ** 2)
                    if cost < cost_after[p]:
                        cost_after[p], after[p] = cost, q
                    if cost < cost_before[q]:
                        cost_before[q], before[q] = cost, p
    for p in range(count):
        if after[p] >= 0 and before[after[p]] != p:
            after[p] = -1
    return after


def _chosen(chains: list[np.ndarray], pairs: np.ndarray) -> list[np.ndarray]:
    """A detection can only be part of one streak. Where chains conflict, keep the set that is longest in total.

    Balls shot in quick succession follow each other closely, and the tail of one and the head of the next can also be
    exactly one shutter time apart. What should stay is head-tail, head-tail, not the pair in the middle. Groups that
    don't conflict are solved separately, so they don't slow each other down. A group that is too big is settled piece
    by piece: each round only fixes the first half, and the second half is compared again with what comes after it.
    """
    if not chains:
        return []
    length = np.array([len(chain) for chain in chains])
    _, detection = np.unique(np.concatenate([pairs[chain].ravel() for chain in chains]), return_inverse=True)
    uses = sparse.csc_array((np.ones(len(detection)), (detection, np.repeat(np.arange(len(chains)), 2 * length))))
    _, group = connected_components(uses.T @ uses, directed=False)
    kept = np.ones(len(chains), dtype=bool)
    for one in np.flatnonzero(np.bincount(group) > 1):
        rivals = np.flatnonzero(group == one)                                 # roughly in time order already
        kept[rivals] = False
        while len(rivals):
            some, settled = rivals[:_MANY], len(rivals) if len(rivals) <= _MANY else _MANY // 2
            best = milp(-length[some], integrality=np.ones(len(some)), bounds=Bounds(0, 1),
                        constraints=LinearConstraint(uses[:, some], ub=1.0), options={"mip_rel_gap": _CLOSE_ENOUGH})
            won = some[:settled][best.x[:settled] > 0.5]
            kept[won] = True
            rivals = rivals[settled:]
            rivals = rivals[uses[:, won].sum(axis=1) @ uses[:, rivals] == 0]  # drop what conflicts with the winners
    return [chain for chain, keep in zip(chains, kept) if keep]


def _smooth(chain: list[int], when: np.ndarray, head: np.ndarray, tail: np.ndarray, delay: float) -> list[np.ndarray]:
    """Keep only the parts of a chain that really follow one parabola.

    A chain of at least _SURE frames can't be chance and is taken as it is. In a shorter one, every three frames in a
    row must fit, with the head half a shutter time ahead and the tail half behind. Parts shorter than _LEAST are
    dropped.
    """
    if len(chain) < _LEAST:
        return []
    chain = np.array(chain)
    if len(chain) >= _SURE:
        return [chain]
    good = np.zeros(len(chain), dtype=bool)
    for k in range(len(chain) - 2):
        three = chain[k:k + 3]
        moment = when[three] - when[three[1]]
        moment = np.append(moment + delay / 2, moment - delay / 2)
        curve = np.stack([np.ones(6), moment, moment**2], axis=1)
        place = np.concatenate([head[three], tail[three]])
        left = place - curve @ np.linalg.lstsq(curve, place, rcond=None)[0]
        good[k] = (left**2).sum() < 6 * _OFF**2                              # 12 numbers, 6 unknowns
    parts, begin = [], None
    for k, fits in enumerate(good):
        if fits and begin is None:
            begin = k
        elif not fits and begin is not None:
            parts.append(chain[begin:k + 2])
            begin = None
    return [part for part in parts if len(part) >= _LEAST]


def _whole(time: np.ndarray, xy: np.ndarray, radius: np.ndarray, delay: float) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Each streak, frame by frame: (capture time, middle, which two detections are its ends). time must be sorted."""
    start = _frames(time)
    found = np.array(_ends(start, xy, radius, delay)).reshape(-1, 4)
    if len(found) == 0:
        return []
    found = found[np.lexsort((found[:, 1], found[:, 0]))]
    first, pairs = np.searchsorted(found[:, 0], np.arange(len(start))), found[:, 2:].astype(int)
    when, head, tail = time[pairs[:, 0]], xy[pairs[:, 0]], xy[pairs[:, 1]]
    middle, velocity = (head + tail) / 2, (head - tail) / delay
    after = _next(first, time[start[:-1]], middle, velocity)
    begins = after >= 0
    begins[after[after >= 0]] = False
    chains = []
    for p in np.flatnonzero(begins).tolist():
        chain = [p]
        while after[chain[-1]] >= 0:
            chain.append(int(after[chain[-1]]))
        chains += _smooth(chain, when, head, tail, delay)
    return [(when[chain], middle[chain], pairs[chain]) for chain in _chosen(chains, pairs)]


def _by_track(points: ViewPoints, tracks: Sequence[Tracklet], delay: float) -> ViewPoints:
    """Merge whole tracks that stay one shutter time apart: the head and tail of the same ball.

    This catches the ones too broken up to match in three frames in a row.
    """
    ball, early = _same_streak(tracks, delay)
    shared = np.flatnonzero(np.bincount(ball, minlength=len(ball))[ball] > 1)
    if len(shared) == 0:
        return points
    xy, radius, score, owner = points.xy.copy(), points.radius.copy(), points.score.copy(), np.full(len(points), -1)
    for one in np.unique(ball[shared]):
        members = np.flatnonzero(ball == one)
        middle = (early[members].min() + early[members].max()) / 2
        for k in members:
            xy[tracks[k].index] -= (early[k] - middle) * np.gradient(tracks[k].xy, tracks[k].time, axis=0)
            owner[tracks[k].index] = one
    rows = np.flatnonzero(owner >= 0)
    rows = rows[np.lexsort((points.time[rows], owner[rows]))]
    first = np.flatnonzero((np.diff(owner[rows], prepend=-1) != 0) | (np.diff(points.time[rows], prepend=-np.inf) != 0))
    share = np.diff(np.append(first, len(rows)))
    kept = rows[first]
    xy[kept] = np.add.reduceat(xy[rows], first) / share[:, None]
    radius[kept] = np.add.reduceat(radius[rows], first) / share
    score[kept] = np.maximum.reduceat(score[rows], first)
    needed = np.ones(len(points), dtype=bool)
    needed[rows], needed[kept] = False, True
    return ViewPoints(points.time, xy, radius, score, points.frame).take(needed)


def _same_streak(tracks: Sequence[Tracklet], delay: float) -> tuple[np.ndarray, np.ndarray]:
    """Which ball each track belongs to, and how far ahead in time it is of that ball's other tracks.

    Only the differences mean anything.
    """
    ball, early = np.arange(len(tracks)), np.zeros(len(tracks))
    pairs = _beside(tracks, 0.3) if len(tracks) > 1 else np.zeros((0, 4))
    pairs = pairs[np.abs(np.abs(pairs[:, 3]) - delay) < _ALIKE + 0.1]
    for _, a, b, between in sorted(pairs.tolist(), reverse=True):            # seen together most often goes first
        a, b = int(a), int(b)
        others = ball == ball[b]
        moved = early[others] - early[b] + early[a] + between
        # The result must still be one streak, not a string of balls.
        if ball[a] != ball[b] and np.ptp(np.append(early[ball == ball[a]], moved)) < delay + _ALIKE + 0.1:
            ball[others], early[others] = ball[a], moved
    return ball, early


def _by_frame(points: ViewPoints, delay: float) -> ViewPoints:
    """Frame by frame, replace the head and tail of a streak with one point in the middle.

    Where only one end was marked, it is moved to the middle too, so the track doesn't jump back and forth.
    """
    time, xy, radius, score = points.time, points.xy.copy(), points.radius.copy(), points.score.copy()
    whole = _whole(time, xy, radius, delay)
    free, needed = np.ones(len(points), dtype=bool), np.ones(len(points), dtype=bool)
    for *_, pairs in whole:
        free[pairs] = False
    start = _frames(time)
    grid = time[start[:-1]]
    # Detections of each frame that aren't part of a pair, by time.
    loose = {t: a + np.flatnonzero(free[a:b]) for t, a, b in zip(grid.tolist(), start[:-1].tolist(), start[1:].tolist())}
    singles = []
    for when, _, pairs in whole:
        for t in grid[(grid > when[0] - _GAP) & (grid < when[-1] + _GAP)].tolist():
            if len(loose[t]) and t not in when:
                singles += _single_ends(t, loose[t], when, pairs, xy, radius, delay)
    for when, middle, pairs in whole:
        head, tail = pairs.T
        for t, place, size in zip(when.tolist(), middle, radius[head].tolist()):
            some = loose[t]
            needed[some[np.linalg.norm(xy[some] - place, axis=1) < _ONTO * size]] = False
        xy[head], radius[head] = middle, (radius[head] + radius[tail]) / 2
        score[head] = np.maximum(score[head], score[tail])
        needed[tail] = False
    moved: set[int] = set()
    for _, which, place in sorted(singles, key=lambda one: one[0]):
        if which not in moved and needed[which]:
            moved.add(which)
            xy[which] = place
    return ViewPoints(time, xy, radius, score, points.frame).take(needed)


def _single_ends(t: float, some: np.ndarray, when: np.ndarray, pairs: np.ndarray, xy: np.ndarray, radius: np.ndarray,
                 delay: float) -> list[tuple[float, int, np.ndarray]]:
    """Which detections look like an end or the middle of a streak that has no pair in the frame at time t.

    some holds the detections of that frame. Returns rows of (distance off in radii, detection, where the middle is).
    """
    near = np.argsort(np.abs(when - t))[:5]
    moment = np.append(when[near] - t + delay / 2, when[near] - t - delay / 2)
    _, speed, place = np.polyfit(moment, xy[pairs[near].T.ravel()], 2)
    found = []
    for end in (-delay / 2, 0.0, delay / 2):
        away = np.linalg.norm(xy[some] - place - end * speed, axis=1) / radius[some]
        found += [(one, int(which), xy[which] - end * speed) for one, which in zip(away.tolist(), some.tolist()) if one < 0.4]
    return found


def merge(points: ViewPoints, view: str, boxes: np.ndarray = NOTHING) -> ViewPoints:
    """Replace the head and tail of a ball with one point in the middle; other detections stay as they are.

    A view without streaks isn't changed at all.
    """
    def build(some: ViewPoints) -> list[Tracklet]:
        return track2d.build(some.time, some.xy, some.radius, track2d.DEFAULTS[view], some.score, boxes)

    flying = points.score >= CONFIDENT
    clear = np.flatnonzero(flying)
    flying[clear[_still(_frames(points.time[clear]), points.xy[clear], points.radius[clear])]] = False
    balls = points.take(flying)
    delay = shutter(build(balls))
    if not delay:
        return points
    balls = _by_frame(balls, delay)
    balls = _by_track(balls, build(balls), delay)
    others = points.take(~flying)
    both = ViewPoints(*(np.concatenate([getattr(balls, name), getattr(others, name)]) for name in points.__dataclass_fields__))
    return both.take(np.argsort(both.time, kind="stable"))
