"""Match the 2D tracks of all views and build the 3D flight of each ball.

All balls look the same, so their looks can't tell whether two views see the same one. Crossing lines of sight frame by
frame doesn't work either: with a dozen or more balls in the air, most crossings are fake. So whole tracks are compared:
two tracks are fitted together with one flight model, and the result is weighed against "these are two different balls"
(Bayes factor, see evidence in flight.Flight). Pieces of a broken track in one view are joined the same way.
"""
from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, replace
from itertools import count, pairwise

import numpy as np

from . import flight, track2d
from ._jit import njit
from .camera import VIEWS, Rig
from .clocks import SYNCHRONOUS, ViewClock, constant, each_ball, joined
from .field import BALL_RADIUS, HALF_LENGTH, HALF_WIDTH
from .flight import AeroPrior, Flight, Observations
from .track2d import Tracklet

_SEED_POINTS = 5            # a track needs this many points and seconds to start a flight
_SEED_SECONDS = 0.11
_MAX_GAP = 0.5              # longest gap between pieces that may still be joined (s)
_GATE = 4.0                 # most sigmas a prediction and an observation may differ by
_CALIBRATION_PIXELS = 2.0   # slack for calibration error when picking candidates (px)
_VAGUE_PIXELS = 160.0       # a prediction vaguer than this (px) can't rule anything out, so it isn't used
_MAX_CHI2 = 1.4             # limit on Flight.chi2, plus _LUCK/sqrt(n) because a few observations can be high by chance
_LUCK = 2.0
SAME_BALL = 8.0             # log Bayes factor needed to merge as one ball (set using false pairs with shifted times)
_MIN_POINTS = 5
_MIN_SECONDS = 0.13
_TURN = 3.5                 # only consider cutting where the velocity before and after differs by this many sigmas
_TURNS = 3
_MOSTLY = 0.5
_ALOFT = 0.12               # looking this much bigger than a ball on the floor (log ratio) means it is in the air
_MAX_SPEED = 20.0           # no ball is faster than this (m/s)
_CLOCK_POINTS, _CLOCK_SPAN = 10, 19.0      # a main view track needs this many points and length (1/60 s) for timing
_CLOCK_FEWEST, _CLOCK_BRIEF = 5, 9.0       # less for small views: they are close, so balls fly out of them quickly
_CLOCK_SHIFTS = np.array([0.0, -3.0, 3.0, -6.0, 6.0, -9.0, 9.0])     # rough delays to try (1/60 s), smallest first
# a delay this far from the known one (1/60 s) finds no pairs when we match with the known one
_ASTRAY = 2.0
# balls this close in time whose delays differ by less than this belong to one group (1/60 s)
_SPELL, _ALIKE = 120.0, 0.5
# how many balls a group needs, and how many times more than the known delay finds, before we believe
# the small view really jumped
_GROUP, _MANY = 5, 3
_STATION = 2.0              # human players throw from behind the alliance wall, so both ends extend this far (m)
_CORNER = 1.0               # they can stand past its corners too, so behind the wall the sides extend this far (m)
# Ranges of x, y and z that a ball can be in (m).
_AIR = ((-HALF_LENGTH - _STATION, HALF_LENGTH + _STATION), (-HALF_WIDTH, HALF_WIDTH), (0.0, 6.0))


@dataclass(frozen=True)
class Draft:
    """A flight built from 2D tracks, before missed observations are added back (see extend.py)."""

    flight: Flight
    members: tuple[tuple[str, int], ...]     # (view, index of the 2D track in that view)
    start: float                             # time of the first and last observation (s)
    end: float

    @property
    def views(self) -> tuple[str, ...]:
        return tuple(view for view in VIEWS if any(member[0] == view for member in self.members))


@dataclass
class _Group:
    """Tracks that are taken to be one ball for now."""

    tracks: list[int]
    fitted: Flight | None
    count: int               # number of observations
    start: float
    end: float


@njit(cache=True)
def _reachable(params, cov, t0, scale, late, time, origin, ray, side, ppr, first, last, tracks):
    """The tracks whose first, middle and last points all fall where this flight predicts.

    late[i] is how many seconds the delay of track i may still be off.
    """
    chosen = []
    q = np.empty(3 * len(tracks))
    for i in range(len(tracks)):
        a, b = first[tracks[i]], last[tracks[i]] - 1
        q[3 * i], q[3 * i + 1], q[3 * i + 2] = time[a] - t0, time[(a + b) // 2] - t0, time[b] - t0
    if len(q) == 0:
        return chosen
    position, velocity, change = flight._evaluate(params, q)
    slope = np.zeros((2, 8))
    spread = np.zeros((2, 2))
    miss = np.zeros(2)
    for i in range(len(tracks)):
        a, b = first[tracks[i]], last[tracks[i]] - 1
        fits = True
        for j, o in enumerate((a, (a + b) // 2, b)):
            m = 3 * i + j
            depth = 0.0
            for k in range(3):
                depth += (position[m, k] - origin[o, k]) * ray[o, k]
            if depth < 0.3:
                fits = False
                break
            pixels = ppr[o] / depth
            for c in range(2):
                miss[c] = 0.0
                for k in range(3):
                    miss[c] += side[o, c, k] * (position[m, k] - origin[o, k])
                miss[c] *= pixels
            if miss[0] ** 2 + miss[1] ** 2 > (_GATE * _VAGUE_PIXELS) ** 2:      # too far however uncertain it is
                fits = False
                break
            for c in range(2):
                slip = 0.0
                slope[c] = 0.0
                for k in range(3):
                    e = side[o, c, k] * pixels
                    slope[c, k] = e
                    slip += e * velocity[m, k]
                    for a1 in range(5):
                        slope[c, 3 + a1] += e * change[m, k, a1]
                miss_slip = slip * late[tracks[i]]
                spread[c, c] = _CALIBRATION_PIXELS**2 + miss_slip * miss_slip
                if c == 0:
                    first_slip = miss_slip
                else:
                    spread[0, 1] = first_slip * miss_slip
            for r in range(2):
                for c in range(r, 2):
                    total = 0.0
                    for m1 in range(8):
                        for m2 in range(8):
                            total += slope[r, m1] * cov[m1, m2] * slope[c, m2]
                    spread[r, c] += total * scale
            if spread[0, 0] + spread[1, 1] > _VAGUE_PIXELS**2:
                fits = False
                break
            determinant = spread[0, 0] * spread[1, 1] - spread[0, 1] ** 2
            distance = (spread[1, 1] * miss[0] ** 2 - 2 * spread[0, 1] * miss[0] * miss[1]
                        + spread[0, 0] * miss[1] ** 2) / determinant
            if distance > _GATE**2:
                fits = False
                break
        if fits:
            chosen.append(tracks[i])
    return chosen


@njit(cache=True)
def _within_reach(params, cov, scale, t0, start, end):
    """Whether the whole flight stays above the field or the human player area, at a possible speed.

    The position gets three sigmas of slack.
    """
    q = np.linspace(start - t0, end - t0, 5)
    position, velocity, change = flight._evaluate(params, q)
    axes = np.eye(3)
    for i in range(5):
        if velocity[i, 0] ** 2 + velocity[i, 1] ** 2 + velocity[i, 2] ** 2 >= _MAX_SPEED**2:
            return False
        for k in range(3):
            slack = 3 * np.sqrt(flight.variance_along(axes[k], change[i], cov) * scale) + 0.3
            low, high = _AIR[k]
            if k == 1 and abs(position[i, 0]) > HALF_LENGTH - slack:
                slack += _CORNER
            if not low - slack < position[i, k] < high + slack:
                return False
    return True


class _Pool:
    """All 2D tracks of all views, joined into long arrays for fast fitting."""

    def __init__(self, tracklets: dict[str, list[Tracklet]], rig: Rig, clocks: dict[str, ViewClock], prior: AeroPrior):
        self.prior = prior
        self.names = [(view, i) for view in VIEWS for i in range(len(tracklets.get(view, ())))]
        parts, sizes, seconds = [], [], []
        for view in VIEWS:
            tracks = tracklets.get(view, ())
            if tracks:
                time = np.concatenate([track.time for track in tracks])
                delay = clocks.get(view, SYNCHRONOUS).at(time)
                xy, radius, score = (np.concatenate([getattr(track, name) for track in tracks]) for name in ("xy", "radius", "score"))
                parts.append(flight.observe(rig, view, time, xy, delay, radius=radius, score=score))
                sizes += [len(track) for track in tracks]
                seconds.append((time - delay) / flight.FPS)
        self.obs = Observations.concat(parts)
        self.side = flight._side_vectors(self.obs.ray)
        self.last = np.cumsum(sizes)
        self.first = np.concatenate([[0], self.last[:-1]])
        self.view = np.array([VIEWS.index(view) for view, _ in self.names])
        seconds = np.concatenate(seconds)          # without rolling shutter, to tell if two tracks share a frame
        self.start = seconds[self.first]
        self.end = seconds[self.last - 1]
        self.order = np.argsort(self.start, kind="stable")
        self.sorted_start = self.start[self.order]
        self.longest = float((self.end - self.start).max())
        self.late = np.array([0.0, *np.broadcast_to(prior.delay_sigma, 2)])[self.view] / flight.FPS

    def rows(self, tracks: list[int]) -> np.ndarray:
        """Which rows of obs belong to these tracks."""
        return np.concatenate([np.arange(self.first[i], self.last[i]) for i in tracks])

    def group(self, tracks: list[int], start: Flight | None = None) -> _Group:
        """Fit these tracks as one ball. start is a rough flight if one is already known."""
        tracks = sorted(tracks, key=self.start.__getitem__)
        obs = self.obs.take(self.rows(tracks))
        fitted = flight.fit(obs, self.prior, start)
        return _Group(tracks, fitted, len(obs), float(self.start[tracks].min()), float(self.end[tracks].max()))

    def neighbours(self, group: _Group) -> np.ndarray:
        """Tracks close enough in time to join that don't overlap this group's tracks in the same view."""
        low = np.searchsorted(self.sorted_start, group.start - _MAX_GAP - self.longest)
        high = np.searchsorted(self.sorted_start, group.end + _MAX_GAP)
        near = self.order[low:high]
        near = near[self.end[near] >= group.start - _MAX_GAP]
        for i in group.tracks:
            clash = (self.view[near] == self.view[i]) & (self.start[near] <= self.end[i]) & (self.end[near] >= self.start[i])
            near = near[~clash]
        return near

    def reachable(self, group: _Group) -> list[int]:
        """The neighbours that really fall where this group predicts."""
        f, o = group.fitted, self.obs
        return _reachable(f.params, f.cov, f.t0, max(f.chi2, 1.0), self.late,
                          o.t, o.origin, o.ray, self.side, o.ppr, self.first, self.last, self.neighbours(group))

    def lateness(self, track: int, f: Flight) -> tuple[np.ndarray, np.ndarray]:
        """How much later than the known delay each point of a small view track is, if it is flight f.

        Returns that and its standard deviation (1/60 s). The time is how many pixels the ball is ahead or behind along
        its path, divided by its speed.
        """
        rows = slice(self.first[track], self.last[track])
        o, side = self.obs.take(rows), self.side[rows]
        delay = f.params[7 + self.view[track]]
        position, velocity, _ = flight._evaluate(f.params, o.t - delay - f.t0)
        away = position - o.origin
        pixels = o.ppr / np.einsum("nk,nk->n", away, o.ray)
        miss, speed = (np.einsum("nck,nk,n->nc", side, each, pixels) for each in (away, velocity))
        squared = np.maximum((speed**2).sum(axis=1), 1.0)
        early = -(miss * speed).sum(axis=1) / squared
        return (delay - early) * flight.FPS, np.hypot(o.sigma, o.rough) / np.sqrt(squared) * flight.FPS


def _limit(count: int) -> float:
    """How high chi2 can get by chance with this many observations."""
    return _MAX_CHI2 + _LUCK / np.sqrt(count)


def _fits(fitted: Flight | None, count: int) -> bool:
    return fitted is not None and fitted.chi2 <= _limit(count)


def _is_flight(group: _Group) -> bool:
    return (group.count >= _SEED_POINTS and group.end - group.start >= _SEED_SECONDS and _fits(group.fitted, group.count)
            and _stays_in_reach(group.fitted, group.start, group.end))


def _stays_in_reach(f: Flight, start: float, end: float) -> bool:
    return _within_reach(f.params, f.cov, max(f.chi2, 1.0), f.t0, start, end)


def is_plausible(fitted: Flight, obs: Observations) -> bool:
    """Whether to believe a flight fitted to these observations.

    There must be enough of them over enough time, the residuals must fit the noise, and the path must stay where a ball
    can be.
    """
    start, end = float(obs.t.min()), float(obs.t.max())
    return (len(obs) >= _MIN_POINTS and end - start >= _MIN_SECONDS and _fits(fitted, len(obs))
            and _stays_in_reach(fitted, start, end))


def split(tracklets: dict[str, list[Tracklet]], rig: Rig, clocks: dict[str, ViewClock] | None = None,
          prior: AeroPrior = AeroPrior(), known: dict[str, int] | None = None) -> dict[str, list[Tracklet]]:
    """Cut 2D tracks that join a flight to its bounce, or two balls in a row.

    As a whole, such a track doesn't look like any flight, so without a cut the ball would be thrown away. _edges
    decides where to cut. known is how many tracks at the start of each view are flights already known, which need no
    check.
    """
    result = {}
    for view, tracks in tracklets.items():
        done = (known or {}).get(view, 0)
        result[view] = list(tracks[:done])
        clock = (clocks or {}).get(view, SYNCHRONOUS)
        for track in tracks[done:]:
            edges = _edges(rig, view, track, clock, prior)
            result[view] += [track.part(a, b) for a, b in pairwise([0, *edges, len(track)])] if edges else [track]
    return result


def _edges(rig: Rig, view: str, track: Tracklet, clock: ViewClock, prior: AeroPrior) -> list[int]:
    """Where to cut this track so the pieces look like flights. Empty if no cut is needed or none helps.

    Only tracks that don't fit as a whole and are certainly in the air get cut. Balls rolling on the floor or carried by
    a robot aren't flights to begin with. Clear turns are tried first. If none shows (a light touch, or hitting
    something only in the last two or three frames), _rescue tries.
    """
    if len(track) <= _SEED_POINTS or not _is_aloft(rig, view, track):
        return []
    obs = flight.observe(rig, view, track.time, track.xy, clock.at(track.time), radius=track.radius, score=track.score)
    whole = flight.fit(obs, prior)
    if _fits(whole, len(track)):
        return []
    turns = track2d.turns(track.time, track.xy, track.radius)
    return _cuts(obs, turns, 0, len(track), prior, whole) or _rescue(obs, turns, prior)


def _cuts(obs: Observations, turns: np.ndarray, begin: int, end: int, prior: AeroPrior, whole: Flight | None = None) -> list[int]:
    """Where to cut the stretch from begin to end so the pieces look like flights.

    Empty if no cut is needed or none helps. A cut is kept if at least one side then fits. whole is the fit of the whole
    stretch.
    """
    if end - begin < 2 * _SEED_POINTS or _fits(whole or flight.fit(obs.take(slice(begin, end)), prior), end - begin):
        return []
    suspects = _sharpest(turns, begin + _SEED_POINTS, end - _SEED_POINTS + 1, _TURN)
    best = _best_cut(obs, suspects, begin, end, prior)
    if best is None:
        return []
    cut, before, after = best
    first, second = _cuts(obs, turns, begin, cut, prior, before), _cuts(obs, turns, cut, end, prior, after)
    good = _fits(before, cut - begin) or _fits(after, end - cut)
    return [*first, cut, *second] if good or first or second else []


def _sharpest(turns: np.ndarray, begin: int, end: int, least: float) -> list[int]:
    """The sharpest turns between begin and end, sharpest first: at most _TURNS, each above least."""
    inside = turns[begin:end]
    peaks = (inside > least) & (inside >= np.append(inside[1:], 0)) & (inside >= np.append(0, inside[:-1]))
    return sorted((begin + np.flatnonzero(peaks)).tolist(), key=lambda k: -turns[k])[:_TURNS]


def _best_cut(obs: Observations, places: Iterable[int], begin: int, end: int,
              prior: AeroPrior) -> tuple[int, Flight, Flight] | None:
    """The most likely single cut among places: where it splits begin to end, and the flight on each side.

    None if no cut gives a solution on both sides.
    """
    tried = [(c, flight.fit(obs.take(slice(begin, c)), prior), flight.fit(obs.take(slice(c, end)), prior)) for c in places]
    solved = [one for one in tried if one[1] is not None and one[2] is not None]
    return max(solved, key=lambda one: one[1].evidence + one[2].evidence, default=None)


def _rescue(obs: Observations, turns: np.ndarray, prior: AeroPrior) -> list[int]:
    """Last try for a track that doesn't fit one flight but shows no clear turn.

    Tries one cut, and one more on a side that still doesn't fit. Besides the sharper turns, the first and last few
    frames are all tried, because with so few points there a turn can't be measured well. The cuts only count if at
    least _MOSTLY of the points then look like a flight of the right size. A ball carried by a robot won't, however it
    is cut.
    """
    def like_flight(part: Flight, a: int, b: int) -> bool:
        return _fits(part, b - a) and flight.size_surprise(part, obs.take(slice(a, b))) <= _limit(b - a)

    def cut(begin: int, end: int, again: bool) -> tuple[int, list[int]]:
        """(number of points that look like a flight, where to cut)"""
        places = {*_sharpest(turns, begin + 1, end, 0.0),
                  *range(begin + 1, begin + _SEED_POINTS), *range(end - _SEED_POINTS + 1, end)}
        best = _best_cut(obs, sorted(places), begin, end, prior)
        if best is None:
            return 0, []
        c, before, after = best
        good, edges = 0, [c]
        for a, b, part in ((begin, c, before), (c, end, after)):
            if b - a < _SEED_POINTS:
                continue
            if like_flight(part, a, b):
                good += b - a
            elif again:
                more, inner = cut(a, b, False)
                if more:
                    good += more
                    edges += inner
        return good, sorted(edges)

    good, edges = cut(0, len(obs), True)
    return edges if good >= _MOSTLY * len(obs) else []


def _is_aloft(rig: Rig, view: str, track: Tracklet) -> bool:
    """Whether the ball is in the air instead of rolling on the floor.

    It looks bigger than a ball on the floor along the same line of sight, so it must be closer to the camera.
    """
    camera = rig.cameras[view]
    ray = camera.rays(track.xy)
    with np.errstate(divide="ignore"):
        ground = np.where(ray[:, 2] < 0, (BALL_RADIUS - camera.center[2]) / ray[:, 2], np.inf)
    return bool(np.median(track.radius * ground / camera.pixels_per_radian(ray)) > np.exp(_ALOFT) * BALL_RADIUS)


def _merge(pool: _Pool, a: _Group, b: _Group) -> tuple[float, _Group] | None:
    """If a and b are one ball, return how likely that is (log Bayes factor) and the merged group, otherwise None.

    Both must look like a flight on their own. A rolling ball or a wrongly joined track fits so badly by itself that
    merging it with anything looks like an improvement.
    """
    if not (_fits(a.fitted, a.count) and _fits(b.fitted, b.count)):
        return None
    merged = pool.group(a.tracks + b.tracks, a.fitted)
    if not _is_flight(merged):
        return None
    support = merged.fitted.evidence - a.fitted.evidence - b.fitted.evidence
    return (support, merged) if support > SAME_BALL else None


def assemble(tracklets: dict[str, list[Tracklet]], rig: Rig, clocks: dict[str, ViewClock] | None = None,
             prior: AeroPrior = AeroPrior(), known: Sequence[tuple[Sequence[tuple[str, int]], Flight]] = ()) -> list[Draft]:
    """Build the flights, sorted by start time.

    clocks is the delay of each small view; without it they count as in sync. known is the flights already known, each
    written as ([(view, track number), ...], flight).
    """
    if not any(tracklets.values()):
        return []
    pool = _Pool(tracklets, rig, clocks or {}, prior)
    number = {name: i for i, name in enumerate(pool.names)}
    # At first, each known flight is a group and every other track is a group of its own. Merged groups always
    # get a new number.
    initial = [([number[name] for name in members], known_flight) for members, known_flight in known]
    grouped = {i for tracks, _ in initial for i in tracks}
    initial += [([i], None) for i in range(len(pool.names)) if i not in grouped]
    groups = {key: pool.group(*one) for key, one in enumerate(initial)}
    member_of = {i: key for key, group in groups.items() for i in group.tracks}
    fresh = count(len(groups))
    active = {key for key, group in groups.items() if _is_flight(group)}
    proposals: dict[tuple[int, int], tuple[float, _Group]] = {}
    tried: set[tuple[int, int]] = set()
    changed = set(active)
    while changed:
        for a in changed:
            for b in {member_of[i] for i in pool.reachable(groups[a])} - {a}:
                pair = (min(a, b), max(a, b))
                if pair in tried or not _compatible(pool, groups[a], groups[b]):
                    continue
                tried.add(pair)
                if (proposal := _merge(pool, groups[a], groups[b])) is not None:
                    proposals[pair] = proposal
        changed = set()
        used: set[int] = set()
        for (a, b), (_, merged) in sorted(proposals.items(), key=lambda item: -item[1][0]):
            if a in used or b in used:
                continue
            used |= {a, b}
            del groups[a], groups[b]
            key = next(fresh)
            groups[key] = merged
            member_of.update(dict.fromkeys(merged.tracks, key))
            changed.add(key)
        active = active - used | changed
        proposals = {pair: value for pair, value in proposals.items() if not used & set(pair)}
        # A group that hasn't changed may still match a newly merged one, so everything near the new ones is
        # searched again.
        changed |= {a for a in active if any(groups[a].start <= groups[c].end + _MAX_GAP
                                             and groups[a].end >= groups[c].start - _MAX_GAP for c in changed)}
    result = [_finish(pool, groups[i]) for i in active if _is_convincing(pool, groups[i])]
    return sorted(result, key=lambda one: one.start)


def _compatible(pool: _Pool, a: _Group, b: _Group) -> bool:
    """One view can't see the same ball twice at the same time."""
    return not any(pool.view[i] == pool.view[j] and pool.start[i] <= pool.end[j] and pool.end[i] >= pool.start[j]
                   for i in a.tracks for j in b.tracks)


def _is_convincing(pool: _Pool, group: _Group) -> bool:
    return group.fitted is not None and is_plausible(group.fitted, pool.obs.take(pool.rows(group.tracks)))


def _finish(pool: _Pool, group: _Group) -> Draft:
    tracks = sorted(group.tracks, key=lambda i: (pool.view[i], pool.start[i]))
    return Draft(group.fitted, tuple(pool.names[i] for i in tracks), group.start, group.end)


def measure_delays(tracklets: dict[str, list[Tracklet]], rig: Rig, clocks: dict[str, ViewClock] | None = None) -> dict[str, np.ndarray]:
    """Measure the delays using balls that the main view and a small view both see clearly.

    clocks is roughly how late each small view is, as far as we know. In the seconds where a small view suddenly jumps
    by several frames, other delays are tried. Each pair is fitted with the delay as an unknown, then every point in the
    small view gives its own delay. Returns an (n, 4) array per small view: time, delay, standard deviation (all in 1/60
    s), and which pair it is.
    """
    result = {}
    for view in VIEWS[1:]:
        about = (clocks or {}).get(view, SYNCHRONOUS)
        # the first shift is 0, the delay we already know
        guesses = [replace(about, level=about.level + shift) for shift in _CLOCK_SHIFTS]
        known, *others = _paired(tracklets, rig, view, guesses)
        result[view] = joined([known, max((_jumped(rows, known, about) for rows in others), key=len)])
    return result


def _jumped(rows: np.ndarray, known: np.ndarray, about: ViewClock) -> np.ndarray:
    """Of the rows that only pair up with a different delay, the ones that show the small view really jumped: far from
    about, agreeing with each other, in seconds where the known delay finds almost no pairs.
    """
    time, delay, _ = each_ball(rows).T
    usual = each_ball(known)[:, 0]

    def near(moments: np.ndarray, way: int) -> np.ndarray:
        """For every ball (row), looking in direction way: which moments (columns) fall within _SPELL."""
        after = way * (moments - time[:, None])
        return (0 <= after) & (after < _SPELL)

    astray = np.abs(delay - about.at(time)) > _ASTRAY
    alike = astray & astray[:, None] & (np.abs(delay - delay[:, None]) < _ALIKE)
    chosen = np.zeros(len(time), dtype=bool)
    # look ahead, then back: the other side of the jump pairs up fine and must not be counted
    for way in (1, -1):
        chosen |= (alike & near(time, way)).sum(axis=1) >= np.maximum(_MANY * near(usual, way).sum(axis=1), _GROUP)
    chosen &= chosen.sum() >= _GROUP        # just a few of them are chance matches at the edge of a chunk
    _, pair = np.unique(rows[:, 3], return_inverse=True)
    return rows[chosen[pair]]


def try_delays(tracklets: dict[str, list[Tracklet]], rig: Rig) -> dict[str, list[np.ndarray]]:
    """Which balls match the main view when a small view is shifted by each value in _CLOCK_SHIFTS."""
    return {view: _paired(tracklets, rig, view, [constant(shift) for shift in _CLOCK_SHIFTS]) for view in VIEWS[1:]}


def rough_delays(trials: Iterable[dict[str, list[np.ndarray]]]) -> dict[str, ViewClock]:
    """Rough delay of each small view, from try_delays on a few pieces of the video.

    Takes the shift that matches the most balls, and the median delay of those balls. In some broadcasts the main view
    goes through one more conversion and is about five frames later than the small views. A fine search alone would
    match nothing there.
    """
    trials, result = list(trials), {}
    for view in VIEWS[1:]:
        shifted = zip(*(trial[view] for trial in trials))               # for each shift, its matches in every piece
        most = max((np.concatenate([each_ball(rows) for rows in parts]) for parts in shifted), key=len)
        result[view] = constant(float(np.median(most[:, 1]))) if len(most) else SYNCHRONOUS
    return result


def _paired(tracklets: dict[str, list[Tracklet]], rig: Rig, view: str, guesses: Sequence[ViewClock]) -> list[np.ndarray]:
    """The balls that match the main view for each guess of how late a small view is.

    One (n, 4) array per guess, with the columns of measure_delays and times in the small view's own clock.
    """
    prior = AeroPrior(delay_sigma=0.8)
    mains = _lasting(tracklets["main"], _CLOCK_POINTS, _CLOCK_SPAN)
    others = _lasting(tracklets.get(view, ()), _CLOCK_FEWEST, _CLOCK_BRIEF)
    if not mains or not others:
        return [np.zeros((0, 4)) for _ in guesses]
    result, seeds = [], None
    for guess in guesses:
        pool = _Pool({"main": mains, view: others}, rig, {view: guess}, prior)
        if seeds is None:                   # main view only, so one fit serves every guess
            seeds = [group for group in (pool.group([i]) for i in range(len(mains))) if _is_flight(group)]
        rows = [np.zeros((0, 4))]
        for pair, (other, merged) in enumerate(_pairs(pool, seeds)):
            time = others[other - len(mains)].time
            late, sigma = pool.lateness(other, merged.fitted)
            rows.append(np.stack([time, guess.at(time) + late, sigma, np.full(len(time), float(pair))], axis=1))
        result.append(np.concatenate(rows))
    return result


def _lasting(tracks: Sequence[Tracklet], points: int, span: float) -> list[Tracklet]:
    """Tracks with at least this many points that last at least span (1/60 s)."""
    return [track for track in tracks if len(track) >= points and track.time[-1] - track.time[0] >= span]


def _pairs(pool: _Pool, seeds: list[_Group]) -> list[tuple[int, _Group]]:
    """The best pairs of a main view flight and a track in the other view, each used at most once."""
    proposals = []
    alone: dict[int, _Group] = {}
    for index, seed in enumerate(seeds):
        for other in pool.reachable(seed):
            if pool.view[other]:
                if other not in alone:
                    alone[other] = pool.group([other])
                if (proposal := _merge(pool, seed, alone[other])) is not None:
                    proposals.append((proposal[0], index, other, proposal[1]))
    used_seeds, used_others, kept = set(), set(), []
    for _, index, other, merged in sorted(proposals, key=lambda item: -item[0]):
        if index not in used_seeds and other not in used_others:
            used_seeds.add(index)
            used_others.add(other)
            kept.append((other, merged))
    return kept
