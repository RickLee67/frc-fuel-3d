"""Find the 3D flight of every ball from the detections of a whole match.

The match is cut into chunks that are solved in parallel. A sample of the chunks goes first. Its flights are used to
refine the cameras (selfcal.py) and to measure how much too big balls look in each view. Then the clocks are measured
again and every chunk is solved with the refined values.

Neighboring chunks overlap, and a ball stays only in the chunk that contains its middle time. If the two chunks disagree
slightly about that time and both keep the ball, the copy is found by the detections it uses.
"""
from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Sequence
from concurrent.futures import Executor
from dataclasses import dataclass, field, replace
from itertools import repeat

import numpy as np

from . import aloft, associate, clocks, extend, finale, selfcal, sight, streak, timebase
from .calibrate import Calibration, Period
from .camera import VIEW_RECTS, VIEWS, Rig
from .clocks import SYNCHRONOUS, ViewClock
from .detect import DetectionSet
from .extend import CONFIDENT, BallFlight, ViewPoints
from .field import BALL_RADIUS, behind_hub
from .finale import Finale
from .flight import FPS, AeroPrior, Observations, fit, observe
from .selfcal import Refinement
from .timebase import TimeBase

_CHUNK = 1500.0        # length of a chunk (1/60 s)
_OVERLAP = 120.0       # how far to look past both ends (1/60 s); longer than the longest flight
_SAMPLE = 3
_ENOUGH_SIZES = 20
_SHARED = 0.3          # a flight is a duplicate if more than this share of its detections belong to another ball
_TELLING = 5
_OVERLOOKED = 4        # a view that should see the ball but misses this many 1/60 s didn't miss it by chance
_WHOLE = 1.4           # within this many radii of a small view's top edge a ball is cut off and reads up to 2.6 px low


@dataclass(frozen=True)
class Reconstruction:
    calibration: Calibration
    clocks: dict[str, ViewClock]
    points: dict[str, ViewPoints]          # moving balls, shake and radius corrected; BallFlight.points indexes these
    balls: list[BallFlight]
    refinement: Refinement | None
    boxes: np.ndarray = field(default_factory=lambda: sight.BOXES)

    def visible(self, ball: BallFlight, seconds: np.ndarray) -> np.ndarray:
        """At which of these times any view should be able to see this ball.

        None can while a camera is still moving or the broadcast has cut to something else.
        """
        place, seen = ball.flight.position(seconds), np.zeros(len(seconds), dtype=bool)
        for view, period, during in self._filming(ball, seconds):
            seen[during] |= sight.visible(period.camera, view, self.captions(period), place[during])
        return seen

    def captions(self, period: Period) -> np.ndarray:
        """Broadcast graphics (boxes) on screen during this camera period."""
        return self.boxes if period.boxes is None else period.boxes

    def overlooked(self, parts: Sequence[BallFlight]) -> set[str]:
        """Views that should have seen this ball but never did. parts are the flights of the ball.

        Usually there was no ball there at all, or its computed position isn't accurate enough.
        """
        missed = dict.fromkeys(self.points.keys() - {view for ball in parts for view in ball.views}, 0)
        for ball in parts:
            seconds = np.arange(ball.start, ball.end, 1 / FPS)
            place = ball.flight.position(seconds)
            for view, period, during in self._filming(ball, seconds):
                if view in missed:
                    clear = sight.visible(period.camera, view, self.captions(period), place[during])
                    missed[view] += int((clear & ~behind_hub(period.camera.center, place[during])).sum())
        return {view for view, count in missed.items() if count >= _OVERLOOKED}

    def _filming(self, ball: BallFlight, seconds: np.ndarray) -> Iterator[tuple[str, Period, np.ndarray]]:
        """Which cameras are filming at these times: the view, its camera period, and which of the times it covers.

        ball is only used to work out the frame number of each time.
        """
        view, index = next(iter(ball.points.items()))
        points, last = self.points[view], index[-1]
        frame = points.frame[last] + np.rint((seconds - self.seconds(view, points.time[last])) * FPS)
        for name in self.points:
            for period in self.calibration.periods.get(name, ()):
                during = (frame >= period.start) & (frame < period.stop)
                if during.any():
                    yield name, period, during

    def sightings(self, ball: BallFlight) -> list[tuple[str, np.ndarray, float, float]]:
        """The views that saw this ball: name, camera position, first and last time it was seen (main view seconds)."""
        seen = []
        for view, index in ball.points.items():
            points, ends = self.points[view], index[[0, -1]]
            period = self.calibration.at(view, int(points.frame[ends[1]]))
            if period is not None:
                seen.append((view, period.camera.center, *map(float, self.seconds(view, points.time[ends]))))
        return seen

    def aloft(self, ball: BallFlight) -> float:
        """How much more likely this ball is flying than rolling on the floor or riding in a robot (log-odds).

        Infinite if two or more views saw it. Also infinite if there is no way to tell, because it has fewer than
        _TELLING points or the camera moved partway.
        """
        if len(ball.views) > 1 or len(ball) < _TELLING:
            return np.inf
        return min(map(aloft.odds, self.observations(ball).values()), default=np.inf)

    def hidden(self, alliance: str) -> float:
        """Share of the space above this HUB opening that no view can see (behind graphics or out of frame)."""
        return sight.hidden(self.calibration.cameras, self.boxes, alliance)

    def rejoined(self, early: BallFlight, late: BallFlight) -> float:
        """How much more likely two flights are one path hidden partway than two separate paths (log Bayes factor)."""
        first, then = self.observations(early), self.observations(late)
        if not first or not then:
            return -np.inf
        parts = []
        for view in VIEWS:
            one, other = first.get(view), then.get(view)
            if one is not None and other is not None:
                other = other.take(other.t > one.t[-1])                          # don't count shared frames twice
            parts += [part for part in (one, other) if part is not None and len(part)]
        slack = AeroPrior(delay_sigma=tuple(self.clocks.get(view, SYNCHRONOUS).unsteady for view in VIEWS[1:]))
        whole = fit(Observations.concat(parts), slack)
        return -np.inf if whole is None else whole.evidence - early.flight.evidence - late.flight.evidence

    def seconds(self, view: str, time: np.ndarray) -> np.ndarray:
        """Convert a view's own time (1/60 s) to seconds of the main view, which is what balls use."""
        time = np.asarray(time, dtype=float)
        return (time - self.clocks.get(view, SYNCHRONOUS).at(time)) / FPS

    def observations(self, ball: BallFlight) -> dict[str, Observations]:
        """A ball's observations in each view, with times converted to the main view.

        Leaves out views whose camera moved partway.
        """
        seen = {}
        for view, index in ball.points.items():
            one = self.points[view].take(index)
            period = self.calibration.at(view, int(one.frame.min()))
            if period is not None and period is self.calibration.at(view, int(one.frame.max())):
                offset = self.clocks.get(view, SYNCHRONOUS).at(one.time)
                seen[view] = observe(Rig({view: period.camera}), view, one.time, one.xy, offset, radius=one.radius, score=one.score)
        return seen


@dataclass(frozen=True)
class _Chunk:
    points: dict[str, ViewPoints]
    offset: dict[str, int]                 # index of its first detection in the whole match
    begin: float                           # it only keeps balls whose middle time is in [begin, end) (s)
    end: float
    rig: Rig


def time_base(detections: DetectionSet) -> TimeBase:
    """Work out when each frame was really captured, from the detections and how much the image changes.

    Uses only confident detections. The unsure ones are mostly noise, and with many balls they would also give many
    votes to "time didn't advance".
    """
    views = {}
    for i, view in enumerate(VIEWS):
        rows = detections.moving.view(i)
        rows = rows[rows[:, 5] >= CONFIDENT]
        views[view] = timebase.ViewDetections(rows[:, 0].astype(int) - detections.first, rows[:, 2:4].astype(float),
                                              rows[:, 4].astype(float))
    return timebase.estimate(detections.changes, views)


def view_points(detections: DetectionSet, base: TimeBase, calibration: Calibration) -> dict[str, ViewPoints]:
    """Moving detections of each view, sorted by time.

    Only frames with a new image and a known camera position count. Balls partly covered by the graphics or by the top
    edge of a small view are left out.
    """
    points = {}
    for i, view in enumerate(VIEWS):
        rows = detections.moving.view(i)
        rows = rows[~sight.covered(detections.boxes, rows[:, 2:4].astype(float), rows[:, 4].astype(float))]
        if i:
            rows = rows[rows[:, 3] - VIEW_RECTS[view][1] >= _WHOLE * rows[:, 4]]
        frame, xy = rows[:, 0].astype(int), rows[:, 2:4].astype(float)
        time, fresh = base.time[frame - detections.first, i], base.fresh[frame - detections.first, i]
        known = np.zeros(len(rows), dtype=bool)
        for period in calibration.periods.get(view, ()):
            inside = fresh & (frame >= period.start) & (frame < period.stop)
            xy[inside] = period.steady(frame[inside], xy[inside])
            known |= inside
        order = np.flatnonzero(known)
        order = order[np.argsort(time[order], kind="stable")]
        every = ViewPoints(time[order], xy[order], rows[order, 4].astype(float), rows[order, 5].astype(float), frame[order])
        points[view] = streak.merge(every, view, detections.boxes)
    return points


def reconstruct(detections: DetectionSet, base: TimeBase, calibration: Calibration, pool: Executor, prior: AeroPrior = AeroPrior(),
                progress: Callable[[float], None] = lambda share: None, finales: Sequence[Finale] = ()) -> Reconstruction:
    """Find the flights of the whole match.

    calibration holds the cameras solved from AprilTags alone, pool is a process pool for the parallel work, and finales
    are the parts where the broadcast switches to a full-frame view.
    """
    points = view_points(detections, base, calibration)
    chunks = _split(points, calibration, base, detections.first, detections.boxes)
    if not chunks:
        return Reconstruction(calibration, {}, points, [], None, detections.boxes)

    def follow(some: Sequence[_Chunk], late: dict[str, ViewClock], start: float, share: float) -> dict[str, ViewClock]:
        # The second pass knows when the clocks jump. Balls around a jump then match, and delays far
        # from the rough guess aren't pulled toward it.
        for turn in range(2):
            parts = list(_reported(pool.map(_measure, some, repeat(late)), len(some), progress, start + turn * share / 2, share / 2))
            late = clocks.follow({view: clocks.joined([pairs[view] for pairs, _ in parts]) for view in VIEWS[1:]},
                                 {view: np.concatenate([steps[view] for _, steps in parts]) for view in VIEWS[1:]})
        return late

    def solve(some: Sequence[_Chunk], late: dict[str, ViewClock], start: float, share: float) -> list[BallFlight]:
        slack = replace(prior, delay_sigma=tuple(late[view].unsteady for view in VIEWS[1:]))
        parts = _reported(pool.map(_solve, some, repeat(late), repeat(slack)), len(some), progress, start, share)
        return combine(parts)

    sample = _sample(chunks)
    about = associate.rough_delays(_reported(pool.map(_try, sample), len(sample), progress, 0.0, 0.05))
    late = follow(sample, about, 0.05, 0.03)
    balls = solve(sample, late, 0.08, 0.14)
    swollen = excess(points, calibration, late, balls)
    points = {view: replace(seen, radius=seen.radius / swollen[view]) for view, seen in points.items()}
    calibration, refinement = selfcal.refine(calibration, points, late, balls, pool, prior)
    calibration, points = finale.carry_on(finales, calibration, points, base, detections.first, swollen["main"])
    progress(0.25)
    chunks = _split(points, calibration, base, detections.first, detections.boxes)
    late = follow(chunks, about, 0.25, 0.25)
    return Reconstruction(calibration, late, points, solve(chunks, late, 0.5, 0.5), refinement, detections.boxes)


def combine(parts: Iterable[Sequence[BallFlight]]) -> list[BallFlight]:
    """Put the balls of all chunks together, sorted by start time.

    If two neighboring chunks both found a ball, only the one with more observations is kept.
    """
    kept, used = [], set()
    for ball in sorted((ball for part in parts for ball in part), key=len, reverse=True):
        rows = {(view, i) for view, index in ball.points.items() for i in index.tolist()}
        if len(rows & used) <= _SHARED * len(rows):
            kept.append(ball)
            used |= rows
    return sorted(kept, key=lambda ball: ball.start)


def excess(points: dict[str, ViewPoints], calibration: Calibration, clocks: dict[str, ViewClock],
           balls: Sequence[BallFlight]) -> dict[str, float]:
    """How many times too big balls look in each view because of blur.

    Measured on balls seen by two or more views, whose distance is certain. With too few of them, assume no change.
    """
    ratio: dict[str, list[float]] = {view: [] for view in points}
    for ball in balls:
        if len(ball.views) < 2:
            continue
        for view, index in ball.points.items():
            seen, clock = points[view].take(index), clocks.get(view, SYNCHRONOUS)
            camera = calibration.at(view, int(seen.frame[0])).camera
            away = ball.flight.position((seen.time - clock.at(seen.time)) / FPS) - camera.center
            distance = np.linalg.norm(away, axis=1)
            expected = camera.pixels_per_radian(away / distance[:, None]) * BALL_RADIUS / distance
            ratio[view].append(float(np.median(np.log(seen.radius / expected))))
    return {view: float(np.exp(np.median(each))) if len(each) >= _ENOUGH_SIZES else 1.0 for view, each in ratio.items()}


def _reported(results: Iterable, count: int, progress: Callable[[float], None], start: float, share: float) -> Iterator:
    for i, result in enumerate(results, 1):
        progress(start + share * i / count)
        yield result


def _split(points: dict[str, ViewPoints], calibration: Calibration, base: TimeBase, first: int,
           boxes: np.ndarray = sight.BOXES) -> list[_Chunk]:
    """Cut the match into chunks. Within a chunk, no camera changes position."""
    def moment(frame: int, view: str = VIEWS[0]) -> float:
        """Time of this frame; for the end just past the last frame, slightly after the last one."""
        index, time = frame - first, base.time[:, VIEWS.index(view)]
        return float(time[index]) if index < len(time) else float(time[-1]) + 1

    borders = sorted({edge for each in calibration.periods.values() for period in each for edge in (period.start, period.stop)})
    chunks = []
    for start, stop in zip(borders, borders[1:]):
        active: dict[str, Period] = {view: period for view in VIEWS if (period := calibration.at(view, start)) is not None}
        begin, end = moment(start), moment(stop)
        if VIEWS[0] not in active or end <= begin:           # time follows the main view, so skip parts without it
            continue
        covers = active[VIEWS[0]].boxes                      # in full frame the graphics are elsewhere
        rig = Rig({view: period.camera for view, period in active.items()}, boxes if covers is None else covers)
        edges = np.linspace(begin, end, max(round((end - begin) / _CHUNK), 1) + 1)
        for low, high in zip(edges, edges[1:]):
            parts, offset = {}, {}
            for view, period in active.items():
                # Look a bit past both ends, but not past the moment a camera changes position.
                a, b = np.searchsorted(points[view].time, (max(low - _OVERLAP, moment(period.start, view)),
                                                           min(high + _OVERLAP, moment(period.stop, view))))
                parts[view], offset[view] = points[view].take(slice(a, b)), int(a)
            chunks.append(_Chunk(parts, offset, low / FPS, high / FPS, rig))
    return chunks


def _sample(chunks: Sequence[_Chunk]) -> list[_Chunk]:
    """From every _SAMPLE chunks, take the one with the most detections.

    When a camera gets bumped, the cut leaves a very short chunk with too few balls to refine on.
    """
    return [max(chunks[i:i + _SAMPLE], key=lambda chunk: sum(map(len, chunk.points.values()))) for i in range(0, len(chunks), _SAMPLE)]


def _try(chunk: _Chunk) -> dict[str, list[np.ndarray]]:
    return associate.try_delays(extend.track(chunk.points, boxes=chunk.rig.boxes), chunk.rig)


def _measure(chunk: _Chunk, late: dict[str, ViewClock]) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Delay of every matched ball in each small view, and how far each step was too long or too short.

    The overlap on both sides is left to the neighboring chunk.
    """
    tracks = extend.track(chunk.points, boxes=chunk.rig.boxes)
    pairs, steps = associate.measure_delays(tracks, chunk.rig, late), {}
    for view in VIEWS[1:]:
        rows, step = pairs[view], clocks.step_sizes(tracks.get(view, ()))
        _, pair = np.unique(rows[:, 3], return_inverse=True)
        middle = clocks.each_ball(rows)[pair, 0]                # by the pair's mean time, so no pair gets split
        pairs[view], steps[view] = rows[_inside(chunk, middle)], step[_inside(chunk, step[:, 0])]
    return pairs, steps


def _inside(chunk: _Chunk, time: np.ndarray) -> np.ndarray:
    return (time >= chunk.begin * FPS) & (time < chunk.end * FPS)


def _solve(chunk: _Chunk, late: dict[str, ViewClock], prior: AeroPrior) -> list[BallFlight]:
    return [replace(ball, points={view: index + chunk.offset[view] for view, index in ball.points.items()})
            for ball in extend.find_flights(chunk.points, chunk.rig, late, prior)
            if chunk.begin <= (ball.start + ball.end) / 2 < chunk.end]
