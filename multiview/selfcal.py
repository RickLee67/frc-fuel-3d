"""Refine the cameras with the balls in the air.

All AprilTags are between about 0.5 and 1.2 m above the floor. Anything higher relies on extrapolating the lens model,
which can be 1 or 2 px off. Balls fly all over the picture, and the same ball has to follow one path under gravity in
every view, so the balls themselves are good for calibration.

The flights of hundreds of balls (at most _ENOUGH) are solved together with the tags. The path of each ball is
eliminated first (Schur complement). That leaves the intrinsics of each camera (including rolling shutter), its pose in
each period, how much later each small view runs as a whole, and how far the structures on the field are from the
drawings. The structures have to be solved as well: from the tags alone it is hard to tell a camera that is off from a
structure that is off, and an earlier mix-up between the two has to be undone here.
"""
from __future__ import annotations

import math
from collections.abc import Sequence
from concurrent.futures import Executor
from dataclasses import dataclass, field, replace
from itertools import repeat

import numpy as np

from . import flight
from .calibrate import MOUNTED_ON, OUT_OF_PLACE, PIVOTS, Calibration, Lens, Period, settled, soft, trust
from .camera import VIEWS, Camera, Rig
from .clocks import SYNCHRONOUS, ViewClock
from .extend import BallFlight, ViewPoints
from .field import load_tags
from .flight import FPS, AeroPrior, Flight, Observations

_TAG_SIGMA = 0.3               # error of a tag corner (px)
_KNEE = 2.0                    # residuals beyond this many sigma count less
_WORST = 3.0                   # flights with a higher Flight.chi2 than this are not used
_CLEAR = 0.6
_ROUNDS = 12
_ENOUGH = 1500                 # most balls to use
_FEWEST = 40                   # with fewer balls than this, nothing is refined
_LEAST_POINTS = 6
_BATCH = 40
# Without a prior, how far the intrinsics may move from their starting values: f, cx, cy, k1, k2, roll.
LENS_LOOSE = np.array([30.0, 30.0, 30.0, 0.05, 0.05, 1.0])
_KNOWN_ROLL = 0.3              # how far the rolling shutter of a known camera may be off; others use LENS_LOOSE
_DELAY_LOOSE = 0.5             # how far the extra delay of a small view may be from 0 (1/60 s)
_LENS_STEP = np.array([1e-2, 1e-2, 1e-2, 1e-6, 1e-6])      # derivative steps for f, cx, cy, k1, k2
_MOVE_STEP = 1e-6
_LENS, _POSE, _MOVE = 6, 6, 4  # unknowns per camera (intrinsics and roll), per pose, per structure


@dataclass(frozen=True)
class Sighting:
    """One flight as seen in one view."""

    view: str
    place: int                 # index into places: where the camera was at that time
    time: np.ndarray           # 1/60 s, with the ViewClock delay taken off
    xy: np.ndarray             # px, with the shake removed


@dataclass(frozen=True)
class Place:
    """A camera in one place, and the tags seen from there."""

    view: str
    camera: Camera
    corners: dict[int, np.ndarray] = field(default_factory=dict)


@dataclass(frozen=True)
class Refinement:
    places: list[Place]
    delays: dict[str, float]           # extra delay of each small view on top of its ViewClock (1/60 s)
    moved: np.ndarray
    used: int                          # balls that were fitted
    before: dict[str, float]           # usual offset of a ball in each view, before and after (px, median)
    after: dict[str, float]


def refine(calibration: Calibration, points: dict[str, ViewPoints], clocks: dict[str, ViewClock], balls: Sequence[BallFlight],
           pool: Executor | None = None, prior: AeroPrior = AeroPrior()) -> tuple[Calibration, Refinement | None]:
    """Refine all cameras of a match with the flights found so far; unchanged if there are too few usable balls."""
    every = [(view, period) for view in VIEWS for period in calibration.periods.get(view, ())]
    places = [Place(view, period.camera, period.corners) for view, period in every]
    number = {(view, period.start): k for k, (view, period) in enumerate(every)}
    seen = [one for ball in balls if (one := _sightings(calibration, points, clocks, number, ball)) is not None]
    if len(seen) < _FEWEST:
        return calibration, None
    seen = seen[::math.ceil(len(seen) / _ENOUGH)]
    lenses = {view: report.prior for view, report in calibration.reports.items() if report.prior is not None}
    result = solve(places, seen, lenses, calibration.moved, prior, pool)
    periods: dict[str, list[Period]] = {view: [] for view in calibration.periods}
    for (view, period), place in zip(every, result.places):
        periods[view].append(replace(period, camera=place.camera))
    return replace(calibration, periods=periods, moved=result.moved), result


def _sightings(calibration: Calibration, points: dict[str, ViewPoints], clocks: dict[str, ViewClock],
               number: dict[tuple[str, int], int], ball: BallFlight) -> list[Sighting] | None:
    """The clear observations of one ball in each view, up to where it drops into the HUB.

    A view whose camera moved during the flight is left out. None if fewer than two views remain.
    """
    if ball.flight.chi2 > _WORST:
        return None
    result = []
    for view, index in ball.points.items():
        one = points[view].take(index)
        period = calibration.at(view, int(one.frame.min()))
        if period is None or period is not calibration.at(view, int(one.frame.max())):
            continue
        time = one.time - clocks.get(view, SYNCHRONOUS).at(one.time)
        good = (one.score >= _CLEAR) & ~ball.flight.inside_hub(time / FPS)      # unreliable once it hits the funnel
        if good.sum() >= _LEAST_POINTS:
            result.append(Sighting(view, number[view, period.start], time[good], one.xy[good]))
    return result if len(result) > 1 else None


def solve(places: Sequence[Place], balls: Sequence[Sequence[Sighting]], lenses: dict[str, Lens] | None = None,
          moved: np.ndarray | None = None, prior: AeroPrior = AeroPrior(), pool: Executor | None = None) -> Refinement:
    """Solve cameras, delays and structures from balls seen in at least two views.

    places and moved (offsets of the structures) are the starting point. lenses is the prior on the intrinsics of each
    view; without one they stay near the start.
    """
    problem = _Problem(places, lenses or {}, np.zeros((len(PIVOTS), _MOVE)) if moved is None else moved, prior)
    batches = [balls[i:i + _BATCH] for i in range(0, len(balls), _BATCH)]

    def linearize(x: np.ndarray) -> _Linear:
        parts = (pool.map if pool else map)(problem.from_balls, repeat(x), batches)
        return sum(parts, problem.from_tags(x))

    x = problem.start
    now = first = linearize(x)
    damping = 1e-3
    for _ in range(_ROUNDS):
        gain = 0.0
        while damping < 1e6:
            normal = now.normal + np.diag(problem.stiffness + damping * np.diag(now.normal) + 1e-12)
            trial = x + np.linalg.solve(normal, now.target)
            after = linearize(trial)
            gain = now.cost - after.cost
            if gain > 0:
                x, now, damping = trial, after, damping * 0.1
                break
            damping *= 10
        if not gain > 1e-4 * now.cost:
            break
    turned = [replace(place, camera=problem.camera(x, k)) for k, place in enumerate(problem.places)]
    delays = {view: float(x[at]) for view, at in problem.delay_at.items()}
    return Refinement(turned, delays, problem.moved(x), now.used, first.usual_bias(), now.usual_bias())


@dataclass
class _Linear:
    """Quadratic approximation of the total cost near a point."""

    normal: np.ndarray
    target: np.ndarray
    cost: float = 0.0
    used: int = 0
    bias: list[tuple[str, float]] = field(default_factory=list)      # (view, usual offset of one ball in px)

    def __add__(self, other: _Linear) -> _Linear:
        return _Linear(self.normal + other.normal, self.target + other.target, self.cost + other.cost,
                       self.used + other.used, self.bias + other.bias)

    def usual_bias(self) -> dict[str, float]:
        return {view: float(np.median([value for name, value in self.bias if name == view]))
                for view in VIEWS if any(name == view for name, _ in self.bias)}


class _Problem:
    """The unknowns, in order: 6 per camera (intrinsics), 6 per pose, 1 delay per small view, 4 per structure."""

    def __init__(self, places: Sequence[Place], lenses: dict[str, Lens], moved: np.ndarray, prior: AeroPrior):
        self.places, self.prior = list(places), prior
        views = [view for view in VIEWS if any(place.view == view for place in self.places)]
        self.lens_at = {view: _LENS * i for i, view in enumerate(views)}
        first = _LENS * len(views)
        self.pose_at = [first + _POSE * i for i in range(len(self.places))]
        first += _POSE * len(self.places)
        self.delay_at = {view: first + i for i, view in enumerate(view for view in views if view != VIEWS[0])}
        self.move_at = first + len(self.delay_at)
        self.size = self.move_at + moved.size
        loose = np.full(self.size, np.inf)
        self.start = np.zeros(self.size)
        for view, at in self.lens_at.items():
            loose[at:at + _LENS] = LENS_LOOSE
            self.start[at:at + _LENS] = np.mean([(*place.camera.params[:5], place.camera.roll)
                                                 for place in self.places if place.view == view], axis=0)
        for place, at in zip(self.places, self.pose_at):
            self.start[at:at + _POSE] = place.camera.params[5:]
        for at in self.delay_at.values():
            loose[at] = _DELAY_LOOSE
        self.start[self.move_at:] = moved.ravel()
        self.usual = self.start.copy()                  # center of the prior
        for view, lens in lenses.items():
            if (at := self.lens_at.get(view)) is not None:
                self.usual[at:at + 5], loose[at:at + 5] = lens.mean, lens.sigma
                if lens.exact and lens.roll is not None:
                    self.usual[at + 5], loose[at + 5] = lens.roll, _KNOWN_ROLL
        self.stiffness = loose**-2.0                    # structures are in from_tags, where a few may be far off
        self.expected, self.belief = prior.table        # prior on the unknowns of a ball

    def camera(self, x: np.ndarray, k: int) -> Camera:
        lens, pose = x[self.lens_at[self.places[k].view]:][:_LENS], x[self.pose_at[k]:][:_POSE]
        return Camera.from_params([*lens[:5], *pose], float(lens[5]))

    def moved(self, x: np.ndarray) -> np.ndarray:
        return x[self.move_at:].reshape(-1, _MOVE)

    def from_tags(self, x: np.ndarray) -> _Linear:
        away = x - self.usual
        result = _Linear(np.zeros((self.size, self.size)), -self.stiffness * away, float((self.stiffness * away**2).sum()))
        moved = self.moved(x)
        far = moved / OUT_OF_PLACE
        held = trust(far)[:, None] * OUT_OF_PLACE**-2
        result.normal[np.diag_indices(self.size)] += np.append(np.zeros(self.move_at), held)
        result.target[self.move_at:] -= (held * moved).ravel()
        result.cost += float(soft(far).sum())
        for k, place in enumerate(self.places):
            camera = self.camera(x, k)
            for tag, corners in place.corners.items():
                drawn, mount = load_tags()[tag], MOUNTED_ON[tag]
                here = settled(drawn, mount, moved[mount])
                error, by_place, columns, slope = self.project(camera, k, here, corners)
                change = np.stack([settled(drawn, mount, moved[mount] + step) - here
                                   for step in np.eye(_MOVE) * _MOVE_STEP], axis=2) / _MOVE_STEP
                columns = np.append(columns, self.move_at + _MOVE * mount + np.arange(_MOVE))
                slope = np.concatenate([slope, by_place @ change], axis=2)
                error, slope = error / _TAG_SIGMA, slope / _TAG_SIGMA
                size = np.linalg.norm(error, axis=1)
                weight = 1 / np.maximum(1.0, size / _KNEE)
                result.normal[np.ix_(columns, columns)] += np.einsum("nia,n,nib->ab", slope, weight, slope)
                result.target[columns] += np.einsum("nia,n,ni->a", slope, weight, error)
                result.cost += float(_robust(size).sum())
        return result

    def from_balls(self, x: np.ndarray, balls: Sequence[Sequence[Sighting]]) -> _Linear:
        """Fit every ball again with the current cameras, then differentiate the residuals by the camera parameters."""
        cameras = [self.camera(x, k) for k in range(len(self.places))]
        result = _Linear(np.zeros((self.size, self.size)), np.zeros(self.size))
        for ball in balls:
            parts = [flight.observe(Rig({one.view: cameras[one.place]}), one.view, one.time, one.xy,
                                    x[self.delay_at[one.view]] if one.view in self.delay_at else 0.0) for one in ball]
            fitted = flight.fit(Observations.concat(parts), self.prior)
            if fitted is None:
                result.cost += 2 * _KNEE * sum(flight.INDEPENDENT[VIEWS.index(one.view)] * len(one.time) for one in ball)
            else:
                self._add_ball(result, cameras, ball, parts, fitted)
        return result

    def _add_ball(self, result: _Linear, cameras: list[Camera], ball: Sequence[Sighting], parts: list[Observations],
                  fitted: Flight) -> None:
        away = fitted.params - self.expected
        own, own_target = np.diag(self.belief), -self.belief * away
        cross, shared, shared_target = np.zeros((flight._UNKNOWNS, self.size)), np.zeros((self.size, self.size)), np.zeros(self.size)
        result.cost += float((self.belief * away**2).sum())
        result.used += 1
        for one, obs in zip(ball, parts):
            index, camera, sigma = VIEWS.index(one.view), cameras[one.place], flight.VIEW_SIGMA[one.view]
            q = obs.t - fitted.t0 - (fitted.params[7 + index] if index else 0.0)
            position, velocity, change = flight._evaluate(fitted.params, q)
            error, by_place, columns, slope = self.project(camera, one.place, position, one.xy)
            motion = np.einsum("nij,nj->ni", by_place, velocity) / FPS              # px per 1/60 s on the screen
            slope[:, :, 5] = motion * (one.xy[:, 1] - camera.cy)[:, None] / 1000    # rolling shutter
            if index:
                columns = np.append(columns, self.delay_at[one.view])
                slope = np.concatenate([slope, -motion[:, :, None]], axis=2)
            mine = np.zeros((len(q), 2, flight._UNKNOWNS))
            mine[:, :, :3] = by_place
            mine[:, :, 3:8] = by_place @ change
            if index:
                mine[:, :, 7 + index] = -motion * FPS
            size = np.linalg.norm(error, axis=1) / sigma
            share = flight.INDEPENDENT[index]
            weight = share / np.maximum(1.0, size / _KNEE) / sigma**2
            result.cost += float(share * _robust(size).sum())
            own += np.einsum("nia,n,nib->ab", mine, weight, mine)
            own_target += np.einsum("nia,n,ni->a", mine, weight, error)
            cross[:, columns] += np.einsum("nia,n,nib->ab", mine, weight, slope)
            shared[np.ix_(columns, columns)] += np.einsum("nia,n,nib->ab", slope, weight, slope)
            shared_target[columns] += np.einsum("nia,n,ni->a", slope, weight, error)
            result.bias.append((one.view, float(np.linalg.norm(np.median(error, axis=0)))))
        if fitted.chi2 <= _WORST:
            solved = np.linalg.solve(own, np.column_stack([cross, own_target]))        # removes the ball's 10 unknowns
            result.normal += shared - cross.T @ solved[:, :-1]
            result.target += shared_target - cross.T @ solved[:, -1]

    def project(self, camera: Camera, k: int, points: np.ndarray, seen: np.ndarray,
                ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Measured minus predicted, and the derivatives of the prediction.

        Returns (error, derivative by 3D position, indices of the unknowns of place k, derivative by those unknowns).
        The derivative by rolling shutter depends on how fast the ball moves, so it stays 0 here and _add_ball fills it
        in. Tags don't move, so for them 0 is right.
        """
        uv, _ = camera.project(points)
        by_place = np.stack([(camera.project(points + step)[0] - uv) / 1e-5 for step in np.eye(3) * 1e-5], axis=2)
        params = camera.params
        slope = np.zeros((len(points), 2, _LENS + _POSE))
        for j, step in enumerate([*_LENS_STEP, *[1e-6] * _POSE]):
            moved = params.copy()
            moved[j] += step
            slope[:, :, j if j < 5 else j + 1] = (Camera.from_params(moved).project(points)[0] - uv) / step
        columns = np.concatenate([self.lens_at[self.places[k].view] + np.arange(_LENS), self.pose_at[k] + np.arange(_POSE)])
        return seen - uv, by_place, columns, slope


def _robust(size: np.ndarray) -> np.ndarray:
    """Huber cost: quadratic when small, linear when large."""
    return np.where(size <= _KNEE, size**2, 2 * _KNEE * size - _KNEE**2)
