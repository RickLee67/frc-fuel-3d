"""Find the flight of every ball from the detections of all three views.

2D tracks break when balls cover each other, pass in front of something yellow or are missed for a moment, but a 3D
flight already knows where the ball will be next. So the 2D tracks are first put together into draft flights. Each
flight then claims the detections at its predicted positions, earlier, later and in the other views, and is fitted
again, for a few rounds. Detections that no flight claimed are then tracked once more, which also finds the balls that
were hidden at first. Shake-The-Box, which tracks large numbers of particles in fluid dynamics, uses the same idea.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from . import associate, flight, knock, origins, seek, sight, track2d
from ._jit import njit
from .associate import SAME_BALL
from .camera import VIEWS, Rig, project_one
from .clocks import SYNCHRONOUS, ViewClock
from .field import BALL_RADIUS
from .flight import AeroPrior, Flight, Observations
from .track2d import Tracklet

_LOOK = 1.2                # search this far back and ahead (s); the scoreboard hides a high shot for about 1 s at most
_SILENCE = 0.14            # stop extending after this long without any view seeing a ball that should be visible (s)
_GATE = 3.5                # most standard deviations between a detection and the prediction
_SLACK = 1.0               # extra error allowed on top of the detection noise (px)
_FAR = 40.0                # skip detections farther than this from the predicted position (px)
_VAGUE = 5.0               # with a prediction error above this (px) there is no telling if it is the same ball
# False detections next to a ball mostly have low confidence and the wrong size. The log-odds that a detection
# with confidence s is real are about 12 * (s - 0.54), from comparing detections within 2 px of a reliable
# flight with unclaimed ones 4 to 12 px away in 15 matches.
_ODDS, _EVEN = 12.0, 0.54
CONFIDENT = 0.3           # confidence needed for a new 2D track; weaker detections can only join a known flight
_PASSES = 2                # times to run everything; the second looks again at detections nobody claimed
_ROUNDS = 3                # rounds of claiming and refitting after each draft
_NEAR = 1.5                # two flights can only be the same ball if they are this close at the same moment (m)
_ALIKE = 60.0              # don't try merging above this squared Mahalanobis distance of position and velocity
_CLASH = 0.2               # two different balls if both are seen at once in more than this share of the observations
_TOUCHING = 0.14           # two balls can't have centers closer than this (m); they would overlap (diameter 0.15)
_TOGETHER = 0.08           # two flights must coexist at least this long (s) to judge whether they are one ball
_COVERS = 0.9              # a detection within this many radii of the prediction is on top of it
_MOSTLY = 0.85             # at least this share of the detections must be on top
_WITHIN = 0.7              # the shorter flight can only be dropped if this share of its time is within the longer one
_ALONE = 10                # detections needed while both exist to say that only one of them is ever seen
# Looking for balls in the views that missed them (seek.py).
_SOUGHT, _SOUGHT_SECONDS = 8, 0.2      # observations and seconds a flight needs for its prediction to be useful
_BEYOND = 0.1              # search this much earlier and later as well (s)
_WIDER = 1.5               # single-view flights understate their error by about this factor, tested on multi-view balls
_PROMISING = 4.0           # log-odds a route needs before it is worth refitting
_FOUND = 12.0              # log Bayes factor to accept it; higher than SAME_BALL because many routes were tried
_KNOCKS = 3                # cut a flight at most this many levels deep
# Balls dropping out of an exit are soon hidden, so each view often sees only a short piece. In 218 matches, 18%
# of the pairs of pieces that were close in time and had no view in common had evidence above 0 when put
# together. With balls moved in from other times it was only 1 to 2%.
_LEAVING = 0.3             # only try balls that came out of an exit with more than this probability
_SOON = 0.15               # the two pieces must start within this time of each other (s)
_BROKEN = 0.05             # largest gap when one piece follows the other (s)
_REJOINED = 0.0            # log Bayes factor over two separate balls needed to join them

_NO_POINTS = np.zeros(0, dtype=np.int64)


@dataclass(frozen=True)
class ViewPoints:
    """The detections of one view in time order, without repeated frames."""

    time: np.ndarray       # when it was filmed (1/60 s)
    xy: np.ndarray
    radius: np.ndarray
    score: np.ndarray
    frame: np.ndarray

    def __len__(self) -> int:
        return len(self.time)

    def take(self, index: np.ndarray | slice) -> ViewPoints:
        return ViewPoints(*(getattr(self, name)[index] for name in self.__dataclass_fields__))


@dataclass(frozen=True, eq=False)
class BallFlight:
    """One flight of one ball."""

    flight: Flight
    points: dict[str, np.ndarray]      # view -> which of its detections are this ball, in time order
    start: float                       # time of the first and last observation (s)
    end: float

    @property
    def views(self) -> tuple[str, ...]:
        return tuple(view for view in VIEWS if len(self.points.get(view, ())))

    def __len__(self) -> int:
        return sum(len(index) for index in self.points.values())


def find_flights(points: dict[str, ViewPoints], rig: Rig, clocks: dict[str, ViewClock],
                 prior: AeroPrior = AeroPrior()) -> list[BallFlight]:
    """Find every flight in the detections, sorted by start time."""
    scene = _Scene(points, rig, clocks, prior)
    balls: list[BallFlight] = []
    for _ in range(_PASSES):
        known = {view: sum(view in ball.points for ball in balls) for view in points}
        tracklets = associate.split(track(points, balls, rig.boxes), rig, clocks, prior, known)
        drafts = associate.assemble(tracklets, rig, clocks, prior, list(zip(_members(balls), [ball.flight for ball in balls])))
        balls = scene.settle([scene.from_draft(draft, tracklets) for draft in drafts])
    for _ in range(2):                                              # a second view often makes the third one findable
        balls = scene.seek(balls)
    balls = [part for ball in scene.unify(balls) for part in scene.knocked(ball)]
    return sorted(scene.rejoin(balls), key=lambda ball: ball.start)


def track(points: dict[str, ViewPoints], balls: Sequence[BallFlight] = (), boxes: np.ndarray = sight.NOTHING) -> dict[str, list[Tracklet]]:
    """2D tracks of each view: first one per known flight, then new ones from the detections nobody claimed."""
    tracklets = {}
    for view, found in points.items():
        known = [ball.points[view] for ball in balls if view in ball.points]
        free = found.score >= CONFIDENT
        for index in known:
            free[index] = False
        spare = np.flatnonzero(free)
        fresh = track2d.build(found.time[spare], found.xy[spare], found.radius[spare], track2d.DEFAULTS[view], boxes=boxes)
        tracklets[view] = [Tracklet(found.time[index], found.xy[index], found.radius[index], index, found.score[index])
                           for index in known + [spare[one.index] for one in fresh]]
    return tracklets


def _members(balls: Sequence[BallFlight]) -> list[list[tuple[str, int]]]:
    """Which tracks from track() each known flight is made of."""
    count = dict.fromkeys(VIEWS, 0)
    members = []
    for ball in balls:
        members.append([(view, count[view]) for view in ball.points])
        for view in ball.points:
            count[view] += 1
    return members


@njit(cache=True)
def _claims(params, cov, scale, t0, intrinsics, rotation, translation, sigma, seconds, first, xy, radius, score, rough):
    """The detection in each frame that looks most like this ball (position, size, confidence), and its cost."""
    q = seconds - t0
    position, velocity, change = flight._evaluate(params, q)
    chosen, costs = [], []
    ray = np.empty((1, 3))
    up = np.array([0.0, 0.0, 1.0])
    for i in range(len(q)):
        buried = BALL_RADIUS - position[i, 2]                # balls don't go below the floor; that is something else
        if buried > 0 and buried > _GATE * np.sqrt(flight.variance_along(up, change[i], cov) * scale):
            continue
        u, v, depth, ppr, distance = project_one(intrinsics, rotation, translation,
                                                 position[i, 0], position[i, 1], position[i, 2])
        if depth < 0.3:
            continue
        late = intrinsics[5] * (v - intrinsics[2]) / 1000 / flight.FPS         # rolling shutter: this row's delay (s)
        u, v, depth, ppr, distance = project_one(intrinsics, rotation, translation, position[i, 0] + late * velocity[i, 0],
                                                 position[i, 1] + late * velocity[i, 1], position[i, 2] + late * velocity[i, 2])
        for k in range(3):
            centre = -(rotation[0, k] * translation[0] + rotation[1, k] * translation[1] + rotation[2, k] * translation[2])
            ray[0, k] = (position[i, k] - centre) / distance
        side = flight._side_vectors(ray)[0]
        blur = max(flight.variance_along(side[0], change[i], cov), flight.variance_along(side[1], change[i], cov))
        blur = np.sqrt(blur * scale) * ppr / distance
        if blur >= _VAGUE:
            continue
        expected = ppr * BALL_RADIUS / distance
        best, likeliest = np.inf, -1
        for j in range(first[i], first[i + 1]):
            square = (xy[j, 0] - u) ** 2 + (xy[j, 1] - v) ** 2
            if square > _FAR**2:
                continue
            spread = sigma**2 + _SLACK**2 + blur**2 + rough[j] ** 2 + (flight._SQUEEZED * (radius[j] - expected)) ** 2
            size = np.log(radius[j] / expected) ** 2 / (flight._SIZE_BIAS**2 + flight._SIZE_JITTER**2
                                                        + (flight._SIZE_PIXELS / expected) ** 2)
            miss = square / spread + 5 * np.log(1 + size / 4) + 2 * _ODDS * max(_EVEN - score[j], 0.0)
            if miss < _GATE**2 and miss + 2 * np.log(spread) < best:
                best, likeliest = miss + 2 * np.log(spread), j
        if likeliest >= 0:
            chosen.append(likeliest)
            costs.append(best)
    return np.array(chosen, dtype=np.int64), np.array(costs, dtype=np.float64)


@njit(cache=True)
def paths(params, t0, start, end, look):
    """Positions of every flight each 1/30 s, including look seconds before and after it.

    Returns the index of each flight's first position (in 1/30 s) and the positions.
    """
    first = np.floor((start - look) * 30).astype(np.int64)
    return first, [flight._evaluate(params[i], np.arange(first[i], np.ceil((end[i] + look) * 30) + 1) / 30 - t0[i])[0]
                   for i in range(len(t0))]


@njit(cache=True)
def _alike(params, cov, t0, start, end):
    """Pairs of flights close enough in time whose position and velocity midway agree within their errors.

    start must be in ascending order.
    """
    first, path = paths(params, t0, start, end, _LOOK)
    pairs = []
    for i in range(len(t0)):
        for j in range(i + 1, len(t0)):
            if start[j] > end[i] + _LOOK:
                break
            middle = (start[j] + min(end[i], end[j])) / 2
            k = int(np.rint(middle * 30))
            if ((path[i][k - first[i]] - path[j][k - first[j]]) ** 2).sum() > _NEAR**2:
                continue
            here, unsure = flight.state(params[i], cov[i], middle - t0[i])
            there, also = flight.state(params[j], cov[j], middle - t0[j])
            solved, lower = flight._factor(unsure + also)
            if solved and ((here - there) * flight._solve(lower, here - there)).sum() < _ALIKE:
                pairs.append((i, j))
    return pairs


class _View:
    """The detections of one view, grouped by frame."""

    def __init__(self, view: str, points: ViewPoints, rig: Rig, clock: ViewClock):
        self.name, self.camera, self.boxes = view, rig.cameras[view], rig.boxes
        self.time, self.xy, self.radius, self.score = points.time, points.xy, points.radius, points.score
        self.obs = flight.observe(rig, view, points.time, points.xy, clock.at(points.time), radius=points.radius, score=points.score)
        moments, first = np.unique(points.time, return_index=True)
        self.first = np.append(first, len(points))                  # frame k has detections first[k]:first[k + 1]
        self.seconds = (moments - clock.at(moments)) / flight.FPS
        self.every = float(np.median(np.diff(moments))) if len(moments) > 1 else 1.0       # frame interval (1/60 s)

    def matches(self, ball: BallFlight) -> tuple[np.ndarray, np.ndarray]:
        """Detections at the predicted positions and the cost of each (-2 times the log density; lower is more likely).

        Comparing standard deviations alone would favor flights with vague predictions.
        """
        low, high = np.searchsorted(self.seconds, (ball.start - _LOOK, ball.end + _LOOK))
        if low == high:
            return _NO_POINTS, np.zeros(0)
        f = ball.flight
        return _claims(f.params, f.cov, max(f.chi2, 1.0), f.t0 + f.late(self.name), *self.camera.packed, self.obs.sigma[0],
                       self.seconds[low:high], self.first[low:high + 1], self.xy, self.radius, self.score, self.obs.rough)

    def route(self, ball: BallFlight, free: np.ndarray) -> tuple[float, np.ndarray]:
        """Find the route along the least certain direction of ball that stays on the free detections.

        Returns its log-odds and which detections it covers.
        """
        low, high = np.searchsorted(self.seconds, (ball.start - _BEYOND, ball.end + _BEYOND))
        if high - low < seek.LEAST:
            return -np.inf, _NO_POINTS
        f = ball.flight
        return seek.route(f.params, f.cov * max(f.chi2, 1.0) * _WIDER**2, self.seconds[low:high] - f.t0, *self.camera.packed,
                          np.array(sight.REGIONS[self.name], dtype=float), self.boxes, self.obs.sigma[0], self.first[low:high + 1],
                          self.xy, self.radius, self.score, np.minimum(_ODDS * (self.score - _EVEN), 0.0), self.obs.rough, free)

    def distinct(self, ball: BallFlight, mine: np.ndarray, other: np.ndarray) -> int:
        """How many pairs look like two real balls rather than the head and tail of one motion blur.

        mine are detections of ball, and other are the ones in the same frames.
        """
        t = self.obs.t[mine]
        motion = ball.flight.appears(self.camera, t + 0.5 / flight.FPS) - ball.flight.appears(self.camera, t - 0.5 / flight.FPS)
        apart = [_off_path(dx, dy, vx, vy, self.every) for (dx, dy), (vx, vy) in zip(self.xy[other] - self.xy[mine], motion)]
        near = _COVERS * (self.radius[mine] + self.radius[other]) / 2
        return int(np.count_nonzero(~(np.array(apart) < near)))

    def blur(self, ball: BallFlight, pair: tuple[BallFlight, BallFlight]) -> float:
        """Largest error of the predicted position of ball in this view while both flights exist (px)."""
        moments = np.linspace(max(one.start for one in pair), min(one.end for one in pair), 3)
        away = ball.flight.position(moments) - self.camera.center
        distance = np.linalg.norm(away, axis=1)
        across = np.eye(3) - away[:, :, None] * away[:, None, :] / distance[:, None, None] ** 2
        spread = np.linalg.eigvalsh(across @ ball.flight.position_cov(moments) @ across)[:, -1]
        return float((np.sqrt(np.maximum(spread, 0)) * self.camera.pixels_per_radian(away / distance[:, None]) / distance).max())


@njit(cache=True)
def _off_path(dx, dy, vx, vy, every):
    """How far a detection is from the path the ball sweeps during this frame (px).

    The detection is (dx, dy) px from the ball, which moves (vx, vy) px per 1/60 s. While the shutter is open the ball
    smears into a streak, and what gets measured may be its head, its tail or anything in between. The shutter can't
    stay open longer than the time between two frames (every), so a detection up to that far along the direction of
    flight may be the same ball. If there really are two balls, one shooter never fires them this close together, and
    balls side by side are off to the side.
    """
    speed = np.hypot(vx, vy)
    along, across = np.hypot(dx, dy), 0.0
    if speed > 1e-6:
        along, across = abs(dx * vx + dy * vy) / speed, abs(dx * vy - dy * vx) / speed
    return np.hypot(max(along - every * speed, 0.0), across)


@njit(cache=True)
def _overlapping(params, t0, start, end):
    """Pairs of flights that exist at the same time and overlap all the way; start must be in ascending order."""
    first, path = paths(params, t0, start, end, _LOOK)
    pairs = []
    for i in range(len(t0)):
        for j in range(i + 1, len(t0)):
            if start[j] > end[i]:
                break
            last = min(end[i], end[j])
            if last - start[j] < _TOGETHER:
                continue
            for k in range(int(np.rint(start[j] * 30)), int(np.rint(last * 30)) + 1):
                if ((path[i][k - first[i]] - path[j][k - first[j]]) ** 2).sum() > _TOUCHING**2:
                    break
            else:
                pairs.append((i, j))
    return pairs


@njit(cache=True)
def _covered(params, t0, start, end, intrinsics, rotation, translation, cut, seconds, xy, radius, every):
    """For flights i and j at the same time, how far i's detections are from the path j sweeps (_off_path).

    cut[i]:cut[i + 1] are the detections of flight i in this view. Each row is i, j, how many were compared, how many
    were on top, mean distance (px) and mean radius (px).
    """
    first, path = paths(params, t0, start, end, _LOOK)
    rows = []
    for i in range(len(t0)):
        if cut[i] == cut[i + 1]:
            continue
        for j in range(len(t0)):
            low, high = max(start[i], start[j]), min(end[i], end[j])
            if i == j or high - low < _TOGETHER:
                continue
            count, covered, apart, size = 0, 0, 0.0, 0.0
            for k in range(cut[i] + np.searchsorted(seconds[cut[i]:cut[i + 1]], low - 1e-6), cut[i + 1]):
                if seconds[k] > high + 1e-6:
                    break
                distance = _off_flight(seconds[k], xy[k], first[j], path[j], intrinsics, rotation, translation, every)
                count, covered = count + 1, covered + (distance < _COVERS * radius[k])
                apart, size = apart + distance, size + radius[k]
                if count == 4 and covered == 0 and apart > 12 * size:
                    break
            if count:
                rows.append((float(i), float(j), float(count), float(covered), apart / count, size / count))
    return rows


@njit(cache=True)
def _off_flight(second, xy, first, path, intrinsics, rotation, translation, every):
    """How far detection xy is from the path a flight sweeps in the frame at time second (_off_path).

    first and path belong to that flight, see paths.
    """
    late = 0.0
    for _ in range(2):                                      # the first round finds the row, which sets the delay
        at = (second + late) * 30 - first
        n = min(max(int(at), 0), len(path) - 2)
        step = path[n + 1] - path[n]                        # 1/30 s between points; a straight line is only 1 mm off
        place = path[n] + (at - n) * step
        u, v, depth, _, _ = project_one(intrinsics, rotation, translation, place[0], place[1], place[2])
        if depth < 0.3:
            return 1e4
        late = intrinsics[5] * (v - intrinsics[2]) / 1000 / flight.FPS
    ahead = place + step / 2                                # 1/60 s later
    u2, v2, _, _, _ = project_one(intrinsics, rotation, translation, ahead[0], ahead[1], ahead[2])
    return _off_path(xy[0] - u, xy[1] - v, u2 - u, v2 - v, every)


class _Scene:
    """All detections and cameras; claims detections, refits flights and merges them."""

    def __init__(self, points: dict[str, ViewPoints], rig: Rig, clocks: dict[str, ViewClock], prior: AeroPrior):
        self.prior = prior
        self.checked: set[BallFlight] = set()
        self.views = {view: _View(view, found, rig, clocks.get(view, SYNCHRONOUS))
                      for view, found in points.items() if len(found) and view in rig.cameras}

    def from_draft(self, draft: associate.Draft, tracklets: dict[str, list[Tracklet]]) -> BallFlight:
        points: dict[str, list[np.ndarray]] = {}
        for view, i in draft.members:
            points.setdefault(view, []).append(tracklets[view][i].index)
        return BallFlight(draft.flight, {view: np.sort(np.concatenate(index)) for view, index in points.items()},
                          draft.start, draft.end)

    def settle(self, balls: list[BallFlight]) -> list[BallFlight]:
        """Claim and refit again and again, checking that all views of a flight show the same ball.

        After the first round, flights that are the same ball are merged.
        """
        for turn in range(_ROUNDS):
            balls = [part for ball in self.claim(balls) for part in self.divide(ball)]
            if turn == 0:
                balls = self.merge(balls)
        return balls

    def claim(self, balls: list[BallFlight]) -> list[BallFlight]:
        """Give each detection to the most likely flight, then refit every flight."""
        if not balls:
            return []
        claimed: list[dict[str, np.ndarray]] = [{} for _ in balls]
        for name, view in self.views.items():
            matches = [view.matches(ball) for ball in balls]
            owner = np.concatenate([np.full(len(index), i) for i, (index, _) in enumerate(matches)])
            index = np.concatenate([index for index, _ in matches])
            order = np.argsort(np.concatenate([cost for _, cost in matches]), kind="stable")
            taken, winner = np.unique(index[order], return_index=True)      # cheapest claim per detection; taken sorted
            for i, group in zip(*_split(owner[order[winner]], taken)):
                claimed[i][name] = group
        settled = [self.refit(ball, self.reach(ball, points)) for ball, points in zip(balls, claimed)]
        return [ball for ball in settled if ball is not None]

    def seek(self, balls: list[BallFlight]) -> list[BallFlight]:
        """Look for flights in the views that missed them; the result is sorted by start time.

        The detections found may already belong to another flight that only this view saw. First assume both are the
        same ball and take over all of it; if that doesn't fit, move only the detections on the route.
        """
        routes = []
        for name, view in self.views.items():
            free = np.ones(len(view.xy), dtype=bool)
            for ball in balls:
                if name in ball.points and len(ball.views) > 1:
                    free[ball.points[name]] = False
            for i, ball in enumerate(balls):
                if name not in ball.points and len(ball) >= _SOUGHT and ball.end - ball.start >= _SOUGHT_SECONDS:
                    odds, index = view.route(ball, free)
                    if odds > _PROMISING and len(index) >= seek.LEAST:
                        routes.append((odds, i, name, index))
        found = dict(enumerate(balls))
        owner = {name: np.full(len(view.xy), -1) for name, view in self.views.items()}
        for i, ball in enumerate(balls):
            for name, index in ball.points.items():
                owner[name][index] = i
        for _, i, name, index in sorted(routes, key=lambda route: -route[0]):
            if i not in found or name in found[i].points:
                continue
            # An earlier route may have just put some of these into a two-view flight; those can't be taken.
            index = index[[k not in found or len(found[k].views) == 1 for k in owner[name][index].tolist()]]
            others = set(owner[name][index].tolist()) & found.keys()
            whole = np.unique(np.concatenate([index] + [found[k].points[name] for k in others]))
            both = self.completed(found[i], name, whole) or self.completed(found[i], name, np.sort(index))
            if both is None:
                continue
            for k in others:
                rest = np.setdiff1d(found[k].points[name], both.points[name])
                left = self.fit({name: rest}, found[k].flight) if 2 * len(rest) >= len(found[k]) else None
                if left is None:
                    del found[k]
                else:
                    found[k] = left
            found[i] = both
            owner[name][both.points[name]] = i
        return sorted(found.values(), key=lambda ball: ball.start)

    def completed(self, ball: BallFlight, name: str, index: np.ndarray) -> BallFlight | None:
        """Add the detections of another view; None unless this is much more likely than a different ball."""
        if len(index) < seek.LEAST:
            return None
        both = self.fit({**ball.points, name: index}, ball.flight)
        other = flight.fit(self.views[name].obs.take(index), self.prior)
        if both is None or other is None or both.flight.evidence - ball.flight.evidence - other.evidence < _FOUND:
            return None
        return both

    def knocked(self, ball: BallFlight, depth: int = 0) -> list[BallFlight]:
        """Cut a flight in two where another ball brushed it; events.py later joins the parts into one ball."""
        if depth == _KNOCKS or len(ball) < 12 or ball.end - ball.start < _SOUGHT_SECONDS:
            return [ball]
        moment = knock.when(self.observations(ball.points), ball.flight, self.prior)
        if moment is None:
            return [ball]
        parts = []
        for later in (False, True):
            points = {view: index[(self.views[view].obs.t[index] >= moment) == later] for view, index in ball.points.items()}
            points = {view: index for view, index in points.items() if len(index)}
            obs = self.observations(points)
            fitted = flight.fit(obs, self.prior, ball.flight) if len(obs) >= 4 else None
            if fitted is None:
                return [ball]
            parts.append(BallFlight(fitted, points, float(obs.t.min()), float(obs.t.max())))
        return [piece for part in parts for piece in self.knocked(part, depth + 1)]

    def reach(self, ball: BallFlight, points: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        """Extend from the original time span to both sides; stop once no view has seen the ball for too long."""
        if not points:
            return points
        seconds = np.sort(np.concatenate([self.views[view].obs.t[index] for view, index in points.items()]))
        inside = seconds[(seconds >= ball.start - 1e-6) & (seconds <= ball.end + 1e-6)]
        start, end = (inside[0], inside[-1]) if len(inside) else (ball.start, ball.end)
        for moment in seconds[seconds > end]:
            if self.quiet(ball, end, moment) > _SILENCE:
                break
            end = moment
        for moment in seconds[seconds < start][::-1]:
            if self.quiet(ball, moment, start) > _SILENCE:
                break
            start = moment
        kept = {view: index[(self.views[view].obs.t[index] >= start) & (self.views[view].obs.t[index] <= end)]
                for view, index in points.items()}
        return {view: index for view, index in kept.items() if len(index)}

    def quiet(self, ball: BallFlight, start: float, end: float) -> float:
        """Seconds between start and end, while the ball wasn't seen, in which it should have been visible."""
        if end - start <= _SILENCE:
            return end - start
        moments = np.arange(start, end, 1 / flight.FPS)
        place = ball.flight.position(moments)
        missed = np.any([sight.visible(view.camera, name, view.boxes, place) for name, view in self.views.items()], axis=0)
        return float(missed.sum() / flight.FPS)

    def observations(self, points: dict[str, np.ndarray]) -> Observations:
        return Observations.concat([self.views[view].obs.take(index) for view, index in points.items()])

    def fit(self, points: dict[str, np.ndarray], start: Flight | None = None) -> BallFlight | None:
        """Fit one flight to these detections; None if the result isn't plausible.

        start is a rough flight that is already known.
        """
        if not points:
            return None
        obs = self.observations(points)
        fitted = flight.fit(obs, self.prior, start)
        if fitted is None or not associate.is_plausible(fitted, obs):
            return None
        return BallFlight(fitted, points, float(obs.t.min()), float(obs.t.max()))

    def divide(self, ball: BallFlight) -> list[BallFlight]:
        """Check for each view whether it shows the same ball as the others; if not, split the flight in two."""
        if len(ball.views) < 2 or ball in self.checked:
            return [ball]
        parts = {view: {view: index} for view, index in ball.points.items()}
        rest = {view: {other: index for other, index in ball.points.items() if other != view} for view in parts}
        support = {}
        for view in parts:
            both = [flight.fit(self.observations(some), self.prior) for some in (parts[view], rest[view])]
            support[view] = ball.flight.evidence - sum(one.evidence for one in both) if None not in both else np.inf
        odd = min(support, key=lambda view: (support[view], len(ball.points[view])))
        if support[odd] > SAME_BALL:
            self.checked.add(ball)
            return [ball]
        halves = [self.fit(rest[odd]), self.fit(parts[odd])]
        return [part for half in halves if half is not None for part in self.divide(half)]

    def refit(self, ball: BallFlight, points: dict[str, np.ndarray]) -> BallFlight | None:
        """Refit with the claimed detections.

        If the new fit isn't plausible, keep the old flight, or return None if other flights claimed most of its
        observations.
        """
        if points.keys() == ball.points.keys() and all(np.array_equal(index, ball.points[view]) for view, index in points.items()):
            return ball
        fitted = self.fit(points, ball.flight)
        if fitted is not None:
            return fitted
        lost = sum(len(index) for index in points.values()) < 0.5 * len(ball)
        return None if lost else ball

    def merge(self, balls: list[BallFlight]) -> list[BallFlight]:
        """Merge flights that are really the same ball.

        They have the same position and velocity at the same moment, and one ball is more likely than two.
        """
        tried: set[tuple[int, int]] = set()
        numbered = list(enumerate(balls))
        count = len(balls)
        while len(numbered) > 1:
            numbered.sort(key=lambda item: item[1].start)
            params, times = _packed([ball for _, ball in numbered])
            cov = np.array([ball.flight.cov * max(ball.flight.chi2, 1.0) for _, ball in numbered])
            gone: set[int] = set()
            for i, j in _alike(params, cov, *times):
                (first, a), (second, b) = numbered[i], numbered[j]
                if i in gone or j in gone or (first, second) in tried:
                    continue
                merged = self.joined(a, b)
                tried.add((first, second))
                if merged is not None:
                    gone |= {i, j}
                    numbered.append((count, merged))
                    count += 1
            if not gone:
                break
            numbered = [item for k, item in enumerate(numbered) if k not in gone]
        return [ball for _, ball in numbered]

    def unify(self, balls: list[BallFlight]) -> list[BallFlight]:
        """Two flights that overlap all the way are one ball: merge them, or else keep the one with more observations.

        balls must be sorted by start time. If only a short part overlaps, it isn't certain, so they are merged only if
        one ball is more likely than two; the same goes for flights that overlap one that was already merged away. For
        flights that were never seen at the same time, any evidence above zero is enough: with the time of the small
        views shifted on purpose, false matches were only 6% of the real ones.
        """
        balls = list(balls)
        into = np.arange(len(balls))
        surely, perhaps = self.same(balls)
        for k, pair in enumerate(surely + perhaps):
            i, j = into[list(pair)]
            if i == j:
                continue
            shorter, longer = sorted((i, j), key=lambda one: len(balls[one]))
            a, b = balls[longer], balls[shorter]
            if k < len(surely) and (i, j) == pair:
                whole = self.fit(self.union(a, b)[0], a.flight)
                if whole is None and min(a.end, b.end) - max(a.start, b.start) >= _WITHIN * (b.end - b.start):
                    whole = a
            else:
                whole = self.joined(a, b, 0.0 if self.alone(a, b) else SAME_BALL)
            if whole is not None:
                balls[longer] = whole
                into[into == shorter] = longer
        return [ball for k, ball in enumerate(balls) if into[k] == k]

    def rejoin(self, balls: list[BallFlight]) -> list[BallFlight]:
        """Join the pieces of a ball that dropped out of an exit.

        Each view may have seen only a short piece, or the flight broke in two. The official count has one ball there,
        and without this it would be two here.
        """
        balls = list(balls)
        while balls:
            begins = origins.of(balls)
            leaving = np.flatnonzero(begins.chance(origins.EXIT) > _LEAVING)
            leaving = leaving[np.argsort([balls[k].start for k in leaving], kind="stable")]
            pairs = []
            for n, i in enumerate(leaving):
                for j in leaving[n + 1:]:
                    a, b = balls[i], balls[j]
                    if b.start - a.start > _SOON and b.start - a.end > _BROKEN:
                        break
                    apart = not a.points.keys() & b.points.keys() and b.start - a.start <= _SOON
                    if begins.alliance[i] == begins.alliance[j] and (apart or 0 < b.start - a.end <= _BROKEN):
                        whole = self.joined(a, b, _REJOINED)
                        if whole is not None:
                            pairs.append((whole.flight.evidence - a.flight.evidence - b.flight.evidence, i, j, whole))
            if not pairs:
                break
            used: set[int] = set()
            for _, i, j, whole in sorted(pairs, key=lambda pair: -pair[0]):
                if not {i, j} & used:
                    used |= {i, j}
                    balls.append(whole)
            balls = [ball for k, ball in enumerate(balls) if k not in used]
        return balls

    def same(self, balls: list[BallFlight]) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
        """Pairs of flights that are certainly the same ball, and pairs that may be, in the order to merge them.

        Flights that overlap in space all the way certainly are. So are flights that overlap in the picture, unless a
        view sees two balls at once or shows them in different places. The fit alone isn't enough to tell: if a
        prediction is only a few centimeters off, the later detections can't be claimed and become another flight, and
        the two then don't fit well together. If only a few detections overlap, it may be one ball or two crossing.
        """
        if len(balls) < 2:
            return [], []
        params, times = _packed(balls)
        yes: dict[tuple[int, int], float] = {}
        touching: dict[tuple[int, int], float] = {}
        no: set[tuple[int, int]] = set()
        far = []
        for name, view in self.views.items():
            rows = [ball.points.get(name, _NO_POINTS) for ball in balls]
            index = np.concatenate(rows)
            found = _covered(params, *times, *view.camera.packed, np.append(0, np.cumsum([len(row) for row in rows])),
                             view.obs.t[index], view.xy[index], view.radius[index], view.every)
            for i, j, count, covered, apart, size in found:
                pair = (int(min(i, j)), int(max(i, j)))
                if covered >= 2:
                    touching[pair] = max(touching.get(pair, 0.0), covered / count)
                if covered < _MOSTLY * count:
                    far.append((pair, int(j), view, apart - _COVERS * size))
                elif count >= 4:
                    yes[pair] = min(yes.get(pair, np.inf), apart / size)
        for pair, j, view, beyond in far:            # in different places, and not just because the prediction is poor
            if pair in yes and pair not in no and beyond > _GATE * view.blur(balls[j], (balls[pair[0]], balls[pair[1]])):
                no.add(pair)
        pairs = _overlapping(params, *times)
        for pair in sorted(yes, key=yes.get):
            a, b = balls[pair[0]], balls[pair[1]]
            if pair not in no and pair not in pairs and self.union(a, b)[1] <= _CLASH * min(len(a), len(b)):
                pairs.append(pair)
        return pairs, sorted(touching.keys() - set(pairs), key=touching.get, reverse=True)

    def union(self, a: BallFlight, b: BallFlight) -> tuple[dict[str, np.ndarray], int]:
        """Observations of two flights put together; where both have one in the same view and frame, a's is used.

        Also returns how often they really look like two balls.
        """
        points, clashes = dict(a.points), 0
        for name, index in b.points.items():
            if name not in points:
                points[name] = index
                continue
            view, mine = self.views[name], points[name]
            shared = np.isin(view.time[index], view.time[mine])
            if shared.any():
                twin = mine[np.searchsorted(view.time[mine], view.time[index[shared]])]
                clashes += view.distinct(max(a, b, key=len), twin, index[shared])
            points[name] = np.sort(np.concatenate([mine, index[~shared]]))
        return points, clashes

    def alone(self, a: BallFlight, b: BallFlight) -> bool:
        """Whether each frame shows only one of the two while both exist.

        With two real balls, most frames would show both.
        """
        low, high = max(a.start, b.start) - 1e-6, min(a.end, b.end) + 1e-6
        single = 0
        for view in self.views.values():
            mine, other = (index[(low <= view.obs.t[index]) & (view.obs.t[index] <= high)]
                           for index in (ball.points.get(view.name, _NO_POINTS) for ball in (a, b)))
            if np.isin(view.time[mine], view.time[other]).any():
                return False
            single += len(mine) + len(other)
        return single >= _ALONE

    def joined(self, a: BallFlight, b: BallFlight, least: float = SAME_BALL) -> BallFlight | None:
        """The flight of a and b as one ball; None if the evidence is below least or it doesn't look like one ball."""
        points, clashes = self.union(a, b)
        if clashes > _CLASH * min(len(a), len(b)):
            return None
        merged = self.fit(points, max(a, b, key=len).flight)
        if merged is None or merged.flight.evidence - a.flight.evidence - b.flight.evidence < least:
            return None
        return merged


def _packed(balls: Sequence[BallFlight]) -> tuple[np.ndarray, np.ndarray]:
    """Arrays for the compiled functions: parameters of each flight (n, 10), and reference time, start, end (3, n)."""
    times = np.array([(ball.flight.t0, ball.start, ball.end) for ball in balls]).T
    return np.array([ball.flight.params for ball in balls]), np.ascontiguousarray(times)


def _split(key: np.ndarray, value: np.ndarray) -> tuple[np.ndarray, list[np.ndarray]]:
    order = np.argsort(key, kind="stable")
    names, first = np.unique(key[order], return_index=True)
    return names, np.split(value[order], first[1:]) if len(names) else []
