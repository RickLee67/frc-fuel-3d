"""Ball flight with gravity, drag and backspin lift, fitted to observations from any of the views.

Ten unknowns describe a flight: the position and velocity at one moment, the drag and lift coefficients, and a delay for
each small view. Integrating the equations of motion gives the position at any time, together with how it depends on the
unknowns (variational equations).

An observation is a line of sight from a camera, and saying the ball is on that line gives two equations. So
observations from all views go into one least-squares problem, and no two views have to see the ball at the same
instant. The cameras don't share a clock, so a small view is still off from the main view by less than a frame. That is
solved as an unknown too: an observation that is delta late is the same as a ball that is off by -v * delta.

Every ball has the same diameter, so how big it looks tells how far away it is. This matters most with a single view:
from position alone, a ball that is closer and a ball flying toward the camera follow almost the same path for a short
while.

A ball that drops into the HUB opening hits the funnel and is no longer in free flight. It stays visible for a few more
frames, but those only count as an unknown change in velocity, so they can't bend the path before it.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from functools import cached_property

import numpy as np
from scipy.special import digamma

from ._jit import njit
from .camera import VIEWS, Camera, Rig
from .field import BALL_MASS, BALL_RADIUS, HUB_HALF_WIDTH, HUB_OPENING_HEIGHT, HUB_X

FPS = 60.0
# The ball is light, so the air counts: buoyancy cancels about 1% of gravity, and having to push the surrounding
# air adds about 0.5% to the ball's inertia. _AIR is the mass of the air it displaces over its own mass.
_AIR = 1.19 * 4 / 3 * np.pi * BALL_RADIUS**3 / BALL_MASS
_G = 9.80 * (1 - _AIR) / (1 + _AIR / 2)
GRAVITY = np.array([0.0, 0.0, -_G])
# An observation of a clear ball is off from its path in two ways. One is jitter, independent in every frame and
# only about 0.12 px. The other is a slowly drifting bias of about 0.6 px: the lens model is slightly off or the
# ball is lit from one side, so many frames in a row are off the same way, and it takes about 10 frames to turn
# around. The noise values below are the set with the highest total evidence on 750 multi-view balls from 10
# matches, checked on 600 other balls.
VIEW_SIGMA = {"main": 0.55, "left": 0.63, "right": 0.63}       # both parts together, standard deviation per axis (px)
_SLOW = np.array([0.95, 0.96, 0.96])        # share of the error variance that drifts slowly (main, left, right)
_CARRY = np.array([0.909, 0.905, 0.905])    # correlation of that part left after each 1/60 s
# An unclear detection (blocked, touching another ball, bright background) has its center off. This adds to the
# independent error of each frame: 0.5/s - 0.55 px for a confidence of s, and 0.6 px for every px the radius
# differs from the prediction.
_WEAK, _SURE = 0.5, 0.55
_SQUEEZED = 0.6
# Some detections are still wrong, so the errors follow a Student t distribution. This is its degrees of
# freedom: the smaller, the less a wild observation changes the answer.
_TAIL = 4.0
_CALM = 1e6                 # in effect a normal distribution; fits start with it, since a t barely pulls from far away
# How many independent observations each one counts for when there are many.
INDEPENDENT = 1 / (1 - _SLOW + _SLOW * (1 + _CARRY) / (1 - _CARRY))
# Balls that entered the opening: how much their velocity changes (standard deviation per axis, m/s), and an
# extra error proportional to time (m/s), because they don't all hit the funnel at the same moment. Measured on
# 278 balls in 4 matches where this part is visible, plus balls that couldn't be paired up because of it.
_DEFLECTION, _SCATTER = 1.5, 0.25

_GRID_RATE = 30.0           # integration steps per second; air acts slowly, so the error is only about 0.1 mm
_STEEP = 0.5
_MAX_SPAN = 10.0
_ITERATIONS = 25
_SETTLED = 1e-2             # stop when a step should gain less than this; _NEARBY is for the first of the two stages
_NEARBY = 1.0
_DISTANCES = np.array([1.5, 3.0, 6.0, 12.0, 24.0])      # starting distances to try with one view and no ball size (m)
_AROUND = np.array([0.7, 1.0, 1.4])           # if the size is known, only these multiples of the distance it implies
_MIN_DEPTH = 0.3
_FLOOR_SIGMA = 0.03         # a center this far (m) below that of a ball on the floor is one sigma off
# How accurate a measured radius is, as a log (so a ratio), from 9,000 multi-view balls in 5 matches. The first
# is how much too big or too small one ball looks in one view for its whole track. The other two are the jitter
# of each frame: a fixed ratio and a fixed number of pixels. Errors in neighboring frames are related, so these
# are already scaled up to what independent observations should have.
_SIZE_BIAS = 0.05
_SIZE_JITTER, _SIZE_PIXELS = 0.06, 0.6
_UNKNOWNS = 10
# Where a ball is and how fast it moves (m, m/s) before anything has been observed. The range is so wide that it
# only matters with very few observations.
_PLACE, _PLACE_SIGMA = (0.0, 0.0, 1.5), (5.0, 3.0, 1.5)
_SPEED_SIGMA = (6.0, 4.0, 4.0)


@dataclass(frozen=True)
class AeroPrior:
    """Prior for each unknown. With too little data the result falls back to it.

    kd and kl are the drag and lift coefficients (1/m). delay_sigma is how far a small view may still be off from the
    main view (1/60 s) once the known delay is taken out; give two values if left and right differ.
    """

    # Measured on 3033 multi-view shots from 5 matches. They amount to a drag coefficient of 0.46 and a lift
    # coefficient of 0.30, and the sigmas are how much robots differ from each other.
    kd: float = 0.0225
    kd_sigma: float = 0.005
    kl: float = 0.0145
    kl_sigma: float = 0.0065
    delay_sigma: float | tuple[float, float] = 0.1

    @cached_property
    def table(self) -> np.ndarray:
        """(2, 10): prior mean and precision (1/sigma^2) of the ten unknowns."""
        left, right = np.broadcast_to(self.delay_sigma, 2) / FPS
        mean = [*_PLACE, 0.0, 0.0, 0.0, self.kd, self.kl, 0.0, 0.0]
        sigma = np.array([*_PLACE_SIGMA, *_SPEED_SIGMA, self.kd_sigma, self.kl_sigma, left, right])
        return np.array([mean, sigma**-2.0])


@dataclass(frozen=True)
class Observations:
    """Observations of one ball, from any view at any time."""

    t: np.ndarray        # s
    view: np.ndarray     # index into VIEWS
    uv: np.ndarray       # (n, 2) pixel coordinates
    origin: np.ndarray   # (n, 3) camera position
    ray: np.ndarray      # (n, 3) unit vector along the line of sight
    ppr: np.ndarray      # pixels per radian
    sigma: np.ndarray    # noise per axis (px)
    far: np.ndarray      # distance implied by how big the ball looks (m); nan if its size wasn't measured
    rough: np.ndarray    # extra independent error per frame when the ball is unclear (px)

    def __len__(self) -> int:
        return len(self.t)

    def take(self, index: np.ndarray | slice) -> Observations:
        return Observations(*(getattr(self, name)[index] for name in self.__dataclass_fields__))

    @staticmethod
    def concat(parts: list[Observations]) -> Observations:
        return Observations(*(np.concatenate([getattr(part, name) for part in parts])
                              for name in Observations.__dataclass_fields__))


def observe(rig: Rig, view: str, frames: np.ndarray, uv: np.ndarray, offset: float | np.ndarray = 0.0,
            sigma: float | None = None, radius: np.ndarray | None = None, score: np.ndarray | None = None) -> Observations:
    """Turn pixel coordinates in one view into lines of sight.

    frames is when each one was observed and offset is how much later this view is than the main view, both in 1/60 s:
    what the main view captures at time n, this view captures at n + offset. Rolling shutter is corrected here too.
    radius is the measured radius (px) and score is the detection confidence (0 to 1).
    """
    camera = rig.cameras[view]
    uv = np.asarray(uv, dtype=float).reshape(-1, 2)
    count = len(uv)
    ray = camera.rays(uv)
    ppr = camera.pixels_per_radian(ray)
    return Observations(
        t=(np.asarray(frames, dtype=float) - offset + camera.lag(uv[:, 1])) / FPS,
        view=np.full(count, VIEWS.index(view)),
        uv=uv,
        origin=np.repeat(camera.center[None], count, axis=0),
        ray=ray,
        ppr=ppr,
        sigma=np.full(count, VIEW_SIGMA[view] if sigma is None else sigma, dtype=float),
        far=np.full(count, np.nan) if radius is None else ppr * BALL_RADIUS / radius,
        rough=np.zeros(count) if score is None else roughness(np.asarray(score, dtype=float)),
    )


def roughness(score: np.ndarray) -> np.ndarray:
    """Extra independent error per frame (px) for a detection with this confidence."""
    return np.maximum(_WEAK / score - _SURE, 0.0)


@njit(cache=True)
def _motion(v, p, push, bend, drive):
    """Acceleration at velocity v and its derivatives, written into push, bend and drive.

    bend is the derivative with respect to v, and drive is the direct derivative with respect to v0 (three), kd and kl.
    The backspin axis is horizontal and perpendicular to the horizontal direction of v0. A ball going almost straight up
    or down (horizontal speed of about _STEEP m/s or less) has no clear axis, so its lift fades out smoothly.
    """
    kd, kl = p[6], p[7]
    level = np.sqrt(p[3] ** 2 + p[4] ** 2 + _STEEP**2)
    spin_x, spin_y = p[4] / level, -p[3] / level
    speed = np.sqrt(v[0] ** 2 + v[1] ** 2 + v[2] ** 2) + 1e-9
    lift = (spin_y * v[2], -spin_x * v[2], spin_x * v[1] - spin_y * v[0])
    for i in range(3):
        push[i] = speed * (kl * lift[i] - kd * v[i])
        for j in range(3):
            bend[i, j] = (kl * lift[i] - kd * v[i]) * v[j] / speed
        bend[i, i] -= speed * kd
        drive[i, 3] = -speed * v[i]
        drive[i, 4] = speed * lift[i]
    push[2] -= _G
    turn = speed * kl
    bend[0, 2] += turn * spin_y
    bend[1, 2] -= turn * spin_x
    bend[2, 0] -= turn * spin_y
    bend[2, 1] += turn * spin_x
    for j in range(2):
        turned_x = ((j == 1) - p[4] * p[3 + j] / level**2) / level
        turned_y = (-(j == 0) + p[3] * p[3 + j] / level**2) / level
        drive[0, j] = turn * turned_y * v[2]
        drive[1, j] = -turn * turned_x * v[2]
        drive[2, j] = turn * (turned_x * v[1] - turned_y * v[0])


@njit(cache=True)
def _evaluate(p, q):
    """Position and velocity at relative times q, and the derivatives of the position (n, 3, 5).

    The derivatives are with respect to v0 (three), kd and kl. Heun's method integrates from time 0 in both directions
    on a grid, and constant acceleration fills in between the grid points.
    """
    if len(q) == 0:
        return np.empty((0, 3)), np.empty((0, 3)), np.empty((0, 3, 5))
    h = 1.0 / _GRID_RATE
    before = max(int(np.ceil(-q.min() * _GRID_RATE - 0.5)), 0)
    count = before + 1 + max(int(np.ceil(q.max() * _GRID_RATE - 0.5)), 0)
    x, v, a = np.empty((count, 3)), np.empty((count, 3)), np.empty((count, 3))
    dx, dv, da = np.zeros((count, 3, 5)), np.zeros((count, 3, 5)), np.zeros((count, 3, 5))
    bend, drive = np.zeros((3, 3)), np.zeros((3, 5))
    x[before], v[before] = p[:3], p[3:6]
    for j in range(3):
        dv[before, j, j] = 1.0
    _motion(v[before], p, a[before], bend, drive)
    da[before] = drive
    da[before, :, :3] += bend
    first_bend = bend.copy()
    for way in (1, -1):
        step = way * h
        bend[:] = first_bend
        i = before
        while 0 <= i + way < count:
            j = i + way
            v[j] = v[i] + step * a[i]
            _motion(v[j], p, a[j], bend, drive)
            v[j] = v[i] + 0.5 * step * (a[i] + a[j])
            x[j] = x[i] + step * v[i] + step * step * (2 * a[i] + a[j]) / 6
            _motion(v[j], p, a[j], bend, drive)
            for k in range(3):
                for m in range(5):
                    total = drive[k, m]
                    for n in range(3):
                        total += bend[k, n] * (dv[i, n, m] + step * da[i, n, m])
                    da[j, k, m] = total
                    dv[j, k, m] = dv[i, k, m] + 0.5 * step * (da[i, k, m] + total)
                    dx[j, k, m] = dx[i, k, m] + step * dv[i, k, m] + step * step * (2 * da[i, k, m] + total) / 6
            i = j
    position, velocity, slope = np.empty((len(q), 3)), np.empty((len(q), 3)), np.empty((len(q), 3, 5))
    for i in range(len(q)):
        j = min(max(int(np.rint(q[i] * _GRID_RATE)) + before, 0), count - 1)
        part = q[i] - (j - before) * h
        for k in range(3):
            position[i, k] = x[j, k] + part * (v[j, k] + 0.5 * part * a[j, k])
            velocity[i, k] = v[j, k] + part * a[j, k]
            for m in range(5):
                slope[i, k, m] = dx[j, k, m] + part * (dv[j, k, m] + 0.5 * part * da[j, k, m])
    return position, velocity, slope


@njit(cache=True)
def variance_along(direction, change, cov):
    """Variance of the position along direction. change is the derivative of the position (3, 5), see _evaluate."""
    slope = np.empty(8)
    slope[:3] = direction
    for a in range(5):
        slope[3 + a] = direction[0] * change[0, a] + direction[1] * change[1, a] + direction[2] * change[2, a]
    total = 0.0
    for a in range(8):
        for b in range(8):
            total += slope[a] * cov[a, b] * slope[b]
    return max(total, 0.0)


@njit(cache=True)
def _side_vectors(ray):
    """Two unit vectors perpendicular to each line of sight. How far a ball is off the line is measured along them."""
    side = np.empty((len(ray), 2, 3))
    for i in range(len(ray)):
        x, y, z = ray[i]
        if abs(z) < 0.9:
            ax, ay, az = y, -x, 0.0           # ray × (0, 0, 1)
        else:
            ax, ay, az = 0.0, z, -y           # ray × (1, 0, 0)
        norm = np.sqrt(ax * ax + ay * ay + az * az)
        ax, ay, az = ax / norm, ay / norm, az / norm
        side[i, 0] = np.array([ax, ay, az])
        side[i, 1] = np.array([y * az - z * ay, z * ax - x * az, x * ay - y * ax])
    return side


@njit(cache=True)
def _factor(matrix):
    """Cholesky factorization. Returns False first if the matrix isn't positive definite."""
    n = len(matrix)
    lower = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1):
            total = matrix[i, j]
            for k in range(j):
                total -= lower[i, k] * lower[j, k]
            if i == j:
                if not total > 1e-14 * max(matrix[i, i], 1e-300):
                    return False, lower
                lower[i, i] = np.sqrt(total)
            else:
                lower[i, j] = total / lower[j, j]
    return True, lower


@njit(cache=True)
def _solve(lower, vector):
    """Solve L L^T x = vector, where lower is L."""
    n = len(vector)
    x = np.empty(n)
    for i in range(n):
        total = vector[i]
        for k in range(i):
            total -= lower[i, k] * x[k]
        x[i] = total / lower[i, i]
    for i in range(n - 1, -1, -1):
        total = x[i]
        for k in range(i + 1, n):
            total -= lower[k, i] * x[k]
        x[i] = total / lower[i, i]
    return x


@njit(cache=True)
def _inverse(lower):
    """Inverse of L L^T, where lower is L."""
    n = len(lower)
    result = np.empty((n, n))
    for i in range(n):
        unit = np.zeros(n)
        unit[i] = 1.0
        result[i] = _solve(lower, unit)
    return result


@njit(cache=True)
def _first_guess(q, origin, ray, side, distance, prior):
    """Starting point for the iterations: position and velocity solved directly, ignoring the air.

    With distance above 0, the ball is assumed to stay about that far from the camera. With a single view only gravity
    tells the depth, and a bad start may never find its way back. With distance 0, the start is where the lines of sight
    of the views meet.
    """
    normal = np.diag(prior[1, :6])
    target = prior[1, :6] * prior[0, :6]
    across = (0.003 * max(distance, 8.0)) ** -2
    for i in range(len(q)):
        for k in range(3 if distance > 0 else 2):
            e = side[i, k] if k < 2 else ray[i]
            weight = across if k < 2 else (0.1 * distance) ** -2
            goal = e[0] * origin[i, 0] + e[1] * origin[i, 1] + e[2] * (origin[i, 2] + 0.5 * _G * q[i] * q[i])
            if k == 2:
                goal += distance
            for a in range(6):
                at_a = weight * e[a % 3] * (q[i] if a > 2 else 1.0)
                target[a] += at_a * goal
                for b in range(6):
                    normal[a, b] += at_a * e[b % 3] * (q[i] if b > 2 else 1.0)
    p = prior[0].copy()
    solved, lower = _factor(normal)
    if solved:
        p[:6] = _solve(lower, target)
    return p


@njit(cache=True)
def _below_floor(position, velocity, slope, moment, view, floor):
    """A ball can't go through the floor: return a cost if the first or last observation is below it.

    Height is concave in time, so if both ends are above the floor, everything between them is too. The two rows of
    floor get the derivatives of the height with respect to the unknowns, and in the last entry how many sigmas too low
    it is. The row of an end that isn't below the floor stays all 0.
    """
    floor[:] = 0.0
    for row, i in enumerate((np.argmin(moment), np.argmax(moment))):
        short = BALL_RADIUS - position[i, 2]
        if short <= 0:
            continue
        floor[row, 2] = 1.0
        floor[row, 3:8] = slope[i, 2]
        if view[i] > 0:
            floor[row, 7 + view[i]] = -velocity[i, 2]
        floor[row, _UNKNOWNS] = short
    floor /= _FLOOR_SIGMA
    return (floor[:, _UNKNOWNS] ** 2).sum()


@njit(cache=True)
def _judge_size(depth, velocity, slope, ray, ppr, far, view, normal, push, wrong, tail):
    """Compare how big the ball looks with how far away it is, and return the cost.

    The cost is also added to normal (lower triangle) and push. In one view, a ball looks too big or too small by the
    same ratio for its whole track. That bias is unknown as well, but each step just puts in the best value, so there is
    no extra variable to solve for. A partly hidden ball looks much smaller, so the error is a Student t with tail
    degrees of freedom, like the position error. wrong gets how many pixels each radius is off from the prediction after
    the bias is removed.
    """
    wrong[:] = 0.0
    apart, tight = np.zeros(len(depth)), np.zeros(len(depth))     # log(depth / depth from size), and its precision
    known = np.full(3, _SIZE_BIAS**-2)
    for i in range(len(depth)):
        if not np.isnan(far[i]):
            apart[i] = np.log(depth[i] / far[i])
            tight[i] = 1 / (_SIZE_JITTER**2 + (_SIZE_PIXELS * far[i] / (ppr[i] * BALL_RADIUS)) ** 2)
            known[view[i]] += tight[i]
    cost = np.log(known * _SIZE_BIAS**2).sum()
    bias, pull = np.zeros(3), np.zeros(len(depth))
    for _ in range(4):
        total, known = np.zeros(3), np.full(3, _SIZE_BIAS**-2)
        for i in range(len(depth)):
            pull[i] = tight[i] * (tail + 1) / (tail + tight[i] * (apart[i] - bias[view[i]]) ** 2)
            total[view[i]] += pull[i] * apart[i]
            known[view[i]] += pull[i]
        bias = total / known
    cost += ((bias / _SIZE_BIAS) ** 2).sum()
    row, shared = np.zeros(_UNKNOWNS), np.zeros((3, _UNKNOWNS))
    for i in range(len(depth)):
        if tight[i] == 0:
            continue
        miss = apart[i] - bias[view[i]]
        wrong[i] = abs(np.exp(miss) - 1) * ppr[i] * BALL_RADIUS / depth[i]
        cost += (tail + 1) * np.log(1 + tight[i] * miss**2 / tail)
        row[3:] = late = 0.0
        for j in range(3):
            row[j] = ray[i, j] / depth[i]
            late -= row[j] * velocity[i, j]
            for m in range(5):
                row[3 + m] += row[j] * slope[i, j, m]
        if view[i] > 0:
            row[7 + view[i]] = late
        for a in range(_UNKNOWNS):
            scaled = pull[i] * row[a]
            shared[view[i], a] += scaled
            push[a] -= scaled * miss
            for b in range(a + 1):
                normal[a, b] += scaled * row[b]
    for v in range(3):
        for a in range(_UNKNOWNS):
            for b in range(a + 1):
                normal[a, b] -= shared[v, a] * shared[v, b] / known[v]
    return cost


@njit(cache=True)
def _since_entry(position, velocity):
    """How long ago the ball dropped into the HUB opening from above (s); 0 if it hasn't or came in another way."""
    below = HUB_OPENING_HEIGHT - position[2]
    square = velocity[2] ** 2 - 2 * _G * below               # vertical speed squared at the height of the opening
    if below <= 0 or velocity[2] >= 0 or square < 0:
        return 0.0
    since = (-velocity[2] - np.sqrt(square)) / _G
    along = abs(position[0] - velocity[0] * since) - HUB_X
    across = position[1] - velocity[1] * since
    return since if max(abs(along), abs(across)) < HUB_HALF_WIDTH else 0.0


@njit(cache=True)
def _foresee(unsure, gap, reach, extra, view):
    """What the earlier observations in the same view say about the next one (Kalman filter).

    Two things are tracked: the slowly drifting bias, and the velocity change after entering the HUB. unsure holds the
    variance of the bias, the covariance of the two and the variance of the velocity change, and is updated in place to
    this moment. Returns how much of the last bias estimate is left, the covariance of this observation with each of the
    two, and the variance of this observation (in units of the usual total variance). reach is how many sigmas a
    velocity change of 1 m/s moves the ball in the image, and extra is the added variance of an unclear detection.
    """
    fade = _CARRY[view] ** gap
    unsure[0] = fade**2 * unsure[0] + (1 - fade**2) * _SLOW[view]
    unsure[1] *= fade
    first, second = unsure[0] + reach * unsure[1], unsure[1] + reach * unsure[2]
    return fade, first, second, first + reach * second + 1 - _SLOW[view] + (_SCATTER * reach) ** 2 + extra


@njit(cache=True)
def _learn(unsure, first, second, spread, weight):
    """How much to correct the two estimates after this observation. Updates unsure in place.

    A wild observation (weight below 1) corrects less.
    """
    spread /= min(weight, 1.0)
    gain, turn = first / spread, second / spread
    unsure[0] -= gain * first
    unsure[1] -= gain * second
    unsure[2] -= turn * second
    return gain, turn


@njit(cache=True)
def _unknown():
    """unsure before anything has been observed, one row per view."""
    unsure = np.zeros((3, 3))
    unsure[:, 0], unsure[:, 2] = _SLOW, _DEFLECTION**2
    return unsure


@njit(cache=True)
def _linearize(p, q, origin, ray, side, ppr, sigma, far, rough, view, prior, frozen, trust, normal, push, residual, floor, tail):
    """Approximate the cost around p as a quadratic: fill in normal (curvature), push (downhill) and residual (px).

    The cost is -2 times the log probability. The three columns of trust say how far to believe each observation: its
    weight (lower for wild ones), how many sigmas a velocity change of 1 m/s inside the HUB moves it, and the added
    variance of an unclear detection. They depend on where the ball is, so two costs are returned. One uses frozen, the
    trust from the previous step, and tells whether this step made progress. The other uses the new trust. Both are
    infinite if the ball ends up behind the camera or closer than _MIN_DEPTH meters.

    The slowly drifting bias and the velocity change inside the HUB go through a Kalman filter. Each row first loses the
    part that earlier frames predict. What is left is independent and can simply be added up.

    The floor only affects where the answer is, so it goes into floor and not into normal. It is one-sided and does
    nothing once the ball is off the floor, so it can't count as a measurement that makes the answer more certain.
    """
    n = len(q)
    moment = q.copy()
    for i in range(n):
        if view[i] > 0:
            moment[i] -= p[7 + view[i]]
    position, velocity, slope = _evaluate(p, moment)
    depth, wrong = np.empty(n), np.empty(n)
    for i in range(n):
        dx, dy, dz = position[i, 0] - origin[i, 0], position[i, 1] - origin[i, 1], position[i, 2] - origin[i, 2]
        depth[i] = dx * ray[i, 0] + dy * ray[i, 1] + dz * ray[i, 2]
        if not depth[i] > _MIN_DEPTH:
            return np.inf, np.inf
        for k in range(2):
            e = side[i, k]
            residual[i, k] = (dx * e[0] + dy * e[1] + dz * e[2]) * ppr[i] / depth[i]
        trust[i, 1] = _since_entry(position[i], velocity[i]) * ppr[i] / (depth[i] * sigma[i])
    normal[:] = 0.0
    cost = _below_floor(position, velocity, slope, moment, view, floor)
    for a in range(_UNKNOWNS):
        normal[a, a] = prior[1, a]
        push[a] = prior[1, a] * (prior[0, a] - p[a])
        for one in floor:
            push[a] += one[a] * one[_UNKNOWNS]
        cost += prior[1, a] * (prior[0, a] - p[a]) ** 2
    cost += _judge_size(depth, velocity, slope, ray, ppr, far, view, normal, push, wrong, tail)
    judged = cost + _surprise(residual, q, view, sigma, frozen, tail)
    row = np.zeros(_UNKNOWNS + 1)                   # the last entry is the residual left to make up
    fresh = np.zeros((2, _UNKNOWNS + 1))
    drift = np.zeros((3, 2, 2, _UNKNOWNS + 1))      # bias and velocity change estimated so far, per view and axis
    unsure, last = _unknown(), np.full(3, q[0])
    for i in range(n):
        v, reach = view[i], trust[i, 1]
        trust[i, 2] = (rough[i] ** 2 + (_SQUEEZED * wrong[i]) ** 2) / sigma[i] ** 2
        fade, first, second, spread = _foresee(unsure[v], abs(q[i] - last[v]) * FPS, reach, trust[i, 2], v)
        last[v] = q[i]
        scale = ppr[i] / (depth[i] * sigma[i])
        row[8] = row[9] = 0.0
        for k in range(2):
            lean = residual[i, k] / ppr[i]          # angle off the line of sight (rad); moving in depth changes it too
            row[3:8] = late = 0.0
            for j in range(3):
                e = (side[i, k, j] - lean * ray[i, j]) * scale
                row[j] = e
                late -= e * velocity[i, j]
                for m in range(5):
                    row[3 + m] += e * slope[i, j, m]
            if v > 0:
                row[7 + v] = late
            row[_UNKNOWNS] = -residual[i, k] / sigma[i]
            bias, turned = drift[v, k]
            for a in range(_UNKNOWNS + 1):
                bias[a] *= fade
                fresh[k, a] = row[a] - bias[a] - reach * turned[a]
        square = (fresh[0, _UNKNOWNS] ** 2 + fresh[1, _UNKNOWNS] ** 2) / spread
        cost += 2 * np.log(spread) + (tail + 2) * np.log(1 + square / tail)
        trust[i, 0] = (tail + 2) / (tail + square)
        gain, turn = _learn(unsure[v], first, second, spread, trust[i, 0])
        for k in range(2):
            bias, turned = drift[v, k]
            for a in range(_UNKNOWNS + 1):
                bias[a] += gain * fresh[k, a]
                turned[a] += turn * fresh[k, a]
            for a in range(_UNKNOWNS):
                scaled = fresh[k, a] * trust[i, 0] / spread
                push[a] += scaled * fresh[k, _UNKNOWNS]
                for b in range(a + 1):
                    normal[a, b] += scaled * fresh[k, b]
    for a in range(_UNKNOWNS):
        for b in range(a):
            normal[b, a] = normal[a, b]
    return judged, cost


@njit(cache=True)
def _surprise(residual, q, view, sigma, trust, tail):
    """Cost of the residuals when each observation is trusted as much as trust says."""
    drift = np.zeros((3, 2, 2))
    unsure, last = _unknown(), np.full(3, q[0])
    cost = 0.0
    for i in range(len(q)):
        v, weight, reach = view[i], trust[i, 0], trust[i, 1]
        fade, first, second, spread = _foresee(unsure[v], abs(q[i] - last[v]) * FPS, reach, trust[i, 2], v)
        last[v] = q[i]
        # With the weight fixed, the cost is quadratic in the residual. The last two terms make it equal the
        # Student t cost exactly when the weight is right.
        cost += 2 * np.log(spread) + tail * weight - (tail + 2) * (1 + np.log(tail * weight / (tail + 2)))
        gain, turn = _learn(unsure[v], first, second, spread, weight)
        for k in range(2):
            known = drift[v, k]
            known[0] *= fade
            fresh = residual[i, k] / sigma[i] - known[0] - reach * known[1]
            known[0] += gain * fresh
            known[1] += turn * fresh
            cost += weight * fresh**2 / spread
    return cost


@njit(cache=True)
def _step(p, centre, normal, push, damping):
    """Next point to try from the quadratic approximation, and how much the cost should drop.

    Returns False first if it can't be solved. The step is taken in other variables: the direction seen from the camera
    at centre, one over the distance, and velocity over distance. The image of a single view is almost linear in these,
    so a few steps are enough. With plain position and velocity, depth and speed are tied together and progress is very
    slow.
    """
    away = p[:3] - centre
    distance = np.sqrt((away**2).sum())
    across = _side_vectors((away / distance).reshape(1, 3))[0]
    turn = np.eye(_UNKNOWNS)                        # derivative of p with respect to the new variables
    for k in range(3):
        turn[k, 0], turn[k, 1] = distance * across[0, k], distance * across[1, k]
        turn[k, 2], turn[3 + k, 2] = -distance * away[k], -distance * p[3 + k]
        turn[3 + k, 3 + k] = distance
    curved = turn.T @ normal @ turn
    for a in range(_UNKNOWNS):
        curved[a, a] *= 1 + damping
    solved, lower = _factor(curved)
    if not solved:
        return False, p, 0.0
    downhill = turn.T @ push
    step = _solve(lower, downhill)
    nearness = 1 / distance + step[2]
    if nearness < 0.01:                             # never more than 100 m from the camera
        return False, p, 0.0
    trial = p + step
    for k in range(3):
        trial[k] = centre[k] + (away[k] / distance + step[0] * across[0, k] + step[1] * across[1, k]) / nearness
        trial[3 + k] = (p[3 + k] / distance + step[3 + k]) / nearness
    return True, trial, (downhill * step).sum()


@njit(cache=True)
def _fit_kernel(q, origin, ray, ppr, sigma, far, rough, view, prior, starts):
    """Levenberg-Marquardt from the best of starts (one per row): each step lowers the cost, until nothing is gained.

    The unknowns in order are p0 (3), v0 (3), kd, kl, and the delays of the left and right views (s). view is the view
    of each observation (0 main, 1 left, 2 right), and observations of the same view must be in time order. For prior
    see AeroPrior.table. Column 0 of starts is a distance for _first_guess to build the start from; if it is nan, the
    other ten columns are the start itself.

    Returns whether it was solved, the unknowns, their covariance, the residuals (px), trust (see _linearize) and
    evidence (see Flight). If it wasn't solved, the rest mean nothing.
    """
    side = _side_vectors(ray)
    prior = np.ascontiguousarray(prior)
    normal, trial_normal = np.empty((_UNKNOWNS, _UNKNOWNS)), np.empty((_UNKNOWNS, _UNKNOWNS))
    push, trial_push = np.empty(_UNKNOWNS), np.empty(_UNKNOWNS)
    residual, trial_residual = np.empty((len(q), 2)), np.empty((len(q), 2))
    trust, trial_trust = np.ones((len(q), 3)), np.ones((len(q), 3))
    floor, trial_floor = np.zeros((2, _UNKNOWNS + 1)), np.zeros((2, _UNKNOWNS + 1))
    p, cost = prior[0].copy(), np.inf
    for start in starts:
        trial = start[1:].copy() if np.isnan(start[0]) else _first_guess(q, origin, ray, side, start[0], prior)
        _, after = _linearize(trial, q, origin, ray, side, ppr, sigma, far, rough, view, prior, trust,
                              trial_trust, trial_normal, trial_push, trial_residual, trial_floor, _CALM)
        if after < cost:
            p, cost = trial, after
    if not np.isfinite(cost):
        return False, p, normal, residual, trust, cost
    for tail, enough in ((_CALM, _NEARBY), (_TAIL, _SETTLED)):
        _, cost = _linearize(p, q, origin, ray, side, ppr, sigma, far, rough, view, prior, trust,
                             trial_trust, normal, push, residual, floor, tail)
        trust, trial_trust = trial_trust, trust
        damping = 1e-3
        for _ in range(_ITERATIONS):
            steep = np.ascontiguousarray(floor[:, :_UNKNOWNS])
            solved, trial, expected = _step(p, origin[0], normal + steep.T @ steep, push, damping)
            if (solved and expected < enough and damping < 0.1) or damping > 1e6:
                break
            if solved:
                judged, after = _linearize(trial, q, origin, ray, side, ppr, sigma, far, rough, view, prior, trust,
                                           trial_trust, trial_normal, trial_push, trial_residual, trial_floor, tail)
            if not solved or not judged < cost:
                damping *= 10
                continue
            p, cost, damping = trial, after, damping * 0.1
            normal, trial_normal = trial_normal, normal
            push, trial_push = trial_push, push
            residual, trial_residual = trial_residual, residual
            trust, trial_trust = trial_trust, trust
            floor, trial_floor = trial_floor, floor
    solved, lower = _factor(normal)
    if not solved:
        return False, p, normal, residual, trust, cost
    evidence = (np.log(prior[1]).sum() - cost) / 2 - np.log(np.diag(lower)).sum()
    return True, p, _inverse(lower), residual, trust, evidence


@njit(cache=True)
def _state(params, moment):
    """Position and velocity (6,) at relative time moment, and their derivatives for the first eight unknowns (6, 8).

    The derivatives of the velocity are approximated from the positions 1/60 s before and after.
    """
    step = 1 / 60
    position, velocity, slope = _evaluate(params, np.array([moment - step, moment, moment + step]))
    jacobian = np.zeros((6, 8))
    for k in range(3):
        jacobian[k, k] = 1.0
        jacobian[k, 3:] = slope[1, k]
        jacobian[3 + k, 3:] = (slope[2, k] - slope[0, k]) / (2 * step)
    return np.concatenate((position[1], velocity[1])), jacobian


@njit(cache=True)
def state(params, cov, moment):
    """Position and velocity (6,) at relative time moment, and their covariance (6, 6)."""
    known, jacobian = _state(params, moment)
    return known, jacobian @ np.ascontiguousarray(cov[:8, :8]) @ jacobian.T


@dataclass(frozen=True)
class Flight:
    """One fitted flight. Times are in seconds, on the same time axis as the observations.

    evidence is the support for "these observations are one ball" (log marginal likelihood, without constants that are
    the same for every hypothesis). Smaller residuals raise it, and the more the parameters get narrowed down, the more
    it loses. For two sets of observations A and B, the evidence of fitting them together minus the evidence of fitting
    each alone is how much more likely one ball is than two different balls (log Bayes factor).
    """

    params: np.ndarray       # p0 (3), v0 (3), kd, kl, delays of the left and right views (s); p0 and v0 are at t0
    t0: float
    cov: np.ndarray
    chi2: float              # mean surprise of the n observations: about 1 +/- 1/sqrt(n) if noise and model are right
    residuals: np.ndarray    # (n, 2), px
    evidence: float

    @property
    def kd(self) -> float:
        return float(self.params[6])

    @property
    def kl(self) -> float:
        return float(self.params[7])

    @property
    def delays(self) -> dict[str, tuple[float, float]]:
        """How much later each small view is than the known delay (1/60 s), with the standard deviation."""
        return {view: (float(self.params[7 + i]) * FPS, float(np.sqrt(self.cov[7 + i, 7 + i] * max(self.chi2, 1.0))) * FPS)
                for i, view in enumerate(VIEWS) if i}

    def late(self, view: str) -> float:
        """How much later than the known delay this ball shows up in view (s); 0 for the main view, the reference."""
        index = VIEWS.index(view)
        return float(self.params[7 + index]) if index else 0.0

    @cached_property
    def rms(self) -> float:
        return float(np.sqrt((self.residuals**2).sum(axis=1).mean()))

    def _relative(self, t: float | np.ndarray) -> np.ndarray:
        q = np.atleast_1d(np.asarray(t, dtype=float)) - self.t0
        if len(q) and np.abs(q).max() > _MAX_SPAN:
            raise ValueError(f"extrapolated more than {_MAX_SPAN:.0f} seconds")
        return q

    def position(self, t: float | np.ndarray) -> np.ndarray:
        return _evaluate(self.params, self._relative(t))[0]

    def velocity(self, t: float | np.ndarray) -> np.ndarray:
        return _evaluate(self.params, self._relative(t))[1]

    def inside_hub(self, t: float | np.ndarray) -> np.ndarray:
        """Whether the ball has dropped into the HUB opening by time t.

        After that it hits the funnel, so the real position drifts further and further from the computed one.
        """
        position, velocity, _ = _evaluate(self.params, self._relative(t))
        return np.array([_since_entry(x, v) > 0 for x, v in zip(position, velocity)], dtype=bool)

    def position_cov(self, t: float | np.ndarray) -> np.ndarray:
        """Covariance of the position (n, 3, 3) in m^2, scaled up when the residuals are larger than expected."""
        q = self._relative(t)
        jacobian = np.zeros((len(q), 3, 8))
        jacobian[:, range(3), range(3)] = 1.0
        jacobian[:, :, 3:] = _evaluate(self.params, q)[2]
        return jacobian @ self.cov[:8, :8] @ jacobian.transpose(0, 2, 1) * max(self.chi2, 1.0)

    def position_sigma(self, t: float | np.ndarray) -> np.ndarray:
        """Standard deviation of the position on each axis (m)."""
        return np.sqrt(np.maximum(np.diagonal(self.position_cov(t), axis1=1, axis2=2), 0.0))

    def given(self, t: float, state: np.ndarray, cov: np.ndarray) -> Flight:
        """This flight updated with outside knowledge: at time t, position and velocity are about state.

        cov is the covariance of state. A flight with only a few points doesn't show its depth. Knowing where it started
        and roughly how fast settles that.
        """
        noise, moment = cov / max(self.chi2, 1.0), float(self._relative(t)[0])
        params, slope = self.params, np.zeros((6, _UNKNOWNS))
        for _ in range(3):                           # the path isn't linear in the parameters, so it takes a few steps
            now, slope[:, :8] = _state(params, moment)
            gain = np.linalg.solve(slope @ self.cov @ slope.T + noise, slope @ self.cov).T
            params = self.params + gain @ (state - now - slope @ (self.params - params))
        return replace(self, params=params, cov=self.cov - gain @ slope @ self.cov)

    def appears(self, camera: Camera, t: np.ndarray) -> np.ndarray:
        """Where the ball appears in the frame taken at time t (px), with rolling shutter included."""
        t = np.asarray(t, dtype=float)
        uv, _ = camera.project(self.position(t))
        for _ in range(2):
            uv, _ = camera.project(self.position(t + camera.lag(uv[:, 1]) / FPS))
        return uv

    def image_sigma(self, camera: Camera, t: float | np.ndarray) -> np.ndarray:
        """Standard deviation of the predicted position in a view (px, the larger of the two axes).

        Only the error across the line of sight shows. The depth of a flight seen by one view can be far off, yet the
        prediction in that same view is still accurate.
        """
        offset = self.position(t) - camera.center
        distance = np.linalg.norm(offset, axis=1)
        ray = offset / distance[:, None]
        side = _side_vectors(ray)
        across = np.einsum("nki,nij,nkj->nk", side, self.position_cov(t), side).max(axis=1)
        return np.sqrt(np.maximum(across, 0.0)) * camera.pixels_per_radian(ray) / distance


def fit(obs: Observations, prior: AeroPrior = AeroPrior(), start: Flight | None = None) -> Flight | None:
    """Fit one flight. Observations of the same view must be in time order.

    Returns None if there are no observations, if any is more than _MAX_SPAN seconds from their mean time, if there is
    no solution, or if the ball ends up behind the camera. With few observations there is still an answer, but it mostly
    comes from the prior, so check cov. start is a rough flight if one is already known; starting from it is faster and
    less likely to go wrong.
    """
    if len(obs) == 0:
        return None
    t0 = float(obs.t.mean())
    q = obs.t - t0
    if np.abs(q).max() > _MAX_SPAN:
        return None
    if start is not None:
        starts = np.array([[np.nan, *start.position(t0)[0], *start.velocity(t0)[0], *start.params[6:]]])
    else:
        if (obs.view != obs.view[0]).any():
            distances = np.zeros(1)
        else:
            distances = _DISTANCES if np.isnan(obs.far).all() else np.nanmedian(obs.far) * _AROUND
        starts = np.zeros((len(distances), 1 + _UNKNOWNS))
        starts[:, 0] = distances
    solved, params, cov, residuals, trust, evidence = _fit_kernel(q, obs.origin, obs.ray, obs.ppr, obs.sigma, obs.far, obs.rough, obs.view,
                                                                   prior.table, starts)
    if not solved or not np.isfinite(params).all():
        return None
    # If the errors really are Student t, the cost of each observation is exponentially distributed with a known
    # mean. Position and velocity use up about three observations.
    surprise = _TAIL / 2 * np.log((_TAIL + 2) / (_TAIL * trust[:, 0]))
    chi2 = surprise.sum() / max(len(obs) - 3, 1)
    return Flight(params, t0, cov, float(chi2), residuals, float(evidence))


def sharpness(obs: Observations) -> np.ndarray:
    """Precision (1/sigma^2) of the log distance implied by how big the ball looks; nan if that wasn't measured."""
    return 1 / (_SIZE_JITTER**2 + (_SIZE_PIXELS * obs.far / (obs.ppr * BALL_RADIUS)) ** 2)


def size_surprise(f: Flight, obs: Observations) -> float:
    """How badly the ball's size disagrees with its distance in flight f, on average. 1 is plain measurement noise.

    Returns 0 if no size was measured. chi2 only looks at position. A ball carried by a robot can pass for one flying
    straight at the camera, but then it would have to look bigger and bigger. Looking too big or too small by the same
    ratio the whole time doesn't count (see _judge_size).
    """
    away = f.position(obs.t - np.append(0.0, f.params[8:])[obs.view]) - obs.origin
    depth = np.maximum(np.einsum("nk,nk->n", away, obs.ray), 0.1)
    sized = np.isfinite(obs.far)
    squares = []
    for view in np.unique(obs.view[sized]):
        seen = sized & (obs.view == view)
        apart = np.log(depth[seen] / obs.far[seen])
        unsure = _SIZE_JITTER**2 + (_SIZE_PIXELS * obs.far[seen] / (obs.ppr[seen] * BALL_RADIUS)) ** 2
        squares.append((apart - np.median(apart)) ** 2 / unsure)
    if not squares:
        return 0.0
    total = np.concatenate(squares)
    # If the noise is exactly Student t, the terms of the sum average expected. The median of each view uses up
    # one observation.
    expected = digamma((_TAIL + 1) / 2) - digamma(_TAIL / 2)
    return float(np.log(1 + total / _TAIL).sum() / expected / max(len(total) - len(squares), 1))


def free_acceleration(obs: Observations) -> tuple[np.ndarray, np.ndarray]:
    """Fit constant acceleration without assuming any physics; returns the acceleration and its standard deviation.

    This checks the scale and the timing: nothing tells it what gravity is, so the vertical part should come out close
    to gravity by itself.
    """
    q = obs.t - obs.t.mean()
    side = _side_vectors(obs.ray)
    design = np.concatenate([side, side * q[:, None, None], side * (q**2 / 2)[:, None, None]], axis=2)
    goal = np.einsum("nij,nj->ni", side, obs.origin)
    depth = np.full(len(obs), 8.0)
    for _ in range(3):
        weight = (obs.ppr / (depth * obs.sigma) * np.sqrt(INDEPENDENT[obs.view]))[:, None]
        a, b = (design * weight[..., None]).reshape(-1, 9), (goal * weight).ravel()
        solution = np.linalg.lstsq(a, b, rcond=None)[0]
        position = solution[:3] + q[:, None] * solution[3:6] + (q**2 / 2)[:, None] * solution[6:]
        depth = np.maximum(((position - obs.origin) * obs.ray).sum(axis=1), _MIN_DEPTH)
    chi2 = np.sum((a @ solution - b) ** 2) / max(2 * INDEPENDENT[obs.view].sum() - 9, 1)
    cov = np.linalg.inv(a.T @ a) * max(chi2, 1.0)
    return solution[6:], np.sqrt(np.diag(cov)[6:])


@njit(cache=True)
def _push(v, spin_x, spin_y, kd, kl):
    """Acceleration at velocity v: gravity + drag + lift."""
    speed = np.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
    return np.array([
        speed * (-kd * v[0] + kl * spin_y * v[2]),
        speed * (-kd * v[1] - kl * spin_x * v[2]),
        speed * (-kd * v[2] + kl * (spin_x * v[1] - spin_y * v[0])) - _G,
    ])


@njit(cache=True)
def _simulate_kernel(position, velocity, kd, kl, t):
    level = np.sqrt(velocity[0] ** 2 + velocity[1] ** 2 + _STEEP**2)
    spin_x, spin_y = velocity[1] / level, -velocity[0] / level
    path = np.empty((len(t), 3))
    now = 0.0
    for i in range(len(t)):
        while t[i] - now > 1e-12:
            h = min(1 / 240, t[i] - now)
            k1 = _push(velocity, spin_x, spin_y, kd, kl)
            k2 = _push(velocity + k1 * h / 2, spin_x, spin_y, kd, kl)
            k3 = _push(velocity + k2 * h / 2, spin_x, spin_y, kd, kl)
            k4 = _push(velocity + k3 * h, spin_x, spin_y, kd, kl)
            position = position + velocity * h + (k1 + k2 + k3) * h * h / 6
            velocity = velocity + (k1 + 2 * k2 + 2 * k3 + k4) * h / 6
            now += h
        path[i] = position
    return path


def simulate(p0: np.ndarray, v0: np.ndarray, kd: float, kl: float, t: float | np.ndarray) -> np.ndarray:
    """Path from RK4 integration (t increasing, from 0), for tests and synthetic data.

    It is completely independent of the approximation used for fitting.
    """
    return _simulate_kernel(np.array(p0, dtype=float), np.array(v0, dtype=float), float(kd), float(kl),
                            np.atleast_1d(np.asarray(t, dtype=float)))
