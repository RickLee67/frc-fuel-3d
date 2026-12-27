"""Tell whether a track seen in only one view is really flying, or rolling on the floor or carried by a robot.

One view shows direction but not depth. A ball carried by a robot barely moves on screen, so it can also be explained as
flying straight along the line of sight. The residuals are small, but in the other views it would be a long track out of
nowhere. So the evidence for "constant height, slowly changing horizontal speed" is computed as well and compared with
the evidence for flying. Both use the same measurement errors (a bit looser on the floor, see below) and both integrate
out their unknowns, so the difference of the two log marginal likelihoods says how much more believable flying is.
"""
from __future__ import annotations

import numpy as np

from . import flight
from ._jit import njit
from .field import BALL_RADIUS, HALF_LENGTH, HALF_WIDTH
from .flight import Observations

_HEIGHTS = (BALL_RADIUS, 0.35, 0.7)    # ball center (m): on the floor, in a robot, piled on top (robots reach 0.76 m)
_BEYOND = 1.0                          # also allow this far outside the field (m)
_PLACE_SIGMA = (5.0, 3.0)              # std dev of the starting position (m) and, on the next line, velocity (m/s)
_SPEED_SIGMA = 2.5
_SHAKE = 3.0                           # how fast velocity wanders (m^2/s^3): about sqrt(3t) m/s per axis after t s
_JOSTLE = 0.8                          # extra error in each frame (px): balls in a robot wobble and are partly covered
_SIZE_BIAS, _SIZE_JITTER = 0.12, 0.12  # so apparent size is also less accurate than in flight (log, std dev)
_LEVEL = -0.02                         # a line of sight must point down at least this much to reach the floor


def odds(seen: Observations) -> float:
    """Log-odds that these observations from one view are a flying ball, not one on the floor or in a robot.

    Positive means flying. Infinite if a line of sight never meets the field, because then the ball has to be flying;
    minus infinity if it doesn't even fit a flight.
    """
    flown = flight.fit(seen)
    if flown is None:
        return -np.inf
    view, side = seen.view[0], flight._side_vectors(seen.ray)
    grounded = max(_evidence(seen.t, seen.origin[0], seen.ray, side, seen.ppr, seen.sigma, seen.far, seen.rough,
                             flight._SLOW[view], flight._CARRY[view], height) for height in _HEIGHTS)
    # The evidence from flight leaves out a constant for how accurately size is measured. Size is less accurate
    # on the floor, so that constant differs between the two and has to go back in before subtracting.
    return float(flown.evidence + np.log(flight.sharpness(seen)).sum() / 2 - grounded)


@njit(cache=True)
def _evidence(t, eye, ray, side, ppr, sigma, far, rough, slow, carry, height):
    """Log marginal likelihood of these observations if the ball center stays at this height.

    It leaves out the same constants as flight, except the one for size accuracy (see odds), and is minus infinity if a
    line of sight misses the field. The unknowns are horizontal position, horizontal velocity and a slowly drifting
    pixel bias, two axes each, stepped from one observation to the next (Kalman filter).
    """
    state, cov = np.zeros(6), np.zeros((6, 6))
    for k in range(2):
        cov[k, k], cov[2 + k, 2 + k], cov[4 + k, 4 + k] = _PLACE_SIGMA[k] ** 2, _SPEED_SIGMA**2, slow * sigma[0] ** 2
    move, look = np.eye(6), np.zeros((2, 6))
    look[0, 4] = look[1, 5] = 1.0
    apart, tight, cost = np.empty(len(t)), np.empty(len(t)), 0.0
    tail = flight._TAIL
    for i in range(len(t)):
        if ray[i, 2] > _LEVEL:
            return -np.inf
        depth = (height - eye[2]) / ray[i, 2]
        place = eye[:2] + ray[i, :2] * depth
        if abs(place[0]) > HALF_LENGTH + _BEYOND or abs(place[1]) > HALF_WIDTH + _BEYOND:
            return -np.inf
        if i:
            gap = t[i] - t[i - 1]
            fade = carry ** (gap * flight.FPS)
            move[0, 2] = move[1, 3] = gap
            move[4, 4] = move[5, 5] = fade
            state, cov = move @ state, move @ cov @ move.T
            for k in range(2):
                cov[k, k] += _SHAKE * gap**3 / 3
                cov[k, 2 + k] += _SHAKE * gap**2 / 2
                cov[2 + k, k] += _SHAKE * gap**2 / 2
                cov[2 + k, 2 + k] += _SHAKE * gap
                cov[4 + k, 4 + k] += (1 - fade**2) * slow * sigma[i] ** 2
        look[:, :2] = side[i, :, :2] * (ppr[i] / depth)
        miss = look[:, :2] @ place - look @ state
        spread = look @ cov @ look.T
        for k in range(2):
            spread[k, k] += (1 - slow) * sigma[i] ** 2 + rough[i] ** 2 + _JOSTLE**2
        size = spread[0, 0] * spread[1, 1] - spread[0, 1] ** 2
        sharp = np.array([[spread[1, 1], -spread[0, 1]], [-spread[0, 1], spread[0, 0]]]) / size
        square = (miss * (sharp @ miss)).sum()
        cost += np.log(size) - 4 * np.log(sigma[i]) + (tail + 2) * np.log(1 + square / tail)
        gain = cov @ look.T @ sharp * min((tail + 2) / (tail + square), 1.0)          # outliers count for less
        state, cov = state + gain @ miss, cov - gain @ look @ cov
        cov = (cov + cov.T) / 2
        apart[i] = np.log(depth / far[i])
        tight[i] = 1 / (_SIZE_JITTER**2 + (flight._SIZE_PIXELS * far[i] / (ppr[i] * BALL_RADIUS)) ** 2)
    return -(cost + _size_cost(apart, tight)) / 2


@njit(cache=True)
def _size_cost(apart, tight):
    """How well the apparent size agrees with the distance; same method as flight._judge_size, with larger errors."""
    tail, bias = flight._TAIL, 0.0
    cost = np.log(1 + tight.sum() * _SIZE_BIAS**2) - np.log(tight).sum()
    for _ in range(4):
        pull = tight * (tail + 1) / (tail + tight * (apart - bias) ** 2)
        bias = (pull * apart).sum() / (pull.sum() + _SIZE_BIAS**-2)
    return cost + (bias / _SIZE_BIAS) ** 2 + ((tail + 1) * np.log(1 + tight * (apart - bias) ** 2 / tail)).sum()
