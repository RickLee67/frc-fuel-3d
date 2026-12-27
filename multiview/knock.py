"""Check whether another ball lightly brushed this one in flight.

Balls flying side by side often touch lightly. The velocity changes by only about 0.3 m/s, there is no visible kink on
screen, and the 2D track isn't cut there. But for a ball seen in one view, depth comes entirely from how the path
curves, so even this small change moves the landing point by almost a meter. So three more unknowns (the velocity change
at that moment) are tried at every possible moment, and it only counts as a brush if the evidence rises enough.

"Enough" was set with balls that several views measured accurately, hiding all views but one. Where the evidence rose by
more than 10, allowing for the brush cut the median depth error from 31 cm to 22 cm. A rise of 5 to 10 made it worse, so
those don't count.
"""
from __future__ import annotations

import numpy as np

from . import flight
from ._jit import njit
from .flight import AeroPrior, Flight, Observations

_SURE = 10.0               # the log evidence must rise by this much
_CHANGE = 0.3              # typical velocity change from a brush (m/s, std dev per axis)
_EVERY = 1 / 30
_FROM_START, _TO_END = 0.07, 0.05      # any closer to the start or end (s), one side has too few observations


@njit(cache=True)
def _gains(p, q, origin, ray, ppr, sigma, far, rough, view, prior, moments):
    """How much the log evidence rises with three extra unknowns, for each time in moments.

    The cost is treated as quadratic around p, so nothing is fitted again. Errors are handled as in flight._linearize:
    the part predicted from earlier frames is subtracted from each row first, which makes the rest independent. Each row
    holds the original unknowns, then the residual, then three columns per moment.
    """
    count, known, tries = len(q), flight._UNKNOWNS, len(moments)
    side = flight._side_vectors(ray)
    normal, push, residual = np.empty((known, known)), np.empty(known), np.empty((count, 2))
    trust = np.ones((count, 3))
    flight._linearize(p, q, origin, ray, side, ppr, sigma, far, rough, view, prior, np.ones((count, 3)), trust,
                      normal, push, residual, np.zeros((2, known + 1)), flight._TAIL)
    moment = q.copy()
    for i in range(count):
        if view[i] > 0:
            moment[i] -= p[7 + view[i]]
    position, velocity, slope = flight._evaluate(p, moment)

    wide = known + 1 + 3 * tries
    row, fresh, drift = np.zeros(wide), np.empty((2, wide)), np.zeros((3, 2, 2, wide))
    unsure, last = flight._unknown(), np.full(3, q[0])
    mixed, extra, pull = np.zeros((tries, known, 3)), np.zeros((tries, 3, 3)), np.zeros((tries, 3))
    for i in range(count):
        v, weight, reach = view[i], trust[i, 0], trust[i, 1]
        fade, first, second, spread = flight._foresee(unsure[v], abs(q[i] - last[v]) * flight.FPS, reach, trust[i, 2], v)
        last[v] = q[i]
        depth = ((position[i] - origin[i]) * ray[i]).sum()
        scale = ppr[i] / (depth * sigma[i])
        for k in range(2):
            lean = residual[i, k] / ppr[i]
            row[:] = 0.0
            for j in range(3):
                e = (side[i, k, j] - lean * ray[i, j]) * scale
                row[j] = e
                for m in range(5):
                    row[3 + m] += e * slope[i, j, m]
                if v > 0:
                    row[7 + v] -= e * velocity[i, j]
                for t in range(tries):
                    row[known + 1 + 3 * t + j] = e * max(moment[i] - moments[t], 0.0)
            row[known] = -residual[i, k] / sigma[i]
            bias, turned = drift[v, k]
            for a in range(wide):
                bias[a] *= fade
                fresh[k, a] = row[a] - bias[a] - reach * turned[a]
        gain, turn = flight._learn(unsure[v], first, second, spread, weight)
        for k in range(2):
            bias, turned = drift[v, k]
            for a in range(wide):
                bias[a] += gain * fresh[k, a]
                turned[a] += turn * fresh[k, a]
            for t in range(tries):
                for x in range(3):
                    scaled = fresh[k, known + 1 + 3 * t + x] * weight / spread
                    if scaled == 0:
                        continue
                    pull[t, x] += scaled * fresh[k, known]
                    for a in range(known):
                        mixed[t, a, x] += scaled * fresh[k, a]
                    for y in range(3):
                        extra[t, x, y] += scaled * fresh[k, known + 1 + 3 * t + y]

    unknown = np.linalg.inv(normal)
    gains = np.empty(tries)
    for t in range(tries):
        curve = extra[t] + np.eye(3) / _CHANGE**2 - mixed[t].T @ unknown @ mixed[t]
        left = pull[t] - mixed[t].T @ (unknown @ push)
        gains[t] = (left @ np.linalg.solve(curve, left) - np.log(np.linalg.det(curve) * _CHANGE**6)) / 2
    return gains


def when(obs: Observations, fitted: Flight, prior: AeroPrior = AeroPrior()) -> float | None:
    """When this flight was brushed by another ball (s), or None."""
    moments = np.arange(obs.t.min() + _FROM_START, obs.t.max() - _TO_END, _EVERY)
    if len(moments):
        moments = moments[~fitted.inside_hub(moments)]      # inside the HUB, hits are expected and already in the fit
    if len(moments) < 2:
        return None
    gains = _gains(fitted.params, obs.t - fitted.t0, obs.origin, obs.ray, obs.ppr, obs.sigma, obs.far, obs.rough, obs.view,
                   prior.table, moments - fitted.t0)
    best = int(gains.argmax())
    return float(moments[best]) if gains[best] >= _SURE else None
