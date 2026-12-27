"""Where a ball came from when its launch wasn't seen.

It may have bounced up in the funnel or dropped out of an exit, or it may be bouncing on the floor or just flying past.
Each of these sources gives very different positions and velocities at the moment a ball is first seen. Every ball is
compared with all of them to see which one fits best. The less certain its position is, the less this can tell.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from scipy.special import expit, logsumexp

from . import field, flight

if TYPE_CHECKING:
    from .extend import BallFlight

FUNNEL, EXIT = 0, 1        # indices into _KINDS; the other sources don't need a name

# (relative number, mean position and velocity when first seen, standard deviation); HUB coordinates, m, m/s.
# Measured on 2,146 balls from the AUTO of 25 matches, located to within 12 cm, without using official counts.
_KINDS = (
    # bounced up in the funnel
    (1.0, np.array([0.0, 0.0, 1.65, 0.3, 0.1, 1.1]), np.array([0.38, 0.36, 0.22, 1.5, 1.35, 1.35])),
    # Dropped out of an exit. In the official drawings the lower edge of the exit is 0.765 m above the floor.
    # One ball radius higher, the ball center is at 0.84, which agrees with the measured 0.86.
    (3.0, np.array([-0.46, -0.08, 0.86, -2.0, -0.1, 0.2]), np.array([0.22, 0.37, 0.12, 0.9, 0.65, 0.9])),
    # bouncing on the floor
    (12.0, np.array([-0.8, 0.0, 0.2, -1.0, -0.2, 1.6]), np.array([2.0, 1.3, 0.35, 2.7, 2.0, 1.5])),
    # shot in or flying past
    (1.0, np.array([0.0, 0.0, 2.4, -0.6, -0.3, -1.0]), np.array([1.2, 1.2, 1.0, 2.5, 2.2, 2.2])),
)


@dataclass(frozen=True)
class Origins:
    """Balls when first seen: the closer HUB, and their position and velocity in that HUB's coordinates."""

    alliance: np.ndarray
    state: np.ndarray          # (n, 6)
    cov: np.ndarray            # (n, 6, 6)
    likely: np.ndarray         # (sources, n) log-likelihood

    def take(self, index: np.ndarray) -> Origins:
        return Origins(self.alliance[index], self.state[index], self.cov[index], self.likely[:, index])

    def chance(self, kind: int) -> np.ndarray:
        """Probability that each ball came from this source."""
        return expit(self.likely[kind] - logsumexp(np.delete(self.likely, kind, axis=0), axis=0))

    def begin(self, kind: int) -> tuple[np.ndarray, np.ndarray]:
        """Position and velocity when first seen, with covariance, if the ball did come from this source.

        Knowing the range of the source makes this a bit more accurate than the ball on its own.
        """
        _, mean, spread = _KINDS[kind]
        gain = self.cov @ np.linalg.inv(self.cov + np.diag(spread**2))
        return self.state + (gain @ (mean - self.state)[..., None])[..., 0], self.cov - gain @ self.cov


def of(balls: Sequence[BallFlight]) -> Origins:
    """Compare every ball, as first seen, with all the sources."""
    begins = [flight.state(ball.flight.params, ball.flight.cov * max(ball.flight.chi2, 1.0), ball.start - ball.flight.t0) for ball in balls]
    state = np.array([one for one, _ in begins]).reshape(-1, 6)
    cov = np.array([one for _, one in begins]).reshape(-1, 6, 6)
    side = np.where(state[:, 0] > 0, 1.0, -1.0)
    facing = np.stack([side, side, np.ones(len(side))] * 2, axis=1)   # HUB coordinates: x and y are reversed for red
    state = state * facing - [field.HUB_X, 0, 0, 0, 0, 0]
    cov = cov * facing[:, :, None] * facing[:, None, :]

    def density(share: float, mean: np.ndarray, spread: np.ndarray) -> np.ndarray:
        total, apart = cov + np.diag(spread**2), state - mean
        return np.log(share) - 0.5 * ((apart * np.linalg.solve(total, apart[..., None])[..., 0]).sum(axis=1) + np.linalg.slogdet(total)[1])

    return Origins(np.where(side > 0, "blue", "red"), state, cov, np.array([density(*each) for each in _KINDS]))
