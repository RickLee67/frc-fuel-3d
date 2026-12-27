"""Estimate how many balls scored by combining what was seen at the HUB opening and at the exits.

Every scored ball can be seen twice: when it drops into the funnel, and about 1.4 seconds later when it drops out of an
exit. Both sides make mistakes, but for different reasons. At the opening it is hard to tell whether a near miss went
in. At the exits, robots and piles of balls on the floor block the view. Together they are much clearer:

- A ball seen going in, with one dropping out after about the right time, is almost certainly real.
- If only one side saw it, weigh whether that side was wrong or the other side missed it.
- How crowded it was and how clear the video is also tell how many balls neither side saw.
- If no view showed the exits at that moment, an unseen ball is not a miss at the exits and doesn't mean the opening was
  wrong. The broadcast often cuts away as soon as the match ends, so this is common for the last few balls.

With many balls there is no telling which is which, so instead of picking one matching, every possible matching counts
by its probability (belief propagation). The HUB also lets out only a dozen or so balls per second, so when many go in
at once the later ones have to wait. The code first estimates when each ball's turn comes and then compares that with
the exits. The longer the wait, the less certain the time.
"""
from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np

from ._jit import njit
from .events import Shot
from .extend import BallFlight

_HOPELESS = 0.01                                # leave out balls less likely than this; many would match by chance
# Weights for the log-odds that a ball seen at the opening really went in, one per column of clues, fitted to
# official AUTO totals:
# constant; log-odds from events.py; not seen in the main view; extra if only one small view saw it; near the
# edge of the opening (per 10 cm closer); downward speed (per 2 m/s above 5 m/s); horizontal speed (per 2.5 m/s
# above 2.5 m/s)
ENTRY = np.array([-0.32, 0.75, -0.59, -0.93, -0.01, -0.06, -0.21])
_STUCK, _STUCK_SHAPE, _STUCK_SCALE = 0.03, 4.0, 0.65           # this share gets stuck and takes 2.6 s on average
_SOONEST, _LATEST = 0.05, 9.0                   # outside this range it can't be the same ball (s)
# Most balls the HUB lets out per second. Measured directly during nine jams: 9 to 15, median 12, both at the
# exits and on the scoreboard. There are short gaps within a jam, so this is set a bit higher.
_PER_SECOND = 13.0
# std dev (s): window for counting nearby balls; exit time of a ball not seen going in
_NEARBY, _ABOUT = 0.5, 0.7
_CROWD = 14.0                                   # above this many balls per second, it counts as equally crowded
_LEAST_IN, _LEAST_OUT = 0.15, 0.3               # assume at least this many balls per second even when few are seen
_USUAL = 0.85                                   # share of balls seen by two or more views in a clearly filmed match
# If the exits see less than 60% of what the opening saw within about 5 s either side, the exits are blocked.
# Two balls are added to both sides first, so a few balls don't trigger it.
_WHILE, _BLOCKED, _FEW = 5.0, 0.6, 2.0
_ROUNDS, _SETTLED = 200, 1e-6


class Habits(NamedTuple):
    """How often balls are missed, and how the HUB behaves.

    The first seven are fitted to official AUTO totals, like ENTRY. The miss rates are logs of ratios.
    """

    unseen: float = -3.07                       # balls missed at the opening per real one seen, uncrowded and clear
    unseen_crowd: float = 0.13                  # added per 5 more balls per second nearby
    unseen_clear: float = -0.27                 # added per 15 percentage points more balls seen by two or more views
    hidden: float = -4.40                       # odds that the exits miss a ball that dropped out, if uncrowded
    hidden_crowd: float = 0.30                  # added per 5 more balls per second nearby
    mix: float = 0.51                           # balls per second: share from what the exits saw, rest from the opening
    # Assume the opening misses this many balls per second even with nothing to suggest it. Usually it is far
    # fewer (6 in 7,908 seconds over 49 full matches), but where the opening is blocked, whole stretches go
    # unseen and the exits have to fill in. A smaller value isn't more accurate and only loses those balls.
    stray: float = 0.02
    roll: float = 1.35                          # time a ball rolls in the HUB before it comes out (s), and its std dev
    roll_spread: float = 0.49
    wait_spread: float = 0.60                   # the wait is only an estimate: its std dev as a fraction of the wait


HABITS = Habits()
_NEVER = np.zeros((0, 2))                       # the exits were filmed the whole time


@dataclass(frozen=True)
class Pairs:
    """The result. The first four have one value per ball seen going in, the last two one per ball seen coming out."""

    entered: np.ndarray    # probability that it really went in
    both: np.ndarray       # probability that it really went in and the exits saw it too
    unseen: np.ndarray     # average number of other balls going in around then that neither side saw
    leaving: np.ndarray    # when it gets its turn to roll out (s); its entry time if the HUB isn't jammed
    left: np.ndarray       # probability that it really dropped out of the HUB
    alone: np.ndarray      # probability that it really dropped out but wasn't seen going in


@dataclass(frozen=True)
class Entries:
    """Every ball seen at the HUB opening."""

    time: np.ndarray       # when it dropped in (s)
    clues: np.ndarray      # (n, 7): clues to whether it went in, see ENTRY
    twice: np.ndarray      # seen by two or more views
    hopeless: np.ndarray

    @staticmethod
    def of(balls: Sequence[BallFlight], shots: Sequence[Shot]) -> Entries:
        """shots must all have reached the HUB."""
        chance = np.array([shot.goal for shot in shots], dtype=float)
        goal = np.clip(chance, _HOPELESS, 0.985)
        views = [{view for k in shot.flights for view in balls[k].views} for shot in shots]
        blind = np.array(["main" not in seen for seen in views], dtype=bool)
        twice = np.array([len(seen) > 1 for seen in views], dtype=bool)
        margin = np.array([shot.arrival.margin for shot in shots], dtype=float)
        velocity = np.array([shot.arrival.velocity for shot in shots], dtype=float).reshape(-1, 3)
        level = np.hypot(velocity[:, 0], velocity[:, 1])
        clues = np.stack([np.ones(len(goal)), np.log(goal / (1 - goal)), blind, blind & ~twice, np.clip((0.1 - margin) / 0.1, 0, 2),
                          np.clip((-velocity[:, 2] - 5) / 2, -2, 2), np.clip(level / 2.5 - 1, -1, 2)], axis=1)
        return Entries(np.array([shot.arrival.time for shot in shots], dtype=float), clues, twice, chance <= _HOPELESS)

    def odds(self, weights: np.ndarray = ENTRY) -> np.ndarray:
        """Odds that each ball really went in, before looking at the exits."""
        return np.where(self.hopeless, 0.0, np.exp(self.clues @ weights))

    def clear(self, odds: np.ndarray) -> float:
        """Share of scored balls that two or more views saw; _USUAL if there are none."""
        real = odds / (1 + odds)
        return float(real[self.twice].sum() / real.sum()) if real.sum() > 0 else _USUAL


def pair(enter: np.ndarray, odds_in: np.ndarray, leave: np.ndarray, odds_out: np.ndarray, clear: float = _USUAL, habits: Habits = HABITS,
         dark: np.ndarray = _NEVER) -> Pairs:
    """Combine what was seen at the opening and at the exits of one HUB.

    enter and leave are the times a ball was seen at the opening and at the exits (s, in any order), odds_in and
    odds_out are the odds that each one is real, clear is the share of scored balls that two or more views saw, and dark
    (k, 2) lists the spans when no view showed the exits.
    """
    begin = float(min([*enter, *leave], default=0.0))
    order_in, order_out = np.argsort(enter, kind="stable"), np.argsort(leave, kind="stable")
    entered, both, unseen, leaving, left, alone = _solve(enter[order_in] - begin, leave[order_out] - begin, odds_in[order_in],
                                                         odds_out[order_out], clear, habits, dark - begin)
    back_in, back_out = np.argsort(order_in), np.argsort(order_out)
    return Pairs(entered[back_in], both[back_in], unseen[back_in], leaving[back_in] + begin, left[back_out], alone[back_out])


@njit(cache=True)
def _solve(enter: np.ndarray, leave: np.ndarray, odds_in: np.ndarray, odds_out: np.ndarray, clear: float, habits: Habits, dark: np.ndarray):
    """The work behind pair, with all times sorted. Returns the six fields of Pairs."""
    real_in, real_out = odds_in / (1 + odds_in), odds_out / (1 + odds_out)
    start = _queue(enter, real_in)
    due = start + habits.roll
    # missed: balls the opening missed per real one seen. seen: probability that the exits see a scored ball.
    missed = np.exp(habits.unseen + habits.unseen_crowd * _crowd(enter, enter, real_in)
                    + habits.unseen_clear * max((clear - _USUAL) / 0.15, -4.0))
    filmed = _filmed(due, start - enter, dark, habits)
    plain = 1 / (1 + np.exp(habits.hidden + habits.hidden_crowd * _crowd(due, leave, real_out)))
    # probability of being seen, if filmed; a ball seen at an exit was filmed, so matching uses this
    plain *= _open(due, real_in * filmed, leave, real_out)
    seen = plain * filmed
    # At the time of each ball seen at an exit: balls per second that the opening missed (hidden), and balls per
    # second dropping out in total (busy).
    hidden = _density(leave, due, real_in * missed, _ABOUT) + habits.stray
    busy = (habits.mix * (_density(leave, leave, real_out, _NEARBY) + _LEAST_OUT)
            + (1 - habits.mix) * (_density(leave, due, real_in * (1 + missed) * plain, _ABOUT) + _LEAST_IN))
    # Weight of staying unmatched. A ball at the opening was a mistake or was missed at the exits; a ball at an
    # exit was a mistake or was missed at the opening.
    single_in, stranger = 1 - real_in * seen, odds_out * hidden / busy
    single_out = 1 + stranger
    same, first, last = _same_ball(enter, start, leave, real_in * plain, odds_out / busy, habits)
    both, matched = _spread(same, first, last, single_in, single_out)
    entered = both + (1 - both) * real_in * (1 - seen) / single_in
    alone = (1 - matched) * stranger / single_out
    return entered, both, real_in * missed * (1 - seen), start, matched + alone, alone


@njit(cache=True)
def _queue(enter: np.ndarray, real: np.ndarray) -> np.ndarray:
    """When each ball's turn to roll out comes; the HUB lets out only _PER_SECOND per second, so later ones wait."""
    start = enter.copy()
    free = -np.inf
    for i in range(len(enter)):
        start[i] = max(enter[i], free)
        free = start[i] + real[i] / _PER_SECOND
    return start


@njit(cache=True)
def _density(when: np.ndarray, time: np.ndarray, weight: np.ndarray, spread: float) -> np.ndarray:
    """Balls per second around each of these times."""
    total = np.zeros(len(when))
    for i in range(len(when)):
        for j in range(len(time)):
            gap = (when[i] - time[j]) / spread
            if abs(gap) < 6:
                total[i] += weight[j] * math.exp(-0.5 * gap * gap)
    return total / (spread * math.sqrt(2 * math.pi))


@njit(cache=True)
def _crowd(when: np.ndarray, time: np.ndarray, weight: np.ndarray) -> np.ndarray:
    """How crowded these times are, in units of 5 balls per second."""
    return np.minimum(_density(when, time, weight, _NEARBY), _CROWD) / 5


@njit(cache=True)
def _filmed(due: np.ndarray, wait: np.ndarray, dark: np.ndarray, habits: Habits) -> np.ndarray:
    """Probability that some view shows the exits at the moment each ball drops out.

    wait is the estimated time in the queue. The longer it is, the less certain the drop time.
    """
    share = np.ones(len(due))
    for i in range(len(due)):
        spread = math.sqrt(2) * math.hypot(habits.roll_spread, habits.wait_spread * wait[i])
        for begin, end in dark:
            share[i] -= 0.5 * (math.erf((end - due[i]) / spread) - math.erf((begin - due[i]) / spread))
    return np.maximum(share, 0.0)


@njit(cache=True)
def _open(due: np.ndarray, real_in: np.ndarray, leave: np.ndarray, real_out: np.ndarray) -> np.ndarray:
    """How visible the exits are; 1 is normal.

    If balls went in but hardly any were seen coming out, the exits are blocked, and not seeing one doesn't mean a miss.
    """
    scale = _WHILE * math.sqrt(2 * math.pi)                      # from balls per second (_density) to a number of balls
    out, into = scale * _density(due, leave, real_out, _WHILE), scale * _density(due, due, real_in, _WHILE)
    return np.minimum((out + _FEW) / (into + _FEW) / _BLOCKED, 1.0)


@njit(cache=True)
def _same_ball(enter: np.ndarray, start: np.ndarray, leave: np.ndarray, chance: np.ndarray, odds: np.ndarray, habits: Habits):
    """Weight of exit i and entry j being the same ball, and the range of entries whose times fit each exit."""
    n, m = len(leave), len(enter)
    same, first, last = np.zeros((n, m)), np.zeros(n, np.int64), np.zeros(n, np.int64)
    for i in range(n):
        first[i] = m
        for j in range(m):
            inside, wait = leave[i] - enter[j], start[j] - enter[j]
            if inside > _SOONEST and inside - wait < _LATEST:
                same[i, j] = odds[i] * chance[j] * _roll(inside, wait, habits)
                first[i], last[i] = min(first[i], j), j + 1
    return same, first, last


@njit(cache=True)
def _roll(inside: float, wait: float, habits: Habits) -> float:
    """Probability density of a ball spending inside seconds in the HUB; wait is its estimated time in the queue."""
    mean = wait + habits.roll
    shape = (mean / math.hypot(habits.roll_spread, habits.wait_spread * wait)) ** 2
    stuck = _gamma(inside - wait, _STUCK_SHAPE, _STUCK_SCALE) if inside - wait > _SOONEST else 0.0
    return (1 - _STUCK) * _gamma(inside, shape, mean / shape) + _STUCK * stuck


@njit(cache=True)
def _gamma(x: float, shape: float, scale: float) -> float:
    return math.exp((shape - 1) * math.log(x / scale) - x / scale - math.lgamma(shape)) / scale


@njit(cache=True)
def _spread(same: np.ndarray, first: np.ndarray, last: np.ndarray, single_in: np.ndarray, single_out: np.ndarray):
    """Belief propagation; returns the probability that each entry and each exit has a match.

    Each ball in turn tells the other side how much weight its other options have, until nothing changes.
    """
    n, m = same.shape
    to_exit, to_entry = np.zeros((n, m)), np.ones((n, m))
    for _ in range(_ROUNDS):
        change, others = 0.0, single_in.copy()
        for i in range(n):
            here = slice(first[i], last[i])
            whole = single_out[i] + (same[i, here] * to_entry[i, here]).sum()
            for j in range(first[i], last[i]):
                to_exit[i, j] = same[i, j] / (whole - same[i, j] * to_entry[i, j])
                others[j] += to_exit[i, j]
        for i in range(n):
            for j in range(first[i], last[i]):
                new = 1 / (others[j] - to_exit[i, j])
                change = max(change, abs(new - to_entry[i, j]) * single_in[j])
                to_entry[i, j] = 0.4 * to_entry[i, j] + 0.6 * new
        if change < _SETTLED:
            break
    both, matched = np.zeros(m), np.zeros(n)
    for i in range(n):
        here = slice(first[i], last[i])
        share = same[i, here] * to_entry[i, here]
        share = share / (single_out[i] + share.sum())
        both[here] += share
        matched[i] = share.sum()
    return np.minimum(both, 1.0), matched
