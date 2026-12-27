"""The countdown of the match clock: when in the video each number of seconds is left, and which parts are missing.

This only uses the clock around the moment in question, not the whole match, because match clocks aren't always exact:
in the Newton division, the 140 seconds of TELEOP really took 142 to 147 s. Working from the median over the whole match
would put the period boundaries off by more than four seconds.

Videos aren't always complete either. The broadcast may cut a part out, start in the middle of the match or stop before
the end, and then the clock suddenly loses several seconds. A number that freezes for a few seconds and then catches up
doesn't count as missing, because once it catches up it points to the same end time as before.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import numpy as np

_BESIDE = 0.6          # readings must be closer together than this (s) to tell when the clock changed
_FEWEST = 3
_AROUND = 3            # ticks to compare on each side; a single one that doesn't fit is a misreading
_TICKS = 5             # if the exact moment wasn't seen, work it out from this many nearest ticks
_APART = 1.0           # a change seen this far or farther from the computed time (s) isn't the right one
_SKIP = 0.5            # gaps up to this long (s) don't count as missing


class Gone(NamedTuple):
    """A part of the match that the video doesn't show."""

    moment: float      # where the video picks up again (s)
    was: float         # seconds left on the clock before the gap, and after it
    now: float


@dataclass(frozen=True)
class Countdown:
    """The countdown of one stage, AUTO or TELEOP.

    The clock rounds up, so exactly n seconds are left at the moment it changes to n.
    """

    time: np.ndarray           # midpoint between two readings in a row (s), only where they are close together
    before: np.ndarray
    after: np.ndarray
    gone: tuple[Gone, ...]

    @classmethod
    def of(cls, time: np.ndarray, timer: np.ndarray, total: int, earlier: np.ndarray, following: np.ndarray) -> Countdown | None:
        """Build the countdown from clock readings; None if too few ticks were seen.

        time is when each reading was taken, timer is the seconds it showed, and total is the length of this stage.
        earlier are times when the stage certainly hadn't started, and following are times when it was certainly over
        (or the video ends there). They show whether the beginning or the end is missing.
        """
        step, middle = np.diff(time), (time[1:] + time[:-1]) / 2
        before, after = timer[:-1], timer[1:]
        beside = step < _BESIDE
        ticks = np.flatnonzero((before - after == 1) & beside)
        if len(ticks) < _FEWEST:
            return None
        zero = middle[ticks] + after[ticks]                     # when the clock would hit 0; jumps earlier after a gap
        cuts = [k for k in np.flatnonzero(np.diff(zero) < -_SKIP) + 1
                if np.median(zero[max(k - _AROUND, 0):k]) - np.median(zero[k:k + _AROUND]) > _SKIP]
        # Split at the gaps. The first and the last few ticks of each run tell when the clock would hit 0;
        # subtracting a moment from that gives the seconds left then.
        runs = np.split(zero, cuts)
        heads = [float(np.median(run[:_AROUND])) for run in runs]
        tails = [float(np.median(run[-_AROUND:])) for run in runs]

        gone = []
        waiting = time[:ticks[0] + 1][timer[:ticks[0] + 1] == total]                 # not started, or less than 1 s ago
        since = float(max([0.0, *earlier[earlier < middle[ticks[0]]], *waiting]))    # latest time it hadn't started yet
        if total - (heads[0] - since) > _SKIP + (len(waiting) > 0):
            gone.append(Gone(since, float(total), heads[0] - since))
        for k, was, now in zip(cuts, tails, heads[1:]):
            between = slice(ticks[k - 1] + 1, ticks[k] + 1)
            # The video picks up again where the clock got ahead of it the most.
            moment = float(middle[between][np.argmax((before - after - step)[between])])
            gone.append(Gone(moment, was - moment, now - moment))
        ended = following[following > middle[ticks[-1]]]
        if len(ended) and tails[-1] - ended[0] > _SKIP:
            gone.append(Gone(float(ended[0]), float(tails[-1] - ended[0]), 0.0))
        return cls(middle[beside], before[beside], after[beside], tuple(gone))

    def at(self, left: float) -> float:
        """Time in the video when left seconds remain (s); if that moment is missing, where the video picks up again."""
        ticks = self.before - self.after == 1
        for moment, was, now in self.gone:
            if now <= left <= was:
                return moment
            half = (was + now) / 2
            ticks &= (self.after > half) == (left > half)
        time, after = self.time[ticks], self.after[ticks]
        nearest = np.argsort(np.abs(after - left), kind="stable")[:_TICKS]
        guess = float(np.median((time + after - left)[nearest]))
        passed = (self.before > left) & (self.after <= left) & (np.abs(self.time - guess) < _APART)
        return float(self.time[passed.argmax()]) if passed.any() else guess

    def lost(self, start: float, stop: float) -> float:
        """About how many seconds are missing between start seconds left and stop seconds left."""
        lost = sum(max(min(was, start) - max(now, stop), 0.0) for _, was, now in self.gone)
        return lost if lost > _SKIP else 0.0
