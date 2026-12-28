"""Work out when each video frame was really captured.

The frames of a broadcast video are not evenly spaced in time. Six things happen in real videos:

1. Splices: the video site transcodes the video in pieces of 4 s and 6 s in turn, and every splice gets 3 extra copies
   of a frame. No time passes there, so they have to be subtracted. After that, the video clock and the countdown on
   screen stay within a few frames of each other for the whole match.
2. A 1-frame stop that is made up later: the picture sticks for 1 frame and moves two steps at once a few frames later.
   The total time is right, but the frames in between are 1 frame late.
3. A 50 Hz camera converted to 30 fps: neighboring frames are really 40, 40 and 20 ms apart, not an even 33 ms.
4. A 30 fps main camera with 60 fps small views: the main view always moves 2 steps, but it may switch 1 frame early or
   late, so it doesn't line up with the small views. That is why each view has its own times.
5. The three cameras are connected separately: some run at 50 Hz and some at 60 Hz. Now and then only one of them stops
   for 1 frame and catches up, or stops for half a second.
6. The stream itself keeps freezing: all three views stop for several frames, and then the missing frames follow one by
   one. Time does pass here, so this can't be subtracted like a splice. There is no telling how late each frame is, so
   such a video isn't good enough to analyze (suitable.py).

At 60 fps, one frame off means 17 cm for a ball flying at 10 m/s, so the time from each new frame to the next has to be
worked out step by step.

There are four kinds of evidence: the balls in the air (how far they should move at their earlier speed), how much the
image changed, the fixed cadence of the camera, and that time can't drift away from the video. They are added into one
score, and dynamic programming finds the most plausible steps for the whole match. Views that update every frame usually
freeze together, so they are solved together first. Each view is then corrected with its own balls: their tracks are
smooth, so if all the balls in one frame are ahead or behind, the time of that frame is wrong.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.linalg import solveh_banded
from scipy.ndimage import maximum_filter, percentile_filter
from scipy.stats import poisson

from . import track2d
from ._jit import njit
from .camera import VIEW_RECTS, VIEWS
from .sight import NOTHING

_STALE = 0.2
_SWING = 0.7                     # usual jump in log change if only every 2nd frame is new; real videos have 0.1 or 1.8+
_BLUR = 0.35
_SURGE = 1.4                     # a change this big means the whole image was sent again; can't tell if it is new
_TWICE = 1.5                     # penalty for two new frames in a row where normally every 2nd one is new
_STUCK, _STILL_STUCK = 2.0, 0.3  # penalty when a new frame is due but missing, and for each further missing one
_MAX_STEPS = 4                   # a step is 0 to 4 source frames; after a long stop, one of 5 values around its length
_LAG_UNIT = 0.2                  # grid for the lag (1/60 s); a 50 Hz step is 1.2, which must be a multiple
_LAG_RANGE = 5.0
_FREE_LAG = 1.5                  # video and real time may differ this much without a penalty
_UNEVEN = 1.0                    # added for views that update every 2nd frame, which may switch 1 frame early or late
_OFF_BEAT = 4.0
_LEASH = 20.0                    # in _watch, penalty for drifting from the planned path; votes often reach hundreds
_SETTLE = 0.1
# Fixed cadences: (camera rate, frames between new ones) -> (steps at each beat, index of the next beat).
_CADENCE = {
    (50, 1): ((1, 1, 1, 1, 1, 0), (1, 2, 3, 4, 5, 0)),
    (50, 2): ((2, 2, 1), (1, 2, 0)),
}
_NO_CADENCE = (-1,), (0,)        # no fixed cadence: no step is ever -1, so every step costs the same
_CROWDED = 6.0                   # another ball within this many ball radii counts as crowding
_VOTE_SIGMA = {"main": 1.2, "left": 2.5, "right": 2.5}      # error of a predicted position (px)
_CLEAR_MOTION = 3.0              # a ball votes only if one step moves it this many sigma; slower ones can't tell
_LONE_INSERT = 20.0
_PARTS = 4.0, 6.0                # the video is joined from pieces of these lengths in turn (s)
_SPLICE = 3                      # extra frames at each splice
_MOTIONLESS = 0.1                # nothing moves if all three views change less than this share of the usual amount
_LONG = 2                        # a gap longer than this many usual ones is a stall or a splice
_OFTEN = 2
_CUT, _ABRUPT = 0.22, 1.5        # share of each view that changes at a cut; how many times as much as frames nearby
_BESIDE = np.arange(-5, 6) != 0
_PIECE = 16                      # a track is cut into pieces of up to this many points, one polynomial each
_FEWEST, _CUBIC = 7, 9           # fewest points in a piece; cubic from this many on, quadratic below
_MOVED = 25.0                    # px a piece must cover; a ball that doesn't move can't tell the time
_LOOSE = 3.0                     # how far a time may drift from its first value if no ball pins it down (1/60 s)
_ROUGHNESS = 0.1
_SURPRISE = 12.0                 # largest penalty for one step, so a few badly measured balls can't decide everything


@dataclass(frozen=True)
class ViewDetections:
    """All detections of one view, sorted by frame."""

    frame: np.ndarray
    xy: np.ndarray
    radius: np.ndarray


@dataclass(frozen=True)
class TimeBase:
    time: np.ndarray             # (frame, view): when the image shown was really captured (1/60 s)
    fresh: np.ndarray            # (frame, view): whether the image is new; if not, its detections can't be used
    # Frames where all three views start moving again after stopping together, not counting splices. If there
    # are many, the stream kept freezing and the times can't be trusted.
    stalls: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=int))


@njit(cache=True)
def _vote(slots, xy, trust, begin, end, now, base, step, sigma, votes):
    """Predict the ball of every track in the next frame, and see after how many steps there really is one there.

    votes[n] is the score for base + n steps, 0 if no ball is near the prediction. trust is how much each ball's vote
    counts.
    """
    for slot in range(len(slots.name)):
        count = slots.count[slot]
        if slots.name[slot] < 0 or count < 5 or slots.missed[slot] > 0:
            continue
        times, points, pull = slots.times[slot], slots.points[slot], track2d._PULL * slots.size[slot]
        x0, y0 = track2d._predict(times, points, count, now, pull)
        x1, y1 = track2d._predict(times, points, count, now + 1.0, pull)
        if (x1 - x0) ** 2 + (y1 - y0) ** 2 < (_CLEAR_MOTION * sigma / step) ** 2:
            continue
        for n in range(len(votes)):
            x, y = track2d._predict(times, points, count, now + (base + n) * step, pull)
            distance, found = track2d._nearest(xy, begin, end, x, y)
            if found >= 0:
                votes[n] += trust[found] * np.log(1 + 20 * np.exp(-0.5 * (distance / sigma) ** 2))


@njit(cache=True)
def _room(starts, xy, radius):
    """How much each ball's vote counts: 1 with nothing around it, much less for every ball nearby.

    When a robot drives into the pile of balls in the middle of the field, hundreds are knocked away at once and slow
    down as they hit each other, which looks like time slowing down. There are far more of them than balls in flight, so
    without this they would win the vote.
    """
    trust = np.empty(len(xy))
    for k in range(len(starts) - 1):
        order = starts[k] + np.argsort(xy[starts[k]:starts[k + 1], 0])
        near = np.zeros(len(order))
        for a in range(len(order)):
            for b in range(a + 1, len(order)):
                i, j = order[a], order[b]
                reach = _CROWDED * max(radius[i], radius[j])
                dx, dy = xy[j, 0] - xy[i, 0], xy[j, 1] - xy[i, 1]
                if dx > reach:
                    break
                if dx * dx + dy * dy < reach * reach:
                    near[a] += 1
                    near[b] += 1
        trust[order] = 1 / (1 + near) ** 2
    return trust


@njit(cache=True)
def _watch(slots, starts, points, radii, trust, limits, reward, base, path, step):
    """Track the balls of several views together while deciding each step, and return the votes for every step.

    Step k uses the times already decided, so one wrong step doesn't wipe out all the later votes. Times not reached yet
    are estimated from path, and the result must not drift away from it: if several steps in a row are counted at half
    their length, the balls seem twice as fast, the next predictions still match and the votes look normal, but the time
    is completely wrong. A constant offset is fine, because path itself may have missed a few inserted frames.
    """
    count, choices = reward.shape
    planned = usual = 0.0
    votes = np.zeros((count, choices))
    labels = [np.full(len(p), -1) for p in points]
    moments = np.zeros(count + 1)
    chosen = 1
    for k in range(count + 1):
        now = moments[k]
        for ahead in range(k, min(k + 4, count)):
            moments[ahead + 1] = moments[ahead] + max(path[ahead] * step, 1e-3)
        for v in range(len(slots)):
            if chosen == 0:                     # same image again: two points at the same time have no speed
                break
            max_speed, gate, max_gap, _ = limits[v]
            track2d._advance(slots[v], labels[v], points[v], radii[v], starts[v][k], starts[v][k + 1], now, gate, max_gap, NOTHING)
            if k + 3 <= count and moments[k + 3] - now <= track2d._SEED_SPAN:
                track2d._begin(slots[v], labels[v], points[v], radii[v], starts[v], moments, k, max_speed, gate, 0, NOTHING)
        if k == count:
            break
        for v in range(len(slots)):
            _vote(slots[v], points[v], trust[v], starts[v][k + 1], starts[v][k + 2], now, base[k], step, limits[v][3], votes[k])
        score = votes[k] + reward[k]
        score[path[k] - base[k]] += _OFF_BEAT
        planned += path[k] * step
        for n in range(choices):
            score[n] -= 0.5 * _LEASH * max(0.0, abs(now + (base[k] + n) * step - planned - usual) - _FREE_LAG) ** 2
        chosen = base[k] + np.argmax(score)
        moments[k + 1] = now + chosen * step
        usual += _SETTLE * (moments[k + 1] - planned - usual)
    return votes


@njit(cache=True)
def _best_path(due, inserted, reward, base, cadence, following, first, step, unit, half, free):
    """Find the most plausible steps for the whole match: (source frames moved at each step, total score).

    This is dynamic programming over two states: how far the video is ahead of real time (no penalty up to free, then a
    growing one), and the position in the fixed cadence.

    - reward[k, n]: score for moving base[k] + n frames at step k.
    - due[k]: how far step k should move at the speed the video plays.
    - inserted[k]: frames suspected to be inserted before step k, already taken off due. Taking off one fewer costs a
      little; taking off one that isn't suspected costs a lot.
    - first: beat of the first step, -1 for any. Leaving the cadence costs something, and it can start again at any
      beat.
    """
    count, choices = reward.shape
    lags, beats = 2 * half + 1, len(cadence)
    score = np.full((lags, beats), -np.inf)
    score[half, max(first, 0):first + 1 if first >= 0 else beats] = 0.0
    back = np.full((count, lags, beats, 3), -1, dtype=np.int16)
    for k in range(count):
        fresh = np.full((lags, beats), -np.inf)
        for lag in range(lags):
            for beat in range(beats):
                if score[lag, beat] == -np.inf:
                    continue
                for kept in range(-1, inserted[k] + 1):
                    cost = kept if kept >= 0 else _LONE_INSERT
                    for n in range(choices):
                        target = lag + int(np.round((due[k] + kept - (base[k] + n) * step) / unit))
                        if not 0 <= target < lags:
                            continue
                        excess = max(0.0, abs(target - half) * unit - free)
                        value = score[lag, beat] + reward[k, n] - cost - 0.5 * excess * excess
                        for after in range(beats):
                            on_beat = base[k] + n == cadence[beat] and after == following[beat]
                            total = value if on_beat else value - _OFF_BEAT
                            if total > fresh[target, after]:
                                fresh[target, after] = total
                                back[k, target, after] = lag, beat, n
        score = fresh
    best = np.argmax(score)
    lag, beat = best // beats, best % beats
    total = score[lag, beat]
    path = np.zeros(count, np.int64)
    for k in range(count - 1, -1, -1):
        lag, beat, path[k] = back[k, lag, beat]
    return path + base, total


def updated(changes: np.ndarray) -> np.ndarray:
    """Whether each frame of a view is new.

    A view that updates every frame is easy: a repeated frame hardly changes. A 30 fps view shows every frame twice, and
    after compression the repeat often still changes by 20 or 30 percent of the usual amount, too much to tell from the
    amount alone. But large and small changes take turns, and that rhythm gives it away.
    """
    if len(changes) < 2:                        # nothing before it to compare with
        return np.ones(len(changes), dtype=bool)
    level = np.log(np.maximum(changes, 5.0))
    if np.median(np.abs(np.diff(level))) < _SWING:
        return changes >= _STALE * _usual_change(changes)
    low, high = (percentile_filter(level, share, 61) for share in (25, 75))
    calm = high - low < _SWING                              # nothing is new here, or everything is
    low, high = (np.where(calm, np.percentile(level, share), local) for share, local in ((25, low), (75, high)))
    return _take_turns((level - low) / np.maximum(high - low, _SWING))


@njit(cache=True)
def _take_turns(change):
    """Find the most plausible sequence of new and repeated frames when they normally take turns.

    change is near 0 for a repeat and near 1 for a new frame; only now and then does one come twice in a row. The three
    states are new, first repeat after a new one, and still nothing new (stuck).
    """
    count = len(change)
    cost = np.array([[_TWICE, 0.0, 99.0], [0.0, 99.0, _STUCK], [0.0, 99.0, _STILL_STUCK]])     # from row to column
    back = np.zeros((count, 3), np.int64)
    score = np.zeros(3)
    for k in range(count):
        fresh = np.empty(3)
        for state in range(3):
            before = score - cost[:, state]
            back[k, state] = np.argmax(before)
            fresh[state] = before.max()
            if change[k] < _SURGE:
                away = min(change[k], 1.0) - 1 if state == 0 else max(change[k], 0.0)
                fresh[state] -= 0.5 * min((away / _BLUR) ** 2, 9.0)
        score = fresh
    result = np.empty(count, np.bool_)
    state = int(np.argmax(score))
    for k in range(count - 1, -1, -1):
        result[k] = state == 0
        state = back[k, state]
    return result


def _usual_change(changes: np.ndarray) -> np.ndarray:
    """How much a new frame usually changes, from the 15 frames on either side of each frame of a view."""
    return np.maximum(percentile_filter(changes, 75, 31), 50.0)


def _relative_change(changes: np.ndarray) -> np.ndarray:
    return changes / np.stack([_usual_change(changes[:, v]) for v in range(changes.shape[1])], axis=1)


def _splices(relative: np.ndarray) -> np.ndarray | None:
    """Number of the first new frame after each splice, or None if no pattern of splices is found.

    Of the 3 extra frames at a splice, the first is recompressed and the other two don't change at all in any view. In
    ordinary stalls, two frames in a row are rarely completely still. A single splice can be missed or mistaken, but
    they come at fixed intervals, so together they are clear.
    """
    count, most = len(relative), relative.max(axis=1)
    still = most < _MOTIONLESS
    found = _pattern(2 + np.flatnonzero(still[:-2] & still[1:-1] & ~still[2:]), count)
    if found is None:
        return None
    rate, first = found
    early, period = _spacing(rate)
    turns = np.arange(-count // 600 - 1, count // 600 + 2)
    expected = np.sort(np.concatenate([first + turns * period + offset for offset in (0, early)]))
    expected = expected[(expected > _SPLICE + 2) & (expected < count - 3)]
    # The real place may be a frame or two off, so look nearby for two still frames followed by one that moves.
    nearby = np.round(expected).astype(np.int64)[:, None] + np.arange(-2, 3)
    wrong = np.minimum(most[nearby - 1], 1) + np.minimum(most[nearby - 2], 1) + (most[nearby] < _MOTIONLESS)
    return nearby[np.arange(len(nearby)), np.argmin(wrong + 0.2 * np.abs(nearby - expected[:, None]), axis=1)]


def _spacing(rate: float) -> tuple[float, float]:
    """Frames from the first splice of a round to the second, and to the first of the next round, at rate fps."""
    return _PARTS[0] * rate + _SPLICE, sum(_PARTS) * rate + 2 * _SPLICE


def _pattern(seen: np.ndarray, count: int) -> tuple[float, float] | None:
    """Fit the splice pattern to the places that look like splices (seen): (fps, first splice of one round), or None.

    count is the number of frames in the video.
    """
    most, rate, first = 0, 0.0, 0.0
    for each in np.arange(59.0, 60.4, min(0.02, 60 / count)):
        early, period = _spacing(each)
        phase = np.sort(seen % period)
        laps = np.concatenate([phase - period, phase, phase + period])
        starts = np.stack([seen, seen - early], axis=1).ravel()     # each as the first or the second of a round
        low = np.stack([starts % period, (starts + early) % period]) - 1.5
        hits = (np.searchsorted(laps, low + 3) - np.searchsorted(laps, low)).sum(axis=0)
        if hits.max(initial=0) > most:
            most, rate, first = hits.max(), each, starts[np.argmax(hits)]
    # With many stalls, a few of them fit any pattern by accident. Work out the probability of this many
    # accidental fits (similar rates give nearly the same result, so each start counts for about 10).
    chance = 2 * 3 / _spacing(60)[1]
    if most < 3 or 20 * len(seen) * poisson.sf(most - 1, len(seen) * chance) > 0.01:
        return None
    early, period = _spacing(rate)
    turn, past = np.divmod(seen - first + 1.5, period)
    second = np.abs(past - early - 1.5) < 1.5
    hits = (past < 3) | second
    turn, second, seen = turn[hits], second[hits], seen[hits]
    seconds = turn * sum(_PARTS) + second * _PARTS[0]
    rate, first = np.polyfit(seconds, seen - _SPLICE * (2 * turn + second), 1)
    return rate, first


def _video_clock(relative: np.ndarray, fresh: np.ndarray, usual: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The time of each frame at the speed the video plays, and how many doubtful frames were taken off so far.

    Extra frames at splices are also cleared in fresh.
    """
    count = len(fresh)
    inserted = np.zeros(count, dtype=np.int64)
    places = _splices(relative)
    if places is not None:
        repeated = (places[:, None] - np.arange(1, _SPLICE + 1)).ravel()
        inserted[repeated] = 1
        fresh[repeated] = False
        return np.arange(count) - np.cumsum(inserted), np.zeros_like(inserted)
    # No pattern: treat the extra frames of long stops as inserted for now. If there are far more stops than
    # there should be splices, the stream itself froze and caught up, so time kept running.
    shown = np.flatnonzero(fresh.any(axis=1))
    gap = np.diff(shown)
    stalled = gap > _LONG * usual.min()
    if stalled.sum() <= _OFTEN * (count / _spacing(60)[1] * len(_PARTS) + 1):
        inserted[shown[1:]] = np.where(stalled, gap - usual.min(), 0)
    return np.arange(count) - np.cumsum(inserted), np.cumsum(inserted)


def _change_reward(change: np.ndarray, advance: np.ndarray, usual_gap: int) -> np.ndarray:
    """Score each step by how much the image changed, which grows with about the 0.65 power of the time passed.

    advance[k, n] is the time that choice n takes at step k.
    """
    expected = np.maximum(advance / usual_gap, 0.05) ** 0.65
    error = np.log(np.maximum(change, 0.02))[:, None] - np.log(expected)
    return np.maximum(-0.5 * (error / 0.25) ** 2, -4.0)


def estimate(changes: np.ndarray, detections: dict[str, ViewDetections]) -> TimeBase:
    """Work out when each view really captured every frame.

    changes[f, v] is how many pixels of view v changed from the previous frame to frame f.
    """
    changes = np.asarray(changes, dtype=float)
    relative = _relative_change(changes)
    fresh = np.stack([updated(changes[:, v]) for v in range(len(VIEWS))], axis=1)
    fresh[0] = True
    usual = np.array([_usual_gap(fresh[:, v]) for v in range(len(VIEWS))])
    clock, doubtful = _video_clock(relative, fresh, usual)
    shown = np.flatnonzero(fresh.any(axis=1))
    stalls = shown[1:][np.diff(clock[shown]) > _LONG * usual.min()]
    time = np.repeat(clock[:, None].astype(float), len(VIEWS), axis=1)
    rates = np.full(len(VIEWS), 60)
    if (every := usual == 1).any():
        together, rates[every] = _pace(relative, fresh, every, clock, doubtful, detections)
        time[:, every | (fresh.sum(axis=0) < 2)] = together[:, None]        # views without any updates follow along
    for v in range(len(VIEWS)):
        time[:, v] = _own_pace(relative, fresh, v, usual[v], time[:, v], rates[v], detections)
    return TimeBase(time, fresh, stalls)


def stops(changes: np.ndarray) -> int:
    """How often all three views stop together in a short clip.

    Splices stop them too, so as many as the clip could contain are subtracted. changes is the same as in estimate.
    """
    fresh = np.stack([updated(changes[:, v]) for v in range(len(VIEWS))], axis=1)
    usual = min(_usual_gap(fresh[:, v]) for v in range(len(VIEWS)))
    long = np.count_nonzero(np.diff(np.flatnonzero(fresh.any(axis=1))) > _LONG * usual)
    return max(long - int(np.ceil(len(changes) / _spacing(60)[0])), 0)


def cuts(changes: np.ndarray) -> np.ndarray:
    """Frames where the whole picture is replaced, usually because part of the video was cut out before them.

    A large part of all three views changes at once, and only in that frame. A fade changes many frames in a row, and
    the full recompression every 5 seconds also changes all three, but not as much. changes is the same as in estimate.
    """
    share = changes / [w * h / 4 for _, _, w, h in VIEW_RECTS.values()]      # one pixel in four is compared
    together = share.mean(axis=1)
    return np.flatnonzero((share.min(axis=1) > _CUT) & (together > _ABRUPT * maximum_filter(together, footprint=_BESIDE)))


def _usual_gap(fresh: np.ndarray) -> int:
    """1 if the view usually updates every frame, 2 if only every second one."""
    gap = np.diff(np.flatnonzero(fresh))
    return 1 if len(gap) and np.median(gap) == 1 else 2


@dataclass(frozen=True)
class _Balls:
    """Balls seen in the new frames of one view."""

    view: str
    picture: np.ndarray          # index of the new frame each ball is on
    starts: np.ndarray           # index of the first ball on each new frame
    xy: np.ndarray
    radius: np.ndarray
    trust: np.ndarray

    @classmethod
    def of(cls, seen: ViewDetections, fresh: np.ndarray, order: np.ndarray, pictures: int, view: str) -> _Balls:
        """order[f] is the index of frame f among the new frames."""
        keep = fresh[seen.frame]
        picture, xy = order[seen.frame[keep]], np.ascontiguousarray(seen.xy[keep], dtype=float)
        radius = np.maximum(np.asarray(seen.radius[keep], dtype=float), 1e-3)
        starts = np.searchsorted(picture, np.arange(pictures + 1))
        return cls(view, picture, starts, xy, radius, _room(starts, xy, radius))

    @property
    def params(self) -> track2d.TrackParams:
        return track2d.DEFAULTS[self.view]

    @property
    def limits(self) -> tuple[float, float, float, float]:
        return self.params.max_speed, self.params.gate, float(self.params.max_gap), _VOTE_SIGMA[self.view]


class _Pictures:
    """The new frames of several views, and the balls on them."""

    def __init__(self, relative: np.ndarray, fresh: np.ndarray, chosen: np.ndarray, detections: dict[str, ViewDetections]):
        self.new = fresh[:, chosen].any(axis=1)
        self.shown = np.flatnonzero(self.new)
        change = np.median(relative[np.ix_(self.shown[1:], chosen)], axis=1)
        self.change = change / np.maximum(percentile_filter(change, 60, 61), 1e-6) if len(change) else change
        order = np.full(len(relative), -1)
        order[self.shown] = np.arange(len(self.shown))
        self.balls = [_Balls.of(detections[VIEWS[v]], fresh[:, v], order, len(self.shown), VIEWS[v]) for v in np.flatnonzero(chosen)]

    def due(self, clock: np.ndarray) -> np.ndarray:
        """How far each step should move according to clock."""
        return np.diff(np.round(clock[self.shown] / _LAG_UNIT)) * _LAG_UNIT

    def votes(self, reward: np.ndarray, base: np.ndarray, path: np.ndarray, step: float) -> np.ndarray:
        """Track all the balls and see which steps they support: votes as (step, choice)."""
        starts, points, radii, trust, limits = zip(*((b.starts, b.xy, b.radius, b.trust, b.limits) for b in self.balls))
        return _watch(tuple(track2d.new_slots() for _ in starts), starts, points, radii, trust, limits, reward, base, path, step)

    def spread(self, moment: np.ndarray) -> np.ndarray:
        """Time of the image shown in every video frame; a repeat has the time of the frame before."""
        return moment[np.maximum(np.cumsum(self.new) - 1, 0)]


@dataclass(frozen=True)
class _Beat:
    """A possible rhythm of new frames."""

    rate: int                    # camera rate in Hz (60 or 50)
    usual_gap: int               # video frames from one new frame to the next (1 or 2)
    due: np.ndarray              # how far each step should move at video speed, or by the steps found for all views
    inserted: np.ndarray
    base: np.ndarray             # source frames in the smallest of the 5 choices at each step
    habit: np.ndarray            # (step, choice): bonus for the usual step
    cadence: tuple

    @classmethod
    def of(cls, rate: int, usual_gap: int, due: np.ndarray, inserted: np.ndarray, shared: int) -> _Beat:
        """Set up the rhythm for one camera rate.

        A 60 Hz camera follows due. If it updates only every second frame it can only move an even number of steps; an
        odd due just means the frame was shown 1 frame early or late.

        A 50 Hz camera follows its own fixed cadence, unless all views together (shared) are also at 50 Hz: then due
        already is that cadence.
        """
        steps = np.round(due * rate / 60).astype(np.int64)
        base = np.maximum(steps - _MAX_STEPS + 1, 0)
        if rate != 60 and rate != shared:
            return cls(rate, usual_gap, due, inserted, base, np.zeros((len(due), _MAX_STEPS + 1)), _CADENCE[rate, usual_gap])
        choices = base[:, None] + np.arange(_MAX_STEPS + 1)
        usually = choices == steps[:, None]
        if rate == 60 and usual_gap == 2:
            usually = (choices % 2 == 0) & (np.abs(choices - due[:, None]) < 1.01)
        return cls(rate, usual_gap, due, inserted, base, np.where(usually, _OFF_BEAT, 0.0), _NO_CADENCE)

    @property
    def step(self) -> float:
        return 60 / self.rate

    @property
    def advance(self) -> np.ndarray:
        """(step, choice): how long it takes, in 1/60 s."""
        return (self.base[:, None] + np.arange(_MAX_STEPS + 1)) * self.step

    def path(self, reward: np.ndarray, first: int = -1) -> tuple[np.ndarray, float]:
        """The most plausible steps and their total score; first is the beat of the first step, -1 if unknown."""
        return _best_path(self.due, self.inserted, reward + self.habit, self.base, *(np.array(part) for part in self.cadence), first,
                          self.step, _LAG_UNIT, round(_LAG_RANGE / _LAG_UNIT), _FREE_LAG + _UNEVEN * (self.usual_gap - 1))

    def walk(self, start: float, path: np.ndarray) -> np.ndarray:
        """Time of every new frame if the first one is at start and the steps follow path."""
        return start + np.concatenate([[0.0], np.cumsum(path * self.step)])

    def listen(self, pictures: _Pictures) -> tuple[np.ndarray, np.ndarray, float]:
        """Let the balls vote on the steps: (size of each step, scores of each step, total score).

        For a cadence like 2, 2, 1 the starting beat has to be known. With a wrong guess the tracks break, and then no
        ball is left to vote for a correction. So the balls are tracked once from every starting beat; only the right
        one gets many votes, and that stands out in the sum.
        """
        change = _change_reward(pictures.change, self.advance, self.usual_gap)
        path, _ = self.path(change)
        if len(set(self.cadence[0])) > 1 and self.usual_gap > 1:
            starts = [self.path(np.zeros_like(change), first)[0] for first in range(len(self.cadence[0]))]
            path, _ = self.path(change + sum(pictures.votes(change, self.base, start, self.step) for start in starts))
        reward = change + pictures.votes(change, self.base, path, self.step)
        path, score = self.path(reward)
        return path, reward, score


def _listen(pictures: _Pictures, due: np.ndarray, inserted: np.ndarray, usual_gap: int,
            shared: int) -> tuple[_Beat, np.ndarray, np.ndarray]:
    """The most plausible rhythm: (rhythm, size of each step, scores of each step)."""
    best = None
    for rate in (60,) if pictures.new.mean() > 0.9 else (60, 50):   # 50 Hz at 60 fps repeats at least 1 frame in 6
        beat = _Beat.of(rate, usual_gap, due, inserted, shared)
        path, reward, score = beat.listen(pictures)
        if best is None or score > best[0]:
            best = score, beat, path, reward
    return best[1:]


def _pace(relative: np.ndarray, fresh: np.ndarray, chosen: np.ndarray, clock: np.ndarray, doubtful: np.ndarray,
          detections: dict[str, ViewDetections]) -> tuple[np.ndarray, int]:
    """Solve the views that update every frame (chosen) together: capture time of each frame, and camera rate.

    clock is the time of each frame at the speed the video plays. doubtful counts the frames taken off clock so far
    without being sure.
    """
    pictures = _Pictures(relative, fresh, chosen, detections)
    if len(pictures.shown) < 2:
        return clock.astype(float), 60
    beat, path, _ = _listen(pictures, pictures.due(clock), np.diff(doubtful[pictures.shown]), 1, 60)
    return pictures.spread(beat.walk(clock[pictures.shown[0]], path)), beat.rate


def _own_pace(relative: np.ndarray, fresh: np.ndarray, view: int, usual_gap: int, clock: np.ndarray, shared: int,
              detections: dict[str, ViewDetections]) -> np.ndarray:
    """Times of one view from its own rhythm.

    clock is the time found together with the other views (or the video clock), and shared is the camera rate found
    there. The steps are first decided while tracking, so tracks don't break when the view freezes. They are then
    corrected by how smooth the whole tracks are, which is much more accurate than predicting step by step. Frames that
    seem new but where the balls didn't move are cleared in fresh.
    """
    pictures = _Pictures(relative, fresh, np.arange(len(VIEWS)) == view, detections)
    if len(pictures.shown) < 2:
        return clock
    beat, path, reward = _listen(pictures, pictures.due(clock), np.zeros(len(pictures.shown) - 1, np.int64), usual_gap, shared)
    for _ in range(2):                                              # the tracks are linked again with the new times
        measured, sigma = _measured_steps(beat.walk(0.0, path), pictures.balls[0])
        miss = (beat.advance - measured[:, None]) / sigma[:, None]
        path, _ = beat.path(reward + np.maximum(-0.5 * miss**2, -_SURPRISE))
    fresh[pictures.shown[1:][path == 0], view] = False
    return pictures.spread(beat.walk(clock[pictures.shown[0]], path))


def _measured_steps(moment: np.ndarray, balls: _Balls) -> tuple[np.ndarray, np.ndarray]:
    """Time between neighboring frames and its error, measured from how smooth the tracks are.

    No rhythm is assumed. Each short piece of a track is described by one polynomial, and the times of all frames are
    solved together by least squares. A slow overall speedup or slowdown can't be seen this way, so it stays as it was.
    """
    pieces, picture, xy = [], balls.picture, balls.xy
    for track in track2d.build(moment[picture], xy, balls.radius, balls.params):
        if len(track) >= _FEWEST:
            pieces += np.array_split(track.index, -(-len(track) // _PIECE))
    pieces = [piece for piece in pieces if len(piece) >= _FEWEST and np.linalg.norm(np.ptp(xy[piece], axis=0)) >= _MOVED]
    count = len(moment)
    if not pieces:
        return np.diff(moment), np.full(count - 1, _LOOSE)
    index = np.concatenate(pieces)
    starts = np.concatenate([[0], np.cumsum([len(piece) for piece in pieces])])
    width = 1 + max(picture[piece[-1]] - picture[piece[0]] for piece in pieces)
    solved = moment.copy()
    for _ in range(6):
        band, pull = _timing(starts, picture[index], xy[index], balls.trust[index], solved, width)
        band[0] += 1 / _LOOSE**2
        change = solveh_banded(band, pull + (moment - solved) / _LOOSE**2, lower=True)
        solved += np.clip(change, -1.5, 1.5)
        if np.abs(change).max() < 0.02:
            break
    return np.diff(solved), np.hypot(_step_error(band), _ROUGHNESS)


@njit(cache=True)
def _timing(starts, picture, xy, trust, moment, width):
    """Equations for how much to shift the time of every frame, stored as the lower band of the matrix.

    A ball's position is a polynomial in time, so a time error d moves it by about speed * d. The polynomial
    coefficients are eliminated first.
    """
    band = np.zeros((width, len(moment)))
    pull = np.zeros(len(moment))
    for piece in range(len(starts) - 1):
        begin, end = starts[piece], starts[piece + 1]
        count = end - begin
        terms = 4 if count >= _CUBIC else 3
        when = np.empty(count)
        for i in range(count):
            when[i] = moment[picture[begin + i]]
        when = (when - when.mean()) / 10
        basis, slope = np.ones((count, terms)), np.zeros((count, terms))
        for n in range(1, terms):
            basis[:, n] = basis[:, n - 1] * when
            slope[:, n] = n * basis[:, n - 1] / 10
        points = xy[begin:end].copy()
        weight = trust[begin:end].copy()
        scale = 1.0
        for _ in range(3):                                          # wrong points stand out; make them count less
            weighted = basis * weight.reshape(-1, 1)
            inverse = np.linalg.inv(weighted.T @ basis)
            factors = inverse @ (weighted.T @ points)
            miss = points - basis @ factors
            size = np.sqrt(miss[:, 0] ** 2 + miss[:, 1] ** 2)
            scale = np.sqrt(0.5 + np.median(size) ** 2)
            weight = trust[begin:end] / np.maximum(1.0, size / (2 * scale))
        speed = slope @ factors
        weighted = basis * weight.reshape(-1, 1)
        hidden = weighted @ np.linalg.inv(weighted.T @ basis) @ weighted.T
        for i in range(count):
            a = picture[begin + i]
            pull[a] += weight[i] * (speed[i, 0] * miss[i, 0] + speed[i, 1] * miss[i, 1]) / scale**2
            for j in range(i + 1):
                share = (weight[i] if i == j else 0.0) - hidden[i, j]
                band[a - picture[begin + j], picture[begin + j]] += (
                    share * (speed[i, 0] * speed[j, 0] + speed[i, 1] * speed[j, 1]) / scale**2)
    return band, pull


def _step_error(band: np.ndarray) -> np.ndarray:
    """Error of the time between neighboring frames.

    The full inverse is too big, so it is computed in overlapping blocks; frames far apart don't affect each other.
    """
    width, count = band.shape
    margin, size = 2 * width, 300
    error = np.empty(count - 1)
    for first in range(0, count - 1, size):
        low, high = max(first - margin, 0), min(first + size + margin + 1, count)
        block = np.zeros((high - low, high - low))
        for offset in range(min(width, high - low)):
            i = np.arange(high - low - offset)
            block[i + offset, i] = block[i, i + offset] = band[offset, low + i]
        spread = np.linalg.inv(block)
        k = np.arange(first, min(first + size, count - 1)) - low
        error[k + low] = np.sqrt(spread[k, k] + spread[k + 1, k + 1] - 2 * spread[k, k + 1])
    return error
