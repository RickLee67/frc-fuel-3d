"""For balls that look like they dropped out of an exit, trace back where they were before, and check that they fall as
expected afterward.

Some balls did not come from inside the HUB, yet look exactly like it when first seen: a miss that bounced off the floor
and hit the front of the HUB before falling, a ball that rolled to the exit and got pushed, or one carried out from
behind the HUB by a robot. Tracing back tells them apart, because a ball that really came from inside was nowhere to be
seen before.

Three things are checked: following the ball backward and forward frame by frame in every view; whether another flight
arrived at the same spot just before; and whether balls were already sitting there. The tracing uses every detection in
the view, linked into a flight or not. Distances on screen are in ball radii, so near and far views can be compared.
"""
from __future__ import annotations

from collections.abc import Iterator
from itertools import pairwise
from typing import TYPE_CHECKING, NamedTuple

import numpy as np

from . import drops, field
from ._jit import njit
from .camera import VIEWS, Camera

if TYPE_CHECKING:
    from .exits import Candidates
    from .reconstruct import Reconstruction

# the times below all fall between two frames (a frame is 1/60 s), so rounding can't make the same case count
# one time and not the next
_AROUND = -0.03, 0.13             # the ball must be visible where it should be within this span around dropping out (s)
# follow backward and forward for at most this long, with gaps of at most this long (s)
_BACK, _ON = (0.605, 0.12), (0.42, 0.08)
# long gaps are only allowed after linking this many frames, once its motion is known; until then, at
# most this long (s)
_LINKED, _SOON = 3, 0.075
_LATER = 0.102, 0.202, 0.302      # moments afterward when its distance from the expected spot is checked (s)
# the last stretch of the backward trace used to check for a single parabola, to join it with what
# comes after, and to get the speed before contact (s)
_ARC, _LATELY, _JUST = 0.305, 0.255, 0.105
_FALLING = 0.31                   # check that it speeds up downward as expected within this long after dropping out (s)
_REACH, _BLUR = 1.5, 2.0          # within this many radii plus this many pixels of the expected spot, it is the ball
_FEW = 2                          # views that saw it in fewer frames than this don't count
# only a flight still visible this long before the drop, and first seen this much earlier than it (s), can be
# its earlier part
_CAME, _SOONER = 0.22, 0.06
_CLOSE, _TOGETHER = 0.22, 0.08    # how far away (m) and how far off in time (s) that flight ended, both std dev
# get its speed at that moment from this last stretch (s); if still visible this long after the drop
# (s), it was only passing by
_MOVING, _PASSED = 0.05, 0.058
_INSIDE = -0.55                   # above this on the first HUB axis, it came from inside the HUB (m)
_WAITED = -0.42, -0.142, -0.025   # two spans before the drop: earlier, and just before (s)
# within this many radii of the exit, a ball counts as being right there, and as part of a pile nearby
_THERE, _PILE = 1.6, 6.0
_SMALLEST = 2.5                   # assume a ball is at least this many pixels in radius on screen


class _Seen(NamedTuple):
    """What each entry looks like in each view, all (entries, views). Distances are in ball radii; -1 means it can't be
    told.
    """

    frames: np.ndarray            # frames that saw it just as it dropped out
    back: np.ndarray              # how long it was followed backward (s)
    away: np.ndarray              # how far from the exit the far end of the trace is
    below: np.ndarray             # how much lower than the exit that end is on screen
    links: np.ndarray             # frames linked going backward, including the one where it dropped out
    bent: np.ndarray              # how far the backward trace is from a single parabola
    gap: np.ndarray               # the longest gap going backward (s)
    joined: np.ndarray            # frames in the two parts joined together
    through: np.ndarray           # how far the joined parts are from the same parabola
    turn: np.ndarray              # change of speed between the two parts (per 1/60 s)
    crowd: np.ndarray             # share of the backward trace with another ball close by
    on: np.ndarray                # how long it was followed forward (s)
    soon: np.ndarray              # 0.1, 0.2 and 0.3 s later, its distance from where a real drop would be
    later: np.ndarray
    latest: np.ndarray
    odd: np.ndarray               # how many times off its downward acceleration is from what is expected


class _View(NamedTuple):
    """Every detection in one view, sorted by time."""

    index: int                    # its position in VIEWS
    time: np.ndarray
    xy: np.ndarray
    frame: np.ndarray
    begins: np.ndarray            # index of the first detection of each frame


def features(found: Reconstruction, some: Candidates) -> dict[str, np.ndarray]:
    """The features of each entry, all scaled to about 1."""
    place, speed = _begins(some)
    return {**_traced(_look(found, some, place, speed)), **_visitors(found, some, place), **_waiting(found, some, place, speed)}


def _traced(seen: _Seen) -> dict[str, np.ndarray]:
    """What the frame-by-frame trace looks like. Views that didn't see the ball don't count. If no view did, the number of
    views is -1 and everything else is 0.
    """
    there = seen.frames >= _FEW

    def least(values: np.ndarray) -> np.ndarray:
        return np.where(there.any(axis=1), np.where(there, values, np.inf).min(axis=1), 0)

    def most(values: np.ndarray) -> np.ndarray:
        return np.where(there, values, 0).max(axis=1)

    def usual(values: np.ndarray, high: float) -> np.ndarray:
        known = there & (values >= 0)
        return np.where(known, np.minimum(values, high), 0).sum(axis=1) / np.maximum(known.sum(axis=1), 1)
    away, back, below = np.minimum(seen.away, 12), np.clip(seen.back, 0, 0.6), np.clip(seen.below, -8, 12)
    small = 1 + np.where(there, seen.frames, -1)[:, 1:].argmax(axis=1)          # the small view that saw it better
    columns = {"all_back_distance": least(away) / 3, "all_back_time": least(back) / 0.2}
    for name, view, far in (("main_", np.zeros_like(small), 4.0), ("small_", small, 3.0)):
        each = np.arange(len(small)), view
        for title, values, scale in (("back_distance", away, far), ("back_time", back, 0.2), ("from_below", below, 4.0)):
            columns[f"{name}{title}"] = np.where(there[each], values[each], 0) / scale
    # both parts lie on one parabola: it just flew past the exit
    whole = there & (away > 2.5) & (back > 0.09) & (seen.joined >= 6) & (seen.through >= 0) & (seen.turn >= 0)
    past = np.where(whole, np.exp(-0.5 * (seen.through / 0.35) ** 2 - 0.5 * (seen.turn / 0.5) ** 2), 0)
    best = np.arange(len(past)), past.argmax(axis=1)
    slack = _arrived(seen, away=(1.0, 3.5), back=(0.05, 0.2), bent=(0.6, 0.2), gap=(0.09, 0.05), links=(4.5, 5.0))
    steep = _arrived(seen, away=(1.5, 3.0), back=(0.15, 0.3), bent=(0.55, 0.35), gap=(0.06, 0.045), links=(4.0, 6.0))
    return {**columns, "views": there.sum(axis=1) - 1.0, "passed_through": past.max(axis=1), "all_passed_through": least(past), "passed_through_uncrowded": past[best] * (1 - seen.crowd[best]),
            "same_speed": np.where(whole, 2 - np.minimum(seen.turn, 2), 0).max(axis=1),
            "one_parabola": np.where(whole, 1.5 - np.minimum(seen.through, 1.5), 0).max(axis=1),
            "appeared": (there & (away < 1.6) & (seen.frames >= 3)).sum(axis=1) / 2,
            "off_after_0.1": usual(seen.soon, 4), "off_after_0.2": usual(seen.later, 4) / 1.5, "off_after_0.3": usual(seen.latest, 4) / 2, "not_gravity": usual(seen.odd, 2),
            "on_time": np.clip(most(seen.on), 0, 0.45) / 0.2, "all_flew_in": least(slack), "any_flew_in": most(slack), "all_flew_in_strict": least(steep)}


def _arrived(seen: _Seen, away: tuple, back: tuple, bent: tuple, gap: tuple, links: tuple) -> np.ndarray:
    """Whether the backward trace clearly looks like a ball flying in from outside along a parabola. Each pair is (starts
    to look like it, looks exactly like it).
    """
    def ramp(values: np.ndarray, ends: tuple) -> np.ndarray:
        return np.clip((values - ends[0]) / (ends[1] - ends[0]), 0, 1)
    return ramp(seen.away, away) * ramp(seen.back, back) * np.where(seen.bent >= 0, ramp(seen.bent, bent), 0) * ramp(seen.gap, gap) * ramp(seen.links, links)


def _look(found: Reconstruction, some: Candidates, place: np.ndarray, speed: np.ndarray) -> _Seen:
    """Trace every entry in every view."""
    # entries found directly at an exit have LATE taken off in the list; add it back to get when they
    # really crossed the exit
    when = some.time + np.where(some.drop >= 0, drops.LATE, 0)
    each = np.zeros((len(when), len(VIEWS), len(_Seen._fields)))
    for view, i, (a, b), path in _nearby(found, some, place, speed, when, _AROUND):
        each[i, view.index] = _trace(view, a, b, path)
    return _Seen(*np.moveaxis(each, -1, 0))


def _nearby(found: Reconstruction, some: Candidates, place: np.ndarray, speed: np.ndarray, when: np.ndarray,
            edges: tuple[float, ...]) -> Iterator[tuple[_View, int, list[int], _Path]]:
    """For each view and entry: which detections fall within edges seconds of when, and how the ball should move. Skipped
    if there are no detections or no calibration then.
    """
    for index, name in enumerate(VIEWS):
        points = found.points.get(name)
        if points is None or not len(points):
            continue
        view = _View(index, found.seconds(name, points.time), points.xy, points.frame, _starts(points.frame))
        for i, ends in enumerate(np.searchsorted(view.time, when + np.array(edges)[:, None]).T.tolist()):
            if ends[0] == ends[-1]:
                continue
            period = found.calibration.at(name, int(points.frame[min(ends[-1], len(points) - 1)]))
            if period is not None:
                yield view, i, ends, _Path(period.camera, some.alliance[i], place[i], speed[i], float(when[i]))


def _visitors(found: Reconstruction, some: Candidates, place: np.ndarray) -> dict[str, np.ndarray]:
    """Whether another flight arrived at that spot just before the drop: hitting it, stopping there, or only passing by.
    Balls that came from inside the HUB don't count.
    """
    ran, stayed, passed, sooner = np.zeros((4, len(some.time)))
    row = {drop: i for i, drop in enumerate(some.drop.tolist()) if drop >= 0}
    own: dict[int, list[int]] = {}                      # flight index -> the entries that are really that flight
    for drop, k, count in some.fallen.uses.tolist():
        if count >= _FEW:
            own.setdefault(k, []).append(row[drop])
    for k, mine in own.items():                         # its own flight, but visible long before
        early = some.time[mine] - found.balls[k].start
        sooner[mine] = np.maximum(sooner[mine], np.where(early > 0.08, np.minimum(early, 0.6), 0))
    for alliance in field.ALLIANCES:
        here = np.flatnonzero(some.alliance == alliance)
        for k, ball in enumerate(found.balls):
            near = here[(some.time[here] < ball.end + _CAME) & (some.time[here] > ball.start + _SOONER)]
            if k in own:
                near = near[~np.isin(near, own[k])]
            if not len(near):
                continue
            then = np.minimum(ball.end, some.time[near] + 0.02)
            before, at = (field.to_hub(ball.flight.position(moment), alliance) for moment in (then - _MOVING, then))
            apart, late, moving = np.linalg.norm(at - place[near], axis=1), then - some.time[near], (at - before) / _MOVING
            close = np.where(before[:, 0] > _INSIDE, 0, np.exp(-0.5 * (apart / _CLOSE) ** 2 - 0.5 * (late / _TOGETHER) ** 2))
            passing = ball.end > some.time[near] + _PASSED
            toward = (moving[:, 0] > 0.2) | (moving[:, 2] > 0.5)                # heading for the HUB, or moving up
            for column, which in ((ran, ~passing & toward), (stayed, ~passing & ~toward), (passed, passing)):
                column[near[which]] = np.maximum(column[near[which]], close[which])
    return {"ran_into": ran, "stopped_there": stayed, "went_past": passed, "itself_earlier": sooner}


def _waiting(found: Reconstruction, some: Candidates, place: np.ndarray, speed: np.ndarray) -> dict[str, np.ndarray]:
    """How much of the time before the drop there was already a ball at that spot on screen, and how many were piled up
    nearby. Uses the view that shows it most clearly.
    """
    just, sooner, pile = np.zeros((3, len(some.time)))
    for view, i, (a, b, c), path in _nearby(found, some, place, speed, some.time, _WAITED):
        apart = np.linalg.norm(view.xy[a:c] - path.exit, axis=1) / path.radius
        frame, there = view.frame[a:c], apart < _THERE
        for column, part in ((sooner, slice(0, b - a)), (just, slice(b - a, None))):
            column[i] = max(column[i], len(np.unique(frame[part][there[part]])) / max(len(np.unique(frame[part])), 1))
        pile[i] = max(pile[i], (apart < _PILE).sum() / len(np.unique(frame)))
    return {"there_just_before": just, "there_earlier": sooner, "pile": np.log1p(pile)}


def _begins(some: Candidates) -> tuple[np.ndarray, np.ndarray]:
    """Position and velocity of each entry as it dropped out (HUB coordinates). Entries found directly at an exit use its
    lane and speed; the rest use the start of the flight.
    """
    place, speed = np.zeros((2, len(some.time), 3))
    fallen = some.drop >= 0
    drop, state = some.drop[fallen], some.begins.state[some.flight[~fallen]]
    place[fallen] = drops.FACE, 0, drops.HEIGHT
    place[fallen, 1] = drops.LANES[some.fallen.lane[drop]]
    speed[fallen] = some.fallen.velocity[drop]
    place[~fallen], speed[~fallen] = state[:, :3], state[:, 3:]
    return place, speed


class _Path(NamedTuple):
    """How a ball that really dropped out of the exit would move."""

    camera: Camera
    alliance: str
    place: np.ndarray
    speed: np.ndarray
    begin: float

    def at(self, time: np.ndarray) -> np.ndarray:
        """Where on screen it would be at these times. Before it drops out, assume it rolls out from inside at a steady
        speed.
        """
        late = (time - self.begin)[:, None]
        down = np.array([0, 0, 0.5 * drops.GRAVITY]) * np.maximum(late, 0) ** 2
        return self.camera.project(field.from_hub(self.place + self.speed * late - down, self.alliance))[0]

    @property
    def exit(self) -> np.ndarray:
        """Where the ball is on screen as it drops out."""
        return self.at(np.array([self.begin]))[0]

    @property
    def radius(self) -> float:
        """The ball's radius on screen as it drops out (px)."""
        ends = field.from_hub(self.place + np.outer([0, field.BALL_RADIUS], [0, 0, 1]), self.alliance)
        return max(float(np.linalg.norm(np.diff(self.camera.project(ends)[0], axis=0))), _SMALLEST)


def _trace(view: _View, a: int, b: int, path: _Path) -> _Seen:
    """Trace one entry in one view, so every column holds a single number. Detections a to b are the ones around the drop;
    if the ball can't be seen, everything is 0.
    """
    time, xy, radius, exit_ = view.time, view.xy, path.radius, path.exit
    apart = np.linalg.norm(xy[a:b] - path.at(time[a:b]), axis=1) / radius
    apart[apart >= _REACH + _BLUR / radius] = np.inf
    # the closest detection in each frame
    fits = [a + low + int(apart[low:high].argmin()) for low, high in pairwise(_starts(view.frame[a:b]).tolist())
            if np.isfinite(apart[low:high]).any()]
    if len(fits) < _FEW:
        return _Seen(*np.zeros(len(_Seen._fields)))
    first, *rest = fits
    here = int(np.searchsorted(view.begins, first, side="right")) - 1
    backward, beside, gap = _follow(time, xy, view.begins, here, first, -1, radius, *_BACK)
    before, trail = time[backward], (xy[backward] - exit_) / radius
    recent = (before >= before[0] - _ARC) & (np.arange(len(before)) > 0)
    bent = _misfit(before[recent] - before[0], trail[recent]) if recent.sum() >= 5 else -1.0
    # join the first frames after the drop with the backward trace
    after, falls = time[rest], (xy[rest] - exit_) / radius
    lately = before >= before[0] - _LATELY
    both, joined = np.concatenate([before[lately], after]), np.vstack([trail[lately], falls])
    through = _misfit(both - before[0], joined) if len(both) >= 6 and lately.sum() >= 3 else -1.0
    just, turn = before >= before[0] - _JUST, -1.0
    if just.sum() >= 3 and len(after) >= 2:
        came = _velocity(before[just] - before[0], trail[just])
        went = _velocity(np.append(before[0], after) - before[0], np.vstack([trail[:1], falls]))
        turn = float(np.linalg.norm(came - went)) / 60
    # follow forward and compare with where a real drop would be
    forward, _, _ = _follow(time, xy, view.begins, here, first, 1, radius, *_ON)
    then, goes = time[forward], xy[forward]
    expected = path.at(then)
    off = np.linalg.norm(goes - expected, axis=1) / radius
    # how far each frame is from those moments (s)
    late = [np.abs(then - (path.begin + wait)) for wait in _LATER]
    soon, later, latest = (off[one.argmin()] if one.min() < 0.03 else -1.0 for one in late)
    return _Seen(frames=len(fits), back=path.begin - before[-1], away=np.linalg.norm(trail[-1]), below=trail[-1, 1], links=len(before), bent=bent, gap=gap,
                 joined=len(both), through=through, turn=turn, crowd=(beside / radius < 3).mean() if len(beside) else 0.0,
                 on=then[-1] - path.begin, soon=soon, later=later, latest=latest, odd=_odd(then - path.begin, goes[:, 1], expected[:, 1]))


def _starts(frame: np.ndarray) -> np.ndarray:
    """Index of the first detection of each frame, plus the total at the end; each pair of neighbors spans one frame."""
    return np.append(np.flatnonzero(np.diff(frame, prepend=-1)), len(frame))


def _misfit(time: np.ndarray, place: np.ndarray) -> float:
    """Average distance from a single parabola."""
    table = np.vander(time, 3)
    return float(np.sqrt(((table @ np.linalg.lstsq(table, place, rcond=None)[0] - place) ** 2).sum(axis=1).mean()))


def _velocity(time: np.ndarray, place: np.ndarray) -> np.ndarray:
    """Average movement per second."""
    return np.linalg.lstsq(np.vander(time, 2), place, rcond=None)[0][0]


def _odd(late: np.ndarray, down: np.ndarray, expected: np.ndarray) -> float:
    """How many times off the downward acceleration is from that of a real drop; -1 if the trace is too short to tell.
    """
    early = late <= _FALLING
    if early.sum() < 6 or late[early][-1] - late[0] <= 0.12:
        return -1.0
    mine, real = (np.linalg.lstsq(np.vander(late[early], 3), values[early], rcond=None)[0][0] for values in (down, expected))
    return abs(float(np.clip(mine / real, -3, 4)) - 1) if abs(real) > 1e-6 else -1.0


@njit(cache=True)
def _follow(time, xy, frames, here, first, way, radius, most, gap):
    """From detection first (in frame here), link frame by frame backward (way is -1) or forward (1), taking the detection
    closest to the prediction each time.

    Returns the linked detections, how far the next closest detection was at each link (px), and the longest gap (s).
    """
    which, beside = [first], []
    x, y, dx, dy = xy[first, 0], xy[first, 1], 0.0, 0.0
    begin, last, longest, links = time[first], time[first], 0.0, 0
    k = here + way
    while 0 <= k < len(frames) - 1:
        a, b = frames[k], frames[k + 1]
        k += way
        wait = abs(time[a] - last)
        if abs(time[a] - begin) > most or wait > (gap if links >= _LINKED else _SOON):
            break
        steps = max(wait * 60, 1.0)
        nearest, best = np.inf, a
        for j in range(a, b):
            apart = np.hypot(xy[j, 0] - x - dx * steps, xy[j, 1] - y - dy * steps)
            if apart < nearest:
                nearest, best = apart, j
        # allow it to be farther from the prediction until its motion is known
        reach = 1.3 * steps if links < 2 else 0.9 + 0.35 * (steps - 1)
        if nearest > max(reach * radius, 2.0):
            continue
        other = np.inf
        for j in range(a, b):
            if j != best:
                other = min(other, np.hypot(xy[j, 0] - xy[best, 0], xy[j, 1] - xy[best, 1]))
        sx, sy = (xy[best, 0] - x) / steps, (xy[best, 1] - y) / steps
        dx, dy = (sx, sy) if links == 0 else (0.5 * (dx + sx), 0.5 * (dy + sy))
        x, y, last, longest, links = xy[best, 0], xy[best, 1], time[a], max(longest, wait), links + 1
        which.append(best)
        beside.append(other)
    return np.array(which), np.array(beside, dtype=np.float64), longest
