"""Where every robot is during the match, and which robot shot each volley.

Robots found in each of the three views are first linked into tracks on screen. Then each box is turned into a position
on the field: where would a robot have to stand to give this box? The cameras of the small views are only 0.6 m above
the floor, so they are accurate in direction but poor in distance. The main camera is mounted high and can tell the
distance. Used together, each makes up for the other.

Six things tell which tracks are the same robot:
- the number on the bumper
- whether the bumper is red or blue
- whether positions from different views agree at the same moment
- whether there was time to drive from one track to the next
- tracks in one view at the same time are different robots
- where the balls were shot from

There are only six robots, so each track, in time order, goes to one of the six teams or to "not a robot". Many such
assignments (hypotheses) are carried along side by side, and the probability of each team for each track is worked out
after the whole match. This is called multiple hypothesis tracking.

Finally, the boxes of each team go into one smooth path. While no view sees the robot, its position is estimated from
before and after, and marked as estimated.
"""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field, replace
from functools import cached_property
from itertools import pairwise

import numpy as np
from scipy.optimize import linear_sum_assignment

from ._jit import njit
from .calibrate import Calibration, Period
from .camera import VIEW_RECTS, Camera
from .field import FIELD_LENGTH, FIELD_WIDTH, HUB_HALF_WIDTH, HUB_X, behind_hub, trenches
from .robotnet import EVERY, Sightings, chances

Clock = Callable[[str, np.ndarray], np.ndarray]     # (view, frames) -> when they were really captured (s)

# Expected box of a robot at each spot
_RADIUS = 0.55                       # heading unknown, so a cylinder: average half-width of a turning square bumper (m)
_HEIGHTS = (0.40, 0.55, 0.72)        # heights (m): max .76 (R107), under .57 fits a TRENCH; see-through tops look lower
_GRID = 0.15
_AXES = tuple(np.arange(0.15 - edge / 2, edge / 2 - 0.15 + 1e-9, _GRID) for edge in (FIELD_LENGTH, FIELD_WIDTH))
_AROUND, _LEVELS = 24, 7             # points on the cylinder: directions, heights
_BARELY = 0.08                       # if less than this share of a robot would show, it counts as not visible
# How far off the left, top, right and bottom edges of a box are. Something in front of a robot can only make
# its box smaller, so an edge is often (_OFTEN) too far in, by any amount (on average _DEEP of the box width or
# height), and rarely too far out.
_PIXELS = 2.0
_PORTION = np.array([0.09, 0.10, 0.09, 0.06])        # error when not hidden, vs. box size; _HEIGHTS covers robot height
_OFTEN = np.array([0.25, 0.15, 0.25, 0.30])
_DEEP = np.array([0.35, 0.40, 0.35, 0.45])
# Fixed objects on the field
_FIXED = 0.45                        # a box this close (IoU) to where a TRENCH should be is the TRENCH
_SURE = 0.8                          # unless its score is at least this: then it is a robot parked there
_NEARBY = 30                         # or a number was seen in the box within this many frames
# Linking boxes into tracks
_REACH = 0.2                         # minimum IoU with the predicted box to link
_JUMP = 0.5                          # below this IoU the box jumped, maybe to the robot next to it: start a new track
_LOST = 36                           # end a track after this many frames without a detection
_MURKY, _CLEAR = 0.4, 18             # unclear if another box fits this well vs. the best, until this many clear frames
_LOOK = 0.5                          # boxes within this long count as one look (s)
_AIM = 0.3                           # how far a click lands from the robot's center, as a share of box width and height
_PER_LOOK = 5
# Team numbers and colors
_FAINT, _SHARP = 12.0, 1.0           # e^-12 or less counts as unreadable; factor against overconfidence (1 is off)
# probability of a misread or another robot's number: one clear look, factor per extra look, minimum
_WRONG, _AGAIN, _LEAST = 0.1, 0.2, 0.001
_SWAPPED = 8.0                       # two teams in turn must be e^8 times likelier than one team to count as a swap
# probability that a non-robot looks like a number (at most e^-7); that a clear one is on an extra box
_CHANCE, _TWIN = 7.0, 0.002
_MOVED = 0.35                        # a box must move or grow this much (vs. its longer side) to count as new evidence
_HUE, _HUE_MOST = 12.0, 3.0          # each 10% more red than blue makes red e^1.2 times likelier, at most e^3
# Assigning pieces to the six teams
_START = np.diag([36.0, 12.0, 4.0, 4.0])             # variance of position (m) and velocity (m/s) before the first look
_SPEED, _SETTLES = 2.0, 1.5          # random velocity: its spread (m/s), and about how long until it is forgotten (s)
_FLOOR = 0.2                         # robots aren't really cylinders, so every look is off by at least this much (m)
_ODD, _WIDE = 0.1, 2.5               # probability that a look is far off, and by how much (m)
_LIKE = 0.9                          # probability that it is still the same robot after an unclear stretch
_TWICE = 6.0                         # two boxes on one robot in the same view at once (a duplicate): e^-6
_DOUBLE = 0.8                        # but this likely if one is inside another of similar size: visible part vs. whole
_INSIDE, _SHARE = (0.5, 0.9), (0.1, 0.3)             # share of the small box inside, and IoU: from no effect to full
_THERE, _LATELY = 0.7, 10.0          # same thing seen again: this much IoU with a box this recent (s) in the same view
_THINGS = 3                          # roughly how many things per view keep being mistaken for robots
_APART, _SOLID = 0.6, 0.7            # centers can't be closer (m); positions are rough, so cut the odds by this at most
_TICK = 0.1                          # time step for checking whether two robots could be mixed up (s)
_FORGET = 1.5                        # stop telling hypotheses apart by a piece this long after it ends (s)
_BEAM, _FAITHFUL = 1000, 100         # most hypotheses to keep, and at least this many that agree with the guide
_LONG = 6                            # a piece with this many boxes was seen for long enough
_HOPELESS = 22.0                     # drop hypotheses below e^-22 of the best
_NAMED = 3.0                         # number and color must favor a team by e^3 over another to rule the other out
_CERTAIN = 200.0                     # a user's answer: anything else gets e^-200, which no evidence can outweigh
# Shots
_LAUNCH = 0.4                        # error of a shooter position traced back from the ball (m)
_STRAY = 0.02                        # probability that this position is wrong and fits no robot
_FEW, _LOOSE = 5, 0.4                # bursts this short often have incomplete flights: this probability of being wrong
# Smooth paths
_ALIKE = 5.0                         # ten boxes a second all have similar errors, so multiply their variance by this
_ROUGH = 0.1                         # every box is off by at least this much (m)
_TAIL = 3.0                          # degrees of freedom of the t distribution that gives far-off boxes less weight
_ROUNDS = 6
_SEEN = 0.3                          # counts as seen if located within this long before or after (s)


@dataclass(frozen=True)
class Burst:
    """Shots in a row without a pause: when, from where, and each team's log-probability from the target HUB alone."""

    time: np.ndarray                 # (n,)
    place: np.ndarray                # (n, 2)
    says: np.ndarray                 # (teams,)


@dataclass(frozen=True)
class Pin:
    """The user says the robot at xy (full-frame pixels) in this view and frame is team. None means not a robot."""

    view: str
    frame: int
    xy: tuple[float, float]
    team: str | None


@dataclass(frozen=True)
class Whereabouts:
    """Position of every team during the match, at regular time steps."""

    time: np.ndarray                 # (n,) s
    place: np.ndarray                # (teams, n, 2) m; nan for a team that is never seen
    sigma: np.ndarray                # (teams, n) standard deviation of the position (m)
    seen: np.ndarray                 # (teams, n) located by a view or shot; otherwise estimated from before and after
    sure: np.ndarray                 # (teams, n) probability that this robot really is that team
    # For every box in each view:
    owner: dict[str, np.ndarray] = field(default_factory=dict)         # team index; -1: not a robot, or camera unknown
    trust: dict[str, np.ndarray] = field(default_factory=dict)         # probability that the owner is right
    same: dict[str, np.ndarray] = field(default_factory=dict)          # equal: same robot, any view; -1: camera unknown

    def held(self) -> np.ndarray:
        """Like place, but held still before the first and after the last time the robot is seen. Used for drawing.

        There the estimate has data on one side only, so at the start it drifts toward the middle of the field. The
        robots are really standing at their starting positions then, while the broadcast still shows something else.
        """
        count = self.seen.shape[1]
        first, last = self.seen.argmax(axis=1), count - 1 - self.seen[:, ::-1].argmax(axis=1)
        rows = np.clip(np.arange(count), first[:, None], last[:, None])
        return np.take_along_axis(self.place, rows[..., None], axis=1)


def _nothing() -> np.ndarray:
    return field(default_factory=lambda: np.empty(0, dtype=int))


@dataclass
class _Piece:
    """A track of one robot in one view, or part of it. A burst of shots is also a piece, with an empty view."""

    view: str
    time: np.ndarray                 # (n,)
    spot: np.ndarray = _nothing()         # (n, 2) field position from each box on its own
    spread: np.ndarray = _nothing()       # (n, 2, 2) covariance
    says: np.ndarray = _nothing()         # (teams,) log-probability of each team, from number and color only
    never: float = 0.5               # probability that it isn't a robot
    after: int = -1                  # piece it continues on screen, cut where it got unclear; -1 if none
    looks: list[tuple[int, np.ndarray, np.ndarray]] = field(default_factory=list)      # look number, place, covariance
    rows: np.ndarray = _nothing()         # (n,) rows in Sightings
    numbers: np.ndarray = _nothing()      # rows of the number readings on it
    glances: np.ndarray = _nothing()      # look number of each reading, see _new_looks
    box: np.ndarray = _nothing()          # (n, 4) boxes on screen; empty for bursts and clicks (see Tracks._glimpse)


@dataclass(eq=False)
class Tracks:
    """The robots seen in the three views.

    Linking the boxes and turning them into field positions takes the most time. It doesn't depend on team numbers, so
    it is done only once. After changing the teams or adding an answer from the user, just call solve again.
    """

    seen: dict[str, Sightings]
    time: dict[str, np.ndarray]      # when each box of each view was captured (s)
    calibration: Calibration
    covers: np.ndarray               # broadcast graphics that cover the picture, see sight
    # Filled in by solve:
    parts: dict[str, np.ndarray] = field(default_factory=dict)         # piece of each box; -1: camera unknown
    things: np.ndarray = _nothing()                  # which object and which robot each piece is, see _same
    robots: np.ndarray = _nothing()
    sorted_for: tuple[str, ...] | None = None

    @classmethod
    def of(cls, seen: dict[str, Sightings], calibration: Calibration, clock: Clock, covers: np.ndarray) -> Tracks:
        seen = {view: _only(one, ~_fixtures(one, calibration.periods.get(view, []))) for view, one in seen.items()}
        return cls(seen, {view: clock(view, one.frame) for view, one in seen.items()}, calibration, covers)

    @cached_property
    def _charts(self) -> dict[str, list[tuple[np.ndarray, np.ndarray]]]:
        """One _chart for each camera position in each view."""
        return {view: [_chart(period.camera, view, self.covers) for period in self._periods(view)] for view in self.seen}

    @cached_property
    def _chained(self) -> list[tuple[str, np.ndarray, int]]:
        """Every linked track: its view, the rows of its boxes, and the track it continues (-1 if none).

        Boxes seen while the camera position is unknown are left out.
        """
        found: list[tuple[str, np.ndarray, int]] = []
        for view, seen in self.seen.items():
            era = np.full(len(seen.frame), -1)
            for k, period in enumerate(self._periods(view)):
                era[(seen.frame >= period.start) & (seen.frame < period.stop)] = k
            before = len(found)
            found += [(view, rows, before + after if after >= 0 else -1) for rows, after in _chains(seen.frame, seen.box, era)]
        return found

    def _numbered(self, pieces: Iterable[tuple[str, np.ndarray]]) -> dict[str, np.ndarray]:
        """Piece of every box in each view, or -1 if the camera position is unknown.

        pieces gives the view and the box rows of each piece.
        """
        found = {view: np.full(len(times), -1) for view, times in self.time.items()}
        for k, (view, rows) in enumerate(pieces):
            found[view][rows] = k
        return found

    @cached_property
    def _pieces(self) -> list[_Piece]:
        numbers = defaultdict(list)
        parts = self._numbered((view, rows) for view, rows, _ in self._chained)
        for view, seen in self.seen.items():
            for number, middle in enumerate((seen.number_box[:, :2] + seen.number_box[:, 2:]) / 2):
                if (row := around(seen, seen.number_frame[number], middle)) is not None:
                    numbers[parts[view][row]].append(number)
        pieces = []
        for k, (view, rows, after) in enumerate(self._chained):
            seen, mine = self.seen[view], np.array(numbers[k], dtype=int)
            nearest = rows[np.searchsorted(seen.frame[rows], seen.number_frame[mine]).clip(0, len(rows) - 1)]
            pieces.append(_Piece(view, self.time[view][rows], never=float(np.clip(0.95 - seen.score[rows].mean(), 0.02, 0.7)), after=after,
                                 rows=rows, numbers=mine, glances=_new_looks(seen.box[nearest]) if len(mine) else mine, box=seen.box[rows]))
        for view, seen in self.seen.items():
            for period, chart in zip(self._periods(view), self._charts[view]):
                if here := [piece for piece in pieces if piece.view == view and period.start <= seen.frame[piece.rows[0]] < period.stop]:
                    _place(here, seen.box, chart)
        return pieces

    def _periods(self, view: str) -> list[Period]:
        return self.calibration.periods.get(view, [])

    def prepare(self) -> None:
        """Work out the field positions of all pieces now, so that solve is much faster later."""
        self._pieces                                                       # noqa: B018 the result is cached

    def solve(self, teams: Sequence[str], sides: Sequence[str], bursts: Sequence[Burst], time: np.ndarray,
              pins: Sequence[Pin] = ()) -> tuple[Whereabouts, np.ndarray]:
        """Position of every team at the moments in time, and each team's probability for each burst (bursts, teams).

        teams and sides are the teams in the match and the alliance of each.
        """
        pieces, shots = self._read(teams, sides), [_shooting(burst) for burst in bursts]
        self.parts = self._numbered((piece.view, piece.rows) for piece in pieces)
        everything = pieces + shots
        if not pins or self.sorted_for != tuple(teams):                    # first group pieces without the user's pins
            chance, best = _assign(everything, len(teams))
            self.things, self.robots = _same(pieces, best[:len(pieces)], len(teams))
            self.sorted_for = tuple(teams)
        which: list[tuple] = [(robot,) for robot in self.robots.tolist()]
        if pins:
            pieces, which = self._obey(pieces, teams, pins)
            everything = pieces + shots
            chance, best = _assign(everything, len(teams))

        place = np.full((len(teams), len(time), 2), np.nan)
        sigma, sure, visible = np.full(place.shape[:2], np.nan), np.zeros(place.shape[:2]), np.zeros(place.shape[:2], dtype=bool)
        for team in range(len(teams)):
            mine = np.flatnonzero(best == team)
            if len(mine):
                place[team], sigma[team] = _smooth([everything[i] for i in mine], time)
                visible[team], sure[team] = _watched([everything[i].time for i in mine], chance[mine, team], time)
        owner, same = ({view: np.full(len(times), -1) for view, times in self.time.items()} for _ in range(2))
        trust = {view: np.zeros(len(times)) for view, times in self.time.items()}
        numbers: dict[tuple, int] = {}
        for piece, team, share, one in zip(pieces, best, chance, which):
            owner[piece.view][piece.rows] = team if team < len(teams) else -1
            trust[piece.view][piece.rows] = share[team]
            same[piece.view][piece.rows] = numbers.setdefault(one, len(numbers))
        shooter = chance[len(pieces):]
        # Bursts that fit no robot are shared out by their original probabilities instead of a forced guess.
        prior = np.exp([burst.says for burst in bursts]).reshape(-1, len(teams))
        return Whereabouts(time, place, sigma, visible, sure, owner, trust, same), shooter[:, :-1] + shooter[:, -1:] * prior

    def touched(self, view: str, frame: int, xy: Sequence[float]) -> int | None:
        """Row of the box hit by a click at xy in this view and frame, or None if there is no box."""
        frames = self.seen[view].frame
        near = np.unique(frames[np.abs(frames - frame) <= EVERY])
        for look in near[np.argsort(np.abs(near - frame), kind="stable")]:
            row = around(self.seen[view], look, np.asarray(xy))
            if row is not None and self.calibration.at(view, look) is not None:
                return row
        return None

    def _read(self, teams: Sequence[str], sides: Sequence[str]) -> list[_Piece]:
        """Work out each team's probability for each piece from the number and color on the bumper.

        If a piece clearly shows one team and later another, it switched robots on the way and is split there.
        """
        heard = {view: _heard(chances(seen.number_chance.astype(float), teams)) for view, seen in self.seen.items()}
        red = np.array([1.0 if side == "red" else -1.0 for side in sides])
        pieces, more = [], []
        for piece in self._pieces:
            *first, last = self._divided(piece, heard[piece.view])
            pieces.append(last)                                            # the piece after it continues this last part
            more += first
        return [self._judged(piece, heard[piece.view], red) for piece in pieces + more]

    def _divided(self, piece: _Piece, heard: np.ndarray) -> list[_Piece]:
        """Split a piece wherever the number on it changes to another team."""
        seen = self.seen[piece.view]
        near = np.searchsorted(seen.frame[piece.rows], seen.number_frame[piece.numbers]).clip(0, len(piece.rows) - 1)
        swaps = _swaps(heard[piece.numbers], piece.glances, near) if len(near) else []
        if not swaps:
            return [piece]
        edges = [0, *(_turn(seen.box, piece.rows, piece.rows[near[at - 1]], piece.rows[near[at]]) for at in swaps), len(piece.rows)]
        parts = []
        for start, stop in pairwise(edges):
            mine = (near >= start) & (near < stop)
            parts.append(replace(_part(piece, start, stop), numbers=piece.numbers[mine], glances=piece.glances[mine]))
        return parts

    def _judged(self, piece: _Piece, heard: np.ndarray, red: np.ndarray) -> _Piece:
        """Fill in the probability of each team, and of not being a robot, from the bumper color and the numbers read.

        red is 1 for teams on the red alliance and -1 for blue.
        """
        paint = np.median(self.seen[piece.view].paint[piece.rows], axis=0)
        says = red / 2 * np.clip(_HUE * (paint[0] - paint[1]), -_HUE_MOST, _HUE_MOST)
        never = piece.never
        if len(piece.numbers):
            _, look = np.unique(piece.glances, return_inverse=True)        # a later part doesn't start at look 0
            looks = np.zeros((look[-1] + 1, len(red)))
            np.add.at(looks, look, _by_look(heard[piece.numbers], look))
            total = looks.sum(axis=0)
            best = np.argmax(total)
            clear = np.count_nonzero(looks[:, best] - np.delete(looks, best, axis=1).max(axis=1) > _NAMED)
            wrong = max(_WRONG * _AGAIN ** max(clear - 1, 0), _LEAST)
            says += np.log((1 - wrong) * _share(total[None])[0] + wrong / len(red))
            never *= max(np.exp(-np.maximum(looks[:, best] + _CHANCE, 0.0).sum()), _TWIN)
        return replace(piece, says=np.log(_share(says[None])[0]), never=never)

    def settled(self, pins: Sequence[Pin]) -> dict[str, np.ndarray]:
        """Index of the user's answer that applies to each box in each view.

        -1 means nobody said anything. -2 means the answers before and after differ and it isn't known where the robot
        changed. The piece that was clicked follows its answer, and so do the other pieces of the same robot.
        """
        told: defaultdict[int, dict[int, int]] = defaultdict(dict)
        for number, pin in enumerate(pins):
            if (row := self.touched(pin.view, pin.frame, pin.xy)) is not None:
                told[int(self.parts[pin.view][row])][row] = number
        heard = defaultdict(list)
        for k, answers in told.items():
            for row, number in answers.items():
                same = self.things if pins[number].team is None else self.robots
                for other in np.flatnonzero(same == same[k]):
                    heard[int(other)].append((float(self.time[pins[number].view][row]), number))
        found = {view: np.full(len(times), -1) for view, times in self.time.items()}
        for k, answers in heard.items():
            view = next(view for view, parts in self.parts.items() if k in parts)
            rows = np.flatnonzero(self.parts[view] == k)
            if k in told:
                marks, start = sorted(told[k]), 0
                for one, other in pairwise(marks):
                    stop = _turn(self.seen[view].box, rows, one, other)
                    found[view][rows[start:stop]], start = told[k][one], stop
                found[view][rows[start:]] = told[k][marks[-1]]
            else:
                answers.sort()
                later = np.searchsorted([moment for moment, _ in answers], self.time[view][rows].mean())
                near = [number for _, number in answers[max(later - 1, 0):later + 1]]
                found[view][rows] = near[0] if len({pins[number].team for number in near}) == 1 else -2
        return found

    def _obey(self, pieces: list[_Piece], teams: Sequence[str], pins: Sequence[Pin]) -> tuple[list[_Piece], list[tuple]]:
        """Apply the user's answers to the pieces. A click where there is no box counts as one more look.

        The second list says which robot each piece shows; equal entries are the same robot.
        """
        settled, more, others = self.settled(pins), [], []
        which: list[tuple] = [(robot,) for robot in self.robots.tolist()]
        for k, (piece, robot) in enumerate(zip(pieces, self.robots.tolist())):
            answers = settled[piece.view][piece.rows]
            if answers[0] < 0:
                if answers[0] == -2:                                       # could be either robot, so solve as usual
                    which[k] = robot, k
                continue
            told = [pins[number].team for number in answers]
            edges = [0, *(at + 1 for at, (one, other) in enumerate(pairwise(told)) if one != other), len(told)]
            # the piece after it continues this last part
            *first, pieces[k] = [replace(_part(piece, start, stop), **_certain(told[start], teams)) for start, stop in pairwise(edges)]
            *before, which[k] = [(robot, told[start]) for start in edges[:-1]]
            more += first
            others += before
        for number, pin in enumerate(pins):
            if self.touched(pin.view, pin.frame, pin.xy) is None and pin.team is not None and (glimpse := self._glimpse(pin)) is not None:
                more.append(replace(glimpse, **_certain(pin.team, teams)))
                others.append(("glimpse", number))
        return pieces + more, which + others

    def _glimpse(self, pin: Pin) -> _Piece | None:
        """Where a robot without a box stands, going by the user's click. None if no robot could be there."""
        if not len(self.time[pin.view]):
            return None
        for period, chart in zip(self._periods(pin.view), self._charts[pin.view]):
            if period.start <= pin.frame < period.stop and (found := _pointed(chart, np.asarray(pin.xy, dtype=float))) is not None:
                where, error = found
                frames = self.seen[pin.view].frame
                known = np.clip(pin.frame, frames[0], frames[-1])          # outside the range of boxes, assume 60 fps
                moment = np.interp([known], frames, self.time[pin.view]) + (pin.frame - known) / 60
                return _Piece(pin.view, moment, where[None], error[None],
                              looks=[(int(moment[0] // _LOOK), where, error + _FLOOR**2 * np.eye(2))])
        return None


def _fixtures(seen: Sightings, periods: Sequence[Period]) -> np.ndarray:
    """Which boxes are a TRENCH and not a robot (n,).

    The arm of the TRENCH is red or blue too, and at some venues it keeps being detected as a robot. When a robot then
    drives past, the track goes along with it. The place and size of the TRENCH are published, so its box on screen can
    be computed. Robots also park under the arm, so boxes with a number in them or a high score are kept.
    """
    fixed, arms = np.zeros(len(seen.frame), dtype=bool), trenches()
    plate = (seen.number_box[:, :2] + seen.number_box[:, 2:]) / 2
    for period in periods:
        pixel, depth = period.camera.project(arms.reshape(-1, 3))
        ahead = (depth.reshape(arms.shape[:2]) > 0.3).all(axis=1)
        pixel = pixel.reshape(*arms.shape[:2], 2)[ahead]
        rows = np.flatnonzero((seen.frame >= period.start) & (seen.frame < period.stop) & (seen.score < _SURE))
        alike = overlaps(np.concatenate([pixel.min(axis=1), pixel.max(axis=1)], axis=1), seen.box[rows]) > _FIXED
        for row in rows[alike.any(axis=0)]:
            near = plate[np.abs(seen.number_frame - seen.frame[row]) <= _NEARBY]
            fixed[row] = not ((near > seen.box[row, :2]) & (near < seen.box[row, 2:])).all(axis=1).any()
    return fixed


def _only(seen: Sightings, kept: np.ndarray) -> Sightings:
    return replace(seen, frame=seen.frame[kept], box=seen.box[kept], score=seen.score[kept], paint=seen.paint[kept])


def _chart(camera: Camera, view: str, covers: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The box this camera should see for a robot on every grid cell, and the share of the robot that shows.

    The shapes are (variants, nx, ny, 4) and (variants, nx, ny). Each robot height is a variant. When a bar of graphics
    crosses the lower half of the view, a bit of the robot shows above and below it, but the detector often boxes only
    the part above. So every height then comes both with and without the part below.
    """
    _, top, _, high = VIEW_RECTS[view]
    bars = covers[(covers[:, 1] > top + high / 2) & (covers[:, 3] < top + high)]
    bars[:, 3] = top + high                                                # lower part left out: bar reaches the bottom
    ways = [covers, np.concatenate([covers, bars])] if len(bars) else [covers]
    boxes, shares = zip(*(_drawn(camera, view, way, height) for way in ways for height in _HEIGHTS))
    return np.stack(boxes), np.stack(shares)


def _drawn(camera: Camera, view: str, covers: np.ndarray, height: float) -> tuple[np.ndarray, np.ndarray]:
    """_chart for robots of one height."""
    turn = 2 * np.pi * np.arange(_AROUND) / _AROUND
    x, y = np.meshgrid(*_AXES, indexing="ij")
    points = np.empty((*x.shape, _LEVELS, _AROUND, 3))
    points[..., :2] = np.stack([x, y], axis=-1)[:, :, None, None] + _RADIUS * np.stack([np.cos(turn), np.sin(turn)], axis=1)
    points[..., 2] = np.linspace(0, height, _LEVELS)[:, None]
    pixel, depth = camera.project(points.reshape(-1, 3))
    pixel, depth = pixel.reshape(*points.shape[:-1], 2), depth.reshape(points.shape[:-1])
    left, top, wide, high = VIEW_RECTS[view]
    clear = (depth > 0.3) & (np.abs(pixel - (left + wide / 2, top + high / 2)) < (wide / 2, high / 2)).all(axis=-1)
    clear &= ~behind_hub(camera.center, points)
    for x0, y0, x1, y1 in covers:
        clear &= ~((pixel > (x0, y0)) & (pixel < (x1, y1))).all(axis=-1)
    share = clear.mean(axis=(2, 3))
    share[(np.abs(np.abs(x) - HUB_X) < HUB_HALF_WIDTH) & (np.abs(y) < HUB_HALF_WIDTH)] = 0
    first = np.where(clear[..., None], pixel, np.inf).min(axis=(2, 3))
    last = np.where(clear[..., None], pixel, -np.inf).max(axis=(2, 3))
    return np.where(share[..., None] > 0, np.concatenate([first, last], axis=-1), 0.0), share


def _locate(chart: tuple[np.ndarray, np.ndarray], boxes: np.ndarray, first: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Position (n, 2) and covariance (n, 2, 2) of each look; look k saw boxes[first[k]:first[k + 1]]."""
    return _weigh(np.asarray(boxes, dtype=float), np.asarray(first, dtype=np.int64), *chart, _PORTION, _OFTEN, _DEEP, *_AXES)


@njit(cache=True)
def _weigh(boxes, first, box, share, portion, often, deep, along, across):
    """Mean position and covariance for each look, from the likelihood of every grid cell.

    The likelihood comes from how far the four edges of the boxes are from the expected ones, summed over the variants.
    """
    looks = len(first) - 1
    mean, spread = np.zeros((looks, 2)), np.zeros((looks, 2, 2))
    score = np.empty(share.shape[1:])
    for k in range(looks):
        score[:] = -1e9
        left, right = boxes[first[k]:first[k + 1], 0].min(), boxes[first[k]:first[k + 1], 2].max()
        best = -1e8
        for i in range(score.shape[0]):
            for j in range(score.shape[1]):
                likely = 0.0
                for h in range(share.shape[0]):
                    if share[h, i, j] < _BARELY or box[h, i, j, 2] < left or box[h, i, j, 0] > right:
                        continue
                    total = 0.0
                    for r in range(first[k], first[k + 1]):
                        for edge in range(4):
                            axis = edge % 2
                            size = max(boxes[r, axis + 2] - boxes[r, axis], box[h, i, j, axis + 2] - box[h, i, j, axis])
                            out = boxes[r, edge] - box[h, i, j, edge]
                            if edge < 2:
                                out = -out                                # positive means further out than expected
                            sigma = _PIXELS + portion[edge] * size
                            chance = (1 - often[edge]) * 0.3679 / sigma / (1 + (out / sigma) ** 2 / 3) ** 2
                            if out < 0:
                                chance += often[edge] * np.exp(out / (deep[edge] * size)) / (deep[edge] * size)
                            total += np.log(chance + 1e-9)
                    likely += np.exp(total / (first[k + 1] - first[k])) * min(1.0, 0.1 + 1.5 * share[h, i, j])
                if likely > 0:
                    score[i, j] = np.log(likely)
                    best = max(best, score[i, j])
        weight = a = b = aa = bb = ab = 0.0
        for i in range(score.shape[0]):
            for j in range(score.shape[1]):
                if score[i, j] > best - 14:
                    p = np.exp(score[i, j] - best)
                    weight += p
                    a += p * along[i]
                    b += p * across[j]
                    aa += p * along[i] ** 2
                    bb += p * across[j] ** 2
                    ab += p * along[i] * across[j]
        if weight == 0:
            spread[k, 0, 0] = spread[k, 1, 1] = 99.0
            continue
        a, b = a / weight, b / weight
        mean[k, 0], mean[k, 1] = a, b
        spread[k, 0, 0] = aa / weight - a * a + _GRID**2 / 12
        spread[k, 1, 1] = bb / weight - b * b + _GRID**2 / 12
        spread[k, 0, 1] = spread[k, 1, 0] = ab / weight - a * b
    return mean, spread


def _pointed(chart: tuple[np.ndarray, np.ndarray], xy: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    """Where a robot the user clicked on probably stands: position (2,) and covariance (2, 2).

    People mostly click the middle, so the further the click is from the expected box, the less likely the spot.
    """
    box, share = chart
    off = (xy - (box[..., :2] + box[..., 2:]) / 2) / np.maximum(box[..., 2:] - box[..., :2], 1.0)
    weight = np.where(share > _BARELY, np.exp(-0.5 * ((off / _AIM) ** 2).sum(axis=-1)), 0.0).mean(axis=0)
    if weight.max() < 0.05:
        return None
    spots = np.stack(np.meshgrid(*_AXES, indexing="ij"), axis=-1).reshape(-1, 2)
    return np.average(spots, axis=0, weights=weight.ravel()), np.cov(spots.T, aweights=weight.ravel(), ddof=0)


def _place(pieces: Sequence[_Piece], box: np.ndarray, chart: tuple[np.ndarray, np.ndarray]) -> None:
    """Turn the boxes of all pieces into field positions: once per box, and once per look for assigning teams."""
    every = np.concatenate([piece.rows for piece in pieces])
    spot, spread = _locate(chart, box[every], np.arange(len(every) + 1))
    borders = np.cumsum([len(piece.rows) for piece in pieces])[:-1]
    used, owner = [], []
    for piece, piece.spot, piece.spread in zip(pieces, np.split(spot, borders), np.split(spread, borders)):
        moment = np.floor(piece.time / _LOOK).astype(int)
        for look in np.unique(moment):
            same = piece.rows[moment == look]
            used.append(same[np.linspace(0, len(same) - 1, min(len(same), _PER_LOOK)).round().astype(int)])
            owner.append((piece, int(look)))
    first = np.concatenate([[0], np.cumsum([len(rows) for rows in used])])
    for (piece, look), where, error in zip(owner, *_locate(chart, box[np.concatenate(used)], first)):
        piece.looks.append((look, where, error + _FLOOR**2 * np.eye(2)))


def _chains(frame: np.ndarray, box: np.ndarray, era: np.ndarray) -> list[tuple[np.ndarray, int]]:
    """Link boxes into tracks, cutting where two robots are too close to tell apart or the camera has moved.

    Returns the rows of each track and the track it continues (-1 if none). era numbers the camera positions, and boxes
    with era -1 are not used.
    """
    chains: list[tuple[np.ndarray, int]] = []

    def finish(chain: _Chain) -> int:
        """Store the track so far and return its index."""
        if chain.rows:
            chains.append((np.array(chain.rows), chain.after))
            chain.rows, chain.after = [], len(chains) - 1
        return chain.after

    alive: list[_Chain] = []
    for now in np.unique(frame[era >= 0]):
        here = np.flatnonzero((frame == now) & (era >= 0))
        for chain in [chain for chain in alive if now - chain.frame > _LOST]:
            finish(chain)
            alive.remove(chain)
        free = set(range(len(here)))
        if alive:
            overlap = overlaps(np.array([chain.expected(now) for chain in alive]), box[here])
            for i, j in zip(*linear_sum_assignment(-overlap)):
                if overlap[i, j] < _REACH:
                    continue
                chain, row = alive[i], here[j]
                rival = max(np.delete(overlap[i], j).max(initial=0), np.delete(overlap[:, j], i).max(initial=0))
                murky = rival > _MURKY * overlap[i, j]
                if era[row] != chain.era or overlap[i, j] < _JUMP or murky != chain.murky and (murky or now - chain.confused > _CLEAR):
                    finish(chain)
                    chain.murky, chain.era = murky, era[row]
                if murky:
                    chain.confused = now
                chain.add(now, box[row], row)
                free.remove(j)
        alive += [_Chain(now, box[here[j]], here[j], era[here[j]]) for j in sorted(free)]
    for chain in alive:
        finish(chain)
    return chains


class _Chain:
    """A track that is still growing."""

    def __init__(self, frame: int, box: np.ndarray, row: int, era: int):
        self.frame, self.box, self.rows, self.after, self.era = frame, box, [row], -1, era
        self.murky, self.confused = False, -10**9
        self._speed = np.zeros(2)

    def expected(self, frame: int) -> np.ndarray:
        return self.box + np.tile(self._speed, 2) * (frame - self.frame)

    def add(self, frame: int, box: np.ndarray, row: int) -> None:
        moved = (box - self.box) / (frame - self.frame)
        self._speed = 0.5 * self._speed + 0.25 * (moved[:2] + moved[2:])   # ignore size changes: mostly occlusion
        self.frame, self.box = frame, box
        self.rows.append(row)


def around(seen: Sightings, frame: int, xy: np.ndarray) -> int | None:
    """Row of the robot at the point xy in this frame: the smallest box around the point.

    A larger box is usually a robot in front that just happens to include the point.
    """
    here = np.flatnonzero(seen.frame == frame)
    boxes = seen.box[here]
    around = ((xy > boxes[:, :2]) & (xy < boxes[:, 2:])).all(axis=1)
    if not around.any():
        return None
    return int(here[around][np.prod(boxes[around, 2:] - boxes[around, :2], axis=1).argmin()])


def _new_looks(box: np.ndarray) -> np.ndarray:
    """Which look each number reading belongs to.

    While a robot hardly moves, every frame looks the same and a misreading repeats itself, so it is all one look.
    """
    look, last = np.zeros(len(box), dtype=int), box[0]
    for k in range(1, len(box)):
        wide = max(last[2:] - last[:2])
        look[k] = look[k - 1] + (np.abs(box[k] - last).max() > _MOVED * wide)
        if look[k] > look[k - 1]:
            last = box[k]
    return look


def _heard(fits: np.ndarray) -> np.ndarray:
    """Log-probability of each team for each reading (n, teams). An unreadable one favors no team."""
    return np.logaddexp(_SHARP * fits, -_FAINT)


def _by_look(heard: np.ndarray, look: np.ndarray) -> np.ndarray:
    """Weight the readings so that each look counts only once, with more weight on the clearer ones."""
    clear = np.exp(heard.max(axis=1))
    return heard * (clear / np.bincount(look, clear)[look])[:, None]


def _swaps(heard: np.ndarray, look: np.ndarray, near: np.ndarray) -> list[int]:
    """Indices of the readings where the number switches to another team, going through them in order.

    look is the look each reading belongs to. near is the box it is on, since readings on one box can't be two robots.

    During a switch the two robots are usually squeezed together and the box hardly moves, so readings from before and
    after fall into the same look. That is why each side is added up on its own. Otherwise the robot that reads more
    clearly would drown out the other.
    """
    before = _so_far(heard, look)[:-1]
    after = _so_far(heard[::-1], look[::-1])[-2::-1]                       # row k: both sides when cut after reading k
    gain = before.max(axis=1) + after.max(axis=1) - (before + after).max(axis=1)
    could = np.flatnonzero((gain >= _SWAPPED) & (near[1:] != near[:-1]))
    if not len(could):
        return []
    total = np.cumsum(heard, axis=0)                                       # nearby cuts tie, so use the single readings
    fits = total[could].max(axis=1) + (total[-1] - total[could]).max(axis=1)
    at = int(could[np.argmax(fits)]) + 1
    return [*_swaps(heard[:at], look[:at], near[:at]), at, *(at + later for later in _swaps(heard[at:], look[at:], near[at:]))]


def _so_far(heard: np.ndarray, look: np.ndarray) -> np.ndarray:
    """Log-probability of each team from all readings up to each one (n, teams).

    Each look counts only once, weighted as in _by_look.
    """
    clear, zero = np.exp(heard.max(axis=1)), np.zeros((1, heard.shape[1]))
    fresh = np.r_[True, look[1:] != look[:-1]]
    start, which = np.flatnonzero(fresh), np.cumsum(fresh) - 1
    first = start[which]
    weight = np.cumsum(np.r_[0.0, clear])
    total = np.vstack([zero, np.cumsum(clear[:, None] * heard, axis=0)])
    now = (total[1:] - total[first]) / (weight[1:] - weight[first])[:, None]           # this look so far
    done = np.vstack([zero, np.cumsum(now[start[1:] - 1], axis=0)])        # row k: the first k looks together
    return done[which] + now


def _turn(box: np.ndarray, rows: np.ndarray, one: int, other: int) -> int:
    """Where a piece (rows) changes robots between box rows one and other: where the box changes the most.

    Returns the index in rows of the first box after the change.
    """
    start, stop = np.searchsorted(rows, (one, other))
    return start + 1 + int(np.argmin(overlaps(box[rows[start:stop]], box[rows[start + 1:stop + 1]]).diagonal()))


def _part(piece: _Piece, start: int, stop: int) -> _Piece:
    """Boxes start:stop of a piece.

    If the cut is in the middle of a look, both parts keep that look. They are different robots, so a slightly wrong
    position doesn't matter.
    """
    first, last = np.floor(piece.time[[start, stop - 1]] / _LOOK)
    return replace(piece, time=piece.time[start:stop], spot=piece.spot[start:stop], spread=piece.spread[start:stop],
                   rows=piece.rows[start:stop], box=piece.box[start:stop], looks=[look for look in piece.looks if first <= look[0] <= last],
                   after=piece.after if start == 0 else -1)


def _same(pieces: Sequence[_Piece], owner: np.ndarray, teams: int) -> tuple[np.ndarray, np.ndarray]:
    """Which pieces show the same thing: every piece gets a number, and equal numbers mean the same thing.

    owner is the team already assigned to each piece. The first set of numbers only joins pieces seen at the same time.
    The second also joins across a time when the robot wasn't seen but can't have been mixed up with another one, so
    everything it joins is one robot.
    """
    things, robots = np.arange(len(pieces)), np.arange(len(pieces))
    # per team: each stretch in view as [first time, last time, pieces], and the path over the match
    runs, tracks = {}, {}
    absent = []                                                            # teams without a piece; could be anywhere
    moments = np.arange(min(piece.time[0] for piece in pieces), max(piece.time[-1] for piece in pieces) + _TICK, _TICK) if pieces else []
    for team in range(teams):
        mine = sorted(np.flatnonzero(owner == team), key=lambda i: pieces[i].time[0])
        if not mine:
            absent.append(team)
            continue
        run = runs[team] = []
        for i in mine:
            if run and pieces[i].time[0] <= run[-1][1]:
                run[-1][1] = max(run[-1][1], pieces[i].time[-1])
                run[-1][2].append(i)
            else:
                run.append([pieces[i].time[0], pieces[i].time[-1], [i]])
        tracks[team] = _smooth([pieces[i] for i in mine], moments)
    gaps = {team: [(-np.inf, mine[0][0]), *((one[1], other[0]) for one, other in pairwise(mine)), (mine[-1][1], np.inf)]
            for team, mine in runs.items()}

    def named(team: int, group: list[int]) -> bool:
        """Whether the number and color in this stretch rule out every absent team."""
        says = sum(pieces[i].says for i in group)
        return all(says[team] - says[other] > _NAMED for other in absent)

    def confusable(one: int, gap: tuple[float, float]) -> bool:
        """Whether another robot was out of sight during the same gap and may have touched this one."""
        for other in runs:
            for start, stop in gaps[other] if other != one else ():
                low, high = np.searchsorted(moments, (max(start, gap[0]) - _TICK, min(stop, gap[1]) + _TICK))
                if low < high and max(start, gap[0]) <= min(stop, gap[1]) + 3 * _TICK:
                    apart = np.hypot(*(tracks[one][0][low:high] - tracks[other][0][low:high]).T)
                    if (apart < _APART + 3 * np.hypot(tracks[one][1][low:high], tracks[other][1][low:high])).any():
                        return True
        return False

    for team, mine in runs.items():
        for _, _, group in mine:
            things[group] = robots[group] = group[0]
        for one, other in pairwise(mine):
            if named(team, one[2]) and named(team, other[2]) and not confusable(team, (one[1], other[0])):
                robots[other[2]] = robots[one[2][0]]
    return things, robots


def certainly(team: str | None, teams: Sequence[str]) -> np.ndarray:
    """Log-probability of each team when the user says it is team. None means none of them."""
    return np.where([one == team for one in teams], 0.0, -_CERTAIN)


def _certain(team: str | None, teams: Sequence[str]) -> dict:
    """New says and never for a piece the user gave an answer for."""
    return {"says": certainly(team, teams), "never": 0.5 if team is None else np.exp(-_CERTAIN)}


def overlaps(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU of every pair from two sets of boxes: (n, 4) and (m, 4) -> (n, m)."""
    both = np.clip(np.minimum(a[:, None, 2:], b[None, :, 2:]) - np.maximum(a[:, None, :2], b[None, :, :2]), 0, None).prod(axis=2)
    return both / np.maximum(_area(a)[:, None] + _area(b) - both, 1e-9)


def _doubled(one: _Piece, other: _Piece) -> tuple[float, bool]:
    """Probability that two pieces seen at once in one view are the same robot, and whether one has the larger box.

    A robot partly hidden by broadcast graphics, a post or a referee often gets two boxes. In 96 pairs picked at random,
    60% were the same robot if the small box was almost entirely inside the large one, and 80% if the sizes were similar
    too. Pairs that only overlapped in part were mostly one robot behind another.
    """
    if not len(one.box) or not len(other.box):
        return 0.0, False
    moments = np.linspace(max(one.time[0], other.time[0]), min(one.time[-1], other.time[-1]), 7)
    a, b = (piece.box[np.searchsorted(piece.time, moments).clip(0, len(piece.box) - 1)] for piece in (one, other))
    both = np.clip(np.minimum(a[:, 2:], b[:, 2:]) - np.maximum(a[:, :2], b[:, :2]), 0, None).prod(axis=1)
    mine, its = _area(a), _area(b)
    inside, share = np.median(both / np.minimum(mine, its)), np.median(both / (mine + its - both))
    return _DOUBLE * np.interp(inside, _INSIDE, (0, 1)) * np.interp(share, _SHARE, (0, 1)), mine.sum() > its.sum()


def _area(box: np.ndarray) -> np.ndarray:
    return (box[:, 2:] - box[:, :2]).prod(axis=1)


def _share(log: np.ndarray) -> np.ndarray:
    """Softmax of each row: log-likelihoods to probabilities that add up to 1."""
    return np.exp(log - np.logaddexp.reduce(log, axis=1, keepdims=True))


def _shooting(burst: Burst) -> _Piece:
    """A burst as a piece that saw the shooter. The position is accurate, and it is certainly a robot.

    So never is the probability that the position is wrong.
    """
    piece = _Piece("", burst.time, burst.place, np.tile(_LAUNCH**2 * np.eye(2), (len(burst.time), 1, 1)), burst.says,
                   _STRAY if len(burst.time) > _FEW else _LOOSE)
    moment = np.floor(burst.time / _LOOK).astype(int)
    piece.looks = [(int(look), burst.place[moment == look].mean(axis=0), (_LAUNCH**2 + _FLOOR**2) * np.eye(2)) for look in np.unique(moment)]
    return piece


def _assign(pieces: Sequence[_Piece], teams: int) -> tuple[np.ndarray, np.ndarray]:
    """Each team's probability for each piece (pieces, teams + 1), and each piece's team in the best hypothesis.

    The last column is "not a robot". There are too many hypotheses, so only the best are kept along the way. Short
    pieces without a readable number would crowd out the hypotheses that really differ, and no later evidence could
    bring those back. So it goes from coarse to fine: first only the pieces with a clear number, then also those seen
    for long enough, and finally all of them. Each round keeps some hypotheses that agree with the round before.
    """
    chance, best = np.zeros((len(pieces), teams + 1)), np.full(len(pieces), -1)
    clear = np.array([np.ptp(np.sort(piece.says)[-2:]) > _NAMED for piece in pieces], dtype=bool)
    long = np.array([len(piece.time) >= _LONG for piece in pieces], dtype=bool)
    for some in (clear, clear | long, np.ones(len(pieces), dtype=bool)):
        rows = np.flatnonzero(some)
        place = np.full(len(pieces) + 1, -1)                               # old index -> new; last one for after = -1
        place[rows] = np.arange(len(rows))
        if len(rows):
            chance[rows], best[rows] = _search([replace(pieces[i], after=int(place[pieces[i].after])) for i in rows], teams, best[rows])
    return chance, best


def _search(pieces: Sequence[_Piece], teams: int, guide: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """One round of _assign, returning the same. guide is the rough team of each piece, -1 if not known yet."""
    arriving = defaultdict(list)
    for i, piece in enumerate(pieces):
        for j, (look, *_) in enumerate(piece.looks):
            arriving[look].append((j == 0, i, j))
    guesses = _Guesses(pieces, teams, guide)
    for look in range(min(arriving), max(arriving) + 1):
        guesses.move()
        for new, i, j in sorted(arriving.get(look, [])):                   # assigned pieces first, then the new ones
            guesses.begin(i) if new else guesses.carry_on(i, j)
        guesses.keep_apart()
        guesses.merge(look * _LOOK - _FORGET)
    return guesses.finish()


class _Guesses:
    """Many hypotheses side by side: where the six robots are, how fast, and who the recent pieces went to."""

    def __init__(self, pieces: Sequence[_Piece], teams: int, guide: np.ndarray):
        self._pieces, self._teams, self._guide = pieces, teams, guide
        self._alone = [_alone(piece) for piece in pieces]
        self._start, self._stop = (np.array([piece.time[k] for piece in pieces]) for k in (0, -1))
        self._view = np.array([piece.view for piece in pieces])
        self._state, self._spread = np.zeros((1, teams, 4)), np.tile(_START, (1, teams, 1, 1))
        self._score, self._faithful = np.zeros(1), np.ones(1, dtype=bool)  # log-likelihood; agrees with guide so far
        # the recent pieces, and the team of each in every hypothesis
        self._near, self._owner = np.zeros(0, dtype=int), np.zeros((1, 0), dtype=np.int8)
        self._latest = np.full((1, teams), -1)
        self._again = _again(pieces)
        self._until = self._stop.copy()                                    # remember until the same spot is seen again
        np.maximum.at(self._until, self._again[self._again >= 0], self._start[self._again >= 0])
        self._larger: defaultdict[int, list[int]] = defaultdict(list)      # piece -> larger boxes, maybe the same robot
        self._twins: set[frozenset[int]] = set()
        self._code = np.random.default_rng(0).integers(2**62, size=len(pieces) + teams)        # to hash a hypothesis
        # For working out the probabilities backwards, see _step.
        self._gain, self._steps = np.zeros(1), []

    def move(self) -> None:
        """Let _LOOK seconds pass."""
        _advance(self._state, self._spread, *_motion(_LOOK))

    def begin(self, i: int) -> None:
        """Piece i appears: split every hypothesis into one for each team it could be, and one for not a robot."""
        value = self._value(i)
        total = self._score[:, None] + value
        faithful = self._faithful[:, None] & ((self._guide[i] < 0) | (np.arange(self._teams + 1) == self._guide[i]))
        source, pick = np.unravel_index(_best(total.ravel(), faithful.ravel(), 2), total.shape)
        self._step(source, np.arange(len(source)), self._gain[source] + value[source, pick], source, pick, i)
        self._take(source, total[source, pick], faithful[source, pick])
        self._near, self._owner = np.append(self._near, i), np.column_stack([self._owner, pick.astype(np.int8)])
        rows, team, _ = self._see(i, 0)
        self._latest[rows, team] = i

    def _value(self, i: int) -> np.ndarray:
        """Log-likelihood of each team, or not a robot, for a new piece i in every hypothesis (n, teams + 1)."""
        piece, near, choice = self._pieces[i], self._near, np.arange(self._teams + 1)
        fit = _fit(self._state.reshape(-1, 4), self._spread.reshape(-1, 4, 4), *piece.looks[0][1:]).reshape(-1, self._teams)
        together = (self._view[near] == piece.view) & (self._start[near] <= self._stop[i]) & (self._stop[near] >= self._start[i])
        for at in np.flatnonzero(together):
            if (revised := self._twin(i, int(near[at]), fit)) is not None:
                together[at], fit = False, revised
        twice = (self._owner[:, together, None] == choice[:-1]).sum(axis=1)
        value = np.empty((len(self._score), len(choice)))
        value[:, -1] = np.log(piece.never)
        # seen again in the same spot: probably the same parked robot, or the same false detection
        if (there := near == self._again[i]).any():
            exact = _exactly(*piece.looks[0][1:])
            fit = np.where(self._latest == self._again[i], np.maximum(fit, exact), fit)
            value[:, -1:] += np.where(self._owner[:, there] == self._teams, exact - np.log(_THINGS), 0.0)
        value[:, :-1] = fit + piece.says + np.log(1 - piece.never) - (_TWICE if piece.view else 2.0) * twice
        if (before := near == piece.after).any():
            value += np.where(self._owner[:, before] == choice, np.log(_LIKE * len(choice)), np.log((1 - _LIKE) * len(choice) / self._teams))
        return value

    def _twin(self, i: int, other: int, fit: np.ndarray) -> np.ndarray | None:
        """Adjust fit for piece i, because it and other, seen at the same time, may be two boxes on one robot.

        fit is how well the position of piece i suits each team (n, teams). Returns None if they can't be one robot.
        """
        piece, twin, choice = self._pieces[i], self._pieces[other], np.arange(self._teams)
        double, larger = _doubled(piece, twin)
        if double <= np.exp(-_TWICE):
            return None
        if larger:                                                         # only the small box so far, so a bit off
            self._larger[other].append(i)
            here = np.maximum(fit, 0.0)
        # the large box shows where it is; a piece that continues its track is surely still there
        else:
            self._larger[i].append(other)
            last = self._owner[:, self._near == piece.after, None]
            here = np.where((last == choice).any(axis=1), _exactly(*piece.looks[0][1:]), 0.0)
        owner = self._owner[:, self._near == other]
        # If a box broke off and was linked again, the probability of being one robot was already counted.
        if not any(frozenset((piece.after, one)) in self._twins for one in (other, twin.after)):
            here, fit = here + np.log(double), fit + np.where(owner < self._teams, np.log(1 - double), 0.0)
        self._twins.add(frozenset((i, other)))
        return np.where(owner == choice, here, fit)

    def carry_on(self, i: int, j: int) -> None:
        """Look j of piece i, after its first."""
        rows, _, fit = self._see(i, j)
        self._add(rows, fit - self._alone[i][j])

    def _see(self, i: int, j: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Take look j of piece i and update the position of the team it belongs to.

        Returns the hypotheses this applies to, the team in each, and how well the look fits. When a robot has two
        boxes, only the large one is used. The small one is cut short, so its position is off.
        """
        look, place, error = self._pieces[i].looks[j]
        owner = self._owner[:, np.flatnonzero(self._near == i)[0]]
        useful = owner < self._teams
        for other in self._larger[i]:
            if self._start[other] // _LOOK <= look <= self._stop[other] // _LOOK:
                useful &= self._owner[:, np.flatnonzero(self._near == other)[0]] != owner
        rows = np.flatnonzero(useful)
        team = owner[rows]
        self._state[rows, team], self._spread[rows, team], fit = _update(self._state[rows, team], self._spread[rows, team], place, error)
        return rows, team, fit

    def keep_apart(self) -> None:
        """Two robots can't stand in the same place. This is what merges one robot seen in several views into one."""
        self._add(slice(None), _crowded(self._state, self._spread))

    def merge(self, since: float) -> None:
        """Merge hypotheses with the same recent assignments, since they will go the same way, and keep the best."""
        recent = self._until[self._near] > since
        self._near, self._owner = self._near[recent], self._owner[:, recent]
        _, group = np.unique(self._owner @ self._code[self._near] + self._latest @ self._code[-self._teams:], return_inverse=True)
        total = np.full(group.max() + 1, -np.inf)
        np.logaddexp.at(total, group, self._score)
        order = np.argsort(self._score)
        leader = np.zeros(len(total), dtype=int)
        leader[group[order]] = order                                       # best of each group; its positions are kept
        faithful = np.zeros(len(total), dtype=bool)
        faithful[group[self._faithful]] = True
        kept = _best(total, faithful, 1)
        place = np.full(len(total), -1)
        place[kept] = np.arange(len(kept))
        source = np.flatnonzero(place[group] >= 0)
        self._step(source, place[group[source]], self._gain[source], leader[kept])
        self._take(leader[kept], total[kept] - total.max(), faithful[kept])

    def finish(self) -> tuple[np.ndarray, np.ndarray]:
        """Each team's probability for each piece, and the best hypothesis.

        Works back from the end (forward-backward algorithm).
        """
        ahead = [np.zeros(1)]
        for source, target, gain, *_ in self._steps:
            reached = np.full(target.max() + 1, -np.inf)
            np.logaddexp.at(reached, target, ahead[-1][source] + gain)
            ahead.append(reached - reached.max())
        chance, best = np.zeros((len(self._pieces), self._teams + 1)), np.zeros(len(self._pieces), dtype=int)
        behind, row = np.zeros(len(ahead[-1])), self._score.argmax()
        for (source, target, gain, came, pick, i), before in zip(self._steps[::-1], ahead[-2::-1]):
            later = gain + behind[target]
            if pick is not None:
                np.add.at(chance[i], pick, _share((before[source] + later)[None])[0])
                best[i] = pick[row]
            behind = np.full(len(before), -np.inf)
            np.logaddexp.at(behind, source, later)
            behind -= behind.max()
            row = came[row]
        return chance, best

    def _add(self, rows: np.ndarray | slice, gain: np.ndarray) -> None:
        self._gain[rows] += gain
        self._score[rows] += gain

    def _step(self, source: np.ndarray, target: np.ndarray, gain: np.ndarray, came: np.ndarray, pick: np.ndarray | None = None,
              piece: int = -1) -> None:
        """Record a step: hypothesis source became hypothesis target, and how much log-likelihood it gained.

        came is the old hypothesis that the best version of each new one came from. piece is the piece being assigned,
        and pick is who it went to.
        """
        self._steps.append((source, target, gain, came, pick, piece))

    def _take(self, source: np.ndarray, score: np.ndarray, faithful: np.ndarray) -> None:
        """Keep only these hypotheses. One can be kept more than once."""
        self._state, self._spread = self._state[source], self._spread[source]
        self._owner, self._latest = self._owner[source], self._latest[source]
        self._score, self._gain, self._faithful = score, np.zeros(len(source)), faithful


def _best(score: np.ndarray, faithful: np.ndarray, times: int) -> np.ndarray:
    """Which hypotheses to keep: the best _BEAM x times, plus the best _FAITHFUL x times that agree with the guide.

    The first group leaves out hopeless ones.
    """
    def top(rows: np.ndarray, most: int) -> np.ndarray:
        return rows[np.argpartition(-score[rows], most)[:most]] if len(rows) > most else rows

    likely = np.flatnonzero(score > score.max() - _HOPELESS)
    return np.union1d(top(likely, _BEAM * times), top(np.flatnonzero(faithful), _FAITHFUL * times))


def _again(pieces: Sequence[_Piece]) -> np.ndarray:
    """(n,) the latest piece seen in the same spot of the same view before each piece starts, -1 if none."""
    found = np.full(len(pieces), -1)
    for view in {piece.view for piece in pieces if len(piece.box)}:
        mine = np.array([i for i, piece in enumerate(pieces) if piece.view == view and len(piece.box)])
        first, last = (np.array([pieces[i].box[k] for i in mine], dtype=float) for k in (0, -1))
        start, stop = (np.array([pieces[i].time[k] for i in mine]) for k in (0, -1))
        same = (overlaps(first, last) > _THERE) & (stop < start[:, None]) & (stop > start[:, None] - _LATELY)
        latest = np.where(same, stop, -np.inf).argmax(axis=1)
        found[mine] = np.where(same.any(axis=1), mine[latest], -1)
    return found


def _exactly(place: np.ndarray, error: np.ndarray) -> float:
    """How well seeing a robot at place fits when it is already known to be there."""
    return float(_fit(np.array([[*place, 0.0, 0.0]]), np.zeros((1, 4, 4)), place, error)[0])


def _alone(piece: _Piece) -> list[float]:
    """How well each look of a piece follows from the looks before it.

    The likelihood after assigning a team is compared with this, so long pieces have no advantage or disadvantage.
    """
    state, spread, fits, last = np.zeros((1, 4)), _START[None], [], None
    for look, place, error in piece.looks:
        if last is not None:
            push, noise = _motion((look - last) * _LOOK)
            state, spread = state @ push.T, push @ spread @ push.T + noise
        state, spread, fit = _update(state, spread, place, error)
        fits.append(0.0 if last is None else float(fit[0]))
        last = look
    return fits


@njit(cache=True)
def _odds(state, spread, place, error):
    """How well a look at place fits a robot with state (4,) and covariance spread (4, 4).

    Returns the log-likelihood compared with being anywhere on the field, then the covariance of the position (a b; b d)
    and its determinant.
    """
    area = FIELD_LENGTH * FIELD_WIDTH / (2 * np.pi)
    x, y = place[0] - state[0], place[1] - state[1]
    a, b, d = spread[0, 0] + error[0, 0], spread[0, 1] + error[0, 1], spread[1, 1] + error[1, 1]
    det = a * d - b * b
    fit = np.log((1 - _ODD) * area) - np.log(det) / 2 - (d * x * x - 2 * b * x * y + a * y * y) / (2 * det)
    more, wide = a + _WIDE**2, d + _WIDE**2
    much = more * wide - b * b
    other = np.log(_ODD * area) - np.log(much) / 2 - (wide * x * x - 2 * b * x * y + more * y * y) / (2 * much)
    both = np.logaddexp(fit, other)
    return (both, more, b, wide, much) if other > fit else (both, a, b, d, det)


@njit(cache=True)
def _fit(state, spread, place, error):
    """How well the look fits each robot (n,)."""
    fits = np.empty(len(state))
    for k in range(len(state)):
        fits[k] = _odds(state[k], spread[k], place, error)[0]
    return fits


@njit(cache=True)
def _update(state, spread, place, error):
    """Kalman update with a look at place: new states (n, 4), covariances (n, 4, 4), and how well it fits (n,)."""
    state, spread, fits, fresh = state.copy(), spread.copy(), np.empty(len(state)), np.empty((4, 4))
    for k in range(len(state)):
        fits[k], a, b, d, det = _odds(state[k], spread[k], place, error)
        x, y = place[0] - state[k, 0], place[1] - state[k, 1]
        for i in range(4):
            p, q = spread[k, i, 0], spread[k, i, 1]
            along, across = (p * d - q * b) / det, (q * a - p * b) / det    # Kalman gain: correction per meter off
            state[k, i] += along * x + across * y
            # use the first two columns only, which keeps it symmetric; otherwise rounding errors grow
            for j in range(4):
                fresh[i, j] = along * spread[k, j, 0] + across * spread[k, j, 1]
        spread[k] -= fresh
    return state, spread, fits


@njit(cache=True)
def _advance(state, spread, push, noise):
    """Let time pass: update the states (n, 6, 4) and covariances (n, 6, 4, 4) in place.

    push and noise come from _motion.
    """
    slide, keep = push[0, 2], push[2, 2]
    for one, wide in zip(state.reshape(-1, 4), spread.reshape(-1, 4, 4)):
        for i in range(2):
            one[i] += slide * one[i + 2]
            one[i + 2] *= keep
        for i in range(4):
            for j in range(2):
                wide[i, j] += slide * wide[i, j + 2]
                wide[i, j + 2] *= keep
        for j in range(4):
            for i in range(2):
                wide[i, j] += slide * wide[i + 2, j]
                wide[i + 2, j] *= keep
        wide += noise


@njit(cache=True)
def _crowded(state, spread):
    """Log-likelihood to add (negative) for robots standing too close together, for each hypothesis (n,)."""
    lost = np.zeros(len(state))
    for k in range(len(state)):
        for one in range(state.shape[1]):
            for other in range(one):
                p, q = spread[k, one], spread[k, other]
                x, y = state[k, one, 0] - state[k, other, 0], state[k, one, 1] - state[k, other, 1]
                a, b, d = p[0, 0] + q[0, 0], p[0, 1] + q[0, 1], p[1, 1] + q[1, 1]
                det = a * d - b * b
                far = (d * x * x - 2 * b * x * y + a * y * y) / det
                # probability that the centers are closer than _APART
                touch = min(_APART**2 / (2 * np.sqrt(det)) * np.exp(-far / 2), 1.0)
                lost[k] += np.log(1 - _SOLID * touch)
    return lost


@njit(cache=True)
def _motion(wait):
    """How position and velocity change over wait seconds (4, 4), and the uncertainty this adds (4, 4).

    The velocity slowly forgets its old value (Ornstein-Uhlenbeck process).
    """
    gap = wait / _SETTLES
    keep = np.exp(-gap)
    push, noise = np.eye(4), np.zeros((4, 4))
    for a in range(2):
        push[a, a + 2], push[a + 2, a + 2] = _SETTLES * (1 - keep), keep
        noise[a, a] = (_SPEED * _SETTLES) ** 2 * max(2 * gap - 3 + 4 * keep - keep**2, 0.0)
        noise[a, a + 2] = noise[a + 2, a] = _SPEED**2 * _SETTLES * (1 - keep) ** 2
        noise[a + 2, a + 2] = _SPEED**2 * (1 - keep**2)
    return push, noise


def _largest(piece: _Piece, pieces: Sequence[_Piece]) -> np.ndarray:
    """(n,) whether each box is the largest on this robot in that view at that moment.

    Smaller ones only cover the part that shows, so their position is off.
    """
    keep = np.ones(len(piece.time), dtype=bool)
    for other in pieces:
        together = other.time[0] <= piece.time[-1] and piece.time[0] <= other.time[-1]
        if other is not piece and other.view == piece.view and together and len(piece.box) and len(other.box):
            _, mine, its = np.intersect1d(piece.time, other.time, return_indices=True)
            keep[mine] &= _area(piece.box[mine]) >= _area(other.box[its])
    return keep


def _smooth(pieces: Sequence[_Piece], wanted: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Position (n, 2) and standard deviation (n,) at the wanted times, from all pieces of one robot.

    There are ten boxes a second, all with similar errors, and some may be the wrong robot, so they can't be fully
    trusted. A click (see _glimpse) comes only once and isn't wrong, so it keeps its own error.
    """
    keep = np.concatenate([_largest(piece, pieces) for piece in pieces])
    moment = np.concatenate([piece.time for piece in pieces])[keep]
    spot = np.concatenate([piece.spot for piece in pieces])[keep]
    firm = np.linalg.inv(np.concatenate([piece.spread for piece in pieces])[keep] + _ROUGH**2 * np.eye(2))
    # Clicks have a view but no box. Bursts have no box either, but they don't belong to a view.
    pointed = np.concatenate([np.full(len(piece.time), piece.view != "" and not len(piece.box)) for piece in pieces])[keep]
    time = np.unique(np.concatenate([moment, wanted]))
    row, trust = np.searchsorted(time, moment), np.ones(len(moment))
    for _ in range(_ROUNDS):
        known, pull = np.zeros((len(time), 2, 2)), np.zeros((len(time), 2))
        weight = firm * np.where(pointed, 1.0, trust / _ALIKE)[:, None, None]
        np.add.at(known, row, weight)
        np.add.at(pull, row, np.einsum("nab,nb->na", weight, spot))
        place, spread = _glide(time, known, pull, _START)
        off = spot - place[row]
        trust = (_TAIL + 2) / (_TAIL + np.einsum("na,nab,nb->n", off, firm, off))
    row = np.searchsorted(time, wanted)
    edge = np.array([FIELD_LENGTH, FIELD_WIDTH]) / 2
    return np.clip(place[row], -edge, edge), np.sqrt(np.trace(spread[row], axis1=1, axis2=2) / 2)


def _watched(times: Sequence[np.ndarray], chance: np.ndarray, wanted: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Whether this robot was seen at the wanted times, and the probability that it really is this team.

    times and chance belong to the pieces assigned to this team. While the robot is seen, the probability is the average
    within _SEEN seconds before and after. While it isn't, the estimate is only right if the looks before and after are
    both right, so the smaller of the two is used.
    """
    moment, owner = np.concatenate(times), np.repeat(np.arange(len(times)), [len(one) for one in times])
    order = np.argsort(moment, kind="stable")
    moment, trust = moment[order], chance[owner[order]]
    total = np.concatenate([[0.0], np.cumsum(trust)])
    low, high = np.searchsorted(moment, wanted - _SEEN), np.searchsorted(moment, wanted + _SEEN)
    seen = high > low
    around = np.minimum(trust[np.maximum(low - 1, 0)], trust[np.minimum(low, len(trust) - 1)])
    return seen, np.where(seen, (total[high] - total[low]) / np.maximum(high - low, 1), around)


@njit(cache=True)
def _glide(time, known, pull, start):
    """Position (n, 2) and covariance (n, 2, 2) at every moment.

    known and pull are the information matrix and information vector of what was seen at that moment, 0 if nothing was.
    This goes once forward and once back (Kalman filter and Rauch-Tung-Striebel smoother).
    """
    n = len(time)
    state, spread = np.zeros((n, 4)), np.zeros((n, 4, 4))
    ahead_state, ahead_spread, pushes = np.zeros((n, 4)), np.zeros((n, 4, 4)), np.zeros((n, 4, 4))
    now, wide = np.zeros(4), start.copy()
    for k in range(n):
        if k:
            push, noise = _motion(time[k] - time[k - 1])
            now, wide = push @ now, push @ wide @ push.T + noise
            pushes[k] = push
        ahead_state[k], ahead_spread[k] = now, wide
        if known[k, 0, 0] + known[k, 1, 1] > 0:
            firm = np.linalg.inv(wide)
            held = firm @ now
            firm[:2, :2] += known[k]
            held[:2] += pull[k]
            wide = np.linalg.inv(firm)
            now = wide @ held
        state[k], spread[k] = now, wide
    for k in range(n - 2, -1, -1):
        gain = spread[k] @ pushes[k + 1].T @ np.linalg.inv(ahead_spread[k + 1])
        state[k] = state[k] + gain @ (state[k + 1] - ahead_state[k + 1])
        spread[k] = spread[k] + gain @ (spread[k + 1] - ahead_spread[k + 1]) @ gain.T
    return state[:, :2], spread[:, :2, :2]
