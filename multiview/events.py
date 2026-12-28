"""Where each ball was launched and whether it went into the HUB, worked out from its flights.

One ball can be several flights: bouncing off the rim or another ball starts a new one, and being hidden partway can cut
one in two. The flights of one ball are linked first, and its last contact with the HUB decides whether it scored. After
a bounce there are often only a few points from a single view, too few to tell depth. But the ball has to start where
the previous flight ended, so linking the two fixes its position.

Scoring is a probability, not a yes or no (Shot.goal). Balls that land in the middle of the opening almost always go in,
balls at the rim often bounce out, and for a ball seen in only one view even the landing point is uncertain.

When the funnel is full of balls, later ones bounce back up, often out of sight for a moment, so there is no telling
which ball it is. But it has to be one of the earlier arrivals. So every ball seen bouncing up in the funnel takes one
away from the earlier arrivals and is followed on its own from there: if it falls back in it is still one ball, if it
lands outside it no longer counts. The funnel is transparent, so a ball rolling around inside is still visible. If it is
seen sinking, it stayed in and nothing is taken away.

At some fields the broadcast graphics cover the space above the opening, so a ball is often already in the funnel when
it is first seen. If it is seen sinking and no ball had just arrived nearby, an arrival was missed and is added back.
"""
from __future__ import annotations

from collections.abc import Callable, Collection, Sequence
from dataclasses import dataclass, replace

import numpy as np
from scipy.special import expit, ndtr, ndtri

from . import field, flight, origins
from ._jit import njit
from .extend import BallFlight, paths

_STEP = 1 / 240
_LATE = 0.35               # stop extrapolating after this long unseen when it should be visible (s)
_FAR = 0.9                 # landing farther than this outside the opening has nothing to do with the HUB (m)
_VAGUE = 0.8               # a position with a larger std dev than this (m) says nothing

# The next three numbers come from balls in 195 AUTO periods whose landing point is known to within 5 cm. None
# of them used the official scores. The aim point is the mean of 16,707 landings. How blurred the edge is comes
# from checking whether 19,032 balls later dropped out of an exit.
_EDGE = 0.04               # this far inside the edge (m), the probability of going in has risen from half to 84%
_AIM = np.array([0.02, 0.0])      # where balls aimed at the HUB land on average (HUB coordinates, m)
_AIM_SPREAD = 0.28
_AIMED = 0.95              # share of balls near the HUB that are aimed at it; the rest are spread over _AROUND (m^2)
_AROUND = 9.0
# Share of balls hitting the net that slide into the funnel. The net sags back about 40 cm and its lower edge is
# behind the HUB shell, so balls sliding down it mostly end up outside the funnel. A regression on the official
# AUTO totals of 17 matches gives only 0.0 +/- 0.25 goals for each ball that hits the net.
_NET_HOLDS = 0.0

_STILL_SEEN = 0.14         # seen this long (s) after dropping below the opening, it is in front of or behind the HUB
_STILL_SEEN_ODDS = 0.03    # then the odds that it went in are multiplied by this

_COINCIDENCE = 3.0         # log-odds added for landing in the opening; only about 1 in 20 rolling balls seem to do so

_GAP = 0.6                 # longest gap between two flights of one ball (s)
_REACH = 0.05              # position mismatch where two flights meet, beyond their own errors (m, std dev per axis)
_KEEPS = 0.5               # velocity change if the ball was only hidden in between (m/s, std dev per axis)
# velocity after a bounce: mean 0, std dev per axis this many times the speed before; from 127
# collisions near the HUB in 17 matches
_LEFT = 0.38
_ALIKE = 16.8              # largest mismatch in position and velocity (chi-square); 1% of true pairs exceed it
_SOON = np.array([0.2, 0.02])         # hidden, bounced: gap until seen again (s), exponential: 1/e per this long
_DOUBTFUL = 0.0            # above this mismatch, links are no more common than fake ones made by shifting the time
_VAGUEST = 2.5             # never look farther away than this, however uncertain the positions are (m)
_COARSE = 0.15             # error of the closest approach when only checking every 1/30 s (m, std dev per axis)
_BOTH = 0.05               # flights of one ball overlap by at most this (s, 3 frames); any longer and it is two balls
# unless they stay this close (m; a ball is 0.15 wide, so two don't fit), then up to _LONGER (s)
_ONE_PLACE, _LONGER = 0.14, 0.5
_CERTAIN = 0.1             # if they overlap, positions must be this accurate (m) to tell one ball from two in a row
_RIM = 0.07                # longest time from dropping to opening height until hitting the rim (s)
_UNLIKELY = 0.02
_LINGER = 0.2              # mean time between last seeing a ball and seeing it bounce back up (s)
_SHIFTS = 0.4              # how far from its landing point a ball bounces up (m, std dev per axis)
_SPILLS = 0.1              # at least this share bounces back up, even when landing in the middle of the opening
_SINKS = (1.35, 1.70)      # heights where a sinking ball is last seen (m): funnel bottom to one ball below the opening
_WALL = 0.03               # and at least this far from the funnel wall (m)
_SUNK = 0.95               # share of balls seen sinking that really stayed in
_ALONG_FUNNEL = np.arange(-0.7, 0.7, 0.03)      # distances from the HUB center to check along a line of sight (m)
_ARRIVALS = 4.0            # balls arriving per second at one HUB, roughly
_MISSED = 0.05             # share of them not seen, plus the share of the space above the opening that no view can see
_RELEASE = 0.55            # an unseen launch is traced back to this height (m); robots mostly release at 0.4 to 0.8
_LOW = 1.1                 # a flight that starts below this (m), rising faster than _RISING (m/s), includes its launch
_RISING = 1.5
_LONGEST = 1.6             # longest time a ball is in the air (s)
_FALLS = 2.2               # follow a ball lost in mid-flight forward by at most this much (s)
_BLOCKED = 1.0             # unseen launch: look back this long (s) for a flight cut off by the scoreboard or graphics
_ASTRAY = 4.0              # a short flight seen in one view can be this far off in depth (m); skip only what is farther
_REJOINED = 0.8            # share of matches that are really one ball; flights taken from other times match 20% too
# log evidence for joining at which the probability is down to half, and the further drop that cuts
# the odds to 1/e; a ball that grazed something fits a bit worse, so joining need not fit better
_DOUBT, _SOFT = -38.0, 8.0
_MEANT = 2.0               # landing this close to a HUB center counts as aimed at it (m)
_FAST = (3.5, 15.0)        # plausible launch speeds (m/s)

Visible = Callable[[BallFlight, np.ndarray], np.ndarray]      # (flight, times) -> whether the ball should be visible
Sighting = tuple[str, np.ndarray, float, float]               # view, camera position, first and last time it was seen
Seen = Callable[[BallFlight], Sequence[Sighting]]
Hidden = Callable[[str], float]                               # alliance -> share above its HUB opening no view can see
Aloft = Callable[[BallFlight], float]                         # flight -> log-odds of flying over rolling on the floor
Overlooked = Callable[[Sequence[BallFlight]], Collection[str]]     # flights of a ball -> views that should have seen it
Rejoined = Callable[[BallFlight, BallFlight], float]               # two flights -> log evidence for one path over two

_ALONG, _ACROSS = ndtri((np.arange(21) + 0.5) / 21), ndtri((np.arange(5) + 0.5) / 5)


@dataclass(frozen=True)
class Arrival:
    """A flight's first contact with the HUB from above."""

    alliance: str
    time: float                # seconds
    # opening: the bottom of the ball came down to the height of the opening. net: it touched the net at the
    # back. behind: it hit the net from outside. funnel: it was already in the funnel when first seen. lost: it
    # was lost in mid-flight and its path was followed forward (see landing; never used in Shot.arrival).
    surface: str
    place: np.ndarray          # HUB coordinates: toward the alliance wall, sideways, height above the floor (m)
    margin: float              # distance inside the edge of the opening, or of the net (m); negative outside
    velocity: np.ndarray       # field coordinates (m/s)
    cov: np.ndarray            # covariance of the first two axes of place (m^2)

    @property
    def angle(self) -> float:
        """Angle below horizontal at which it comes down (deg)."""
        return float(np.degrees(np.arctan2(-self.velocity[2], np.hypot(*self.velocity[:2]))))

    @property
    def sigma(self) -> float:
        """Standard deviation of the landing point in its least certain direction (m)."""
        return float(np.sqrt(np.linalg.eigvalsh(self.cov)[-1]))


@dataclass(frozen=True)
class Launch:
    time: float
    place: np.ndarray          # field coordinates (m)
    velocity: np.ndarray
    alliance: str              # whose HUB it was shot at; if it never got there, judged by where it would land
    seen: bool                 # launch actually seen, not traced back from later in the flight
    human: bool = False

    @property
    def speed(self) -> float:
        return float(np.linalg.norm(self.velocity))

    @property
    def elevation(self) -> float:
        """Launch angle above horizontal (deg)."""
        return float(np.degrees(np.arcsin(self.velocity[2] / self.speed)))

    @property
    def distance(self) -> float:
        """Horizontal distance to the HUB center (m)."""
        return float(np.linalg.norm(self.place[:2] - field.hub_center(self.alliance)))


@dataclass(frozen=True)
class Shot:
    """One ball, from launch to finish."""

    flights: tuple[int, ...]   # indices of its flights, in order
    launch: Launch | None
    arrival: Arrival | None    # last contact with the HUB; None if it never got there
    goal: float                # probability that it scored
    overlooked: tuple[str, ...] = ()
    # if the launch wasn't seen: earlier flights it may follow, each with a probability; it bounced up
    # in the funnel or was hidden in between
    before: tuple[tuple[int, float], ...] = ()


def read(balls: Sequence[BallFlight], visible: Visible | None = None, seen: Seen | None = None,
         hidden: Hidden | None = None, aloft: Aloft | None = None, overlooked: Overlooked | None = None,
         rejoined: Rejoined | None = None) -> list[Shot]:
    """Find every launch and every ball that reached a HUB, sorted by time.

    balls must be sorted by start time. Leaving out an argument skips its check:
    - visible: every ball counts as always visible
    - seen: balls sinking into the funnel are not recognized
    - hidden: the space above the opening counts as fully visible
    - aloft: every flight counts as really flying
    - overlooked: it doesn't matter whether other views saw the ball
    - rejoined: no search for the cut-off earlier part of a ball whose launch wasn't seen
    """
    arrivals = [arrival(ball, _until(ball, visible)) for ball in balls]
    flying = [k for k, (ball, hit) in enumerate(zip(balls, arrivals))
              if aloft is None or aloft(ball) + _COINCIDENCE * (hit is not None and hit.margin > 0) > 0]
    if not flying:
        return []
    balls, arrivals = [balls[k] for k in flying], [arrivals[k] for k in flying]
    after = _chain(balls, arrivals)
    later = {j for j, *_ in after.values()}
    whole = []
    for first in range(len(balls)):
        if first in later:
            continue
        flights, parts, hits = [first], [balls[first]], [arrivals[first]]
        while flights[-1] in after:
            following, *joint = after[flights[-1]]
            flights.append(following)
            parts.append(_from_there(parts[-1], balls[following], *joint))
            hits.append(arrival(parts[-1], _until(parts[-1], visible)))
        start = launch(balls[first], next((hit.alliance for hit in hits if hit is not None), None))
        views = {view for part in parts for view in part.views}
        if start is not None and start.seen and _must_pass(start) and len(views) < 2:
            hits = [None] * len(hits)            # poor depth with one view: it probably passed in front or behind
        whole.append((flights, parts, hits, start))
    unknown = [flights[0] for flights, *_, start in whole if start is None]
    popped = dict(zip(unknown, _from_funnel([balls[k] for k in unknown])))
    sightings = [seen(ball) if seen else [] for ball in balls]
    trips = [_follow(flights, parts, hits, start, sightings[flights[0]], sightings[flights[-1]], popped.get(flights[0]))
             for flights, parts, hits, start in whole]
    shots = _hand_over(trips, hidden)
    if overlooked is not None:
        shots = [replace(shot, overlooked=tuple(sorted(overlooked([balls[k] for k in shot.flights])))) for shot in shots]
        shots = [shot for shot in shots if not _imagined(shot, {view for k in shot.flights for view in balls[k].views})]
    if rejoined is not None:
        shots = [shot if shot.launch is not None else replace(shot, before=_blocked(shot, balls, rejoined)) for shot in shots]
    return [replace(shot, flights=tuple(flying[k] for k in shot.flights), before=tuple((flying[k], chance) for k, chance in shot.before))
            for shot in shots]


def _blocked(shot: Shot, balls: Sequence[BallFlight], rejoined: Rejoined) -> tuple[tuple[int, float], ...]:
    """Which earlier flights a ball with an unseen launch may continue, and how probable each is.

    It may be on the same path as an earlier flight and was only hidden by the scoreboard or other graphics in between.
    If not, it may still have bounced up in the funnel. This is only used to tell who shot it and never changes the
    count: even if the earlier flight is really the ball just ahead, both were shot from the same place.
    """
    ball = balls[shot.flights[0]]
    here, best = ball.flight.position(ball.start)[0], (-np.inf, -1)
    for k, other in enumerate(balls):
        if other.start >= ball.start - _BOTH:
            break
        lately = ball.start - _BLOCKED < other.end < ball.start + 2 * _BOTH
        if lately and k not in shot.flights and np.linalg.norm(other.flight.position(ball.start)[0] - here) < _ASTRAY:
            best = max(best, (rejoined(other, ball), k))
    joined = _REJOINED * expit((best[0] - _DOUBT) / _SOFT)
    links = [(k, chance * (1 - joined)) for k, chance in shot.before] + [(best[1], joined)]
    return tuple((k, float(chance)) for k, chance in links if chance > _UNLIKELY)


def _imagined(shot: Shot, views: set[str]) -> bool:
    """Whether the ball isn't real: only one view saw it, others should have, and it probably didn't score.

    Most of these are different balls in a pile joined into one line, or pieces of a bounced ball placed at the wrong
    depth. A ball the main view saw is kept unless it was launched from outside its own zone: there are no piles inside,
    so the small views probably just missed it. views are the views that saw it.
    """
    if not shot.overlooked or len(views) > 1 or shot.goal > 0.5:
        return False
    return "main" not in views or (shot.launch is not None and _must_pass(shot.launch))


@dataclass(frozen=True)
class _Origin:
    """Where a ball starts if it bounced up in the funnel.

    chance is the probability that it did, alliance is whose HUB, and place and cov are its horizontal position and
    covariance in HUB coordinates.
    """

    chance: float
    alliance: str
    place: np.ndarray
    cov: np.ndarray


@dataclass(frozen=True)
class _Trip:
    """One ball from start to finish, before it is compared with the others."""

    shot: Shot
    origin: _Origin | None
    begin: float
    end: float
    first: Sequence[Sighting]  # when each view saw the first and the last flight
    last: Sequence[Sighting]
    stays: float               # probability that it ended up in the HUB, even if only seen sinking, with no arrival
    entry: Arrival | None      # if only seen sinking: the arrival to use in case it is the one that was missed


def _follow(flights: list[int], parts: list[BallFlight], hits: list[Arrival | None], start: Launch | None,
            first: Sequence[Sighting], last: Sequence[Sighting], origin: _Origin | None) -> _Trip:
    """Decide whether a ball ended up in the HUB, from its flights, arrivals and launch.

    first and last are when each view saw its first and last flight.
    """
    begin, end = parts[0].start, parts[-1].end
    sunk = _sinks(parts[-1], last)
    touched = [k for k, hit in enumerate(hits) if hit is not None]
    chance, hit, entry = 0.0, None, None
    if touched:
        k = touched[-1]
        hit = hits[k]
        if sunk and k < len(parts) - 1:
            chance = _SUNK
        elif not any(_rises(part) for part in parts[k + 1:]):         # if one rises and never lands, it bounced away
            # if it was seen sinking, seeing it after the arrival is not a bad sign
            part = replace(parts[k], end=min(end, hit.time) if sunk else end)
            chance = _chance(part, hit, aimed=False)
            if k == 0:                           # only a ball shot straight in was aimed, not one from the funnel
                direct = 1.0 if origin is None else 1 - origin.chance
                chance += direct * (_chance(part, hit, aimed=True) - chance)
    elif sunk and origin is not None:
        place = np.array([*origin.place, field.HUB_OPENING_HEIGHT])
        entry = Arrival(origin.alliance, begin, "funnel", place, float(field.catch_margin(place)),
                        parts[0].flight.velocity(begin)[0], origin.cov)
    shot = Shot(tuple(flights), start, hit, chance)
    stays = max(chance, _SUNK) if sunk else chance
    return _Trip(shot, origin, begin, end, first, last, stays, entry)


def _hand_over(trips: list[_Trip], hidden: Hidden | None) -> list[Shot]:
    """A ball that bounces up in the funnel is one that went in earlier, so it takes over that ball's score.

    This keeps one ball from being counted twice. If no earlier ball fits, an arrival was missed, and a ball seen
    sinking then counts by itself. A ball rolling in the funnel gets hidden and reappears, and each view sees its own
    part, so the same ball can show up several times. It has to be traced back to the first time.
    """
    shots = [trip.shot for trip in trips]
    hits = [trip.shot.arrival or trip.entry for trip in trips]
    inside = np.array([k for k, hit in enumerate(hits) if hit is not None], dtype=int)
    time = np.array([hits[k].time for k in inside])
    side = np.array([hits[k].alliance for k in inside])
    place = np.array([hits[k].place[:2] for k in inside]).reshape(-1, 2)
    cov = np.array([hits[k].cov for k in inside]).reshape(-1, 2, 2)
    end = np.array([trips[k].end for k in inside])
    stays = np.array([trips[k].stays for k in inside])
    goal = np.array([shots[k].goal for k in inside])
    # how likely a later bounce is this ball; one still seen after arriving must really have stayed in
    here = np.where(end - time < _STILL_SEEN, 1.0, stays)
    same = np.eye(len(inside))                                   # probability that balls i and j are really one ball
    for k, trip in enumerate(trips):
        origin = trip.origin
        if origin is None:
            continue
        lag = np.maximum(trip.begin - end, 0.0)
        near = np.flatnonzero((inside < k) & (side == origin.alliance) & (time < trip.begin + _BOTH) & (lag < 6 * _LINGER))
        near = near[[not _together(trips[other].last, trip.first) for other in inside[near]]]
        spread = cov[near] + origin.cov + np.eye(2) * _SHIFTS**2
        apart = place[near] - origin.place
        unlike = (apart * np.linalg.solve(spread, apart[..., None])[..., 0]).sum(axis=1)
        density = np.exp(-lag[near] / _LINGER - 0.5 * unlike) / (_LINGER * 2 * np.pi * np.sqrt(np.linalg.det(spread)))
        likely = density * np.maximum(1 - stays[near], _SPILLS) * here[near]
        missed = _MISSED if hidden is None else min(_MISSED + hidden(origin.alliance), 1.0)
        unseen = _ARRIVALS * missed * _SPILLS                    # the opening is about 1 m^2, so this is also per m^2
        total = likely.sum() + unseen
        # probability that each was its previous arrival; for earlier ones, see that ball's own before
        last = origin.chance * likely / total
        shots[k] = replace(shots[k], before=tuple((shots[other].flights[0], float(chance))
                                                  for other, chance in zip(inside[near], last) if chance > _UNLIKELY))
        who = last @ same[near]                                  # probability that it is the same ball as each of them
        here *= 1 - who                                          # a later bounce has to start from where it was last
        # Balls that stayed in but aren't counted in their own entry (seen sinking back, with no recorded
        # arrival) still count for the original ball.
        uncounted = trip.stays - trip.shot.goal
        goal *= 1 - who * (1 - uncounted)
        # part of its score is still with earlier balls; noted, so a later bounce takes that away too
        if trip.entry is not None:
            i = np.searchsorted(inside, k)
            same[i] += who
            goal[i] = origin.chance * trip.stays * unseen / total
    for k, chance in zip(inside, goal):
        if shots[k].arrival is not None or chance > _UNLIKELY:
            shots[k] = replace(shots[k], arrival=hits[k], goal=float(chance))
    return [shot for shot in shots if shot.launch is not None or shot.arrival is not None]


def _together(one: Sequence[Sighting], other: Sequence[Sighting]) -> bool:
    """Whether some view saw both flights at the same time, which makes them two balls.

    Flights seen by different views can still be one ball.
    """
    return any(view == another and min(stop, end) - max(start, begin) > _BOTH
               for view, _, start, stop in one for another, _, begin, end in other)


def _from_funnel(balls: Sequence[BallFlight]) -> list[_Origin | None]:
    """How probable it is that each of these balls, whose launch wasn't seen, bounced up in the funnel.

    The less certain the position, the less it says.
    """
    begins = origins.of(balls)
    chance = begins.chance(origins.FUNNEL)
    place, unsure = begins.begin(origins.FUNNEL)
    return [None if chance[k] < _UNLIKELY else _Origin(float(chance[k]), str(begins.alliance[k]), place[k, :2], unsure[k, :2, :2])
            for k in range(len(balls))]


def _sinks(ball: BallFlight, seen: Sequence[Sighting]) -> bool:
    """Whether the ball was sinking into the funnel when it was last seen.

    Once a ball is in the funnel, often only one view still sees it and depth is poor, so this only looks at lines of
    sight: in every view that saw it, the line has to pass through the funnel at least one ball below the opening, and
    the ball has to be moving down. If its position is well known, it also has to be in the funnel and not dropping in
    front of it.
    """
    end = np.array([ball.end])
    unsure = ball.flight.position_sigma(end).max()
    if unsure < _CERTAIN:
        place = ball.flight.position(end)
        if field.opening_margin(place, "blue" if place[0, 0] > 0 else "red")[0] < -3 * unsure:
            return False
    for _, camera, _, moment in seen:
        place = ball.flight.position(np.array([moment - 1 / 30, moment]))
        alliance = "blue" if place[1, 0] > 0 else "red"
        sight = place - camera
        sight /= np.hypot(sight[:, 0], sight[:, 1])[:, None]
        if sight[1, 2] >= sight[0, 2]:
            return False
        away = np.hypot(*(field.hub_center(alliance) - camera[:2])) + _ALONG_FUNNEL
        path = camera + sight[1] * away[:, None]
        inside = field.opening_margin(path, alliance) > _WALL
        if not (inside & (path[:, 2] > _SINKS[0]) & (path[:, 2] < _SINKS[1])).any():
            return False
    return len(seen) > 0


def _until(ball: BallFlight, visible: Visible | None) -> float:
    """Latest time this flight may be extrapolated to (s).

    Time spent behind the scoreboard or out of frame doesn't count toward _LATE, because the ball can't be seen there.
    """
    usual = ball.end + _LATE
    if visible is None or ball.flight.position(np.array([usual]))[0, 2] < field.HUB_OPENING_HEIGHT:
        return usual
    moments = np.arange(ball.end, ball.end + _LONGEST, 1 / flight.FPS)
    missed = np.cumsum(visible(ball, moments)) / flight.FPS
    return float(moments[min(np.searchsorted(missed, _LATE), len(moments) - 1)])


def arrival(ball: BallFlight, until: float | None = None) -> Arrival | None:
    """Where this flight first touches the HUB from above; None if it doesn't or its position is too uncertain.

    until is the latest time to extrapolate to.
    """
    seconds = np.arange(ball.start, ball.end + _LATE if until is None else until, _STEP)
    path = ball.flight.position(seconds)
    if path[:, 2].max() < field.HUB_TOUCH_HEIGHT:
        return None
    found = [one for alliance in field.ALLIANCES if (one := _touch(ball, seconds, path, alliance)) is not None]
    nearest = max(found, key=lambda one: one.margin, default=None)
    return nearest if nearest is not None and nearest.sigma < _VAGUE else None


def _touch(ball: BallFlight, seconds: np.ndarray, path: np.ndarray, alliance: str) -> Arrival | None:
    """Like arrival, but only for this alliance's HUB. path is where the ball is at each of seconds."""
    place = field.to_hub(path, alliance)
    u, v, z = place.T
    back, half_width = field.net_at(z)
    beside = (z > field.HUB_TOUCH_HEIGHT) & (z < field.NET_TOP)
    ahead, between = u > back + field.BALL_RADIUS, np.abs(v) < half_width - field.BALL_RADIUS
    # The net at the back spans the two posts; the side nets only exist behind the posts.
    behind_net, beside_net = beside & (np.abs(v) < half_width), beside & (u < field.net_side(z))

    def first(before: np.ndarray, now: np.ndarray) -> int:
        """First step where now is true and before was true one step earlier; len(z) if there is none."""
        index = np.flatnonzero(before[:-1] & now[1:])
        return int(index[0]) + 1 if len(index) else len(z)

    touched = {
        "opening": first(z > field.HUB_TOUCH_HEIGHT, z <= field.HUB_TOUCH_HEIGHT),
        "net": min(first(ahead, ~ahead & behind_net), first(between & ahead, ~between & ahead & beside_net)),
        "behind": min(first(~ahead, ahead & behind_net), first(~between & ahead, between & ahead & beside_net)),
    }
    surface = min(touched, key=touched.get)
    k = touched[surface]
    if k == len(z):
        return None
    if surface == "opening":
        margin = float(field.catch_margin(place[k]))
    else:
        margin = float(min(half_width[k] - abs(v[k]), field.NET_TOP - z[k])) * (1 if surface == "net" else -1)
    if margin < -_FAR:
        return None
    return _arrived(ball, float(seconds[k]), alliance, surface, place[k], margin)


def _arrived(ball: BallFlight, moment: float, alliance: str, surface: str, place: np.ndarray, margin: float) -> Arrival:
    velocity = ball.flight.velocity(moment)[0]
    along = np.eye(3)
    if surface in ("opening", "lost"):           # an error in height moves the landing point along the path
        along[:, 2] -= velocity / min(velocity[2], -0.5)
    cov = (along @ ball.flight.position_cov(moment)[0] @ along.T)[:2, :2]
    return Arrival(alliance, moment, surface, place, margin, velocity, cov)


def landing(ball: BallFlight, alliance: str) -> Arrival | None:
    """Where on the alliance's HUB a ball lost in mid-flight would come down, following its path forward. None if it was
    already below the opening when it was lost, or was not heading there.
    """
    seconds = np.arange(ball.end, ball.end + _FALLS, _STEP)
    path = ball.flight.position(seconds)
    below = (path[:, 2] < field.HUB_TOUCH_HEIGHT) & (ball.flight.velocity(seconds)[:, 2] < 0)
    k = int(below.argmax())
    if below[0] or not below[k]:
        return None
    place = field.to_hub(path[k], alliance)
    return _arrived(ball, float(seconds[k]), alliance, "lost", place, float(field.catch_margin(place)))


def _chance(ball: BallFlight, hit: Arrival, aimed: bool) -> float:
    """Probability that this arrival goes in. aimed means it came straight from a robot, not off a bounce."""
    if hit.surface == "behind":
        return 0.0
    if hit.surface == "net":
        return float(_NET_HOLDS * ndtr(hit.margin / np.hypot(_EDGE, hit.sigma)))
    centre, cov = hit.place[:2], hit.cov
    chance = _falls_in(centre, cov)
    if aimed:
        # The less certain the position, the more this leans on where balls aimed at the HUB usually land.
        # Well-measured balls are not affected.
        total = cov + np.eye(2) * _AIM_SPREAD**2
        away = _AIM - centre
        gain = cov @ np.linalg.inv(total)
        likely = _AIMED * np.exp(-0.5 * away @ np.linalg.solve(total, away)) / (2 * np.pi * np.sqrt(np.linalg.det(total)))
        stray = (1 - _AIMED) / _AROUND
        chance = (likely * _falls_in(centre + gain @ away, cov - gain @ cov) + stray * chance) / (likely + stray)
    if ball.end - hit.time > _STILL_SEEN:
        chance = chance * _STILL_SEEN_ODDS / (chance * _STILL_SEEN_ODDS + 1 - chance)
    return float(chance)


def _falls_in(centre: np.ndarray, cov: np.ndarray) -> float:
    """Probability of falling into the funnel when the landing point is distributed as (centre, cov)."""
    size, axes = np.linalg.eigh(cov)
    long, short = (axes[:, k] * np.sqrt(max(size[k], 0.0)) for k in (1, 0))
    places = centre + _ALONG[:, None, None] * long + _ACROSS[None, :, None] * short
    return float(ndtr(field.catch_margin(places) / _EDGE).mean())


def _chain(balls: Sequence[BallFlight], arrivals: Sequence[Arrival | None]) -> dict[int, tuple[int, float, bool]]:
    """For each flight, the one that follows it, when they meet, and whether the ball bounced there.

    A flight continues as another when the ball was hidden in between, or when it hit something.
    """
    params = np.array([ball.flight.params for ball in balls])
    cov = np.array([ball.flight.cov * max(ball.flight.chi2, 1.0) for ball in balls])
    t0, start, end = np.ascontiguousarray(np.array([(ball.flight.t0, ball.start, ball.end) for ball in balls]).T)
    # A ball that has dropped below the opening doesn't bounce back out, so one that later drops out of an exit
    # can't be its next flight.
    until = np.array([np.inf if hit is None else hit.time + _RIM for hit in arrivals])
    after: dict[int, tuple[int, float, bool]] = {}
    taken = set()
    for _, i, j, moment, bounced in sorted(_joints(params, cov, t0, start, end, until)):
        if i not in after and j not in taken:
            after[i] = j, moment, bounced
            taken.add(j)
    return after


@njit(cache=True)
def _joints(params, cov, t0, start, end, until):
    """Pairs of flights that may be one ball: (mismatch, i, j, when they meet, bounced), with j following i.

    start must be in increasing order. mismatch is -2 times the log of the probability density of the gaps in position,
    velocity and time, so very uncertain flights that fit anything are penalized too.
    """
    first, path = paths(params, t0, start, end, _GAP + 2 * _BOTH)
    leaves = [flight.state(params[i], cov[i], end[i] - t0[i])[1] for i in range(len(t0))]
    enters = [flight.state(params[i], cov[i], start[i] - t0[i])[1] for i in range(len(t0))]
    found = []
    for i in range(len(t0)):
        for j in range(max(np.searchsorted(start, end[i] - _LONGER), i + 1), len(t0)):
            if start[j] > end[i] + _GAP:
                break
            if end[j] <= end[i]:
                continue
            if start[j] < end[i] - _BOTH:
                widest = 0.0
                for k in range(int(np.floor(start[j] * 30)), int(np.ceil(end[i] * 30)) + 1):
                    widest = max(widest, ((path[i][k - first[i]] - path[j][k - first[j]]) ** 2).sum())
                if widest > _ONE_PLACE**2:
                    continue
            begin, stop = min(end[i], start[j]) - _BOTH, min(max(end[i], start[j]), until[i]) + _BOTH
            nearest, around = 2 * _ALIKE, 0.0               # coarse pass: every 1/30 s and position only, see _COARSE
            for k in range(int(np.floor(begin * 30)), int(np.ceil(stop * 30)) + 1):
                apart = path[i][k - first[i]] - path[j][k - first[j]]
                if (apart**2).sum() > (_VAGUEST + _COARSE) ** 2:
                    continue
                solved, lower = flight._factor(_drift(leaves[i], k / 30 - end[i]) + _drift(enters[j], k / 30 - start[j])
                                               + np.eye(3) * _COARSE**2)
                unlike = (apart * flight._solve(lower, apart)).sum()
                if solved and unlike < nearest:
                    nearest, around = unlike, k / 30
            if nearest < _ALIKE:
                moments = np.arange(max(around - 1 / 30, begin), min(around + 1 / 30, stop) + 1e-6, 1 / 120)
                best = _meet(moments, params[i], cov[i], t0[i], params[j], cov[j], t0[j], start[j] - end[i])
                if best[0] < _DOUBTFUL:
                    found.append((best[0], i, j, best[1], best[2]))
    return found


@njit(cache=True)
def _drift(cov, seconds):
    """Covariance of the position after this many seconds, if position and velocity now have covariance cov."""
    grows = cov[:3, 3:] * seconds
    return cov[:3, :3] + grows + grows.T + cov[3:, 3:] * seconds**2


@njit(cache=True)
def _meet(moments, a, a_cov, a_begin, b, b_cov, b_begin, gap):
    """The most likely way for a to continue as b at one of moments: (mismatch, moment, bounced).

    mismatch is infinite if nothing fits. gap is the time from the end of a to the start of b. Two balls seen at the
    same time flying the same way are usually two in a row, not one that was hidden, unless both positions are so
    accurate that there is no room for two.
    """
    best = (np.inf, 0.0, False)
    for moment in moments:
        before, came = flight.state(a, a_cov, moment - a_begin)
        after, goes = flight.state(b, b_cov, moment - b_begin)
        speed = np.sqrt((before[3:] ** 2).sum())
        for bounced in (True, False):
            if not bounced and gap < 0 and np.trace(came[:3, :3] + goes[:3, :3]) > _CERTAIN**2:
                continue
            expected, unsure = _next(before, came, speed, bounced)
            solved, lower = flight._factor(unsure + goes)
            unlike = ((after - expected) * flight._solve(lower, after - expected)).sum()
            total = unlike + 2 * np.log(np.diag(lower)).sum() + 2 * max(gap, 0.0) / _SOON[int(bounced)]
            if solved and unlike < _ALIKE and total < best[0]:
                best = (total, moment, bounced)
    return best


@njit(cache=True)
def _next(state, cov, speed, bounced):
    """Position, velocity and covariance at the start of the next flight, if the previous one ends in (state, cov)."""
    state, cov = state.copy(), cov.copy()
    if bounced:                                  # it can bounce any way, whatever direction it came from
        state[3:] = 0.0
        cov[3:] = 0.0
        cov[:, 3:] = 0.0
    for k in range(3):
        cov[k, k] += _REACH**2
        cov[3 + k, 3 + k] += (_LEFT * speed) ** 2 if bounced else _KEEPS**2
    return state, cov


def _from_there(a: BallFlight, b: BallFlight, moment: float, bounced: bool) -> BallFlight:
    """b, updated with the knowledge that it follows a at this moment."""
    one = a.flight
    state, cov = flight.state(one.params, one.cov * max(one.chi2, 1.0), moment - one.t0)
    return replace(b, flight=b.flight.given(moment, *_next(state, cov, float(np.linalg.norm(state[3:])), bounced)))


def _rises(ball: BallFlight) -> bool:
    """Whether the ball is above the opening at any time while this flight is seen."""
    return bool((ball.flight.position(np.arange(ball.start, ball.end + _STEP, _STEP))[:, 2] > field.HUB_OPENING_HEIGHT).any())


def _inside_hub(path: np.ndarray) -> np.ndarray:
    """Whether these positions are inside the HUB shell, where no robot can be."""
    offset = np.abs(np.abs(path[:, :2]) - (field.HUB_X, 0.0))
    return (offset < field.HUB_HALF_WIDTH).all(axis=1) & (path[:, 2] < field.HUB_OPENING_HEIGHT)


def launch(ball: BallFlight, alliance: str | None = None) -> Launch | None:
    """Where this flight was launched, or None if it doesn't look like a robot or human player launched it.

    alliance is whose HUB it went on to reach, if known.
    """
    moment = np.array([ball.start])
    place, velocity = ball.flight.position(moment)[0], ball.flight.velocity(moment)[0]
    seen = place[2] < _LOW and velocity[2] > _RISING
    path = place[None]
    if not seen:
        seconds = np.arange(ball.start, ball.start - _GAP, -_STEP)
        path = ball.flight.position(seconds)
        # Robots release low and inside the field. Human players throw from outside the alliance wall, so
        # tracing back crosses the wall first.
        low = np.flatnonzero((path[:, 2] <= _RELEASE) | (np.abs(path[:, 0]) > field.HALF_LENGTH))
        if not len(low) or (low[0] > 0 and path[low[0], 2] >= path[0, 2]):
            return None
        moment, path = seconds[low[:1]], path[:low[0] + 1]
        place, velocity = ball.flight.position(moment)[0], ball.flight.velocity(moment)[0]
    if _inside_hub(path).any():                  # dropped out of a HUB exit
        return None
    if velocity[2] < _RISING or not _FAST[0] < np.linalg.norm(velocity) < _FAST[1]:
        return None
    if ball.flight.position_sigma(moment).max() > _VAGUE:
        return None
    if not seen and alliance and field.homeward(place, alliance) < field.ZONE_OUTSIDE:
        return None                              # no shot at the HUB starts in midfield, so it bounced on the way
    return Launch(float(moment[0]), place, velocity, alliance or _heading(ball, float(moment[0])), bool(seen),
                  bool(abs(place[0]) > field.HALF_LENGTH - field.BALL_RADIUS))


def _must_pass(start: Launch) -> bool:
    """Whether it was launched from a place where shooting at the HUB is not allowed.

    Human players throw from outside the alliance wall, so this doesn't apply to them.
    """
    return not start.human and field.homeward(start.place, start.alliance) < field.ZONE_OUTSIDE


def _heading(ball: BallFlight, start: float) -> str:
    """Which side a ball that never reached a HUB was shot toward.

    If it lands close to a HUB, that one. Otherwise it is a pass, and the direction it flies decides.
    """
    path = ball.flight.position(np.arange(start, start + _LONGEST, 1 / 30))
    falling = np.flatnonzero((np.diff(path[:, 2]) < 0) & (path[1:, 2] < field.HUB_OPENING_HEIGHT))
    lands = path[falling[0] + 1 if len(falling) else -1, :2]
    apart = {alliance: float(np.linalg.norm(lands - field.hub_center(alliance))) for alliance in field.ALLIANCES}
    nearest = min(apart, key=apart.get)
    if apart[nearest] < _MEANT:
        return nearest
    return "blue" if lands[0] > path[0, 0] else "red"
