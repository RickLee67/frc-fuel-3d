"""Which team shot each ball, and where all six robots are during the match.

Tracing a 3D flight back shows where on the field the shooter was. At that moment its number is often hard to read,
because another robot is in the way or the bumper is side-on to the camera. So every volley is also used as a clue that
"some robot was here at this time". It goes in together with the robots seen in the three views, and the paths of all
six robots are solved at once (see whereabouts). The shooter is the team that was standing there. When that is unclear,
the probabilities come out about equal instead of a forced guess.

The user can correct what the program got wrong or couldn't recognize (Corrections): which team a robot on screen is, or
who shot a volley. A correction goes back in as a certain fact and everything is solved again. So one correction also
changes that robot's path before and after, and the balls it shot.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field, replace

import numpy as np

from .events import Shot
from .extend import BallFlight
from .field import ALLIANCES, HALF_LENGTH, hub_center
from .shooters import Volley
from .whereabouts import Burst, Pin, Tracks, Whereabouts, certainly

_BREAK = 0.5                         # split a volley at pauses longer than this (s): two robots may have taken turns
# Probability that the shooter is from the other alliance. For balls shot at the HUB that is nearly impossible.
# Of the balls not shot at the HUB, 80% are passes back to their own side. The rest are the other alliance
# missing or clearing balls.
_AWAY = {"hub": 1e-3, "pass": 0.2}
# Balls whose launch wasn't seen: trace them back to see where they came from.
_BACK, _STEP = 1.4, 1 / 60           # how far back to trace at most, and the time step (s)
_MUZZLE, _BODY = 0.75, (0.35, 0.35, 0.3)       # launch height at the robot's center, and standard deviation x, y, z (m)
# where throws from the OUTPOST cross the alliance wall (sideways, height), and their spread (m)
_THROWN, _THROWN_SPREAD = (2.97, 2.71), (0.55, 0.30)
_ELSEWHERE = 0.004                   # a ball that hit something traces back badly, so every candidate keeps this much
_ANYWHERE = 1e10                     # a traced-back variance this large (m^2) means we have no idea where it was
_GLIMPSED = 0.02                     # first seen less than this before going in (s): likely a funnel bounce, not traced
# balls one robot shoots in a row drop in about this far apart: time (s), velocity (m/s), place (m)
_APART_TIME, _APART_SPEED, _APART_PLACE = 0.5, 0.65, 0.55
_ANYWAY = 0.12                       # weight of a ball that is close in time but not in velocity or place
_ANYONE, _LONE_THROW = 0.04, 0.16    # weight with no other shots around; higher for humans, who often throw just one
_STRANGER = 1e-4                     # if nothing points to anyone it is only a guess, so leave a little for unknown
_SAME_FRAME, _SAME_PLACE = 12.0, 1.0      # launches from two runs closer than this (frames, m) can be the same ball


@dataclass(frozen=True)
class Corrections:
    """What the user corrected."""

    teams: dict[str, tuple[str, ...]] = field(default_factory=dict)         # by alliance; if missing, the scoreboard's
    pins: tuple[Pin, ...] = ()
    shooters: dict[int, str | None] = field(default_factory=dict)           # volley -> team; None is a human player


@dataclass(frozen=True)
class Earlier:
    """What the user corrected the last time this video was analyzed.

    Volley numbers can change from one run to the next, so the frame and place of those shots are stored as well.
    """

    frames: int                      # how many frames the video had then
    said: Corrections
    fired: dict[int, np.ndarray]     # corrected volley -> frame, x, y of each ball

    def renumbered(self, shots: Sequence[Shot], volleys: Sequence[Volley], seconds: np.ndarray) -> tuple[Corrections, int]:
        """The corrections with this run's volley numbers, and how many corrected volleys can't be found anymore.

        seconds is the time of every video frame.
        """
        now = np.array([(number, np.searchsorted(seconds, shots[i].launch.time), *shots[i].launch.place[:2])
                        for number, volley in enumerate(volleys) for i in volley.shots]).reshape(-1, 4)
        found: dict[int, str | None] = {}
        lost = 0
        for number, before in self.fired.items():
            apart = np.hypot((now[:, None, 1] - before[:, 0]) / _SAME_FRAME, np.linalg.norm(now[:, None, 2:] - before[:, 1:], axis=2) / _SAME_PLACE)
            again = apart.argmin(axis=0)[apart.min(axis=0) < 1] if len(now) else []
            if len(again):                                                 # each ball votes for its volley in this run
                found[int(np.bincount(now[again, 0].astype(int)).argmax())] = self.said.shooters[number]
            else:
                lost += 1
        return replace(self.said, shooters=found), lost


@dataclass(frozen=True)
class Shooters:
    """Which team shot each ball."""

    teams: tuple[str, ...]
    sides: tuple[str, ...]
    chance: np.ndarray               # (shots, teams) probability
    human: np.ndarray                # (shots,) probability of a human player; the rest up to 1 is unknown

    def team(self, shots: Sequence[int]) -> tuple[str | None, float]:
        """The team that most likely shot these balls, and how sure that is."""
        share = self.chance[list(shots)].mean(axis=0)
        return (self.teams[int(share.argmax())], float(share.max())) if share.any() else (None, 0.0)


def identify(balls: Sequence[BallFlight], shots: Sequence[Shot], volleys: Sequence[Volley], tracks: Tracks, teams: dict[str, Sequence[str]],
             time: np.ndarray, corrections: Corrections = Corrections()) -> tuple[Shooters, Whereabouts]:
    """Which team shot each ball, and where every team was at the moments in time.

    balls are all flights, and teams are the team numbers of each alliance. volleys must have gone through by_whom
    first, which applies what the user corrected about human players.
    """
    names = tuple(team for alliance in teams for team in teams[alliance])
    side = np.array([alliance for alliance in teams for _ in teams[alliance]])
    bursts, fired = [], []
    for number, volley in enumerate(volleys):
        if volley.human:
            continue
        away = _AWAY[volley.target]
        prior = np.where(side == volley.alliance, 1 - away, away)
        says = certainly(corrections.shooters[number], names) if number in corrections.shooters else np.log(prior / prior.sum())
        for part in _parts(shots, volley):
            fired.append([volley.shots[k] for k in part])
            bursts.append(Burst(np.array([shots[i].launch.time for i in fired[-1]]), volley.path[part], says))
    where, share = tracks.solve(names, side, bursts, time, corrections.pins)

    chance = np.zeros((len(shots), len(names) + 1))                    # the last column is the human player
    chance[[i for volley in volleys if volley.human for i in volley.shots], -1] = 1.0
    for mine, row in zip(fired, share):
        chance[mine, :-1] = row
    _credit_glimpses(balls, shots, volleys, where, side, chance)
    return Shooters(names, tuple(side.tolist()), chance[:, :-1], chance[:, -1]), where


def by_whom(shots: Sequence[Shot], volleys: Sequence[Volley], corrections: Corrections) -> list[Volley]:
    """Mark which volleys a human player threw: as the user corrected, otherwise as the program judged."""
    return [replace(volley, human=corrections.shooters[number] is None if number in corrections.shooters
                    else shots[volley.shots[0]].launch.human) for number, volley in enumerate(volleys)]


def _parts(shots: Sequence[Shot], volley: Volley) -> list[np.ndarray]:
    """Split a volley where the shooting paused. Each part holds positions within the volley."""
    times = np.array([shots[i].launch.time for i in volley.shots])
    return np.split(np.arange(len(times)), np.flatnonzero(np.diff(times) > _BREAK) + 1)


def _credit_glimpses(balls: Sequence[BallFlight], shots: Sequence[Shot], volleys: Sequence[Volley], where: Whereabouts, side: np.ndarray,
                     chance: np.ndarray) -> None:
    """Share out balls whose launch wasn't seen, by where they came from and who was shooting then.

    Balls that drop into the HUB with a similar time, velocity and place usually come from one robot shooting in a row,
    but that can't separate two robots standing together. Tracing the ball back to see which robot it passes can. A ball
    that hit something on the way doesn't trace back well, though, so robots it didn't pass keep a small probability
    too. A ball first seen in the funnel is judged by time alone. If it is probably the same ball as an earlier one (see
    events.Shot.before), it goes to whoever shot that one.

    The constants were tuned on 49 matches, with more than ten thousand balls whose shooter is known. When a flight was
    broken in two, only the later part was used; when it wasn't, the part with the launch was cut off. The cases were
    weighted to be as hard as the real ones. In matches not used for tuning, 81% went to the right team. As another
    check, 75 random balls whose launch really wasn't seen were read from the video by an AI model, and 60 agreed (80%).
    Some of the rules were changed after seeing part of these balls, so that is only a rough check.
    """
    known = [i for volley in volleys for i in volley.shots]
    whole = {k: i for i, shot in enumerate(shots) for k in shot.flights}
    alone = np.append(np.full(len(side), _ANYONE), _LONE_THROW)
    for alliance in ALLIANCES:
        here = np.flatnonzero([shot.arrival is not None and shot.arrival.alliance == alliance for shot in shots])
        told = np.isin(here, known)
        whose = chance[here[told]]
        arrivals = [shots[i].arrival for i in here[told]]
        time = np.array([arrival.time for arrival in arrivals])
        velocity = np.array([arrival.velocity for arrival in arrivals]).reshape(-1, 3)
        place = np.array([arrival.place[:2] for arrival in arrivals]).reshape(-1, 2)
        fair = np.append(np.where(side == alliance, 1.0, _AWAY["hub"]), 1.0)
        for i in here[~told]:                                # in time order, so the earlier balls already have a team
            ball, arrival = balls[shots[i].flights[0]], shots[i].arrival
            if arrival.time - ball.start < _GLIMPSED:
                alike, came = 0.0, _ELSEWHERE
            else:
                unlike = ((velocity - arrival.velocity) ** 2).sum(axis=1)
                apart = ((place - arrival.place[:2]) ** 2).sum(axis=1)
                alike = np.exp(-(unlike / _APART_SPEED**2 + apart / _APART_PLACE**2) / 2)
                came = _came_from(ball, where, alliance)
            together = np.exp(-((time - arrival.time) / _APART_TIME) ** 2 / 2)
            share = fair * ((together * (alike + _ANYWAY)) @ whose + alone) * came
            # How likely this is the same ball as each earlier one, and who shot that one (skipped if unknown).
            # Only what is left over is judged as above.
            earlier = [(same, chance[whole[k]]) for k, same in shots[i].before if k in whole and chance[whole[k]].any()]
            rest = 1 - sum(same for same, _ in earlier)
            chance[i] = rest * share / (share.sum() + _STRANGER) + sum(same * theirs for same, theirs in earlier)


def _came_from(ball: BallFlight, where: Whereabouts, alliance: str) -> np.ndarray:
    """Trace a flight back and score how well it fits a launch from each team's robot.

    The last entry is for the human player at the OUTPOST of alliance.
    """
    moments = ball.start - np.arange(0, _BACK, _STEP)
    path = ball.flight.position(moments)
    cov = ball.flight.position_cov(moments)
    near = np.full(len(where.place) + 1, _ELSEWHERE)
    for team, (place, sigma) in enumerate(zip(where.place, where.sigma)):
        x, y, unsure = (np.interp(moments, where.time, one) for one in (*place.T, sigma))
        spread = cov + np.diag(_BODY) ** 2
        spread[:, (0, 1), (0, 1)] += unsure[:, None] ** 2
        apart = path - np.column_stack([x, y, np.full_like(x, _MUZZLE)])
        near[team] += _likely(apart, spread).sum() * _STEP
    near[-1] += _over_the_wall(ball, alliance)
    return near


def _over_the_wall(ball: BallFlight, alliance: str) -> float:
    """How well a flight fits a throw over the alliance wall by the human player at the OUTPOST of alliance."""
    sign = np.sign(hub_center(alliance)[0])
    turn = np.diag([sign, sign, 1.0])        # turn it so the alliance wall is at +x and the OUTPOST at +y
    # It may already be outside the wall when first seen, so look back from the last time it was seen.
    moments = np.concatenate([np.arange(ball.end, ball.start, -_STEP), ball.start - np.arange(0, _BACK, _STEP)])
    turned = ball.flight.position(moments) @ turn
    beyond = turned[:, 0] > HALF_LENGTH
    if beyond.any():
        last = beyond.argmax()               # moments run backwards, so the first one outside is just before it came in
        velocity = ball.flight.velocity(moments[last])[0] @ turn
        if velocity[0] < -1:                 # only a ball flying into the field was thrown in
            # how an error in position shifts where it crosses the wall
            onto = np.column_stack([-velocity[1:] / velocity[0], np.eye(2)]) @ turn
            unsure = onto @ ball.flight.position_cov(moments[last])[0] @ onto.T
            return _likely(turned[last, 1:] - _THROWN, unsure + np.diag(_THROWN_SPREAD) ** 2) / -velocity[0]
    return 0.0


def _likely(apart: np.ndarray, spread: np.ndarray) -> np.ndarray:
    """Likelihood of being off by apart when the error has covariance spread.

    It is only compared with other values from here, so the constant factor is left out. An unknown position counts as
    impossible: a robot that is never seen is nan, and tracing back a very odd flight gives errors too large to compute.
    """
    known = np.isfinite(apart).all(axis=-1) & (np.trace(spread, axis1=-2, axis2=-1) < _ANYWHERE)
    spread = np.where(known[..., None, None], spread, np.eye(spread.shape[-1]))
    unlike = (apart * np.linalg.solve(spread, apart[..., None])[..., 0]).sum(axis=-1)
    return np.where(known, np.exp(-unlike / 2) / np.sqrt(np.linalg.det(spread)), 0.0)
