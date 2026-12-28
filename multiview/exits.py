"""Look at the balls a second time, when they drop out of the HUB exits.

The official sensors are in the exits. The opening and the exits are seen at different times and places, so they go
wrong for different reasons: at the opening it is hard to tell whether a near miss went in, and at the exits robots and
piles of balls block the view. pairing.py puts both together.

Exit balls come from two sources: flights that look like they start at an exit, and the drops that drops.py finds
directly. The same ball is often found both ways, and can even be several flights when the views couldn't be linked. So
everything is merged into one list first, and a very small neural network judges how likely each entry is to be real.

The network was trained on matches whose official scores were already known: every time the on-screen score goes up by
one, a ball really dropped out of an exit. The score is never used when analyzing a new match.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace

import numpy as np
from scipy.special import expit

from . import drops, networks, origins, pairing, trails
from .camera import VIEWS
from .drops import Drops
from .events import Shot
from .field import ALLIANCES
from .origins import Origins
from .reconstruct import Reconstruction
from .timebase import TimeBase

_UNLIKELY = 0.02           # skip flights less likely than this to have started at an exit
_SHARE, _ENOUGH = 0.2, 20  # a drop using this share of a flight's detections is the same ball; count this many at most
_NEAR = 0.5                # another entry within this time counts as nearby (s)
_CERTAIN = 1e-4            # leave at least this much doubt, however sure the network is
_WHILE = 0.5               # how far to look either side when measuring how busy it was (std dev, s)


@dataclass(frozen=True)
class Exits:
    """Balls that look like they dropped out of an exit."""

    flight: np.ndarray     # flight index; -1 if it was found directly at an exit and couldn't be linked into a flight
    alliance: np.ndarray
    time: np.ndarray       # when it came out (s)
    chance: np.ndarray     # probability that it really dropped out of an exit
    # (alliance, begin, end) in seconds when no view showed that alliance's exits. Seeing no ball then doesn't
    # mean there was none.
    dark: tuple[tuple[str, float, float], ...] = ()

    def unfilmed(self, alliance: str) -> np.ndarray:
        """Spans (k, 2) when this alliance's exits were not filmed."""
        return np.array([span for side, *span in self.dark if side == alliance]).reshape(-1, 2)


# the exits were not checked
NONE = Exits(np.empty(0, int), np.empty(0, "<U4"), np.empty(0), np.empty(0), tuple((side, -np.inf, np.inf) for side in ALLIANCES))


@dataclass(frozen=True)
class Candidates:
    """The merged list. An entry can have a flight, a directly found drop, or both."""

    # Flights that may start at an exit: where they were first seen, how likely they are from position and
    # velocity alone, and their flight index.
    begins: Origins
    chance: np.ndarray
    number: np.ndarray
    # Drops found directly, and the share of their detections that belongs to the flight of another drop (other)
    # or to a flight that doesn't start at an exit at all (alien).
    fallen: Drops
    other: np.ndarray
    alien: np.ndarray
    # One value per entry: alliance, time, index into the flights and drops above (-1 if none), and how many
    # flights were merged.
    alliance: np.ndarray
    time: np.ndarray
    flight: np.ndarray
    drop: np.ndarray
    parts: np.ndarray


def read(base: TimeBase, found: Reconstruction, shots: Sequence[Shot], first: int = 0, until: float = np.inf) -> Exits:
    """Find the balls that dropped out of the exits.

    shots comes from events.read, first is the video frame where the analysis starts, and nothing after until (s) counts
    (see Scoreboard.cut_short).
    """
    some, dark = candidates(base, found, shots, first), drops.unfilmed(base, found, first, until)
    if not len(some.time):
        return replace(NONE, dark=dark)
    chance = np.clip(expit(networks.score("exits", features(found, some))), _CERTAIN, 1 - _CERTAIN)
    order = np.argsort(some.time, kind="stable")
    order = order[some.time[order] < until]
    return Exits(np.where(some.flight >= 0, some.number[some.flight], -1)[order] if len(some.number) else some.flight[order],
                 some.alliance[order], some.time[order], chance[order], dark)


def candidates(base: TimeBase, found: Reconstruction, shots: Sequence[Shot], first: int = 0) -> Candidates:
    """Balls that may have dropped out of an exit.

    Balls with a known launch are left out, and so is every flight after the first of the same ball.
    """
    balls = found.balls
    launched = {shot.flights[0] for shot in shots if shot.launch is not None}
    known = launched | {k for shot in shots for k in shot.flights[1:]}
    number = np.array([k for k in range(len(balls)) if k not in known], dtype=int)
    begins = origins.of([balls[k] for k in number])
    chance = begins.chance(origins.EXIT)
    keep = np.flatnonzero(chance > _UNLIKELY)
    begins, chance, number = begins.take(keep), chance[keep], number[keep]
    fallen = drops.find(base, found, first, [k for k in launched if len(balls[k].views) > 1])

    length = np.array([min(len(balls[k]), _ENOUGH) for k in number], dtype=float)
    place = {k: i for i, k in enumerate(number.tolist())}
    link: dict[int, tuple[int, int]] = {}                       # flight -> (detections used, by which drop)
    for drop, ball, count in fallen.uses.tolist():
        i = place.get(ball)
        if i is not None and count >= max(2, _SHARE * length[i]) and count > link.get(i, (0, 0))[0]:
            link[i] = count, drop
    members: list[list[int]] = [[] for _ in range(len(fallen))]
    for i, (_, drop) in link.items():
        members[drop].append(i)
    other, alien = np.zeros((2, len(fallen)))
    for drop, ball, count in fallen.uses.tolist():
        i = place.get(ball)
        if i is None:
            alien[drop] = max(alien[drop], count)
        elif link.get(i, (0, -1))[1] != drop:
            other[drop] = max(other[drop], count)
    hits = np.maximum(fallen.hits.sum(axis=1), 1)

    best = [max(mine, key=lambda i: chance[i] * length[i]) if mine else -1 for mine in members]
    lone = np.array([i for i in range(len(number)) if i not in link], dtype=int)
    begun = np.array([balls[k].start for k in number], dtype=float)
    return Candidates(begins, chance, number, fallen, other / hits, alien / hits,
                      np.concatenate([fallen.alliance, begins.alliance[lone]]), np.concatenate([fallen.time - drops.LATE, begun[lone]]),
                      np.concatenate([np.array(best, dtype=int), lone]), np.concatenate([np.arange(len(fallen)), np.full(len(lone), -1)]),
                      np.concatenate([np.array([len(mine) for mine in members], dtype=int), np.ones(len(lone), dtype=int)]))


def features(found: Reconstruction, some: Candidates) -> dict[str, np.ndarray]:
    """Features of every entry, scaled to about 1. The half for a missing flight or drop is 0."""
    flying, fallen = some.flight >= 0, some.drop >= 0
    return {"has_flight": flying.astype(float), "has_drop": fallen.astype(float), "parts": np.minimum(some.parts, 3) - 1.0,
            **_listed(_of_flights(found, some), some.flight), **_listed(_of_drops(some), some.drop), **_of_neighbours(some),
            **trails.features(found, some), "busy": _busy(some)}


def guess(some: Candidates) -> np.ndarray:
    """How real each entry looks from its position and velocity alone. Those not linked into a flight only have their
    votes.
    """
    chance, alone = np.append(some.chance, 0.0)[some.flight], some.flight < 0
    chance[alone] = expit(0.8 * some.fallen.score[some.drop[alone]] - 0.3)
    return chance


def _listed(columns: dict[str, np.ndarray], index: np.ndarray) -> dict[str, np.ndarray]:
    """Turn one value per flight (or drop) into one per entry; entries without one (-1) get 0."""
    return {name: np.append(column, 0.0)[index] for name, column in columns.items()}


def _of_flights(found: Reconstruction, some: Candidates) -> dict[str, np.ndarray]:
    """Features of each flight: how much it looks like it starts at an exit, and how clearly it was seen."""
    balls = [found.balls[k] for k in some.number]
    along, across, height, outward, _, upward = some.begins.state.T
    count = np.array([len(ball) for ball in balls], dtype=float)
    lasts = np.array([ball.end - ball.start for ball in balls], dtype=float)
    early = np.array([sum((found.seconds(view, found.points[view].time[index]) < ball.start + 0.1).sum() for view, index in ball.points.items())
                      for ball in balls], dtype=float)
    ended = np.array([ball.flight.position(np.array([ball.end]))[0, 2] for ball in balls], dtype=float)
    lane = np.abs(across[:, None] - drops.LANES).min(axis=1)
    chance = np.clip(some.chance, 0.001, 0.9995)
    unsure = np.sqrt(np.max([some.begins.cov[:, k, k] for k in range(3)], axis=0)) if len(balls) else np.zeros(0)
    sees = {f"flight_{name}": np.array([view in ball.views for ball in balls], dtype=float) for view, name in zip(VIEWS, ("main", "left", "right"))}
    return {"like_exit": np.log(chance / (1 - chance)) / 4, "frames": np.log(np.maximum(count, 3) / 10), "duration": np.minimum(lasts, 0.8) / 0.3,
            "density": count / np.maximum(lasts, 0.05) / 60, **sees, "start_height": np.clip((height - 0.86) / 0.2, -4, 4),
            "outward": np.clip(-outward - 2, -3, 3), "upward": np.clip(upward / 1.5, -3, 3), "from_exit": np.clip((along + 0.5) / 0.3, -4, 4),
            "from_lane": np.minimum(lane, 1) / 0.15, "sideways": np.minimum(np.abs(across), 2),
            "fit": np.minimum(np.array([ball.flight.chi2 for ball in balls], dtype=float), 4), "unsure": np.log(np.maximum(unsure, 0.005) / 0.05) / 2,
            "early_frames": np.minimum(early, 14) / 5, "end_height": np.clip(ended, -0.5, 1.5)}


def _of_drops(some: Candidates) -> dict[str, np.ndarray]:
    """Features of each direct drop: frames that saw it, how well it fits, and use of another ball's detections."""
    fallen = some.fallen
    each = {f"{title}{name}": np.log1p(seen[:, k]) / scale for title, seen, scale in (("seen_", fallen.hits, 1.0), ("expected_", fallen.wants, 1.5))
            for k, name in enumerate(("main", "left", "right"))}
    hits, wants, speed = fallen.hits.sum(axis=1), fallen.wants.sum(axis=1), (fallen.velocity - drops.SPEED) / drops.SPREAD
    return {"votes": np.arcsinh(fallen.score) / 1.5, "seen_ratio": hits / np.maximum(wants, 1), "seen": np.log1p(hits) / 1.5,
            "expected": np.log1p(wants) / 2, **each, "just_out": np.log1p(fallen.early), "first_seen": np.clip(fallen.first, -0.05, 0.4) / 0.1,
            "last_seen": np.clip(fallen.last, -0.05, 0.45) / 0.2, "off_path": fallen.off * 2, "shared_drop": np.minimum(some.other, 1.5),
            "shared_ball": np.minimum(some.alien, 1.5), "drop_outward": speed[:, 0], "drop_sideways": speed[:, 1], "drop_upward": speed[:, 2]}


def _of_neighbours(some: Candidates) -> dict[str, np.ndarray]:
    """Whether a more solid entry is close by.

    One at the same moment, in the same lane or seen by other views is usually the same ball counted twice.
    """
    fallen = some.drop >= 0
    solid = np.where(some.flight >= 0, 20.0, 0.0)
    solid[fallen] += np.clip(some.fallen.score, -2, 15)
    lane, sees = np.full(len(solid), -1), np.zeros(len(solid), dtype=int)
    lane[fallen] = some.fallen.lane
    sees[fallen] = (some.fallen.hits > 1) @ (1 << np.arange(len(VIEWS)))           # one bit per view
    gaps = np.full((3, len(solid)), 9.0)
    for j in range(len(solid)):
        gap = np.abs(some.time - some.time[j])
        near = np.flatnonzero((gap < _NEAR) & (some.alliance == some.alliance[j]))
        near = near[(solid[near] > solid[j]) | ((solid[near] == solid[j]) & (near < j))]
        same = near[(lane[near] == lane[j]) & fallen[near]] if fallen[j] else near[:0]
        apart = near[((sees[near] & sees[j]) == 0) & (sees[near] > 0)] if sees[j] else near[:0]
        gaps[:, j] = [gap[each].min(initial=9.0) for each in (near, same, apart)]
    return {f"{name}{scale}": np.exp(-gap / scale) for name, gap, scales in zip(("near_", "same_lane_", "other_view_"), gaps, ((0.04, 0.15), (0.06, 0.2), (0.06, 0.2)))
            for scale in scales}


def _busy(some: Candidates) -> np.ndarray:
    """How many other balls per second were dropping out around then, as a log. The more balls, the easier it is to follow
    the wrong one.
    """
    chance, others = np.clip(guess(some), 0.018, 0.97), np.zeros(len(some.time))
    for alliance in ALLIANCES:
        here = some.alliance == alliance
        time, weight = some.time[here], chance[here]
        # the part taken off is the ball itself
        others[here] = pairing.density(time, time, weight, _WHILE) - weight / (_WHILE * np.sqrt(2 * np.pi))
    return np.log((others + 0.3) / 3)
