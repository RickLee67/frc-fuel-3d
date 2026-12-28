"""Judge whether each ball that reached a HUB opening went in.

A ball that comes down in the middle of the opening almost always goes in. One near the edge or touching the net is
harder to call. How clearly it was seen, how crowded it was, and whether it was seen again afterward also matter. A ball
lost in mid-flight is followed forward along its path and also counts as a possible entry (see events.landing). A very
small neural network turns all these clues into one score.

The network was trained on matches whose official scores were already known: every time the on-screen score goes up by
one, a ball really went in. The score is never used when analyzing a new match. Balls seen at the exits are added later,
see pairing.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy.special import expit

from . import field, networks
from .camera import VIEWS
from .events import Arrival, Shot
from .extend import BallFlight
from .pairing import USUAL

# however high or low the probability from the landing spot alone, take it as no more extreme than
# this
_SURELY, _HARDLY = 0.985, 0.01
_LOST = 0.3                           # when counting how crowded it was, a lost ball counts as this much of a ball
# one ball counted as two: the times (s) and landing spots (m) usually differ by about this much
_SAME_TIME, _SAME_PLACE = 0.05, 0.2


@dataclass(frozen=True)
class Entries:
    """Every ball seen at the opening of one HUB."""

    time: np.ndarray       # when it came down to the opening (s)
    chance: np.ndarray     # probability that it really went in
    twice: np.ndarray      # whether two or more views saw it

    @property
    def clear(self) -> float:
        """How clear the video is: the share of the balls that really went in that two or more views saw. With no balls at
        all, use the value of a usual match.
        """
        return float(self.chance[self.twice].sum() / self.chance.sum()) if self.chance.sum() > 0 else USUAL


def read(balls: Sequence[BallFlight], shots: Sequence[Shot], landings: Sequence[Arrival]) -> Entries:
    """All shots must have reached the same HUB. landings says where each of them came down."""
    if not shots:
        return Entries(np.empty(0), np.empty(0), np.empty(0, dtype=bool))
    seen = measure(balls, shots, landings)
    return Entries(seen["time"], expit(networks.score("entries", features(seen))), seen["twice"])


def measure(balls: Sequence[BallFlight], shots: Sequence[Shot], landings: Sequence[Arrival]) -> dict[str, np.ndarray]:
    """What can be measured for each ball, before it is turned into features."""
    parts = [[balls[k] for k in shot.flights] for shot in shots]
    final = [mine[-1] for mine in parts]
    launches = [shot.launch for shot in shots]

    def column(values, kind: type = float) -> np.ndarray:
        return np.array(list(values), dtype=kind)
    points = column([sum(len(ball.points.get(view, ())) for ball in mine) for view in VIEWS] for mine in parts)
    return {
        "goal": column(shot.goal for shot in shots), "surface": column((hit.surface for hit in landings), str),
        "time": column(hit.time for hit in landings), "margin": column(hit.margin for hit in landings), "sigma": column(hit.sigma for hit in landings),
        "velocity": column(hit.velocity for hit in landings), "place": column(hit.place for hit in landings),
        "points": points, "twice": (points > 0).sum(axis=1) > 1,
        "chi2": column(ball.flight.chi2 for ball in final), "rms": column(ball.flight.rms for ball in final),
        "start": column(mine[0].start for mine in parts), "end": column(ball.end for ball in final),
        "last": column(ball.flight.position(ball.end)[0, 2] for ball in final),
        "parts": column(len(mine) for mine in parts), "overlooked": column(len(shot.overlooked) for shot in shots),
        "launched": column(one is not None for one in launches), "observed": column(one is not None and one.seen for one in launches),
        "human": column(one is not None and one.human for one in launches),
        "distance": column(one.distance if one else 0 for one in launches), "speed": column(one.speed if one else 0 for one in launches),
    }


def features(seen: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """The features of each ball, all scaled to about 1. Lost balls have no probability from a landing spot, so theirs is
    0.
    """
    lost, net, opening = (seen["surface"] == surface for surface in ("lost", "net", "opening"))
    goal = np.clip(seen["goal"], _HARDLY, _SURELY)
    margin, sigma = np.clip(seen["margin"], -1.5, 0.6), np.maximum(seen["sigma"], 0.001)
    points, velocity, place = seen["points"], seen["velocity"], seen["place"]
    after, over = seen["end"] - seen["time"], place[:, 2] - field.HUB_TOUCH_HEIGHT
    views = {f"{name}_seen": np.log1p(points[:, k]) for k, name in enumerate(("main", "left", "right"))}
    return {
        "landing_says_in": np.where(lost, 0, np.log(goal / (1 - goal))), "lost": lost, "hit_net": net, "hit_net_outside": seen["surface"] == "behind",
        "already_in_funnel": seen["surface"] == "funnel", "from_edge": margin, "inside": np.tanh(margin / 0.1),
        "certainty": np.clip(margin / np.hypot(sigma, 0.05), -6, 6), "landing_error": np.log(sigma), "opening_from_edge": margin * (opening | lost),
        "net_from_edge": margin * net, "downward": np.clip(velocity[:, 2], -12, 3) / 3, "horizontal": np.hypot(velocity[:, 0], velocity[:, 1]) / 3,
        "front_back": place[:, 0], "sideways": np.abs(place[:, 1]), "height": over, **views, "views": (points > 0).sum(axis=1), "frames": np.log1p(points.sum(axis=1)),
        "fit": np.log(np.clip(seen["chi2"], 0.05, 50)), "pixels_off": np.log(np.clip(seen["rms"], 0.05, 20)), "parts": np.minimum(seen["parts"] - 1, 4),
        "seen_after": np.clip(after, -0.8, 0.8) * 2, "watched": np.clip(seen["time"] - seen["start"], 0, 1.5),
        "last_height": np.clip(seen["last"] - field.HUB_TOUCH_HEIGHT, -2, 2), "seen_below": (seen["last"] < 1.5) & (after > 0.05),
        "launch_known": seen["launched"], "launch_seen": seen["observed"], "by_human": seen["human"], "shot_distance": seen["distance"] / 5, "launch_speed": seen["speed"] / 8,
        "should_be_visible": seen["overlooked"], **_around(seen["time"], place[:, :2], np.where(lost, 0, seen["goal"]), lost),
    }


def _around(time: np.ndarray, place: np.ndarray, goal: np.ndarray, lost: np.ndarray) -> dict[str, np.ndarray]:
    """Which other balls are nearby: whether another one came down at almost the same time and place (usually the same ball
    counted twice), and how crowded it was.
    """
    gap = np.abs(time[:, None] - time)
    alike = np.exp(-np.hypot(gap / _SAME_TIME, np.linalg.norm(place[:, None] - place, axis=2) / _SAME_PLACE) / 2)
    np.fill_diagonal(alike, 0)
    twin = alike.argmax(axis=1)
    alike, weight = alike.max(axis=1), goal + _LOST * lost
    crowd = {f"within_{span}s": np.log1p((weight * (gap < span)).sum(axis=1) - weight) for span in (0.25, 1.0)}
    return {"like_another": alike, "other_likelier_in": alike * (goal[twin] - goal), **crowd}
