"""Group shots by shooter: when a robot shoots while driving, its launch points form one continuous path.

Tracing a ball's 3D flight back gives its launch point, so we know where the shooter was without having to detect any
robots. But once a robot stops shooting for a few seconds, position alone can't tell whether the next shots come from
the same one. So this only finds volleys and doesn't say which robot each one came from.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from . import field
from .events import Shot
from .flight import GRAVITY

_PAUSE = {False: 1.2, True: 4.0}     # longest gap in a volley (s); human players (True) throw one at a time, so slower
_WIDE = 0.45                         # shooters have several lanes, so launch points spread this far sideways (m)
_OVERLAPPING = 0.6                   # robot centers are at least this far apart (m); about 0.85 m wide with bumpers
_FASTEST = 3.0                       # fastest a robot moves while shooting (m/s)
_TRUST = 0.4                         # allowed distance stops growing after this (s): if in doubt, start a new volley
_RECENT = 6
_SMOOTH = 0.35                       # width of the Gaussian that smooths the path (s)
_PASS = 4                            # passes: at least this many in a row not reaching a HUB; strays are mostly bounces
_LOFT = 1.2                          # and their highest point must be above this (m)


@dataclass(frozen=True)
class Volley:
    """Balls shot one after another by the same robot, or thrown by the same human player."""

    shots: tuple[int, ...]           # indices of the Shots, in launch order
    alliance: str                    # the side they are shot toward
    target: str                      # hub: shooting at the HUB; pass: sending balls back to their own side
    human: bool
    path: np.ndarray                 # (n, 2) smoothed position of the shooter at each launch


def volleys(shots: Sequence[Shot]) -> list[Volley]:
    """Group the shots into volleys, sorted by start time."""
    usable = [i for i, one in enumerate(shots)
              if one.launch is not None and (one.arrival is not None or _peak(one) > _LOFT)]
    usable.sort(key=lambda i: shots[i].launch.time)
    groups: list[list[int]] = []
    for i in usable:
        launch = shots[i].launch
        best, nearest = None, 1.0
        for group in reversed(groups):
            last = shots[group[-1]].launch
            wait = launch.time - last.time
            if wait > _PAUSE[launch.human] or last.human != launch.human or last.alliance != launch.alliance:
                continue
            apart = np.linalg.norm(launch.place[:2] - _expected(shots, group, launch.time)) / (_WIDE + _FASTEST * min(wait, _TRUST))
            if apart < nearest:
                best, nearest = group, apart
        if best is None:
            groups.append([i])
        else:
            best.append(i)
    found = _united(shots, [_volley(shots, group) for group in groups])
    return [volley for volley in found
            if len(volley.shots) >= _PASS or any(shots[i].arrival is not None for i in volley.shots)]


def _united(shots: Sequence[Shot], found: list[Volley]) -> list[Volley]:
    """Merge volleys that overlap in time and nearly in place.

    Robots are too big for two centers to get that close, so it must be one robot.
    """
    k = 0
    while k < len(found):
        for other in found[k + 1:]:
            if _same_robot(shots, found[k], other):
                found.remove(other)
                together = sorted(found[k].shots + other.shots, key=lambda i: shots[i].launch.time)
                found[k] = _volley(shots, together)
                break
        else:
            k += 1
    return sorted(found, key=lambda volley: shots[volley.shots[0]].launch.time)


def _same_robot(shots: Sequence[Shot], a: Volley, b: Volley) -> bool:
    if a.alliance != b.alliance or a.human != b.human:
        return False
    first, second = (np.array([shots[i].launch.time for i in one.shots]) for one in (a, b))
    start, stop = max(first[0], second[0]), min(first[-1], second[-1])
    if stop < start:
        return False
    moments = np.linspace(start, stop, 9)
    here, there = (np.stack([np.interp(moments, times, one.path[:, axis]) for axis in (0, 1)], axis=1)
                   for times, one in ((first, a), (second, b)))
    return bool(np.median(np.linalg.norm(here - there, axis=1)) < _OVERLAPPING)


def _peak(shot: Shot) -> float:
    """Highest point of this flight (m), ignoring drag."""
    launch = shot.launch
    return float(launch.place[2] + max(launch.velocity[2], 0.0) ** 2 / (2 * -GRAVITY[2]))


def _expected(shots: Sequence[Shot], group: list[int], time: float) -> np.ndarray:
    """Where the shooter should be at time, going by its last few shots."""
    recent = [shots[i].launch for i in group[-_RECENT:]]
    moments = np.array([one.time for one in recent])
    places = np.array([one.place[:2] for one in recent])
    spread = moments - moments.mean()
    # With few shots in a short time the velocity is unreliable; the extra term pulls it toward zero.
    velocity = spread @ (places - places.mean(axis=0)) / (spread @ spread + 0.1)
    return places.mean(axis=0) + velocity * (time - moments.mean())


def _volley(shots: Sequence[Shot], group: list[int]) -> Volley:
    launches = [shots[i].launch for i in group]
    first = launches[0]
    moments = np.array([one.time for one in launches])
    places = np.array([one.place[:2] for one in launches])
    path = np.empty_like(places)
    for k, moment in enumerate(moments):                   # local line fit: a moving shooter isn't pulled to the middle
        weight = np.exp(-0.5 * ((moments - moment) / _SMOOTH) ** 2)
        middle = weight @ moments / weight.sum()
        centre = weight @ places / weight.sum()
        slope = (weight * (moments - middle)) @ (places - centre) / (weight @ (moments - middle) ** 2 + 0.05)
        path[k] = centre + slope * (moment - middle)
    home = np.median(field.homeward(places, first.alliance))
    if first.human or field.ZONE_OUTSIDE <= home <= field.ZONE_INSIDE:
        # position can't tell, so check whether at least half of them reached the HUB
        at_hub = 2 * sum(shots[i].arrival is not None for i in group) >= len(group)
    else:
        # robots may only shoot from their own alliance zone, and don't pass from there
        at_hub = home > field.ZONE_INSIDE
    return Volley(tuple(group), first.alliance, "hub" if at_hub else "pass", first.human, path)
