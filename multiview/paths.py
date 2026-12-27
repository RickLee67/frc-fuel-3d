"""AUTO paths: where each robot drove during AUTO, as a web page that opens offline.

The viewer can turn the field, play it back, pick robots and save the picture as an image. The output is one small HTML
file with the data and the code inside, so it can be sent to anyone.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d

from . import field
from .result import MatchResult
from .viewer import embed

NAME = "auto_paths.html"
TEMPLATE = Path(__file__).parent / "data" / "paths.html"
_STEP = 0.05               # time between path points (s)
# start drawing this long before AUTO (s), since the scoreboard can be a few tenths of a second off
_LEAD = 1.0
_EARLY, _LATE = 0.5, 1.0   # balls launched this long before or after AUTO still count (s), for the same reason
# positions are a few cm off, so smooth with a Gaussian this wide (s) to stop the line jittering
_SMOOTH = 0.3
_STILL = 0.1               # slower than this (m/s) is a parked robot with position noise, not driving
_KNOWN = 0.5               # an unseen robot's position still counts as known if its error is below this (m)
_MINE = 0.5                # mark a shot only if the chance that this team took it is above this
# Rule G303: a robot starts with its bumpers over the starting line, so its center is about 4.24 m from the
# center line of the field. Of the 292 robots filmed before AUTO began in 81 matches, 95% were inside _WAITING.
# A robot first filmed after the start and already outside that range came from the starting line: mostly from
# 4.24 if it went toward the center line, and from 4.6 if it went toward the wall.
# Tested on 226 robots whose start was filmed, by pretending it wasn't: half of the estimates are within 0.4 m
# and 95% within 0.8 m. Drawing them parked where they were first seen would put 95% within 1.4 m instead.
_WAITING = 3.6, 5.0
_LINE = 4.24, 4.6
_SOON = 1.5                # the start can only be worked out for robots seen this soon after AUTO begins (s)
_REACH = 2.5               # farthest a robot gets in that time (m); anything more is probably the wrong team
_SETTING_OFF = 0.8         # about how long setting off takes (s)


def page(result: MatchResult) -> bytes:
    """The AUTO paths page. If there is nothing to draw, the page says why."""
    return embed(TEMPLATE, scene(result))


def scene(result: MatchResult) -> dict:
    """All the data the page needs.

    Lengths are whole millimeters with the axes of field.py, times are seconds, and turn is the rotation in degrees when
    the page opens. robots has the path of each team, and missing the teams that were never seen during AUTO.
    """
    auto = next((phase for phase in result.phases if phase["name"] == "AUTO"), None)
    data = {"title": result.video, "step": _STEP, "lead": 0.0, "seconds": 0.0, "turn": _turn(result), "field": _field(), "robots": [], "missing": []}
    if auto is None or result.robots is None:
        return data
    where, start, stop = result.robots, auto["start"], auto["stop"]
    begin = max(start - _LEAD, float(where.time[0]))
    there = where.seen[:, (where.time >= start) & (where.time <= stop)].any(axis=1)
    return {**data, "lead": round(start - begin, 3), "seconds": round(stop - start, 3), "robots": _robots(result, there, begin, start, stop),
            "missing": [team for team, seen in zip(result.shooters.teams, there) if not seen]}


def _robots(result: MatchResult, there: np.ndarray, begin: float, start: float, stop: float) -> list[dict]:
    """The path of each team marked in there, from begin to stop: one flat list of positions, _STEP seconds apart.

    AUTO begins at start seconds. In each row, start says whether the robot was filmed where it set off, known whether
    each position can be trusted, shots the path points where it was shooting, and walked how many meters it drove.
    """
    where, shooters = result.robots, result.shooters
    time = begin + _STEP * np.arange(int((stop - begin) / _STEP + 1e-6) + 1)
    here = np.clip(time, where.time[0], where.time[-1])                    # the video may end right when AUTO does
    nearest = np.abs(where.time[:, None] - here).argmin(axis=0)
    place, known = where.held(), where.seen | (where.sigma < _KNOWN)
    goals = {(row["team"], row["alliance"]): row["auto_count"] for row in result.teams if row["source"] == "robot"}
    rows = []
    for k in np.flatnonzero(there):
        team, side = shooters.teams[k], shooters.sides[k]
        filmed = _set_off(place[k], where.time, int(where.seen[k].argmax()), start, side)
        steady = gaussian_filter1d(place[k], _SMOOTH / (where.time[1] - where.time[0]), axis=0, mode="nearest")
        path = CubicSpline(where.time, steady)(here)
        steps = np.linalg.norm(np.diff(path, axis=0), axis=1)
        launches = np.array([result.shots[i].launch.time for i in result.kept
                             if result.shots[i].launch is not None and result.target(i) == "hub" and shooters.chance[i, k] > _MINE])
        launches = launches[(launches >= start - _EARLY) & (launches <= stop + _LATE)]
        rows.append({"team": team, "side": side, "start": filmed, "path": _mm(path.ravel()), "known": known[k, nearest].astype(int).tolist(),
                     "shots": np.unique(np.clip(np.rint((launches - begin) / _STEP), 0, len(time) - 1)).astype(int).tolist(),
                     "goals": goals.get((team, side), 0), "walked": round(float(steps[steps > _STILL * _STEP].sum()), 1)})
    return rows


def _set_off(place: np.ndarray, time: np.ndarray, first: int, start: float, side: str) -> bool:
    """Fill in the way a robot drove before it was first seen (at point first), changing place directly.

    Returns whether it was filmed where it set off. AUTO begins at start seconds. place comes from Whereabouts.held,
    which parks the robot where it was first seen. That is right for a robot still waiting to start, so only one that
    was already moving is changed.
    """
    late, away = time[first] - start, np.sign(field.hub_center(side)[0])
    # distance from the center line, on its own side of the field (m)
    across = away * place[first, 0]
    if late < -_EARLY or _WAITING[0] < across < _WAITING[1]:
        return True
    line = np.clip(across, *_LINE)
    if late <= _SOON and abs(line - across) < _REACH:
        # share of the way still ahead; it moves faster and faster as it sets off
        left = 1 - np.clip(1 - (time[first] - time[:first]) / _SETTING_OFF, 0, 1) ** 2
        place[:first, 0] += away * (line - across) * left
    return False


def _turn(result: MatchResult) -> int:
    """Degrees to turn the page so it looks like the broadcast.

    At 0 degrees blue is on the left, like most broadcasts. Some venues put the main camera on the other side, and then
    it takes 180 degrees.
    """
    periods = result.found.calibration.usual.periods.get("main")
    return 180 if periods and periods[0].camera.center[1] < 0 else 0


def _field() -> dict:
    return {"length": _mm(field.FIELD_LENGTH), "width": _mm(field.FIELD_WIDTH),
            "boxes": [{"side": side, "name": name, "box": _mm(box)} for side in field.ALLIANCES for name, box in field.areas(side)],
            "openings": {side: _mm(field.hub_hexagon(side)[:, :2]) for side in field.ALLIANCES}}


def _mm(metres: np.ndarray | float) -> list | int:
    return np.rint(1000 * np.asarray(metres)).astype(int).tolist()
