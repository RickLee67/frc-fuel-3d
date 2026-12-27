"""Turn the result into a 3D replay, a web page that opens offline.

The output is one HTML file with the data and the code inside. If the video is given too, the page opens it through a
relative path and starts with the 3D paths of the balls drawn over the three broadcast views. It can switch to a plain
3D field to look from other angles. Without the video next to it there is only the 3D field.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from urllib.parse import quote

import numpy as np

from . import field
from .camera import FRAME_SIZE, VIEW_RECTS, VIEWS, Camera
from .events import Shot
from .result import CLEAR, MatchResult

NAME = "replay.html"
TEMPLATE = Path(__file__).parent / "data" / "replay.html"
# time between path points (s); straight lines between them are at most 3 mm off the real path
_STEP = 1 / 20
_REACH = 1.3               # how far out to draw each camera's field of view (m)
_SLOT = "/*DATA*/null"


def page(result: MatchResult, folder: str | Path, video: str | Path | None = None) -> bytes:
    """The replay page that goes into folder. video is where the original video is; without it the page is 3D only."""
    return embed(TEMPLATE, scene(result, _link(Path(folder), video)))


def embed(template: Path, data: dict) -> bytes:
    text = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    # The data sits inside <script>, so it must not contain </script> or <!--. Writing < as the JSON escape
    # u003c doesn't change the meaning.
    return template.read_text(encoding="utf-8").replace(_SLOT, text.replace("<", "\\u003c"), 1).encode("utf-8")


def scene(result: MatchResult, video: str | None = None) -> dict:
    """All the data the page needs, with the axes of field.py.

    Lengths are in whole cm and times in s, except launch distance and lens position (m) and film times (ms).
    """
    return {
        "title": result.video, "seconds": round(result.seconds, 2), "video": video, "step": _STEP,
        "film": _film(result), "field": _field(), "cameras": _cameras(result), "warnings": result.warnings,
        "coverage": None if result.coverage is None else round(100 * result.coverage), "clear": round(100 * CLEAR),
        "shots": [_shot(result, i) for i in result.kept],
        "volleys": [{"alliance": volley.alliance, "target": volley.target, "human": volley.human,
                     "time": [_round(result.shots[i].launch.time) for i in volley.shots], "path": _cm(volley.path),
                     "team": [_shooter(result, i) for i in volley.shots]} for volley in result.volleys],
        "robots": _robots(result), "robot_step": _robot_step(result),
        "tally": [[_round(goal.time), goal.alliance, goal.team or goal.source] for goal in result.tally],
        "teams": [{**{name: row[name] for name in ("team", "alliance", "source", "count", "auto_count")},
                   **{name: round(row[name]) for name in ("shots", "passes")}} for row in result.teams],
        "phases": [{"name": phase["name"], "start": _round(phase["start"]), "stop": _round(phase["stop"]),
                    **{part: {side: round(count, 1) for side, count in phase[part].items()} for part in ("goals", "entered", "left")},
                    "count": phase["count"], "official": phase["official"], "unfinished": phase["unfinished"]}
                   for phase in result.phases],
    }


def _robots(result: MatchResult) -> list[dict]:
    """Each robot's path through the match: its position every robot_step seconds, and how far off that may be.

    Positions are one flat list of whole centimeters. loose, also in centimeters, is 0 while a view sees the robot;
    otherwise the position is estimated and loose is its standard deviation. A team that was never seen is left out.
    """
    where = result.robots
    if where is None:
        return []
    place = where.held()
    return [{"team": team, "side": side, "path": _cm(place[k].ravel()),
             "loose": np.where(where.seen[k], 0, np.maximum(_cm(where.sigma[k]), 1)).tolist(),
             "sure": np.rint(100 * where.sure[k]).astype(int).tolist()}
            for k, (team, side) in enumerate(zip(result.shooters.teams, result.shooters.sides)) if np.isfinite(place[k]).all()]


def _robot_step(result: MatchResult) -> float:
    return _round(result.robots.time[1] - result.robots.time[0]) if result.robots is not None and len(result.robots.time) > 1 else 1.0


def _shot(result: MatchResult, i: int) -> dict:
    shot = result.shots[i]
    start, path, seen = _path(result, shot)
    views = {view for k in shot.flights for view in result.found.balls[k].views}
    side = (shot.arrival or shot.launch).alliance
    one = {"start": _round(start), "path": path, "seen": seen, "side": side,
           "goal": round(float(result.scored[i]), 2), "worth": _round(result.worth[i]),
           "kind": result.target(i), "views": [view for view in VIEWS if view in views],
           "volley": result.volley_of.get(i), "human": _human(result, i), "team": _shooter(result, i), "share": _share(result, i)}
    if shot.overlooked:
        # drawn over these views, it would look like an extra ball
        one["unseen"] = list(shot.overlooked)
    if (launch := shot.launch) is not None:
        one["launch"] = {"time": _round(launch.time), "speed": _round(launch.speed), "elevation": round(launch.elevation, 1),
                         "distance": _round(launch.distance), "seen": launch.seen}
    if (arrival := shot.arrival) is not None:
        one["arrival"] = {"time": _round(arrival.time), "angle": round(arrival.angle, 1), "sigma": round(100 * arrival.sigma, 1),
                          "place": _cm(arrival.place[:2])}
    return one


def _shooter(result: MatchResult, shot: int) -> list | None:
    """[team, confidence] for one shot, or None if the team isn't known."""
    team, sure = result.shooter_of(shot)
    return None if team is None else [team, round(sure, 2)]


def _human(result: MatchResult, shot: int) -> float:
    """Probability that a human player threw this ball."""
    chance = result.by_human(shot) if result.shooters is None else result.shooters.human[shot]
    return round(float(chance), 2)


def _share(result: MatchResult, shot: int) -> dict[str, float]:
    """Probability that each team shot this ball. Below 1% is left out."""
    if result.shooters is None:
        return {}
    return {team: round(float(chance), 2) for team, chance in zip(result.shooters.teams, result.shooters.chance[shot])
            if team is not None and chance >= 0.01}


def _path(result: MatchResult, shot: Shot) -> tuple[float, list[int], list[float]]:
    """Path of a ball from its launch to the HUB, or to where it was last seen.

    Returns the start time, the position every _STEP seconds as one flat list of whole centimeters, and the stretches of
    time when the ball was really seen.
    """
    flights = [result.found.balls[k] for k in shot.flights]
    start = flights[0].start if shot.launch is None else min(shot.launch.time, flights[0].start)
    stop = flights[-1].end if shot.arrival is None else max(shot.arrival.time, start + _STEP)
    time = start + _STEP * np.arange(int(np.ceil((stop - start) / _STEP)) + 1)
    time[-1] = max(stop, time[-2]) if len(time) > 1 else start
    # Two flights in a row are joined in the middle of the gap where the ball isn't seen.
    joints = [(one.end + other.start) / 2 for one, other in zip(flights, flights[1:])]
    owner = np.searchsorted(joints, time)
    place = np.empty((len(time), 3))
    for k, ball in enumerate(flights):
        if (mine := owner == k).any():
            place[mine] = ball.flight.position(time[mine])
    place[:, 2] = np.maximum(place[:, 2], field.BALL_RADIUS)
    return float(start), _cm(place.ravel()), [_round(edge) for ball in flights for edge in (ball.start, ball.end)]


def _cameras(result: MatchResult) -> list[dict]:
    """Where each camera is in each stretch of time, where the edges of its view point, and its lens parameters.

    The lens parameters are needed to draw 3D things back onto the broadcast.
    """
    # after a cut to full screen the views are somewhere else, so nothing is drawn over it
    rows, periods = [], result.found.calibration.usual.periods
    for column, view in enumerate(VIEWS):
        for period in periods.get(view, ()):
            rows.append({"view": view, "start": _seconds(result, period.start, column), "stop": _seconds(result, period.stop, column),
                         "place": _cm(period.camera.center), **_sight(period.camera, view), "lens": _lens(period.camera)})
    return rows


def _lens(camera: Camera) -> dict:
    """The fisheye model of camera.py.

    Focal length, principal point, two distortion coefficients, rolling shutter, position (m), and the rotation from
    field to camera coordinates.
    """
    return {"f": round(camera.f, 3), "x": round(camera.cx, 3), "y": round(camera.cy, 3), "k1": round(camera.k1, 6), "k2": round(camera.k2, 6),
            "roll": round(camera.roll, 3), "place": [round(float(v), 4) for v in camera.center],
            "turn": [[round(float(v), 7) for v in row] for row in camera.rotation]}


def _sight(camera: Camera, view: str) -> dict:
    """Where the four corners of the view are, which way its middle points, and its height and width in degrees."""
    x0, y0, wide, high = VIEW_RECTS[view]
    x1, y1, middle_x, middle_y = x0 + wide, y0 + high, x0 + wide / 2, y0 + high / 2
    rays = camera.rays(np.array([(x0, y0), (x1, y0), (x1, y1), (x0, y1), (middle_x, middle_y)], dtype=float))
    top, bottom, left, right = camera.rays(np.array([(middle_x, y0), (middle_x, y1), (x0, middle_y), (x1, middle_y)], dtype=float))
    return {"corners": _cm(camera.center + _REACH * rays[:4]), "ahead": [round(float(v), 4) for v in rays[4]],
            "tall": _angle(top, bottom), "wide": _angle(left, right)}


def _angle(a: np.ndarray, b: np.ndarray) -> float:
    """Angle between two unit vectors (deg)."""
    return round(float(np.degrees(np.arccos(np.clip(a @ b, -1, 1)))), 1)


def _seconds(result: MatchResult, frame: int, column: int) -> float:
    """When view number column captured this frame (s)."""
    time = result.base.time
    return _round(time[min(max(frame, 0), len(time) - 1), column] / 60)


def _film(result: MatchResult) -> dict:
    """When each frame of the video was captured (ms), listed separately for the three views.

    The broadcast repeats and drops frames, and the views are not captured at the same moment. The first number is the
    time of the first frame, and each one after it is the gap since the frame before. boxes are the broadcast graphics,
    which the 3D lines must not cover.
    """
    count = len(result.base.time)
    shot = [np.rint(1000 * result.found.seconds(view, result.base.time[:, column])) for column, view in enumerate(VIEWS)]
    return {"rate": round(count / max(result.seconds, 1e-9), 4), "size": FRAME_SIZE, "views": VIEW_RECTS,
            "times": {view: np.diff(time, prepend=0).astype(int).tolist() for view, time in zip(VIEWS, shot)},
            "boxes": np.rint(result.found.boxes).astype(int).tolist()}


def _field() -> dict:
    hubs = {}
    for side in field.ALLIANCES:
        middle = field.hub_center(side)
        heights = np.array([field.NET_BOTTOM, field.NET_TOP])
        back, half = field.net_at(heights)
        # the first axis of HUB coordinates points to the alliance wall
        out = np.sign(middle[0])
        net = [(middle[0] + out * back[k], sign * half[k], heights[k]) for k, sign in ((0, -1), (0, 1), (1, 1), (1, -1))]
        hubs[side] = {"middle": _cm(middle), "opening": _cm(field.hub_hexagon(side)), "net": _cm(np.array(net)),
                      "exits": _cm(field.hub_exits(side))}
    return {"length": _cm(field.FIELD_LENGTH), "width": _cm(field.FIELD_WIDTH), "ball": round(100 * field.BALL_RADIUS, 2),
            "hub_half": _cm(field.HUB_HALF_WIDTH), "hub_top": _cm(field.HUB_OPENING_HEIGHT), "hubs": hubs,
            "tags": [_cm(corners) for corners in field.load_tags().values()]}


def _link(folder: Path, video: str | Path | None) -> str | None:
    """URL of the video relative to the page. On another drive there is no relative path, so it is a file: URL."""
    if video is None:
        return None
    video = Path(video).resolve()
    try:
        return quote(Path(os.path.relpath(video, folder.resolve())).as_posix())
    except ValueError:
        return video.as_uri()


def _cm(value: float | np.ndarray) -> int | list:
    """Meters to whole centimeters."""
    return np.rint(100 * np.asarray(value, dtype=float)).astype(int).tolist()


def _round(value: float) -> float:
    return round(float(value), 3)
