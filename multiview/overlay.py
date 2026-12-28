"""Draw the result over the broadcast and save it as a video that any player can open.

All three views get the 3D paths of the balls, a 3D outline of each HUB with its count so far, and a ring and a number
for each of the six robots. The main view also shows how many each team and each human player has scored. A solid ring
means the robot was really seen, a dashed one that its position is estimated. A question mark after the number means the
team or the position is uncertain. The scoreboard and the other broadcast graphics are never covered.
"""
from __future__ import annotations

import shutil
import subprocess
import tempfile
from bisect import bisect_right
from collections import defaultdict
from collections.abc import Callable, Sequence
from contextlib import suppress
from functools import lru_cache
from itertools import pairwise
from pathlib import Path
from typing import NamedTuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from . import field
from .calibrate import Period
from .camera import FRAME_SIZE, VIEWS, Camera
from .events import Arrival, Shot
from .field import ALLIANCES
from .result import MatchResult, put_in_place
from .scoreboard import Phase
from .video import Frames, VideoError

Colour = tuple[int, int, int]                                    # blue, green, red, as in OpenCV

# Where the three views are in the frame (left, top, right, bottom). The main view reaches higher than
# camera.VIEW_RECTS, because high shots fly up to the level of the scoreboard.
PANES = {"main": (0, 0, 1920, 704), "left": (0, 748, 938, 1080), "right": (982, 748, 1920, 1080)}
_INK = {"blue": (255, 176, 64), "red": (96, 96, 255)}
_PLATE = {"blue": (190, 92, 20), "red": (48, 40, 200)}
_PALE = {"blue": (225, 240, 255), "red": (225, 225, 255)}        # the count below a team number
_MISS, _PASS = (235, 235, 235), (170, 200, 60)
_IDLE, _WHITE = (90, 90, 90), (255, 255, 255)
_FONTS = ("msjhbd.ttc", "msjh.ttc", "NotoSansTC-Bold.otf", "NotoSansCJK-Bold.ttc", "PingFang.ttc")

# seconds drawn before and after the periods; FUEL still counts for a while after AUTO ends
_LEAD, _TAIL = 1.0, 4.6
# how long after the HUB goes inactive a ball coming out still counts (s); then its badge turns gray
_COUNTING = 3.4
_FINE = 1 / 120                      # time between points on a ball's path (s)
# the last stretch of flight is drawn stronger (s), in this many pieces that fade with age
_TRAIL, _PIECES = 0.42, 14
_RIPPLE = 0.35                       # how long a ring spreads from the opening when a ball goes in (s)
# standard deviation of a position (m): seen properly below _FIRM, question mark above _VAGUE
_FIRM, _VAGUE = 1.0, 1.5
_SURE = 0.8                          # also a question mark if the team is less certain than this, as in the web replay
# leave out a robot seen well for less than this in total (s); it probably wasn't on the field
_THERE = 1.0
_NEAR = 9.5                          # in the small views, robots farther from the camera than this get no number (m)
_TURN = np.linspace(0, 2 * np.pi, 49)
_RING = np.stack([0.55 * np.cos(_TURN), 0.55 * np.sin(_TURN), np.full(49, 0.02)], axis=1)
# The human players' badges go behind the alliance wall, on the OUTPOST side.
_STANDS = {alliance: np.array([side * (field.HALF_LENGTH + 0.7), side * 3.3, 2.0]) for alliance, side in (("blue", 1), ("red", -1))}
_SHELL_TOP = 1.264                   # top of the HUB's box-shaped shell (m)
_GAP = 3.0
_SHIFT = 4                           # fractional bits in drawing coordinates


def file_name(video: str | Path, whole: bool) -> str:
    """Name for the finished video. It says which match it is, even after being copied somewhere else."""
    return f"{Path(video).stem}_3D_{'full' if whole else 'AUTO'}.mp4"


def write(result: MatchResult, video: str | Path, to: str | Path, whole: bool = False,
          progress: Callable[[float, str], None] = lambda share, text: None, cancelled: Callable[[], bool] = lambda: False) -> list[str]:
    """Draw the result over the video and save that as an .mp4.

    to is where it is saved. whole draws the whole match, otherwise only AUTO.
    Returns what the user should be told, for example that the old video was open and the new one got another name.
    Raises InterruptedError when cancelled() turns True. If it doesn't finish, the old file is untouched.
    """
    to = Path(to)
    scene = Scene(result, whole)
    start, stop = scene.span
    to.parent.mkdir(parents=True, exist_ok=True)
    draft = to.with_name(f"{to.stem}.tmp.mp4")
    try:
        with Frames(video, start, stop) as frames, _Encoder(draft, frames.fps) as film:
            if frames.stop < stop:
                raise VideoError("this video is shorter than when it was analyzed; analyze it again")
            for done, image in enumerate(frames):
                if cancelled():
                    raise InterruptedError
                film.add(scene.draw(image, start + done))
                if done % 30 == 0:
                    progress(done / (stop - start), "Drawing the 3D over the video")
        note = put_in_place(draft, to)
    finally:
        with suppress(OSError):                                  # a failed delete must not hide the real error
            draft.unlink(missing_ok=True)
    return [note] if note else []


class Scene:
    """Everything to draw, prepared so that each frame can be drawn quickly."""

    def __init__(self, result: MatchResult, whole: bool = False):
        phases = list(result.board.phases) if result.board else []
        if not whole:
            phases = [phase for phase in phases if phase.name == "AUTO"]
            if not phases:
                raise ValueError("the AUTO timer isn't visible in this video, so only --film whole works")
        self.span = _span(result, phases)
        self._phases, self._goals = phases, _goals(result, phases)
        balls = _balls(result)
        robots = _Robots(result) if result.robots is not None and len(result.robots.time) > 1 else None
        self._panes = [_Pane(self, result, view, balls, robots) for view in VIEWS]

    def draw(self, image: np.ndarray, frame: int) -> np.ndarray:
        """Draw what belongs in this frame directly onto image."""
        # the views aren't captured together, so all three count up to the main view's time
        clock = float(self._panes[0].now[frame])
        for pane in self._panes:
            pane.draw(image, frame, clock)
        return image

    def count(self, alliance: str, clock: float, who: str | None = None) -> int:
        """How many balls this alliance has scored up to clock, or only those of who (a team number or human)."""
        return bisect_right(self._goals[alliance, who], clock)

    def counting(self, alliance: str, clock: float) -> bool:
        """Whether FUEL still counts for this alliance's HUB at this time. Always True without a scoreboard."""
        return not self._phases or any(phase.start - _LEAD <= clock <= phase.stop + _COUNTING for phase in self._phases if alliance in phase.active)


def _span(result: MatchResult, phases: Sequence[Phase]) -> tuple[int, int]:
    """First frame to draw, and the one after the last. Without periods, the whole video."""
    seconds = result.base.time[:, 0] / 60
    if not phases:
        return 0, len(seconds)
    start, stop = np.searchsorted(seconds, (phases[0].start - _LEAD, phases[-1].stop + _TAIL))
    return int(start), int(stop)


def _goals(result: MatchResult, phases: Sequence[Phase]) -> defaultdict[tuple[str, str | None], list[float]]:
    """When each goal was scored, earliest first, by (alliance, who). Empty for anyone who has not scored.

    who is None for the whole alliance. Only goals in phases are included, or all of them if there are no phases.
    """
    names, times = {phase.name for phase in phases}, defaultdict(list)
    for goal in result.tally:
        if not phases or goal.phase in names:
            times[goal.alliance, None].append(goal.time)
            times[goal.alliance, goal.team or goal.source].append(goal.time)
    return times


class _Ball(NamedTuple):
    """Path of one ball from its launch to the HUB, or to where it was last seen."""

    time: np.ndarray                 # (n,) seconds
    path: np.ndarray                 # (n, 3) meters
    colour: Colour
    scored: bool
    entered: float                   # when it went in; infinity if it didn't
    hidden: tuple[str, ...]          # views to leave it out of: they should have seen it but didn't


def _balls(result: MatchResult) -> list[_Ball]:
    balls = []
    for i in result.kept:
        shot, hit, scored = result.shots[i], result.hit(i), bool(result.scored[i] > 0.5)
        time, path = _route(result, shot, hit)
        above = np.flatnonzero(path[:, 2] > 0.05)                # a launch traced back too far starts below the floor
        if len(time) < 4 or not len(above):
            continue
        if scored:
            colour = _INK[hit.alliance]
        elif result.target(i) == "pass":
            colour = _PASS
        else:
            colour = _MISS
        balls.append(_Ball(time[above[0]:], path[above[0]:], colour, scored, hit.time if scored else np.inf, shot.overlooked))
    return balls


def _route(result: MatchResult, shot: Shot, hit: Arrival | None) -> tuple[np.ndarray, np.ndarray]:
    """A ball's times (n,) and positions (n, 3), _FINE seconds apart, from launch to the HUB or its last sighting."""
    flights = [result.found.balls[k] for k in shot.flights]
    start = shot.launch.time if shot.launch else flights[0].start
    stop = hit.time if hit else flights[-1].end
    time = np.arange(start, stop + _FINE / 2, _FINE)
    owner = np.searchsorted([ball.start for ball in flights], time, side="right").clip(1) - 1
    path = np.empty((len(time), 3))
    for k in np.unique(owner):
        path[owner == k] = flights[k].flight.position(time[owner == k])
    return time, path


class _Robot(NamedTuple):
    """One robot at one moment."""

    team: str
    alliance: str
    place: np.ndarray                # (2,) meters
    seen: bool
    sure: bool                       # both the position and the team are reliable


class _Robots:
    """Where the six robots are at any moment."""

    def __init__(self, result: MatchResult):
        where = result.robots
        self._names = list(zip(result.shooters.teams, result.shooters.sides))
        self._time, self._sure = where.time, (where.sigma <= _VAGUE) & (where.sure >= _SURE)
        self._firm = where.seen & (where.sigma < _FIRM)
        there = self._firm.sum(axis=1) * float(np.median(np.diff(where.time))) >= _THERE
        self._place = np.where(there[:, None, None], where.held(), np.nan)

    def at(self, now: float) -> list[_Robot]:
        """Every robot that can be drawn at this moment."""
        after = int(np.clip(np.searchsorted(self._time, now), 1, len(self._time) - 1))
        share = float(np.clip((now - self._time[after - 1]) / (self._time[after] - self._time[after - 1]), 0, 1))
        nearest = after if share > 0.5 else after - 1
        place = (1 - share) * self._place[:, after - 1] + share * self._place[:, after]
        return [_Robot(team, alliance, place[k], bool(self._firm[k, nearest]), bool(self._sure[k, nearest]))
                for k, (team, alliance) in enumerate(self._names) if np.isfinite(place[k]).all()]


class _Badge(NamedTuple):
    """The badge of a robot or a human player."""

    key: tuple[str, str]             # alliance, and who: team number or human
    picture: np.ndarray
    anchor: np.ndarray


class _Hub(NamedTuple):
    """Where one HUB is in the view."""

    lines: np.ndarray                # (n, 2) net and shell: several polylines separated by nan
    rim: np.ndarray                  # (7, 2) outline of the opening
    face: np.ndarray                 # (2,) the side facing the camera, where the count goes


class _Look:
    """Where the 3D things are in the view while the camera stays in one position. Camera shake is added later."""

    def __init__(self, camera: Camera, corner: tuple[int, int], balls: Sequence[_Ball]):
        self._camera, self._corner = camera, corner
        self.balls = [(ball, self.project(ball.path), self._radius(ball.path)) for ball in balls]
        self.hubs = {alliance: self._hub(alliance) for alliance in ALLIANCES[::-1]}

    def project(self, points: Sequence[Sequence[float]] | np.ndarray) -> np.ndarray:
        """Where points on the field are in the view (n, 2).

        nan if a point is behind the camera or outside the angle the lens model covers.
        """
        points = np.asarray(points, dtype=float)
        uv, depth = self._camera.project(points)
        return np.where(((depth > 0.3) & self._camera.inside(points))[:, None], uv - self._corner, np.nan)

    def late(self, row: float) -> float:
        """How many seconds after the frame's own time this row was captured. Lower rows are captured later.

        An unknown row counts as not late.
        """
        return float(self._camera.lag(row + self._corner[1])) / 60 if np.isfinite(row) else 0.0

    def clear(self, place: np.ndarray) -> bool:
        """Whether place is near enough to this camera and not hidden behind a HUB."""
        eye = self._camera.center
        return bool(np.linalg.norm(place[:2] - eye[:2]) < _NEAR and not field.behind_hub(eye, place))

    def _radius(self, points: np.ndarray) -> np.ndarray:
        """Radius in pixels of a ball at these positions (n,)."""
        toward = points - self._camera.center
        far = np.linalg.norm(toward, axis=1)
        return self._camera.pixels_per_radian(toward / far[:, None]) * field.BALL_RADIUS / far

    def _hub(self, alliance: str) -> _Hub:
        rim, face = field.hub_hexagon(alliance), field.hub_center(alliance)
        away = self._camera.center[:2] - face
        axis = int(abs(away[1]) > abs(away[0]))
        face[axis] += np.sign(away[axis]) * field.HUB_HALF_WIDTH
        return _Hub(self.project(_hub_lines(alliance)), self.project([*rim, rim[0]]), self.project([(*face, 0.66)])[0])


class _Pane:
    """One view. Coordinates start at its top left corner."""

    def __init__(self, scene: Scene, result: MatchResult, view: str, balls: Sequence[_Ball], robots: _Robots | None):
        found, base = result.found, result.base
        periods = found.calibration.usual.periods.get(view, [])
        x0, y0, x1, y1 = self._box = PANES[view]
        self._scene, self._robots, self._main = scene, robots, view == "main"
        self._size = x1 - x0, y1 - y0
        self._line = 2 if self._main else 1
        # when this view captured each frame (s)
        self.now = found.seconds(view, base.time[:, VIEWS.index(view)])
        captions = np.clip(np.subtract(found.boxes, (x0, y0, x0, y0)), 0, self._size * 2).astype(int)
        self._captions = [box for box in captions if (box[:2] < box[2:]).all()]
        shown = [ball for ball in balls if view not in ball.hidden]
        self._looks = [_Look(period.camera, (x0, y0), shown) for period in periods]
        self._which, self._shake = _follow(periods, len(base.time), np.array([x0 + x1, y0 + y1]) / 2)
        # the broadcast cut to full screen, so nothing can be drawn
        for start, stop in found.calibration.full:
            self._which[start:stop] = -1
        self._pushed: dict[tuple[str, str], np.ndarray] = {}
        self._last = -1

    def draw(self, image: np.ndarray, frame: int, clock: float) -> None:
        """Draw everything in this view. clock is the time up to which goals are counted."""
        if not self._looks or self._which[frame] < 0:
            return
        x0, y0, x1, y1 = self._box
        part, look, shake, now = image[y0:y1, x0:x1], self._looks[self._which[frame]], self._shake[frame], float(self.now[frame])
        robots = self._robots.at(now) if self._robots else []
        captions = [_window(part, box)[0] for box in self._captions]
        before = [caption.copy() for caption in captions]
        self._draw_hubs(part, look, shake)
        self._draw_robots(part, look, shake, robots)
        self._draw_balls(part, look, shake, now)
        self._draw_ripples(part, look, shake, now)
        self._put_badges(part, frame, self._hub_badges(look, shake, clock), self._name_badges(look, shake, robots, clock))
        for caption, untouched in zip(captions, before):         # the broadcast graphics always stay on top
            caption[...] = untouched

    def _draw_hubs(self, part: np.ndarray, look: _Look, shake: np.ndarray) -> None:
        for alliance, hub in look.hubs.items():
            ink, lines, rim = _INK[alliance], hub.lines + shake, hub.rim + shake
            box = _around([lines, rim], 6)
            _blend(part, box, 0.38, lambda top, corner: _trace(top, lines - corner, ink, 1))
            if np.isfinite(rim).all():
                _blend(part, box, 0.16, lambda top, corner: cv2.fillPoly(top, [_fixed(rim - corner)], ink, cv2.LINE_AA, _SHIFT))
            _trace(part, rim, ink, 2)

    def _draw_robots(self, part: np.ndarray, look: _Look, shake: np.ndarray, robots: Sequence[_Robot]) -> None:
        """Rings at the robots' feet: solid if seen, dashed if estimated."""
        for robot in robots:
            ink, ring = _INK[robot.alliance], look.project(_RING + (*robot.place, 0)) + shake
            if not np.isfinite(ring).all():
                continue
            if robot.seen:
                cv2.polylines(part, [_fixed(ring)], True, ink, self._line + 1, cv2.LINE_AA, _SHIFT)
            else:
                cv2.polylines(part, [_fixed(ring[k:k + 3]) for k in range(0, 48, 4)], False, ink, self._line, cv2.LINE_AA, _SHIFT)

    def _draw_balls(self, part: np.ndarray, look: _Look, shake: np.ndarray, now: float) -> None:
        """Balls in the air: the whole path faintly if it will score, a stronger trail, and a circle where it is now."""
        flying = [(ball, uv, size) for ball, uv, size in look.balls if ball.time[0] <= now <= ball.time[-1]]
        routes = [(uv[::4] + shake, ball.colour) for ball, uv, _ in flying if ball.scored]
        # fainter when there are many balls, so they don't blur together
        faint = 0.55 if len(flying) < 14 else 0.38
        _blend(part, _around([route for route, _ in routes], 10), faint,
               lambda top, corner: [_trace(top, route - corner, colour, 1) for route, colour in routes])
        trails = []
        for ball, uv, size in flying:
            first, last = ball.time[0], ball.time[-1]
            until = min(max(now + look.late(np.interp(now, ball.time, uv[:, 1])), first), last)
            time = np.linspace(max(first, now - _TRAIL), until, _PIECES + 1)
            trail = np.stack([np.interp(time, ball.time, uv[:, axis]) for axis in (0, 1)], axis=1) + shake
            trails.append((ball, trail, float(np.interp(until, ball.time, size))))
        self._draw_trails(part, trails)
        for ball, trail, radius in trails:
            if np.isfinite(trail[-1]).all():
                _circle(part, trail[-1], radius + (2.5 if self._main else 2), ball.colour, self._line)

    def _draw_trails(self, part: np.ndarray, trails: Sequence[tuple[_Ball, np.ndarray, float]]) -> None:
        """Draw all trails on one layer and blend it in once: one image for color, one for strength."""
        window, corner = _window(part, _around([trail for _, trail, _ in trails], 10))
        if not window.size:
            return
        colours, depth = np.zeros_like(window), np.zeros(window.shape[:2], np.uint8)
        for ball, trail, _ in trails:
            finite = np.isfinite(trail).all(axis=1)
            points = _fixed(np.where(finite[:, None], trail - corner, 0)).tolist()
            width = self._line + (1 if ball.scored else 0)
            for k, strength in enumerate(_fading(ball.scored)):
                if finite[k] and finite[k + 1]:
                    cv2.line(colours, points[k], points[k + 1], ball.colour, width + 2, cv2.LINE_8, _SHIFT)
                    cv2.line(depth, points[k], points[k + 1], strength, width, cv2.LINE_AA, _SHIFT)
        y, x = np.nonzero(depth)
        window[y, x] = _mix(window[y, x], colours[y, x], depth[y, x, None])

    def _draw_ripples(self, part: np.ndarray, look: _Look, shake: np.ndarray, now: float) -> None:
        """When a ball scores, a ring spreads from the opening, fading as it grows."""
        for ball, uv, _ in look.balls:
            if 0 <= now - ball.entered <= _RIPPLE:
                share, middle = (now - ball.entered) / _RIPPLE, uv[-1] + shake
                radius = (7 + 24 * share) * (1 if self._main else 0.6)
                _blend(part, _around([middle[None]], 40), 1 - share, lambda top, corner: _circle(top, middle - corner, radius, _WHITE, self._line))

    def _hub_badges(self, look: _Look, shake: np.ndarray, clock: float) -> list[tuple[np.ndarray, np.ndarray]]:
        """The count on the side of each HUB that faces the camera: the badges and their centers."""
        size, pad = (34, (14, 6)) if self._main else (19, (8, 3))
        badges = []
        for alliance, hub in look.hubs.items():
            back = _PLATE[alliance] if self._scene.counting(alliance, clock) else _IDLE
            picture = _plate(((f"{self._scene.count(alliance, clock)}", size, _WHITE),), back, 0.9, pad)
            middle, half = hub.face + shake, picture.shape[1] / 2
            if np.isfinite(middle).all() and (self._main or half < middle[0] < self._size[0] - half):
                badges.append((picture, middle))
        return badges

    def _name_badges(self, look: _Look, shake: np.ndarray, robots: Sequence[_Robot], clock: float) -> list[_Badge]:
        """Badges for the robots and human players: the number, plus the count in the main view.

        In the small views, the ones far away or hidden behind a HUB get no badge.
        """
        width, height = self._size
        up = 1.05 if self._main else 0.85
        spots = [(robot.alliance, robot.team, robot.team if robot.sure else f"{robot.team}?", (*robot.place, up))
                 for robot in robots if self._main or look.clear(np.array([*robot.place, 0.5]))]
        spots += [(alliance, "human", "HP", stand) for alliance, stand in _STANDS.items() if self._main or look.clear(stand)]
        badges = []
        for alliance, who, name, place in spots:
            anchor = look.project([place])[0] + shake
            if not np.isfinite(anchor).all() or not (self._main or (0 < anchor[0] < width and 0 < anchor[1] < height)):
                continue
            if self._main:
                goals = str(self._scene.count(alliance, clock, who))
                picture = _plate(((name, 21, _WHITE), (goals, 18, _PALE[alliance])), _PLATE[alliance], 0.8, (8, 3))
            else:
                picture = _plate(((name, 14, _WHITE),), _PLATE[alliance], 0.78, (5, 2))
            badges.append(_Badge((alliance, who), picture, anchor))
        return badges

    def _put_badges(self, part: np.ndarray, frame: int, hubs: list[tuple[np.ndarray, np.ndarray]], names: list[_Badge]) -> None:
        """Paste the badges.

        Overlapping ones move apart while the HUB counts stay put. They move gradually, so they don't jump around.
        """
        before, self._pushed = self._pushed if self._last == frame - 1 else {}, {}
        self._last = frame
        if names:
            width = self._size[0]
            size = np.array([badge.picture.shape[1::-1] for badge in names], dtype=float)
            home = _inside(np.array([badge.anchor for badge in names]) - (0, 12 if self._main else 6), size / 2, width)
            push = spread(home, size, [(*middle, *picture.shape[1::-1]) for picture, middle in hubs], width) - home
            # farthest a badge may move in one frame (px)
            most = 5.0 if self._main else 3.0
            for badge, spot, away in zip(names, home, push):
                if badge.key in before:
                    step = away - before[badge.key]
                    away = before[badge.key] + step * min(1.0, most / max(float(np.hypot(*step)), 1e-9))
                self._pushed[badge.key] = away
                # moved far: draw a line back to its robot
                if np.hypot(*away) > (26 if self._main else 14):
                    cv2.line(part, _spot(spot + away), _spot(badge.anchor), _INK[badge.key[0]], self._line, cv2.LINE_AA, _SHIFT)
            for badge, spot in zip(names, home):
                _stamp(part, badge.picture, spot + self._pushed[badge.key])
        for picture, middle in hubs:
            _stamp(part, picture, middle)


def spread(home: np.ndarray, size: np.ndarray, fixed: Sequence[tuple[float, float, float, float]], width: int) -> np.ndarray:
    """Move badges apart until every one can be read.

    home (n, 2) is where the centers would like to be and size (n, 2) is width and height. Two that overlap each give
    way by half, in the direction where they overlap less, and keep the order they had in home. fixed are the ones that
    can't move, each as (center x, y, width, height), and width is how wide the view is. Returns the new centers (n, 2).
    """
    at, half = home.copy(), size / 2
    for _ in range(40):
        still = True
        for i in range(len(at)):
            for j in range(i):
                over = half[i] + half[j] + _GAP - np.abs(at[i] - at[j])
                if over.min() <= 0.01:
                    continue
                axis = int(over[1] < over[0])
                way = 1 if home[i, axis] >= home[j, axis] else -1
                short = half[i, axis] + half[j, axis] + _GAP - way * (at[i, axis] - at[j, axis])
                at[i, axis] += way * short / 2
                at[j, axis] -= way * short / 2
                still = False
        for *middle, wide, tall in fixed:
            for i in range(len(at)):
                over = half[i] + (wide / 2 + 4, tall / 2 + 4) - np.abs(at[i] - middle)
                if over.min() <= 0.01:
                    continue
                axis = int(over[1] <= over[0])
                at[i, axis] += over[axis] if at[i, axis] > middle[axis] else -over[axis]
                still = False
        at = _inside(at, half, width)
        if still:
            break
    return at


def _inside(at: np.ndarray, half: np.ndarray, width: int) -> np.ndarray:
    """Move badges back inside if they stick out at the left, right or top edge.

    at (n, 2) is their centers, half (n, 2) is half of their width and height, and width is how wide the view is.
    """
    low = half + (4, 2)
    return np.clip(at, low, np.maximum((width, np.inf) - half - (4, 0), low))


def _hub_lines(alliance: str) -> np.ndarray:
    """The net behind the HUB and its shell, in field coordinates (n, 3): several polylines separated by nan."""
    middle, half = field.hub_center(alliance)[0], field.HUB_HALF_WIDTH
    side, height, across = np.sign(middle), np.linspace(field.NET_BOTTOM, field.NET_TOP, 5), np.linspace(-1, 1, 7)
    net = np.array([[(side * (back + field.HUB_X), share * wide, z) for share in across] for back, wide, z in zip(*field.net_at(height), height)])
    corners = [(middle + x * half, y * half) for x, y in ((-1, -1), (1, -1), (1, 1), (-1, 1), (-1, -1))]
    shell = np.array([[(*corner, z) for corner in corners] for z in (0.0, _SHELL_TOP)])
    # rows and columns of the net, bottom and top of the shell, its four posts
    lines = [*net, *net.transpose(1, 0, 2), *shell, *shell.transpose(1, 0, 2)[:4]]
    return np.vstack([part for line in lines for part in (line, np.full(3, np.nan))])


def _follow(periods: Sequence[Period], count: int, middle: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Which camera position each frame uses (count,), and how far camera shake moves middle in pixels (count, 2).

    Frames whose position could not be worked out use the nearest one.
    """
    which, shake = np.full(count, -1), np.zeros((count, 2))
    for k, period in enumerate(periods):
        which[period.start:period.stop] = k
    if len(known := np.flatnonzero(which >= 0)):
        # the border is halfway between the two; a tie goes to the earlier one
        which = which[known[np.searchsorted((known[1:] + known[:-1]) / 2, np.arange(count))]]
    for k, period in enumerate(periods):
        frames = np.flatnonzero(which == k)
        moved = period.shaken(np.clip(frames, period.start, period.stop - 1), np.tile(middle, (len(frames), 1)))
        shake[frames] = np.nan_to_num(moved - middle)
    return which, shake


# Drawing primitives


def _fixed(points: np.ndarray) -> np.ndarray:
    """Pixel coordinates as the integers OpenCV wants, with _SHIFT bits for the fraction."""
    return np.round(np.asarray(points) * (1 << _SHIFT)).astype(np.int32)


def _spot(point: np.ndarray) -> tuple[int, int]:
    x, y = _fixed(point)
    return int(x), int(y)


def _circle(image: np.ndarray, middle: np.ndarray, radius: float, colour: Colour, width: int) -> None:
    cv2.circle(image, _spot(middle), int(radius * (1 << _SHIFT)), colour, width, cv2.LINE_AA, _SHIFT)


def _trace(image: np.ndarray, line: np.ndarray, colour: Colour, width: int) -> None:
    """Draw a polyline, broken wherever a point is nan."""
    finite = np.isfinite(line).all(axis=1)
    cuts = np.flatnonzero(np.diff(finite)) + 1
    for start, stop in pairwise((0, *cuts, len(line))):
        if finite[start] and stop - start > 1:
            cv2.polylines(image, [_fixed(line[start:stop])], False, colour, width, cv2.LINE_AA, _SHIFT)


def _around(lines: Sequence[np.ndarray], spare: float) -> tuple[float, float, float, float]:
    """Bounding box of these polylines (left, top, right, bottom), with spare pixels added on every side.

    The box is empty if there is nothing in them.
    """
    points = np.vstack([*lines, np.empty((0, 2))])
    points = points[np.isfinite(points).all(axis=1)]
    return (*(points.min(axis=0) - spare), *(points.max(axis=0) + spare)) if len(points) else (0, 0, 0, 0)


def _window(image: np.ndarray, box: Sequence[float]) -> tuple[np.ndarray, np.ndarray]:
    """The part of image inside box (left, top, right, bottom), and its top left corner.

    Changing the part changes image. It is empty if box is completely outside.
    """
    left, top, right, bottom = (max(int(edge), 0) for edge in box)
    return image[top:bottom, left:right], np.array([left, top])


def _blend(image: np.ndarray, box: Sequence[float], share: float, draw: Callable[[np.ndarray, np.ndarray], object]) -> None:
    """Draw into box with opacity share, by calling draw(part, its top left corner)."""
    part, corner = _window(image, box)
    if part.size:
        top = part.copy()
        draw(top, corner)
        part[...] = cv2.addWeighted(top, share, part, 1 - share, 0)


def _mix(under: np.ndarray, over: np.ndarray, depth: np.ndarray) -> np.ndarray:
    """Blend over onto under. depth is the opacity of each pixel, 0 to 255, with a last axis of length 1."""
    share = depth.astype(np.float32) / 255
    return (under * (1 - share) + over * share).astype(np.uint8)


def _stamp(image: np.ndarray, picture: np.ndarray, middle: np.ndarray) -> None:
    """Paste a badge with its center at middle, cutting off whatever is outside the image."""
    tall, wide = picture.shape[:2]
    left, top = round(middle[0] - wide / 2), round(middle[1] - tall / 2)
    part, (x, y) = _window(image, (left, top, left + wide, top + tall))
    over = picture[y - top:, x - left:][:part.shape[0], :part.shape[1]]
    part[...] = _mix(part, over[..., :3], over[..., 3:])


@lru_cache(maxsize=4096)
def _plate(lines: tuple[tuple[str, int, Colour], ...], back: Colour, share: float, pad: tuple[int, int]) -> np.ndarray:
    """A badge with rounded corners and one line of text per (text, size, color). The last channel is opacity."""
    fonts = [_font(size) for _, size, _ in lines]
    boxes = [font.getbbox(text) for font, (text, _, _) in zip(fonts, lines)]
    wide = max(box[2] - box[0] for box in boxes) + 2 * pad[0]
    tall = sum(int(size * 1.18) for _, size, _ in lines) + 2 * pad[1]
    picture = Image.new("RGBA", (int(wide), tall), (0, 0, 0, 0))
    pen = ImageDraw.Draw(picture)
    pen.rounded_rectangle((0, 0, wide - 1, tall - 1), min(8, tall // 3), fill=(*back[::-1], int(255 * share)))
    y = pad[1]
    for font, box, (text, size, colour) in zip(fonts, boxes, lines):
        pen.text(((wide - (box[2] - box[0])) / 2 - box[0], y + int(size * 0.59)), text, font=font, fill=(*colour[::-1], 255), anchor="lm")
        y += int(size * 1.18)
    return np.asarray(picture)[..., [2, 1, 0, 3]]


@lru_cache(maxsize=None)
def _font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for name in _FONTS:
        with suppress(OSError):
            return ImageFont.truetype(name, size)
    return ImageFont.load_default(size)


@lru_cache(maxsize=None)
def _fading(scored: bool) -> tuple[int, ...]:
    """Strength of each piece of a trail, oldest first. Balls that miss are fainter."""
    return tuple(int(235 * ((k + 1) / _PIECES) ** 1.3 * (1 if scored else 0.6)) for k in range(_PIECES))


class _Encoder:
    """Saves frames one by one as a video. Use it in a with block.

    It uses ffmpeg if that is installed, otherwise the encoder built into OpenCV, which makes larger files.
    """

    def __init__(self, path: Path, fps: float):
        self._path, self._fps = path, fps
        self._process: subprocess.Popen | None = None
        self._writer: cv2.VideoWriter | None = None
        self._count = 0

    def __enter__(self) -> _Encoder:
        if tool := shutil.which("ffmpeg"):
            self._said = tempfile.TemporaryFile()
            self._process = subprocess.Popen(
                [tool, "-v", "error", "-y",
                 "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{FRAME_SIZE[0]}x{FRAME_SIZE[1]}", "-r", f"{self._fps:.6g}", "-i", "-",
                 "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(self._path)],
                stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=self._said,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        else:
            self._writer = cv2.VideoWriter(str(self._path), cv2.VideoWriter_fourcc(*"mp4v"), self._fps, FRAME_SIZE)
            if not self._writer.isOpened():
                raise OSError(f"can't write to {self._path.parent}")
        return self

    def add(self, image: np.ndarray) -> None:
        self._count += 1
        if self._writer is not None:
            self._writer.write(image)
            return
        try:
            self._process.stdin.write(image.tobytes())
        except OSError as error:
            raise self._broken() from error

    def __exit__(self, kind, *exc) -> None:
        if self._writer is not None:
            self._writer.release()
            # OpenCV doesn't say so when the disk is full
            if kind is None and self._readable() < self._count:
                raise OSError("the file is incomplete; the disk may be full")
            return
        with self._said:
            if kind is not None:
                self._process.kill()
            with suppress(OSError):
                self._process.stdin.close()
            if self._process.wait() and kind is None:
                raise self._broken()

    def _readable(self) -> int:
        """Number of frames in the saved file."""
        film = cv2.VideoCapture(str(self._path))
        try:
            return int(film.get(cv2.CAP_PROP_FRAME_COUNT))
        finally:
            film.release()

    def _broken(self) -> OSError:
        self._process.wait()
        self._said.seek(0)
        said = self._said.read().decode("utf-8", errors="replace").strip()
        return OSError(f"ffmpeg failed: {said[-300:] or 'unknown reason'}")
