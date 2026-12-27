"""The few seconds after the match ends.

At many events the broadcast fades out the stone border and the two small views right after the match (within 0.3
seconds), leaving the main camera in full screen. The camera usually tilts up too, which moves the field to the lower
half of the picture. But official counting goes on for 3 more seconds. The last wave of balls is dropping out of the HUB
exits just then, and skipping it would undercount END GAME.

So once the whole video has been read, these seconds are looked at again. The AprilTags give where the camera stops,
feature points are followed back through the turn, and the balls found in this time are added to the main view. The area
searched is as big as the usual main view, so the rest of the program doesn't need to know about the switch. It only
sees a main camera at a new angle with the graphics in other places.
"""
from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from itertools import dropwhile

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from . import calibrate, detect, sight, streak
from .ballnet import BallNet
from .calibrate import WHOLE, Calibration, Lens, Period, Stay, Watcher
from .camera import FRAME_SIZE, VIEWS, Camera
from .detect import DetectionSet
from .extend import ViewPoints
from .field import HUB_X
from .timebase import TimeBase
from .video import Frames

_STRIP = np.s_[706:750]        # rows of the stone bar; its pattern stays the same unless the broadcast switches
_PIECES = 120
_OTHER = 12.0                  # if the pieces are this far from their usual brightness on average, the border is gone
_BRIEF = 30                    # a border missing for fewer frames than this is not a switch
_USUAL = 600                   # needs this many frames with three views before it, so intro screens don't count
_FADING = 12                   # frames the fade takes; until it is done, nothing below the stone border can be used
_SETTLED = 30                  # frames the AprilTags must stay still; the pause before the camera turns is shorter
_LASTS = 312                   # frames to look at: 3 s of official counting plus time for the fade and the scoring
_X, _, _WIDE, _HIGH = sight.REGIONS["main"]         # search area: as big as the main view, starting at another row
_ABOVE = 350                   # start this many rows above the AprilTags: the exits just below are then in the middle
_ELSEWHERE = 0.3               # a camera this far or more from its old position is not the main camera (m)
_MISFIT = 1.5                  # neither is one with a larger AprilTag error than this (px, median)
# how much the lens may change: focal length (ratio), image center (px), two distortion coefficients
_GIVE = np.array([0.04, 8.0, 8.0, 0.08, 0.15])
_STAND = 0.05                  # how far the camera may have moved (m)
# some cameras zoom in while turning; if the focal length changed by this much, the zoom during the
# turn is unknown and those frames are skipped
_ZOOMED = 0.02

_EARLIER = 30                  # the camera often starts turning before the fade; look back at most this many frames
_LONGEST = 120                 # and at most this many frames back from where it stopped
_HEADER = 180                  # the top rows are the scoreboard and logos, which don't move with the camera
_POINTS, _APART = 600, 18      # most feature points to follow, at least this far (px) from each other and the graphics
_CHANGED = 25.0                # a point is lost if the brightness around it changes by this much on average
_TOGETHER = 4.0                # points this close to where the common motion puts them move together (px)
_FEWEST = 15
_EXIT = 0.9                    # approximate height of the exits (m)
_AROUND = 150.0                # points this many rows from the exits count 1/e as much when solving for the direction


@dataclass(frozen=True)
class Finale:
    """One stretch of full-screen broadcast: the fade starts at frame start, and it ends before frame stop.

    All coordinates are in the whole picture.
    """

    start: int
    stop: int
    stays: list[Stay]                          # where the AprilTags are; empty if the broadcast cut to something else
    top: int = 0                               # row where the ball search starts
    # (frames, points, 2): the feature points, up to frame stays[0].start; lost ones are NaN
    swing: np.ndarray = field(default_factory=lambda: np.zeros((1, 0, 2)))
    detections: DetectionSet | None = None
    boxes: np.ndarray = field(default_factory=lambda: sight.NOTHING)          # broadcast graphics covering the picture


class Border:
    """Records the stone bar in every frame, to work out afterwards when the broadcast switched to another picture."""

    def __init__(self) -> None:
        self._looks: list[np.ndarray] = []

    def update(self, image: np.ndarray) -> None:
        strip = image[_STRIP][:, ::2]
        self._looks.append(strip.reshape(len(strip), _PIECES, -1).mean(axis=(0, 2), dtype=np.float32))

    def replaced(self) -> list[tuple[int, int]]:
        """Every stretch where another picture was shown, as (start, stop) counted from the first frame read.

        It goes from the start of the fade until the border is back or the video ends.
        """
        if not self._looks:
            return []
        looks = np.array(self._looks)
        # the three-view layout is on the longest, so the median is what the border looks like
        there = np.abs(looks - np.median(looks, axis=0)).mean(axis=1) < _OTHER
        edges = np.flatnonzero(np.diff(there, prepend=True, append=True))
        return [(int(start), int(stop)) for start, stop in zip(edges[::2], edges[1::2])
                if stop - start >= _BRIEF and there[:start].sum() >= _USUAL]


def look(frames: Frames, border: Border, net: BallNet, lenses: Sequence[Lens],
         cancelled: Callable[[], bool] = lambda: False) -> tuple[Finale, ...]:
    """Look again at the few seconds after the broadcast switched to another picture.

    First the AprilTags, to see where the camera stopped; then back through the turn, to see how it got there; then the
    balls.
    """
    found, own = [], [replace(lens, view=WHOLE) for lens in lenses if lens.view == "main"]
    for start, stop in border.replaced():
        start, stop, watcher = frames.start + start, frames.start + stop, Watcher(own, (WHOLE,))
        with frames.again(start, min(stop, start + _LASTS)) as part:
            for frame, image in enumerate(part, start):
                if cancelled():
                    raise InterruptedError
                watcher.update(frame, image)
        stays = list(dropwhile(lambda stay: stay.stop - stay.start < _SETTLED, watcher.result()[WHOLE]))
        if not stays:
            found.append(Finale(start, stop, stays))
            continue
        still, top, boxes = int(stays[0].frames[0]), _top(stays[0]), sight.boxes(image, stone=False)
        # the AprilTags were found in an average of the first frames, while the camera may still be
        # slowing down, so start at the first frame measured on its own
        stays[0] = replace(stays[0], start=still)
        with frames.again(max(start - _EARLIER, still - _LONGEST, frames.start), still + 1) as part:
            swing = _followed([cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) for image in part], boxes)
        # skip frames the turn wasn't followed to: a ball is no use without the camera direction
        with frames.again(still + 1 - len(swing), stays[-1].stop) as part:
            balls = detect.detect(part, net, part, cancelled=cancelled, regions={"main": (_X, top, _WIDE, _HIGH)})
        found.append(Finale(start, stop, stays, top, swing, balls, boxes))
    return tuple(found)


def _top(stay: Stay) -> int:
    """Row where the ball search starts. stay holds the AprilTags seen after the camera stopped."""
    tags = np.median([corners[:, 1].mean() for corners in stay.corners.values()])
    # the network works on a 4-pixel grid, so start on a grid line
    return int(np.clip(tags - _ABOVE, 0, FRAME_SIZE[1] - _HIGH)) // 4 * 4


def _followed(images: Sequence[np.ndarray], boxes: np.ndarray) -> np.ndarray:
    """Follow the feature points of the last frame back through the turn: (frames, points, 2), NaN where lost.

    It stops at the first frame where they can't be followed.
    """
    last, mask = images[-1], np.full_like(images[-1], 255)
    mask[:_HEADER] = 0
    for x0, y0, x1, y1 in np.rint(boxes).astype(int):                            # graphics don't move with the camera
        mask[max(y0 - _APART, 0):y1 + _APART, max(x0 - _APART, 0):x1 + _APART] = 0
    points = cv2.goodFeaturesToTrack(last, _POINTS, 0.01, _APART, mask=mask)
    if points is None:
        return np.zeros((1, 0, 2))
    points = points[:, 0]
    # now, before: where the common motion puts each point in this frame and the one before
    found, now, before = [points], points, points
    for image in images[-2::-1]:
        guess = 2 * now - before                                                 # the turning speed changes smoothly
        spot, known, error = cv2.calcOpticalFlowPyrLK(last, image, points, guess, winSize=(21, 21), maxLevel=2,
                                                      flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
        good = (known[:, 0] > 0) & (error[:, 0] < _CHANGED) & ((spot > 0) & (spot < FRAME_SIZE)).all(axis=1)
        if good.sum() < _FEWEST:
            break
        move, agree = cv2.findHomography(points[good], spot[good], cv2.RANSAC, _TOGETHER)
        if move is None or agree.sum() < _FEWEST:
            break
        good[good] = agree[:, 0] > 0
        found.append(np.where(good[:, None], spot, np.nan))
        before, now = now, cv2.perspectiveTransform(points[None], move)[0].astype(np.float32)
    return np.array(found[::-1], dtype=float)


def carry_on(finales: Sequence[Finale], calibration: Calibration, points: dict[str, ViewPoints], base: TimeBase, first: int,
             swollen: float) -> tuple[Calibration, dict[str, ViewPoints]]:
    """Add the full-screen seconds to the main view, and drop whatever was read as three views in that time.

    calibration holds the cameras already fine-tuned with the balls, first is the video frame of row 0 of base, and
    swollen is how many times too big balls look in the main view.
    """
    for one in finales:
        if _three_pictures(calibration, one):
            continue
        periods = {view: _without(each, one) for view, each in calibration.periods.items()}
        points = {view: seen.take((seen.frame < one.start) | (seen.frame >= one.stop)) for view, seen in points.items()}
        before = [period for period in periods["main"] if period.stop <= one.start]
        usual = [period.camera for period in before if period.boxes is None]
        if usual and (turned := _turned(usual[-1], before[-1].stop, calibration.tags, one)):
            periods["main"] = sorted([*periods["main"], *turned], key=lambda period: period.start)
            points["main"] = _joined(points["main"], _points(one, base, first, turned, swollen))
        calibration = replace(calibration, periods=periods, full=(*calibration.full, (one.start, one.stop)))
    return calibration, points


def _three_pictures(calibration: Calibration, one: Finale) -> bool:
    """Whether the small views were still in place most of the time, so nothing was switched.

    This happens when most of the video is something else (such as a waiting screen before the stream starts), or when
    something covers the stone border.
    """
    shown = [sum(len(part.turn) for period in calibration.periods.get(view, ()) for part in _within(period, one.start, one.stop))
             for view in VIEWS if view != "main"]
    return max(shown) > (one.stop - one.start) / 2


def _within(period: Period, start: int, stop: int) -> list[Period]:
    """Keep only frames start to stop of a period; an empty list if none of it is inside."""
    start, stop = max(start, period.start), min(stop, period.stop)
    return [replace(period, start=start, stop=stop, turn=period.turn[start - period.start:stop - period.start])] if start < stop else []


def _without(periods: Sequence[Period], one: Finale) -> list[Period]:
    return [part for period in periods for part in _within(period, period.start, one.start) + _within(period, one.stop, period.stop)]


def _joined(one: ViewPoints, other: ViewPoints) -> ViewPoints:
    every = ViewPoints(*(np.concatenate([getattr(one, name), getattr(other, name)]) for name in ViewPoints.__dataclass_fields__))
    return every.take(np.argsort(every.time, kind="stable"))


def _turned(camera: Camera, since: int, tags: dict[int, np.ndarray], one: Finale) -> list[Period]:
    """Where the main camera turned to.

    Coordinates start at row one.top, in an area as big as the usual main view. camera is the main camera before the
    switch, its direction is already known before frame since, and tags holds the actual position of every AprilTag.
    """
    periods, up = [], np.array([0.0, one.top])
    for stay in one.stays:
        now = _posed(camera, tags, stay.corners)
        if now is None or np.linalg.norm(now.center - camera.center) >= _ELSEWHERE:
            continue
        start, turn = stay.start, calibrate._turns(stay, now)
        # put the frames of the turn in front, including the shake already in the frame where it stops
        if stay is one.stays[0] and abs(now.f / camera.f - 1) < _ZOOMED:
            swung = Rotation.from_rotvec(_swung(now, one.swing)) * Rotation.from_rotvec(turn[0])
            start, turn = start + 1 - len(one.swing), np.concatenate([swung.as_rotvec()[:-1], turn])
        whole = Period(start, stay.stop, replace(now, cy=now.cy - one.top), {tag: each - up for tag, each in stay.corners.items()}, turn,
                       one.boxes - np.tile(up, 2))
        periods += _within(whole, since, stay.stop)
    return periods


def _posed(camera: Camera, tags: dict[int, np.ndarray], corners: dict[int, np.ndarray]) -> Camera | None:
    """Find where the same camera points now from the AprilTags, or None if they don't fit.

    The lens parameters may shift a little too: the camera may zoom in while turning, and small errors in them matter
    more at a new angle.
    """
    first = calibrate._pose(camera, corners)
    if first is None:
        return None
    place, seen = np.concatenate([tags[tag] for tag in corners]), np.concatenate(list(corners.values()))
    lens, give = np.array(camera.params[:5]), _GIVE * (camera.f, 1, 1, 1, 1)

    def at(free: np.ndarray) -> Camera:
        return Camera.from_params([*(lens + free[:5] * give), *free[5:]], camera.roll)

    def miss(free: np.ndarray) -> np.ndarray:
        return at(free).project(place)[0] - seen

    def cost(free: np.ndarray) -> np.ndarray:
        return np.concatenate([miss(free).ravel() / calibrate._CORNER_SIGMA, free[:5], (at(free).center - camera.center) / _STAND])

    best = least_squares(cost, [*np.zeros(5), *first.params[5:]], loss="soft_l1").x
    return at(best) if np.median(np.linalg.norm(miss(best), axis=1)) < _MISFIT else None


def _swung(camera: Camera, swing: np.ndarray) -> np.ndarray:
    """How far the camera is turned in each frame compared with the last one (frames, 3). camera is the last frame's.

    A frame isn't captured all at once from top to bottom, so in a fast turn points at different heights move by
    different amounts. The exits are what has to be accurate, so points count less the farther they are from those rows.
    """
    def rays(xy: np.ndarray) -> np.ndarray:
        return camera.rays(xy) @ camera.rotation.T

    exits = camera.project(np.array([[-HUB_X, 0, _EXIT], [HUB_X, 0, _EXIT]]))[0][:, 1].mean()
    near, still, turns = np.exp(-((swing[-1, :, 1] - exits) / _AROUND) ** 2), rays(swing[-1]), []
    for place in swing[:-1]:
        seen = np.isfinite(place[:, 0])
        now, then, trust = rays(place[seen]), still[seen], near[seen]
        weight = trust
        # give points that turn differently from the rest less weight and solve again
        for _ in range(10):
            spin = Rotation.align_vectors(now, then, weights=weight)[0]
            weight = trust / (1 + (camera.f * np.linalg.norm(now - spin.apply(then), axis=1)) ** 2)
        turns.append(spin.as_rotvec())
    return np.array([*turns, np.zeros(3)])


def _points(one: Finale, base: TimeBase, first: int, periods: Sequence[Period], swollen: float) -> ViewPoints:
    """Moving balls in the full-screen frames, converted to where they would be with the camera still, as in periods.

    Balls covered by graphics, or in areas that haven't finished fading, are left out.
    """
    rows = one.detections.moving.view(0)
    frame, xy, radius = rows[:, 0].astype(int), rows[:, 2:4].astype(float), rows[:, 4].astype(float)
    # above the stone border there is no need to wait
    faded = (frame >= one.start + _FADING) | (xy[:, 1] < _STRIP.start - radius)
    clear = base.fresh[frame - first, 0] & faded
    xy -= [0, one.top]
    known = np.zeros(len(rows), dtype=bool)
    for period in periods:
        during = np.flatnonzero(clear & (frame >= period.start) & (frame < period.stop))
        during = during[~sight.covered(period.boxes, xy[during], radius[during])]
        xy[during] = period.steady(frame[during], xy[during])
        known[during] = True
    every = ViewPoints(base.time[frame - first, 0], xy, radius / swollen, rows[:, 5].astype(float), frame).take(known)
    return streak.merge(every.take(np.argsort(every.time, kind="stable")), "main", periods[0].boxes)
