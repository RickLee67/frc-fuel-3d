"""Find the intrinsics, position and direction of each camera from the AprilTags, and undo its shake.

Robots often hit the small cameras beside the field. Such a camera normally doesn't move at all, but one hit shifts the
picture by a few to a few hundred pixels and makes it shake for half a second. So Watcher first goes through the whole
video and tracks how far each AprilTag has moved in every frame:

- If the camera shakes and comes back, it is treated as turning slightly on the spot. Every frame gets its own
  correction, which stabilizes the picture.
- If it ends up in a new place, a new Period starts with its own position and direction.

All periods of a camera have the same intrinsics (focal length, image center, lens distortion), and their positions
differ by only a few centimeters. The result is only stable if they are all solved together (solve).
"""
from __future__ import annotations

import json
from collections import deque
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import median_filter

from . import tags
from .camera import VIEW_NAMES, VIEW_RECTS, VIEWS, Camera
from .field import load_tags

LIBRARY_PATH = Path(__file__).parent / "data" / "cameras.json"
WHOLE = "whole"            # main camera in full screen, often shown after the match; see finale.py
_RECTS = {**VIEW_RECTS, WHOLE: (0, 130, 1920, 950)}      # where each view is; WHOLE leaves out the scoreboard on top

_AVERAGE = 8               # frames averaged into one reference image, to cut noise
_SEARCH = 6                # px searched around where the tag was in the previous frame
_ALIKE = 0.75
_SURE = 0.83               # stricter until the tags are located: real ones score 0.85+, lookalikes at most 0.80
_NEAR, _FAR = 6, 14        # px searched around the predicted position; _FAR only if _NEAR finds nothing new
_TOO_FAR = 12.0            # px; after moving this far the reference images no longer work, so find the tags again
_MOVED = 0.6               # moved if the positions half a second before and after differ by this many px
_SAME_PLACE = 0.15
_HALF = 30                 # frames in half a second
_LOST = 20                 # search for the tags again after missing them this many times in a row
_RETRY = 15
_LONGEST_WAIT = 120
_SHOTS = 60                # frames in the median of a stay; up to 4 times as many are kept to choose from
_SHOT_EVERY = 20
_STEADY = 0.4              # frames within this many px of each other can share a median
_STRIDE = {"main": 10, "left": 1, "right": 1, WHOLE: 1}     # every nth frame; main is steady until the match ends
_MIN_TAGS = 3
_CORNER_SIGMA = 0.3        # error of a measured tag corner (px)
_CENTRE_SIGMA = 0.05       # how far one camera's position differs between stays (m)
_AGREE = 3.0               # a tag agrees with a camera if it is within this many px of its predicted place
_SMALLEST = 5.0
_RESIZED = 1.4             # reject tags this many times larger or smaller than predicted; real ones are 0.78 to 1.14x
_FREE_TAGS = 4             # an unknown lens needs at least this many tags to solve its intrinsics too
_FITS = 0.6                # with the right intrinsics, tags are off by less than this on average (px)
_BAD_TAG = 1.3
_FEW_TAGS = 8
_MISREAD = 25.0            # a tag is misread if the cost falls this much without it (sigma^2) and it doesn't fit
# Every stay of a view is solved together with its longest one. If that multiplies the residual of the longest
# one by this factor or more, the stay was filmed by a different camera. A tiny residual grows several times
# over from almost nothing, so it counts as at least the second number (px). In 58 whole-match videos, the same
# camera after a knock (173 stays) reached at most 1.3 times and was up to 14 cm away. Cuts to other pictures (7
# stays) were all at 1.8 times or more and 0.3 to 5 m away.
_DRAGGED, _FINEST = 1.5, 0.1
# Rolling shutter, in 1/60 s per 1000 rows. The sensor takes about 0.9 frames to read one image, which is drawn
# 1080 rows high in the main view and 528 rows high in the small views.
_USUAL_ROLL = {"main": 0.85, "left": 1.7, "right": 1.7}
# How far the structures on a real field usually are from the drawings: x, y and up in meters, then the turn in
# radians. Most are off by less than 1 cm, a few by several cm.
OUT_OF_PLACE = np.array([0.007, 0.007, 0.007, 0.005])


def _structures() -> tuple[dict[int, int], np.ndarray]:
    """Which structure each AprilTag is mounted on, and the center of the tags on each structure.

    The structures are the two HUBs, the four TRENCHES and the two alliance walls.
    """
    groups: dict[tuple, list[int]] = {}
    for tag, corners in load_tags().items():
        x, y, _ = corners.mean(axis=0)
        if abs(x) > 6:
            kind = ("wall",)
        elif abs(y) > 2:
            kind = ("trench", y > 0)
        else:
            kind = ("hub",)
        groups.setdefault((x > 0, *kind), []).append(tag)
    pivots = np.array([np.mean([load_tags()[tag].mean(axis=0) for tag in group], axis=0) for group in groups.values()])
    return {tag: i for i, group in enumerate(groups.values()) for tag in group}, pivots


MOUNTED_ON, PIVOTS = _structures()


def settled(points: np.ndarray, mount: int | np.ndarray, moved: np.ndarray) -> np.ndarray:
    """Where points from the drawings end up once their structure has moved and turned.

    mount is the index of the structure and moved is its (x, y, z, angle). Both can differ for every point.
    """
    away = points - PIVOTS[mount]
    cos, sin = np.cos(moved[..., 3]), np.sin(moved[..., 3])
    turned = np.stack([cos * away[:, 0] - sin * away[:, 1], sin * away[:, 0] + cos * away[:, 1], away[:, 2]], axis=1)
    return PIVOTS[mount] + turned + moved[..., :3]


class CalibrationError(ValueError):
    """The video doesn't show enough AprilTags to locate a camera."""


@dataclass(frozen=True)
class Lens:
    """Intrinsics of one camera (or one type of camera) and how certain they are, as f, cx, cy, k1, k2."""

    name: str
    view: str
    mean: np.ndarray
    sigma: np.ndarray
    roll: float | None = None          # rolling shutter; still tags don't show it, so None means use _USUAL_ROLL
    exact: bool = True                 # this exact camera; False is a type used at many events, each a bit different
    kind: str = ""                     # type, empty if unknown; left and right are always the same type in a match

    def to_json(self) -> dict:
        return {"name": self.name, "view": self.view, "mean": np.round(self.mean, 5).tolist(),
                "sigma": np.round(self.sigma, 5).tolist(), "roll": None if self.roll is None else round(self.roll, 4),
                "exact": self.exact, "kind": self.kind}

    @classmethod
    def from_json(cls, one: dict) -> Lens:
        return cls(one["name"], one["view"], np.array(one["mean"]), np.array(one["sigma"]), one["roll"], one["exact"], one.get("kind", ""))


@dataclass(frozen=True)
class Stay:
    """What one view saw while its camera stayed in roughly the same place."""

    start: int
    stop: int
    corners: dict[int, np.ndarray]     # tag -> its four corners when the camera is at rest
    frames: np.ndarray
    order: tuple[int, ...]             # the tag in each column of moves
    moves: np.ndarray                  # (frame, tag, 2): px moved from corners, NaN where not seen


@dataclass(frozen=True)
class Period:
    """One camera in one place, for frames start <= f < stop (not a match period)."""

    start: int
    stop: int
    camera: Camera
    corners: dict[int, np.ndarray]
    turn: np.ndarray                   # (frame, 3): extra turn (rad, camera axes), interpolated where no tag is seen
    boxes: np.ndarray | None = None    # broadcast graphics while the main camera is in full screen, otherwise None

    def steady(self, frame: np.ndarray, xy: np.ndarray) -> np.ndarray:
        """Convert pixels seen in these frames to where they would be without camera shake."""
        return self._turned(frame, xy, -1.0)

    def shaken(self, frame: np.ndarray, xy: np.ndarray) -> np.ndarray:
        """The reverse of steady: where points at xy (without shake) actually appear in these frames."""
        return self._turned(frame, xy, 1.0)

    def _turned(self, frame: np.ndarray, xy: np.ndarray, sign: float) -> np.ndarray:
        camera = self.camera
        local = camera.rays(xy) @ camera.rotation.T
        local = _rotate(local, sign * self.turn[np.asarray(frame) - self.start])
        return camera.project(camera.center + local @ camera.rotation)[0]


@dataclass(frozen=True)
class ViewReport:
    lens: Lens | None                  # known camera that was used; None if solved from scratch
    residual: float                    # median residual of the tag corners (px)
    left_out: dict[int, float] = field(default_factory=dict)     # tag -> px it is off when solved without it
    prior: Lens | None = None          # prior on the intrinsics: this camera, its type, or just a rough guess


@dataclass(frozen=True)
class Calibration:
    periods: dict[str, list[Period]]
    reports: dict[str, ViewReport]
    moved: np.ndarray = field(default_factory=lambda: np.zeros((len(PIVOTS), 4)))      # how far each structure is off
    full: tuple[tuple[int, int], ...] = ()             # frames with the main camera in full screen, see finale.py

    @property
    def cameras(self) -> dict[str, Camera]:
        """The camera of each view at the start of the video."""
        return {view: periods[0].camera for view, periods in self.periods.items() if periods}

    @property
    def tags(self) -> dict[int, np.ndarray]:
        """Where the corners of each AprilTag really are on this field."""
        return {tag: settled(corners, MOUNTED_ON[tag], self.moved[MOUNTED_ON[tag]])
                for tag, corners in load_tags().items()}

    @property
    def usual(self) -> Calibration:
        """This calibration, limited to the times when the broadcast shows its usual three views."""
        return replace(self, periods={view: [p for p in periods if p.boxes is None] for view, periods in self.periods.items()})

    def at(self, view: str, frame: int) -> Period | None:
        return next((p for p in self.periods.get(view, ()) if p.start <= frame < p.stop), None)

    def save(self, path: str | Path) -> None:
        arrays, index = {}, {"periods": {}, "reports": {}, "moved": self.moved.tolist(), "full": self.full}
        for view, periods in self.periods.items():
            index["periods"][view] = [{"start": p.start, "stop": p.stop, "camera": p.camera.params.tolist(), "roll": p.camera.roll,
                                       "corners": {str(tag): xy.tolist() for tag, xy in p.corners.items()},
                                       "boxes": None if p.boxes is None else p.boxes.tolist()} for p in periods]
            for i, p in enumerate(periods):
                arrays[f"{view}_{i}"] = p.turn.astype(np.float32)
        for view, report in self.reports.items():
            index["reports"][view] = {"lens": report.lens and report.lens.to_json(), "residual": report.residual,
                                      "left_out": {str(tag): value for tag, value in report.left_out.items()},
                                      "prior": report.prior and report.prior.to_json()}
        np.savez_compressed(path, index=json.dumps(index), **arrays)

    @classmethod
    def load(cls, path: str | Path) -> Calibration:
        with np.load(path) as data:
            index = json.loads(str(data["index"]))
            periods = {view: [Period(p["start"], p["stop"], Camera.from_params(p["camera"], p["roll"]),
                                     {int(tag): np.array(xy) for tag, xy in p["corners"].items()},
                                     data[f"{view}_{i}"].astype(float), None if p["boxes"] is None else np.array(p["boxes"]))
                              for i, p in enumerate(each)]
                       for view, each in index["periods"].items()}
        reports = {view: ViewReport(r["lens"] and Lens.from_json(r["lens"]), r["residual"],
                                    {int(tag): value for tag, value in r["left_out"].items()},
                                    r["prior"] and Lens.from_json(r["prior"]))
                   for view, r in index["reports"].items()}
        return cls(periods, reports, np.array(index["moved"]), tuple(map(tuple, index["full"])))


def load_library(path: Path = LIBRARY_PATH) -> list[Lens]:
    """Known cameras and common camera types, collected from the calibrations of many matches."""
    if not path.is_file():
        return []
    return [Lens.from_json(one) for one in json.loads(path.read_text(encoding="utf-8"))]


# Tracking the AprilTags from frame to frame


def _rotate(vectors: np.ndarray, turn: np.ndarray) -> np.ndarray:
    """Rotate each vector by its own rotation vector (Rodrigues' formula)."""
    turn = np.broadcast_to(turn, vectors.shape)
    angle = np.linalg.norm(turn, axis=1, keepdims=True)
    axis = turn / np.maximum(angle, 1e-12)
    return (vectors * np.cos(angle) + np.cross(axis, vectors) * np.sin(angle)
            + axis * (axis * vectors).sum(axis=1, keepdims=True) * (1 - np.cos(angle)))


@dataclass
class _Watched:
    """A stay that is still being tracked."""

    start: int
    corners: dict[int, np.ndarray]
    patches: list[tuple[int, int, np.ndarray]]         # per tag: x, y of its top left corner, reference image
    shift: np.ndarray = field(default_factory=lambda: np.zeros(2))
    lost: int = 0
    last_seen: int = 0
    rows: list[tuple[int, np.ndarray]] = field(default_factory=list)
    shots: list[tuple[np.ndarray, np.ndarray]] = field(default_factory=list)


class _ViewWatcher:
    """Watches one view and records how far each AprilTag moves in every frame.

    Images are cropped to the view, but corners are in full-frame pixels.
    """

    def __init__(self, view: str, lenses: Sequence[Lens]):
        self.view, self.lenses = view, lenses
        self.origin = np.array(_RECTS[view][:2])
        self.recent: deque[np.ndarray] = deque(maxlen=_AVERAGE)
        self.now: _Watched | None = None
        self.done: list[_Watched] = []
        self.failed: list[tuple[int, np.ndarray]] = []
        self.next_try, self.wait = 0, _RETRY

    def update(self, frame: int, image: np.ndarray) -> None:
        self.recent.append(image)
        if self.now is None:
            if frame >= self.next_try and len(self.recent) == _AVERAGE:
                self._begin(frame)
                # The broadcast has probably cut to something else, so wait longer after every failed search.
                self.next_try, self.wait = frame + self.wait, min(2 * self.wait, _LONGEST_WAIT)
            return
        moves = self._measure(image)
        seen = np.isfinite(moves[:, 0])
        if not seen.any():
            self.now.lost += 1
            if self.now.lost >= _LOST:
                self._close()
            return
        self.now.lost, self.now.last_seen = 0, frame
        self.now.shift = np.median(moves[seen], axis=0)
        self.now.rows.append((frame, moves))
        if np.linalg.norm(self.now.shift) > _TOO_FAR:
            self._close()
        elif frame % _SHOT_EVERY == 0 and len(self.now.shots) < 4 * _SHOTS:
            self.now.shots.append((self.now.shift, image))

    def _begin(self, frame: int) -> None:
        """Look for tags in the average of the last few frames, then start a new stay or resume the last one."""
        average = np.mean(self.recent, axis=0, dtype=np.float32)
        corners = locate(average, self.view, self.lenses)
        first = frame - (_AVERAGE - 1) * _STRIDE[self.view]
        if len(corners) < _MIN_TAGS:
            self.failed.append((first, average))
            return
        if self.done:
            before = self.done[-1].corners
            apart = [corners[tag].mean(axis=0) - before[tag].mean(axis=0) for tag in corners if tag in before]
            # the tags were only hidden for a while, so go on with the last stay
            if apart and np.linalg.norm(shift := np.median(apart, axis=0)) < _TOO_FAR * 0.8:
                self.now = self.done.pop()
                self.now.shift, self.now.lost = shift, 0
                return
        self.now = _Watched(first, corners, self._patches(average, corners), last_seen=frame)
        self._look_back()

    def _look_back(self) -> None:
        """After finding the tags, go back through the images where the search failed.

        If the tags turn out to be in the same place there, the camera was already here, so the stay starts earlier.
        """
        while self.failed:
            first, image = self.failed.pop()
            moves = self._measure(image)
            seen = np.isfinite(moves[:, 0])
            if not seen.any() or np.linalg.norm(np.median(moves[seen], axis=0)) > _SAME_PLACE:
                break
            self.now.start = first
        self.failed.clear()
        if self.done:                                          # the averaged frames may reach into the last stay
            self.now.start = max(self.now.start, self.done[-1].last_seen + 1)

    def _patches(self, image: np.ndarray, corners: dict[int, np.ndarray]) -> list[tuple[int, int, np.ndarray]]:
        patches = []
        for each in corners.values():
            low = np.floor(each.min(axis=0) - self.origin - 3).astype(int)
            high = np.ceil(each.max(axis=0) - self.origin + 4).astype(int)
            low, high = np.maximum(low, 0), np.minimum(high, (image.shape[1], image.shape[0]))
            patches.append((int(low[0]), int(low[1]), image[low[1]:high[1], low[0]:high[0]]))
        return patches

    def _measure(self, image: np.ndarray) -> np.ndarray:
        """How far each tag has moved from its reference image (px), NaN if it can't be seen clearly."""
        height, width = image.shape
        moves = np.full((len(self.now.patches), 2), np.nan)
        base = np.rint(self.now.shift).astype(int)
        for k, (x, y, patch) in enumerate(self.now.patches):
            left, top = x + base[0] - _SEARCH, y + base[1] - _SEARCH
            right, bottom = left + patch.shape[1] + 2 * _SEARCH, top + patch.shape[0] + 2 * _SEARCH
            if left < 0 or top < 0 or right > width or bottom > height:
                continue
            window = image[top:bottom, left:right].astype(np.float32)
            likeness = cv2.matchTemplate(window, patch, cv2.TM_CCOEFF_NORMED)
            _, best, _, (px, py) = cv2.minMaxLoc(likeness)
            if best >= _ALIKE and 0 < px < 2 * _SEARCH and 0 < py < 2 * _SEARCH:
                moves[k] = (px + _vertex(*likeness[py, px - 1:px + 2]), py + _vertex(*likeness[py - 1:py + 2, px]))
                moves[k] += base - _SEARCH
        return moves

    def _close(self) -> None:
        self.done.append(self.now)
        self.now = None
        self.next_try, self.wait = 0, _RETRY

    def result(self) -> list[Stay]:
        if self.now is not None:
            self._close()
        stays = [stay for one in self.done if one.rows for stay in _split(self._settle(one))]
        return [stay for stay in stays if len(stay.corners) >= _MIN_TAGS]

    def _settle(self, one: _Watched) -> Stay:
        """Align the tags again at the place where the camera rested most of the time.

        Taking the median of many frames removes whatever moves, and most of the noise.
        """
        corners, base = one.corners, np.zeros(2)
        if one.shots:
            shifts = np.array([shift for shift, _ in one.shots])
            near = np.linalg.norm(shifts[:, None] - shifts[None], axis=2) < _STEADY
            group = np.flatnonzero(near[near.sum(axis=1).argmax()])
            if len(group) >= 5:
                chosen = group[np.linspace(0, len(group) - 1, min(len(group), _SHOTS)).astype(int)]
                picture = np.median([one.shots[i][1] for i in chosen], axis=0).astype(np.float32)
                base = np.median(shifts[group], axis=0)
                corners = locate(picture, self.view, self.lenses, {tag: each + base for tag, each in one.corners.items()})
        frames = np.array([frame for frame, _ in one.rows])
        return Stay(one.start, one.last_seen + 1, corners, frames, tuple(one.corners),
                    np.array([moves for _, moves in one.rows]) - base)


def _split(stay: Stay) -> list[Stay]:
    """Cut a stay wherever the camera moved; the median move of each part tells where its corners are."""
    cuts = [0, *_moved_at(stay), len(stay.frames)]
    parts = []
    for first, last in zip(cuts, cuts[1:]):
        moves = stay.moves[first:last]
        seen = np.isfinite(moves[:, :, 0]).sum(axis=0) >= max(1, 0.05 * len(moves))
        rest = {tag: np.nanmedian(moves[:, k], axis=0) for k, tag in enumerate(stay.order) if seen[k] and tag in stay.corners}
        shift = np.array([rest.get(tag, (np.nan, np.nan)) for tag in stay.order])
        if rest and np.linalg.norm(np.median(list(rest.values()), axis=0)) < _SAME_PLACE:
            # Tags that were hidden at first have no tracked moves, so they only count if the camera was resting
            # in the place where they were found.
            rest.update({tag: np.zeros(2) for tag in stay.corners if tag not in stay.order})
        parts.append(Stay(int(stay.frames[first]) if first else stay.start,
                          int(stay.frames[last]) if last < len(stay.frames) else stay.stop,
                          {tag: stay.corners[tag] + move for tag, move in rest.items()},
                          stay.frames[first:last], stay.order, moves - shift))
    return parts


def _moved_at(stay: Stay) -> list[int]:
    """Find the measurements at which the camera moved.

    The positions half a second before and after differ a lot there, and more than anywhere nearby.
    """
    if len(stay.frames) < 2:
        return []
    half = max(1, round(_HALF / max(1, np.median(np.diff(stay.frames)))))
    if len(stay.frames) <= 2 * half:
        return []
    moves = median_filter(_fill(stay.moves.copy()), size=(2 * half + 1, 1, 1), mode="nearest")
    jump = np.zeros(len(moves))
    jump[half:-half] = np.median(np.linalg.norm(moves[2 * half:] - moves[:-2 * half], axis=2), axis=1)
    found = []
    while (jump > _MOVED).any():
        at = int(jump.argmax())
        found.append(at)
        jump[max(0, at - 2 * half):at + 2 * half] = 0
    return sorted(found)


def _vertex(before: float, here: float, after: float) -> float:
    """Peak of the parabola through three neighboring likenesses, relative to the middle one."""
    bend = before - 2 * here + after
    return 0.5 * (before - after) / bend if bend < 0 else 0.0


class Watcher:
    """Goes through the frames in order and records where each camera stays, when, and how it shakes."""

    def __init__(self, lenses: Sequence[Lens] = (), views: Sequence[str] = VIEWS):
        self._views = [_ViewWatcher(view, lenses) for view in views]

    def update(self, frame: int, image: np.ndarray) -> None:
        for watcher in self._views:
            if frame % _STRIDE[watcher.view] == 0:
                x, y, w, h = _RECTS[watcher.view]
                watcher.update(frame, cv2.cvtColor(image[y:y + h, x:x + w], cv2.COLOR_BGR2GRAY))

    def result(self) -> dict[str, list[Stay]]:
        return {watcher.view: watcher.result() for watcher in self._views}


# Finding every visible AprilTag in one image


def locate(gray: np.ndarray, view: str, lenses: Sequence[Lens],
           known: dict[int, np.ndarray] | None = None) -> dict[int, np.ndarray]:
    """Find the four corners of every AprilTag in one view, in full-frame pixels.

    Ordinary detection finds a few of them. They give a rough camera position, which predicts where the other tags
    should be, and each of those is then aligned with the image. A few tags close together fit every known camera, so
    the possible cameras are tried in turn and the one that predicts the most tags is used.

    gray is the view's own float32 grayscale image. known is where the tags were thought to be, and may be wrong.
    """
    origin = np.array(_RECTS[view][:2])
    fresh = {tag: each + origin for tag, each in tags.find(gray, (0, 0, gray.shape[1], gray.shape[0])).items()}
    known = known or {}
    guesses = [guess for found in (known, fresh) for guess in _guesses(found, view, lenses)]
    best, most = known, -1
    for guess in guesses:
        placed, agree = _spread(gray, view, guess, fresh)
        if agree > most:
            best, most = placed, agree
        if agree > 0.8 * len(visible(guess.camera, view)):
            break
    return best


def _spread(gray: np.ndarray, view: str, guess: _Guess,
            fresh: dict[int, np.ndarray]) -> tuple[dict[int, np.ndarray], int]:
    """Find all the tags starting from a rough camera, and count how many of them agree with each other.

    With only one or two tags, a prediction on the far side of the image can be over 20 px off. So the certain ones are
    taken first and used to improve the camera, and then the search goes further out until nothing new turns up. fresh
    holds the tags that were detected directly.
    """
    origin = np.array(_RECTS[view][:2])

    def align(reach: int, alike: float) -> dict[int, np.ndarray]:
        found = {}
        for tag, expected in visible(guess.camera, view).items():
            corners, likeness = tags.align(gray, expected - origin, tag, reach)
            size = tags.sides(corners)
            grown = np.divide(size, tags.sides(expected))
            # In the wrong place, the pattern often shrinks to a small patch that matches the background.
            if likeness > alike and min(size) >= _SMALLEST and grown.min() > 1 / _RESIZED and grown.max() < _RESIZED:
                found[tag] = corners + origin
        return found

    def recognised() -> dict[int, np.ndarray]:
        """Directly detected tags that agree with the current camera."""
        return {tag: each for (tag, each), error in zip(fresh.items(), _errors(guess.camera, fresh)) if error < _AGREE}

    placed: dict[int, np.ndarray] = {}
    reach = _NEAR
    while reach:
        sure = recognised() | align(reach, _SURE)
        guess = guess.refined(sure)
        if len(sure) > len(placed):
            placed, reach = sure, _NEAR
        else:
            reach = _FAR if reach == _NEAR else 0
    placed |= recognised() | align(3, _ALIKE)
    return placed, _agreeing(guess.refined(placed).camera, placed)


def visible(camera: Camera, view: str) -> dict[int, np.ndarray]:
    """The tags this camera should see, and where their corners should be."""
    x, y, w, h = _RECTS[view]
    result = {}
    for tag, corners in load_tags().items():
        normal = np.cross(corners[3] - corners[0], corners[1] - corners[0])
        toward = camera.center - corners.mean(axis=0)
        facing = normal @ toward / (np.linalg.norm(normal) * np.linalg.norm(toward))
        uv, depth = camera.project(corners)
        inside = ((uv > (x + 6, y + 6)) & (uv < (x + w - 6, y + h - 6))).all()
        if facing < 0.12 or depth.min() < 0.3 or not inside or not camera.covers(corners):
            continue
        if min(np.linalg.norm(uv[1] - uv[0]), np.linalg.norm(uv[3] - uv[0])) >= 6:
            result[tag] = uv
    return result


@dataclass(frozen=True)
class _Guess:
    camera: Camera
    prior: Lens
    enough: int                        # tags needed to solve the intrinsics as well

    def refined(self, found: dict[int, np.ndarray]) -> _Guess:
        """Solve the camera position again from these tags.

        If the intrinsics clearly don't fit and there are enough tags, they are solved too. Otherwise predictions on the
        far side of the image would be off.
        """
        camera = _pose(self.camera, found)
        if camera is None:
            return self
        posed = replace(self, camera=camera)
        if len(found) < self.enough or max(_errors(camera, found)) < _FITS:
            return posed
        solved = posed.with_lens(found)
        if _misfit(solved.camera, found) > _FITS:
            other = _new_lens(found, self.prior.view)
            if other is not None and _misfit(other.camera, found) < 0.5 * _misfit(solved.camera, found):
                return other
        return solved

    def with_lens(self, found: dict[int, np.ndarray]) -> _Guess:
        """Solve the intrinsics as well."""
        now = adjust([found], self.camera.params[:5], self.camera.params[None, 5:], self.prior)
        return replace(self, camera=Camera.from_params([*now.lens[0], *now.poses[0]]))


def _guesses(found: dict[int, np.ndarray], view: str, lenses: Sequence[Lens]) -> list[_Guess]:
    """Possible cameras, best first: every known one that fits, or one with solved intrinsics if none does."""
    if len(found) < 2:
        return []
    known = [_Guess(camera, _akin(lens), _MIN_TAGS) for lens in lenses if lens.view == view
             if (camera := _pose(_unplaced(lens.mean), found)) and camera.center[2] > 0]
    known.sort(key=lambda guess: _misfit(guess.camera, found))
    exact = [guess for guess in known if _agreeing(guess.camera, found) == len(found)]
    if exact or len(found) < _MIN_TAGS:
        return exact or known[:1]

    def rank(guess: _Guess) -> tuple[int, float]:                    # misfits below _FITS tie, so the order is kept
        return -_agreeing(guess.camera, found), max(_misfit(guess.camera, found), _FITS)

    # Cameras of the same type differ a little. Use the adjusted one if it fits more tags, or fits them better.
    known = sorted((min(guess, guess.refined(found), key=rank) for guess in known), key=rank)
    # now and then one of the detected tags is wrong
    close = [guess for guess in known if _agreeing(guess.camera, found) >= max(len(found) - 1, _MIN_TAGS)]
    if close:
        return close
    new = _new_lens(found, view)
    return sorted(known + ([new] if new else []), key=rank)[:1]


def _new_lens(found: dict[int, np.ndarray], view: str) -> _Guess | None:
    """Treat the camera as unknown: start from a range of focal lengths and keep the best fit.

    With enough tags the intrinsics are solved too.
    """
    lenses = [_anything(view, f) for f in np.geomspace(350, 2400, 14)]
    tried = [_Guess(camera, lens, _FREE_TAGS) for lens in lenses if (camera := _pose(_unplaced(lens.mean), found))]
    tried.sort(key=lambda guess: _misfit(guess.camera, found))
    if len(found) >= _FREE_TAGS:
        tried = [guess.with_lens(found) for guess in tried[:3]]
    return min(tried, key=lambda guess: _misfit(guess.camera, found), default=None)


def _agreeing(camera: Camera, found: dict[int, np.ndarray]) -> int:
    return sum(error < _AGREE for error in _errors(camera, found))


def _errors(camera: Camera, found: dict[int, np.ndarray]) -> list[float]:
    """Mean corner error of each tag (px)."""
    world = load_tags()
    return [float(np.linalg.norm(camera.project(world[tag])[0] - each, axis=1).mean()) for tag, each in found.items()]


def _misfit(camera: Camera, found: dict[int, np.ndarray]) -> float:
    return float(np.median(_errors(camera, found)))


def _unplaced(lens: Iterable[float]) -> Camera:
    """A camera with known intrinsics (f, cx, cy, k1, k2) and no position yet."""
    return Camera(*lens, (0, 0, 0), (0, 0, 1))


def _pose(camera: Camera, found: dict[int, np.ndarray]) -> Camera | None:
    """Position and direction from the tags, with the intrinsics fixed; misplaced tags are left out."""
    layout = load_tags()
    numbers = [tag for tag in found if tag in layout]
    if len(numbers) < 2:
        return None
    world = np.concatenate([layout[tag] for tag in numbers])
    lens = camera.f, camera.cx, camera.cy, camera.k1, camera.k2
    rays = _unplaced(lens).rays(np.concatenate([found[tag] for tag in numbers]))
    if (rays[:, 2] < 0.05).any():
        return None
    plane = rays[:, :2] / rays[:, 2:]                                # as seen without distortion at focal length 1
    try:
        solved, rvec, tvec, inliers = cv2.solvePnPRansac(world, plane, np.eye(3), None, iterationsCount=300,
                                                         reprojectionError=6 / camera.f, flags=cv2.SOLVEPNP_SQPNP)
    except cv2.error:
        return None
    if not solved or inliers is None or len(inliers) < 6:
        return None
    keep = inliers.ravel()
    _, rvec, tvec = cv2.solvePnP(world[keep], plane[keep], np.eye(3), None, rvec, tvec, True, cv2.SOLVEPNP_ITERATIVE)
    return Camera(*lens, tuple(rvec.ravel()), tuple(tvec.ravel()))


# Solving the intrinsics and all stays together


@dataclass(frozen=True)
class Adjusted:
    lens: np.ndarray                   # (cameras, 5): f, cx, cy, k1, k2
    poses: np.ndarray                  # (stays, 6): rotation vector and translation
    moved: np.ndarray                  # (structures, 4): offset from the drawings, as in OUT_OF_PLACE
    error: list[dict[int, float]]      # per stay: tag -> mean residual (px)
    evidence: float                    # log evidence for the priors; only comparable on the same tags
    cost: float                        # all errors added up, in sigma^2


def _project_all(lens: np.ndarray, poses: np.ndarray, world: np.ndarray) -> np.ndarray:
    """Project each point with its own intrinsics and pose."""
    f, cx, cy, k1, k2 = lens.T
    local = _rotate(world, poses[:, :3]) + poses[:, 3:]
    side = np.hypot(local[:, 0], local[:, 1])
    theta = np.arctan2(side, local[:, 2])
    scale = f * theta * (1 + k1 * theta**2 + k2 * theta**4) / np.maximum(side, 1e-12)
    return np.stack([cx + scale * local[:, 0], cy + scale * local[:, 1]], axis=1)


def _centres(poses: np.ndarray) -> np.ndarray:
    """Camera position on the field for each pose."""
    return -_rotate(poses[:, 3:], -poses[:, :3])


def soft(error: np.ndarray) -> np.ndarray:
    """Cost of each row: quadratic when small, linear when large, so a few outliers can't pull everything off."""
    return 8 * (np.sqrt(1 + (error**2).sum(axis=1) / 4) - 1)


def trust(error: np.ndarray) -> np.ndarray:
    """The weights that go with soft."""
    return 1 / np.sqrt(1 + (error**2).sum(axis=1) / 4)


# step sizes for numeric derivatives: intrinsics, pose, structure
_STEPS = np.array([1e-2, 1e-2, 1e-2, 1e-6, 1e-6] + [1e-6] * 6 + [1e-6] * 4)


def adjust(stays: Sequence[dict[int, np.ndarray]], lens: np.ndarray, poses: np.ndarray, prior: Lens) -> Adjusted:
    """Solve the shared intrinsics and the pose of every stay of one camera, with the structures as drawn.

    stays holds the tag corners seen in each stay, lens and poses are starting values, and prior is the prior on the
    intrinsics.
    """
    return _adjust(stays, np.zeros(len(stays), dtype=int), np.reshape(lens, (1, 5)), poses, [prior], movable=False)


def _adjust(stays: Sequence[dict[int, np.ndarray]], owner: np.ndarray, lenses: np.ndarray, poses: np.ndarray,
            priors: Sequence[Lens], movable: bool) -> Adjusted:
    """Solve all stays of several cameras together.

    owner says which camera each stay belongs to. movable lets the structures be slightly off from the drawings. Stays
    of one camera share its intrinsics, and their positions differ by only a few centimeters.
    """
    count, machines = len(stays), len(priors)
    first_pose, first_move = 5 * machines, 5 * machines + 6 * count
    total = first_move + (4 * len(PIVOTS) if movable else 0)
    which = np.repeat(np.arange(count), [4 * len(one) for one in stays])
    mount = np.repeat([MOUNTED_ON[tag] for one in stays for tag in one], 4)
    seen = np.concatenate([each for one in stays for each in one.values()])
    world = np.concatenate([load_tags()[tag] for one in stays for tag in one])
    same = owner[:, None] == owner
    level = np.eye(count) - same / same.sum(axis=1)                                # subtracts the mean of each camera
    # The unknowns each corner depends on: intrinsics of its camera, pose of its stay, offset of its structure.
    columns = np.concatenate([5 * owner[which][:, None] + np.arange(5), first_pose + 6 * which[:, None] + np.arange(6),
                              first_move + 4 * mount[:, None] + np.arange(4)], axis=1)
    columns = columns[:, :15 if movable else 11]
    middle = np.concatenate([prior.mean for prior in priors])
    stiffness = np.concatenate([1 / prior.sigma for prior in priors])

    def unpacked(x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Split x into intrinsics per camera, pose per stay and offset per structure."""
        return x[:first_pose].reshape(-1, 5), x[first_pose:first_move].reshape(-1, 6), x[first_move:].reshape(-1, 4)

    def image_error(each: np.ndarray) -> np.ndarray:
        """Parameters of each corner -> how many sigma it is from where it was measured."""
        place = settled(world, mount, each[:, 11:]) if movable else world
        return (_project_all(each[:, :5], each[:, 5:11], place) - seen) / _CORNER_SIGMA

    def beliefs(x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """How many sigma the intrinsics, the stay positions and the structures are from their priors."""
        lens, places, moved = unpacked(x)
        return stiffness * (lens.ravel() - middle), level @ _centres(places) / _CENTRE_SIGMA, moved / OUT_OF_PLACE

    def cost(miss: np.ndarray, others: tuple[np.ndarray, np.ndarray, np.ndarray]) -> float:
        lens, centre, moved = others
        return float(soft(miss).sum() + soft(moved).sum() + (lens**2).sum() + (centre**2).sum())

    def linearized(x: np.ndarray, miss: np.ndarray, others: tuple[np.ndarray, np.ndarray, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        """Quadratic approximation of the cost near x: (normal matrix, gradient)."""
        each, (lens, centre, moved) = x[columns], others
        slope = np.stack([(image_error(each + step) - miss) / step.max() for step in np.diag(_STEPS[:columns.shape[1]])], axis=2)
        weight, loose = trust(miss), trust(moved)[:, None]
        normal = np.diag(np.concatenate([stiffness**2, np.zeros(6 * count), (loose * OUT_OF_PLACE**-2).ravel()]))
        target = np.concatenate([stiffness * lens, np.zeros(6 * count), (loose * (moved * (1 / OUT_OF_PLACE))).ravel()])
        np.add.at(normal, (columns[:, :, None], columns[:, None, :]), np.einsum("nia,n,nib->nab", slope, weight, slope))
        np.add.at(target, columns, np.einsum("nia,n,ni->na", slope, weight, miss))
        _, places, _ = unpacked(x)
        tilt = np.stack([(_centres(places + step) - _centres(places)) / 1e-6 for step in np.eye(6) * 1e-6], axis=2)
        for axis in range(3):
            design = np.zeros((count, total))
            design[:, first_pose:first_move] = (level[:, :, None] * tilt[None, :, axis] / _CENTRE_SIGMA).reshape(count, -1)
            normal += design.T @ design
            target += design.T @ centre[:, axis]
        return normal, target

    x = np.concatenate([np.ravel(lenses), np.ravel(poses), np.zeros(total - first_move)]).astype(float)
    miss, others = image_error(x[columns]), beliefs(x)
    damping = 1e-3
    for _ in range(80):
        normal, target = linearized(x, miss, others)
        gain, before = 0.0, cost(miss, others)
        while damping < 1e8:
            trial = x - np.linalg.solve(normal + damping * np.diag(np.diag(normal) + 1e-12), target)
            trial_miss, trial_others = image_error(trial[columns]), beliefs(trial)
            gain = before - cost(trial_miss, trial_others)
            if np.isfinite(gain) and gain > 0:
                x, miss, others, damping = trial, trial_miss, trial_others, damping * 0.2
                break
            damping *= 8
        if not gain > 1e-6 * before:
            break
    error = iter(np.linalg.norm(miss, axis=1).reshape(-1, 4).mean(axis=1) * _CORNER_SIGMA)
    left = cost(miss, others)
    evidence = np.log(stiffness).sum() - 0.5 * np.linalg.slogdet(normal)[1] - 0.5 * left
    return Adjusted(*unpacked(x), [{tag: float(next(error)) for tag in one} for one in stays], float(evidence), left)


# Solving the whole match


@dataclass(frozen=True)
class _Solved:
    """One view solved on its own."""

    view: str
    stays: list[Stay]
    now: Adjusted
    prior: Lens
    lens: Lens | None
    left_out: dict[int, float]


def solve(watched: dict[str, list[Stay]], lenses: Sequence[Lens] = ()) -> Calibration:
    """Solve where each camera was in every stay, and its shake in every frame, from the whole video.

    Raises CalibrationError if the main view can't be solved.
    """
    views = []
    for view in VIEWS:
        stays = [stay for stay in watched.get(view, []) if len(stay.corners) >= _MIN_TAGS]
        solved = _solve_view(view, stays, [lens for lens in lenses if lens.view == view])
        if solved is not None:
            views.append(solved)
    if not views or views[0].view != "main":
        raise CalibrationError(f"the {VIEW_NAMES['main']} doesn't show enough AprilTags to locate its camera")
    return _solve_together(views, [lens for lens in lenses if not lens.exact])


def _solve_together(views: list[_Solved], kinds: Sequence[Lens]) -> Calibration:
    """Solve the three views together.

    A structure that is a centimeter or two away from the drawings shows up as several pixels. All views see the same
    structures, so only a joint solution can tell whether a structure or a camera is off.

    The type of an unknown camera (one of kinds) is also decided here. If the structures can't move, their error is
    pushed into the intrinsics and the camera looks like none of the types.
    """
    stays = [stay for one in views for stay in one.stays]
    owner = np.repeat(np.arange(len(views)), [len(one.stays) for one in views])
    seen = [dict(stay.corners) for stay in stays]
    lens, poses = np.concatenate([one.now.lens for one in views]), np.concatenate([one.now.poses for one in views])
    priors = [one.prior for one in views]
    now = _adjust(seen, owner, lens, poses, priors, movable=True)
    for i, one in enumerate(views):
        if one.lens is not None:
            continue
        for prior, lens, poses in _starts(one.view, kinds, i, owner, seen, now):
            trial_priors = [*priors[:i], prior, *priors[i + 1:]]
            trial = _adjust(seen, owner, lens, poses, trial_priors, movable=True)
            if trial.evidence > now.evidence:
                now, priors = trial, trial_priors
    now, priors = _same_kind(views, kinds, owner, seen, now, priors)
    while (worst := _worst_tag(now.error) or _misread(seen, owner, now, priors)) is not None:
        seen[worst[0]].pop(worst[1])
        now = _adjust(seen, owner, now.lens, now.poses, priors, movable=True)
    periods, reports = {}, {}
    for i, one in enumerate(views):
        lens = one.lens if priors[i] is one.prior else None              # comparing left and right may rule it out
        roll = lens.roll if lens and lens.roll is not None else _USUAL_ROLL[one.view]
        periods[one.view], errors = [], []
        for k in np.flatnonzero(owner == i):
            camera = Camera.from_params([*now.lens[i], *now.poses[k]], roll)
            periods[one.view].append(Period(stays[k].start, stays[k].stop, camera, seen[k], _turns(stays[k], camera)))
            errors += now.error[k].values()
        reports[one.view] = ViewReport(lens, float(np.median(errors)), one.left_out, priors[i])
    return Calibration(periods, reports, now.moved)


def _same_kind(views: list[_Solved], kinds: Sequence[Lens], owner: np.ndarray, seen: Sequence[dict[int, np.ndarray]],
               now: Adjusted, priors: list[Lens]) -> tuple[Adjusted, list[Lens]]:
    """Give the left and right view the same camera type if they came out different.

    They are always the same type, so one of them was identified wrong. Both ways of fixing it are tried and the more
    plausible one is kept. The small views often see only a few tags close together on the nearest HUB, and other types
    of lens fit those too. With the wrong type, balls far away end up 20 px off.
    """
    sides = [i for i, one in enumerate(views) if one.view != "main"]
    found = {priors[i].kind for i in sides}
    if len(found) < 2 or "" in found:
        return now, priors
    trials = []
    for i, other in zip(sides, reversed(sides)):
        alike = [kind for kind in kinds if kind.kind == priors[other].kind]
        for prior, lens, poses in _starts(views[i].view, alike, i, owner, seen, now)[1:]:         # [0] is no known type
            trial_priors = [*priors[:i], prior, *priors[i + 1:]]
            trials.append((_adjust(seen, owner, lens, poses, trial_priors, movable=True), trial_priors))
    return max(trials, key=lambda trial: trial[0].evidence, default=(now, priors))


def _misread(seen: Sequence[dict[int, np.ndarray]], owner: np.ndarray, now: Adjusted, priors: Sequence[Lens]) -> tuple[int, int] | None:
    """The misread tag as (stay, tag), or None: solving without it lowers the cost a lot, and it ends up far off.

    Lettering in the broadcast graphics or a grid in the background can look like a tag. When there are few tags, the
    whole camera is pulled toward the wrong one and the error spreads over all of them, so the residuals alone don't
    show which one is wrong.
    """
    worst, gain = None, _MISREAD
    for k, one in enumerate(seen):
        if not _MIN_TAGS < len(one) <= _FEW_TAGS:
            continue
        for tag, corners in one.items():
            rest = [*seen[:k], {other: each for other, each in one.items() if other != tag}, *seen[k + 1:]]
            again = _adjust(rest, owner, now.lens, now.poses, priors, movable=True)
            camera = Camera.from_params([*again.lens[owner[k]], *again.poses[k]])
            place = settled(load_tags()[tag], MOUNTED_ON[tag], again.moved[MOUNTED_ON[tag]])
            away = np.linalg.norm((camera.project(place)[0] - corners).mean(axis=0))
            less = now.cost - again.cost
            if away > _AGREE and less > gain:
                worst, gain = (k, tag), less
    return worst


def _starts(view: str, kinds: Sequence[Lens], i: int, owner: np.ndarray, seen: Sequence[dict[int, np.ndarray]],
            now: Adjusted) -> list[tuple[Lens, np.ndarray, np.ndarray]]:
    """Starting points for solving camera i as each type in kinds, after one for no known type.

    Each is (prior on the intrinsics, intrinsics per camera, pose per stay).
    """
    starts = [(_anything(view, float(now.lens[i, 0])), now.lens, now.poses)]
    for kind in kinds:
        if kind.view != view:
            continue
        poses = _posed_again(kind, owner == i, seen, now.poses)
        if poses is not None:
            lens = now.lens.copy()
            lens[i] = kind.mean
            starts.append((kind, lens, poses))
    return starts


def _posed_again(kind: Lens, mine: np.ndarray, seen: Sequence[dict[int, np.ndarray]], poses: np.ndarray) -> np.ndarray | None:
    """The poses after solving the stays marked in mine again with the intrinsics of kind, or None if that fails."""
    poses = poses.copy()
    for k in np.flatnonzero(mine):
        if (camera := _pose(_unplaced(kind.mean), seen[k])) is None:
            return None
        poses[k] = camera.params[5:]
    return poses


def _solve_view(view: str, stays: list[Stay], lenses: list[Lens]) -> _Solved | None:
    """Solve one view on its own; None if it has too few tags or no solution."""
    seen = [dict(stay.corners) for stay in stays]
    guesses = [_guesses(one, view, lenses) for one in seen]
    usable = [k for k, each in enumerate(guesses) if each]
    if not usable:
        return None
    longest = max(usable, key=lambda k: stays[k].stop - stays[k].start)
    usable = [k for k in usable if k == longest or _same_camera(guesses[longest][0], seen[longest], seen[k])]
    lens = _choose_lens([lens for lens in lenses if lens.exact], [seen[k] for k in usable])
    clearest = max(usable, key=lambda k: len(seen[k]))
    if lens is None and len(seen[clearest]) < guesses[clearest][0].enough:
        return None
    first = lens.mean if lens else np.median([guesses[k][0].camera.params[:5] for k in usable], axis=0)
    placed = {k: camera for k in usable if (camera := _pose(_unplaced(first), seen[k]))}
    if not placed:
        return None
    prior = lens or guesses[clearest][0].prior
    seen = [seen[k] for k in placed]
    now = adjust(seen, first, np.array([camera.params[5:] for camera in placed.values()]), prior)
    if lens is not None:
        other = adjust(seen, now.lens, now.poses, _akin(lens))
        if other.evidence > now.evidence:
            lens, prior, now = None, _akin(lens), other
    while (worst := _worst_tag(now.error)) is not None:
        seen[worst[0]].pop(worst[1])
        now = adjust(seen, now.lens, now.poses, prior)
    errors = [error for one in now.error for error in one.values()]
    if lens is None and max(len(one) for one in seen) <= _FREE_TAGS and max(errors) > _FITS:
        return None                                                  # just enough tags, yet a bad fit: don't trust it
    left_out = {}
    for tag in sorted({tag for one in seen for tag in one}):
        rest = [{other: each for other, each in one.items() if other != tag} for one in seen]
        if min(len(one) for one in rest) >= 2:
            left_out[tag] = _predict_missing(rest, seen, tag, now, prior)
    return _Solved(view, [stays[k] for k in placed], now, prior, lens, left_out)


def _same_camera(guess: _Guess, seen: dict[int, np.ndarray], other: dict[int, np.ndarray]) -> bool:
    """Whether other was filmed by the same camera as seen: solved together, the tags of both still fit.

    Before and after a match the broadcast often cuts to other pictures that show a few tags too. Solving those along
    with the rest would pull the camera off for the whole match.
    """
    lens, pose = guess.camera.params[:5], guess.camera.params[5:]
    if (moved := _pose(guess.camera, other)) is None:
        return False
    alone = adjust([seen], lens, pose[None], guess.prior)
    both = adjust([seen, other], lens, np.array([pose, moved.params[5:]]), guess.prior)
    before, after, there = (float(np.median(list(error.values()))) for error in (*alone.error, *both.error))
    return after <= _DRAGGED * max(before, _FINEST) and there <= _AGREE


def _choose_lens(lenses: list[Lens], seen: list[dict[int, np.ndarray]]) -> Lens | None:
    """The known camera that fits best, or None if all of them are too far off."""
    scores = []
    for lens in lenses:
        cameras = [_pose(_unplaced(lens.mean), one) for one in seen]
        if all(cameras):
            scores.append((float(np.median([_misfit(camera, one) for camera, one in zip(cameras, seen)])), lens))
    best = min(scores, key=lambda item: item[0], default=None)
    return best[1] if best and best[0] < 1.0 else None


def _anything(view: str, f: float) -> Lens:
    """Prior for an unknown lens: image center near the middle of the view, little distortion."""
    x, y, w, h = _RECTS[view]
    return Lens("", view, np.array([f, x + w / 2, y + h / 2, 0.0, 0.0]), np.array([f, 150, 150, 0.3, 0.1]), exact=False)


def _akin(lens: Lens) -> Lens:
    """Prior for another camera of the same type: focal length, image center and distortion differ a little."""
    if not lens.exact:
        return lens
    return Lens("", lens.view, lens.mean, np.array([0.08 * lens.mean[0], 40, 40, 0.15, 0.1]), exact=False, kind=lens.kind)


def _worst_tag(error: list[dict[int, float]]) -> tuple[int, int] | None:
    """The tag whose residual is clearly larger than the others, as (stay, tag), or None."""
    worst, k, tag = max((value, k, tag) for k, one in enumerate(error) for tag, value in one.items())
    usual = np.median([value for one in error for value in one.values()])
    return (k, tag) if worst > max(_BAD_TAG, 4 * usual) and len(error[k]) > _MIN_TAGS else None


def _predict_missing(rest: list[dict[int, np.ndarray]], seen: list[dict[int, np.ndarray]], tag: int, now: Adjusted,
                     prior: Lens) -> float:
    """How far off (px) the center of a tag is predicted when the view is solved without that tag."""
    again = adjust(rest, now.lens, now.poses, prior)
    return float(np.median([
        np.linalg.norm((Camera.from_params([*again.lens[0], *pose]).project(load_tags()[tag])[0] - one[tag]).mean(axis=0))
        for pose, one in zip(again.poses, seen) if tag in one]))


def _turns(stay: Stay, camera: Camera) -> np.ndarray:
    """The extra rotation of the camera in each frame, from how the tags moved."""
    known = [i for i, tag in enumerate(stay.order) if tag in stay.corners]
    centres = np.array([stay.corners[stay.order[i]].mean(axis=0) for i in known])
    local = camera.rays(centres) @ camera.rotation.T
    step = 1e-5
    slope = np.stack([(camera.project(camera.center + _rotate(local, turn) @ camera.rotation)[0] - centres) / step
                      for turn in np.eye(3) * step], axis=2)
    count = stay.stop - stay.start
    moves = np.full((count, len(known), 2), np.nan)
    inside = (stay.frames >= stay.start) & (stay.frames < stay.stop)
    moves[stay.frames[inside] - stay.start] = stay.moves[inside][:, known]
    moves = _fill(moves)
    # First the steady part, from the median over half a second on each side (it follows a jump without lag),
    # then the shake in each frame.
    slow = median_filter(moves, size=(61, 1, 1), mode="nearest")
    base = _solve_turn(slope, slow, np.radians([3.0, 3.0, 3.0]))
    quick = _solve_turn(slope, moves - np.einsum("tik,nk->nti", slope, base), np.radians([1.0, 1.0, 0.1]))
    return base + median_filter(quick, size=(3, 1), mode="nearest")


def _fill(moves: np.ndarray) -> np.ndarray:
    """Fill in a tag that isn't seen from the frames before and after."""
    at = np.arange(len(moves))
    for k in range(moves.shape[1]):
        good = np.isfinite(moves[:, k, 0])
        for axis in range(2):
            moves[:, k, axis] = np.interp(at, at[good], moves[good, k, axis]) if good.any() else 0.0
    return moves


def _solve_turn(slope: np.ndarray, moves: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    """The rotation that best explains the moves of the tags in each frame; outlier tags count less."""
    weight = np.ones(moves.shape[:2])
    turn = np.zeros((len(moves), 3))
    for _ in range(4):
        normal = np.einsum("tia,nt,tib->nab", slope, weight, slope) / 0.15**2 + np.diag(sigma**-2.0)
        target = np.einsum("tia,nt,nti->na", slope, weight, moves) / 0.15**2
        turn = np.linalg.solve(normal, target[..., None])[..., 0]
        miss = np.linalg.norm(moves - np.einsum("tik,nk->nti", slope, turn), axis=2)
        weight = 1 / np.maximum(1.0, miss / 0.4) ** 2
    return turn
