"""Find every ball in the three views of a broadcast video.

Each view of each frame goes through the ball detection network (ballnet.py), which returns the position and radius of
every ball. The network can't tell whether a ball is lying on the floor or moving, so balls at rest are marked
afterwards, by comparing with the frames before and after.
"""
from __future__ import annotations

from collections import deque
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass, field, replace
from functools import cached_property
from pathlib import Path

import cv2
import numpy as np

from . import sight
from ._jit import njit
from .ballnet import BallNet, find_peaks
from .camera import VIEW_RECTS, VIEWS
from .sight import REGIONS
from .video import Frames, VideoError

_THRESHOLD = 0.1            # lowest confidence to keep; set low so 3D flights can still claim unclear balls later
_BLOCK = 4                  # consecutive frames per call of the network
_IN_FLIGHT = 1              # blocks sent to the network and not finished yet, at most
_CHANGED = 12               # brightness must differ by more than this to count as a change
_BOXES_EVERY = 600
_REST_WINDOW = 12
_REST_PIXELS = 1.2
_REST_SHARE = 0.6

Regions = Mapping[str, tuple[int, int, int, int]]       # view -> where to look for balls: x, y, width, height


@dataclass(frozen=True)
class DetectionSet:
    """All detections from a stretch of video."""

    rows: np.ndarray        # each row is (frame, view, x, y, radius, confidence), sorted by frame
    changes: np.ndarray     # (frame, view): how many pixels changed since the previous frame
    fps: float
    first: int = 0          # video frame number of row 0 of changes
    boxes: np.ndarray = field(default_factory=lambda: sight.BOXES)        # broadcast graphics on top of the frame

    def view(self, index: int) -> np.ndarray:
        return self.rows[self.rows[:, 1] == index]

    @cached_property
    def moving(self) -> DetectionSet:
        parts = [part[~resting(part)] for part in map(self.view, range(len(REGIONS)))]
        rows = np.concatenate(parts)
        return replace(self, rows=rows[np.argsort(rows[:, 0], kind="stable")])

    def save(self, path: str | Path) -> None:
        np.savez_compressed(path, rows=self.rows, changes=self.changes, fps=self.fps, first=self.first, boxes=self.boxes)

    @classmethod
    def load(cls, path: str | Path) -> DetectionSet:
        with np.load(path) as data:
            boxes = data["boxes"] if "boxes" in data else sight.BOXES
            return cls(data["rows"], data["changes"], float(data["fps"]), int(data["first"]), boxes)


def resting(rows: np.ndarray) -> np.ndarray:
    """Which detections are balls lying still.

    Most of the 12 frames before and 12 after (at least _REST_SHARE of them) must have a ball in the same place.
    """
    if not len(rows):
        return np.zeros(0, dtype=bool)
    order = np.lexsort((rows[:, 2], rows[:, 0]))
    ordered = rows[order]
    frames = ordered[:, 0].astype(np.int64)
    first = np.searchsorted(frames, np.arange(frames[0], frames[-1] + 2))
    still = np.empty(len(rows), dtype=bool)
    still[order] = _resting(frames, ordered[:, 2].astype(float), ordered[:, 3].astype(float), first)
    return still


@njit(cache=True)
def _resting(frames, x, y, first):
    """Detections must be sorted by frame, then x. first is the first row of each frame, plus one for the end."""
    still = np.zeros(len(frames), np.bool_)
    count = len(first) - 1
    for k in range(len(frames)):
        here = frames[k] - frames[0]
        low, high = max(here - _REST_WINDOW, 0), min(here + _REST_WINDOW, count - 1)
        same, need = 0, _REST_SHARE * max(high - low, 1)
        for f in range(low, high + 1):
            if same >= need or same + high - f + 1 < need:          # the rest can't change the answer
                break
            if f == here:
                continue
            row = first[f] + np.searchsorted(x[first[f]:first[f + 1]], x[k] - _REST_PIXELS)
            while row < first[f + 1] and x[row] <= x[k] + _REST_PIXELS:
                if (x[row] - x[k]) ** 2 + (y[row] - y[k]) ** 2 <= _REST_PIXELS**2:
                    same += 1
                    break
                row += 1
        still[k] = same >= need
    return still


def detect_frames(images: Iterable[np.ndarray], net: BallNet, regions: Regions = REGIONS) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Yield (detections, amount of change) for each frame. Detection rows are (view, x, y, radius, confidence)."""
    clip: list[np.ndarray] = []                 # frames still needed; the first and last are repeated to pad the ends
    changes: deque[np.ndarray] = deque()
    running: deque[list[Callable[[], np.ndarray]]] = deque()          # blocks in progress: one wait function per view

    def submit() -> None:
        running.append([net.start(np.stack([image[y:y + h, x:x + w] for image in clip])) for x, y, w, h in regions.values()])
        del clip[:_BLOCK]

    def collect() -> Iterator[tuple[np.ndarray, np.ndarray]]:
        for maps in zip(*(wait() for wait in running.popleft())):
            if changes:                         # the last block is padded, so drop the extra frames
                yield _find(maps, regions), changes.popleft()

    size = _BLOCK + 2 * net.around
    previous = None
    for image in images:
        if previous is None:
            clip.extend([image] * net.around)
        changes.append(changes_between(previous, image))
        clip.append(image)
        previous = image
        if len(clip) == size:
            submit()
        if len(running) > _IN_FLIGHT:
            yield from collect()
    if len(changes) > _BLOCK * len(running):    # the last few frames didn't fill a block and haven't been sent
        clip.extend([previous] * (size - len(clip)))
        submit()
    while running:
        yield from collect()


def changes_between(previous: np.ndarray | None, image: np.ndarray) -> np.ndarray:
    """How many pixels changed in each view since the previous frame, checking one pixel in four.

    The scoreboard is left out: it is drawn on top and doesn't update with the cameras.
    """
    if previous is None:
        return np.zeros(len(VIEWS))
    counts = []
    for x, y, w, h in VIEW_RECTS.values():
        now, then = (np.ascontiguousarray(each[y:y + h:2, x:x + w:2, 1]) for each in (image, previous))
        counts.append(cv2.countNonZero(cv2.compare(cv2.absdiff(now, then), _CHANGED, cv2.CMP_GT)))
    return np.array(counts, dtype=float)


def _find(maps: Iterable[np.ndarray], regions: Regions) -> np.ndarray:
    """Turn the network output of each view in one frame into detections."""
    rows = []
    for part, (view, (x, y, _, _)) in zip(maps, regions.items()):
        peaks = find_peaks(part, _THRESHOLD)
        rows.append(np.column_stack([np.full(len(peaks), VIEWS.index(view)), peaks + np.array([x, y, 0, 0], dtype=np.float32)]))
    return np.concatenate(rows)


def detect_video(video: str | Path, net: BallNet | None = None, start: int = 0, stop: int | None = None,
                 progress: Callable[[float], None] = lambda share: None,
                 cancelled: Callable[[], bool] = lambda: False) -> DetectionSet:
    with Frames(video, start, stop) as frames:
        return detect(frames, net or BallNet(), frames, progress, cancelled)


def detect(images: Iterable[np.ndarray], net: BallNet, source: Frames, progress: Callable[[float], None] = lambda share: None,
           cancelled: Callable[[], bool] = lambda: False, regions: Regions = REGIONS) -> DetectionSet:
    """Detect the balls in images, the frames read in order from source.

    regions is where to look in each view. Raises InterruptedError when cancelled() turns True.
    """
    rows, changes, boxes = [], [], []

    def watched() -> Iterator[np.ndarray]:
        for k, image in enumerate(images):
            if k % _BOXES_EVERY == 0:
                boxes.append(sight.boxes(image))
            yield image

    for found, change in detect_frames(watched(), net, regions):
        if cancelled():
            raise InterruptedError("stopped by the user")
        rows.append(np.column_stack([np.full(len(found), source.start + len(changes)), found]))
        changes.append(change)
        if len(changes) % 30 == 0:
            progress(len(changes) / max(source.stop - source.start, 1))
    if not changes:
        raise VideoError("no frames could be read from the video")
    return DetectionSet(np.concatenate(rows).astype(np.float32), np.array(changes), source.fps, source.start, sight.usual(boxes))
