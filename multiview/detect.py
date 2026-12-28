"""Find every ball in the three views of a broadcast.

For each frame, the picture of each view goes to the ball center network (ballnet.py), which returns the position and
radius of every ball. A 30 fps camera shows each picture twice in the video. The repeat copies the result of the one
before it instead of running the network again. The network can't tell a ball lying on the floor from a moving one, so
the last step uses the frames before and after to mark balls at rest.
"""
from __future__ import annotations

from collections import deque
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from functools import cached_property
from itertools import count, islice
from pathlib import Path

import cv2
import numpy as np

from . import sight, timebase
from ._jit import njit
from .ballnet import BallNet, find_peaks
from .camera import VIEW_RECTS, VIEWS
from .sight import REGIONS
from .video import Frames, VideoError

_THRESHOLD = 0.1            # lowest confidence to keep; set low so 3D flights can still claim unclear balls later
_BLOCK = 8                  # frames handled at a time
# how many frames on each side to look at when deciding whether a frame is a repeated picture
_AROUND = 30
_IN_FLIGHT = 1              # blocks sent to the network and not finished yet, at most
_CHANGED = 12               # brightness must differ by more than this to count as a change
_BOXES_EVERY = 600
_REST_WINDOW = 12
_REST_PIXELS = 1.2
_REST_SHARE = 0.6

Regions = Mapping[str, tuple[int, int, int, int]]       # view -> where to look for balls: x, y, width, height
# view -> which pictures of this block went to the network, function that waits for the result
_Sent = dict[str, tuple[np.ndarray, Callable[[], np.ndarray]]]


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
    latest: dict[str, np.ndarray] = {}          # the balls found in the last picture that was run, per view
    # blocks sent but not collected yet: how much each frame changed, what was sent
    running: deque[tuple[list[np.ndarray], _Sent]] = deque()

    def collect() -> Iterator[tuple[np.ndarray, np.ndarray]]:
        changes, sent = running.popleft()
        maps = {view: dict(zip(chosen.tolist(), wait())) for view, (chosen, wait) in sent.items()}
        for k, change in enumerate(changes):
            for view, done in maps.items():
                if k in done:                   # the ones that weren't run are repeats, so they copy the one before
                    latest[view] = _find(done[k], view, regions[view])
            yield np.concatenate([latest[view] for view in regions]), change

    for window, changes, fresh in _blocks(images, regions, net.around):
        sent: _Sent = {}
        for view, (x, y, w, h) in regions.items():
            if fresh[view].any():
                chosen = _worth(fresh[view])
                sent[view] = chosen, net.start(np.stack([image[y:y + h, x:x + w] for image in window]), chosen + net.around)
        running.append((changes, sent))
        if len(running) > _IN_FLIGHT:
            yield from collect()
    while running:
        yield from collect()


def _blocks(images: Iterable[np.ndarray], views: Iterable[str],
            around: int) -> Iterator[tuple[list[np.ndarray], list[np.ndarray], dict[str, np.ndarray]]]:
    """Blocks of _BLOCK frames, each with around extra pictures on both sides, how much every frame changed, and which
    frames are new pictures in each view. The first or last picture is repeated where there aren't enough.
    """
    images = iter(images)                       # every block reads on from where the last one stopped
    size = _BLOCK + 2 * around
    held: list[np.ndarray] = []                 # consecutive pictures still needed
    changes: list[np.ndarray] = []
    for start in count(0, _BLOCK):
        # first read _AROUND frames past this block
        for image in islice(images, start + _BLOCK + _AROUND - len(changes)):
            changes.append(changes_between(held[-1] if held else None, image))
            held.extend([image] * (1 if held else 1 + around))
        if start >= len(changes):               # end of the video
            return
        held.extend(held[-1:] * (size - len(held)))
        yield held[:size], changes[start:start + _BLOCK], {view: _fresh(changes, start, view) for view in views}
        del held[:_BLOCK]


def _fresh(changes: Sequence[np.ndarray], start: int, view: str) -> np.ndarray:
    """For the block starting at frame start, whether each frame is a new picture in this view. Only sees _AROUND frames on
    each side; timebase.estimate decides with the whole match.
    """
    low = max(start - _AROUND, 0)
    near = np.array(changes[low:start + _BLOCK + _AROUND])[:, VIEWS.index(view)]
    fresh = timebase.updated(near)[start - low:start - low + _BLOCK]
    fresh[0] |= start == 0                      # the first frame has nothing before it to compare with
    return fresh


def _worth(fresh: np.ndarray) -> np.ndarray:
    """Which pictures of this block to run; at least one must be new. If more than half are new, run them all, otherwise
    repeat the last one to fill up half. With only two sizes, the network doesn't have to be prepared again and again.
    """
    chosen = np.flatnonzero(fresh)
    if len(chosen) > _BLOCK // 2:
        # the network only takes 64-bit; older numpy on Windows defaults to 32-bit
        return np.arange(_BLOCK, dtype=np.int64)
    return np.pad(chosen, (0, _BLOCK // 2 - len(chosen)), mode="edge")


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


def _find(maps: np.ndarray, view: str, region: tuple[int, int, int, int]) -> np.ndarray:
    """Network output for one picture -> detections."""
    peaks = find_peaks(maps, _THRESHOLD)
    return np.column_stack([np.full(len(peaks), VIEWS.index(view)), peaks + np.array([*region[:2], 0, 0], dtype=np.float32)])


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
