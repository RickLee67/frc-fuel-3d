"""Decide whether a video is good enough to analyze.

This only looks at the video, not at how many balls went in or at the official score. The rules were set beforehand, so
a video is never called bad just because its count came out wrong. Three things make a video unsuitable:
1. The camera position of one view is unknown for too much of the time: the layout is different, the AprilTags can't be
   read, or someone keeps adjusting the camera. AUTO is also checked separately, because cameras are often still being
   adjusted when a match starts.
2. A large part of the space above one HUB opening is hidden in all three views, behind broadcast graphics or outside
   the picture, so the balls aren't seen dropping in.
3. The stream keeps freezing, so it is unclear when each frame was filmed and the three views can't be lined up.

glance checks a few short parts first, so that it doesn't take over ten minutes to find out that a video won't work.
problems checks again in detail after the whole video has been read.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import NamedTuple

import numpy as np

from . import calibrate, detect, sight, timebase
from .calibrate import Calibration, CalibrationError, Lens, Watcher
from .camera import VIEW_NAMES, VIEWS
from .field import ALLIANCES
from .scoreboard import Phase, Scoreboard
from .timebase import TimeBase
from .video import Frames


class _Limits(NamedTuple):
    placed: float          # every view needs a known camera position for at least this share of the time
    hidden: float          # at most this share of the space above a HUB opening may be hidden in all three views
    stalls: float          # all three views may freeze together at most this many times per second


_WHOLE = _Limits(0.8, 0.5, 0.3)
_GLANCE = _Limits(0.5, 0.6, 1.0)       # with only a few short parts to go on, only refuse clear cases
_SPOTS, _SPOT = 3, 90                  # parts, frames in each; the main view averages 80 to find tags, then rechecks
_EARLY, _LATE = 0.1, 0.7               # sample from this range: earlier the match may not be on, later come the results
_SIDES = {"red": "red", "blue": "blue"}

Spans = Sequence[tuple[int, int]]      # frame ranges (start, stop), stop not included; there can be several


def problems(calibration: Calibration, base: TimeBase, first: int, boxes: np.ndarray, board: Scoreboard | None) -> list[str]:
    """Reasons why the video can't be analyzed, one sentence each; empty if it is fine.

    For use after the whole video has been read. Row 0 of base is frame first of the video, boxes are the broadcast
    graphics on the screen, and board is what was read from the scoreboard (None if it couldn't be read).
    """
    placed = [one for periods in calibration.periods.values() for one in periods]
    # Only frames of the field count: the still results screen after a match isn't a frozen stream.
    filmed = np.zeros(len(base.time), dtype=bool)
    for one in placed:
        filmed[max(one.start - first, 0):max(one.stop - first, 0)] = True
    # The beginning and end of the video may show something else, so they don't count.
    spans = {"": [(min(one.start for one in placed), max(one.stop for one in placed))]}
    if board is not None and board.phases[0].name == "AUTO":
        spans[" during AUTO"] = _during(board.phases[0], base, first)
    return _wrong(calibration, spans, boxes, np.count_nonzero(filmed[base.stalls]), np.count_nonzero(filmed), _WHOLE)


def gaps(calibration: Calibration, base: TimeBase, first: int, board: Scoreboard) -> list[str]:
    """Periods that will be undercounted; the video as a whole can still be analyzed.

    Either part of the period is missing, or a view's camera position is unknown for too much of it. problems has
    already checked the second one for AUTO.
    """
    said = [f"about {phase.skipped:.0f} seconds of {phase.name} are missing from the video" for phase in board.phases if phase.skipped]
    for phase in board.phases:                 # _lost names only the first problem per view, so take periods one by one
        if phase.name != "AUTO":
            said += _lost(calibration, {f" during {phase.name}": _during(phase, base, first)}, _WHOLE.placed)
    return said


def glance(video: str | Path, lenses: Sequence[Lens], cancelled: Callable[[], bool] = lambda: False) -> list[str]:
    """Check only a few short parts of the video for obvious problems.

    Returns the same as problems. Raises InterruptedError once cancelled() is True.
    """
    with Frames(video) as whole:
        total = whole.stop
    stays, boxes, spans, stalls = {view: [] for view in VIEWS}, [], [], 0
    for start in np.linspace(_EARLY, _LATE, _SPOTS) * total:
        start = int(np.clip(start, 0, max(total - _SPOT, 0)))
        watcher, changes, previous = Watcher(lenses), [], None
        with Frames(video, start, start + _SPOT) as frames:
            for frame, image in enumerate(frames, start):
                if cancelled():
                    raise InterruptedError
                if frame == start:
                    boxes.append(sight.boxes(image))
                watcher.update(frame, image)
                changes.append(detect.changes_between(previous, image))
                previous = image
        if len(changes) < min(_SPOT, total) / 2:
            return [f"the video can't be read after {(start + len(changes)) / 60:.0f} seconds; the download may be incomplete, so download it again"]
        for view, seen in watcher.result().items():
            stays[view] += seen
        spans.append((start, start + len(changes)))
        stalls += timebase.stops(np.array(changes))
    try:
        calibration = calibrate.solve(stays, lenses)
    except CalibrationError:
        return [_unseen("main")]
    return _wrong(calibration, {"": spans}, sight.usual(boxes), stalls, sum(stop - start for start, stop in spans), _GLANCE)


def _wrong(calibration: Calibration, spans: Mapping[str, Spans], boxes: np.ndarray, stalls: int, count: int, limits: _Limits) -> list[str]:
    """Go through the checks.

    spans are the parts where every view needs a camera position. In count frames, all three views froze together stalls
    times.
    """
    said = _lost(calibration, spans, limits.placed)
    for alliance in ALLIANCES:
        if (share := sight.hidden(calibration.cameras, boxes, alliance)) > limits.hidden:
            said.append(f"{share:.0%} of the space above the {_SIDES[alliance]} HUB opening is hidden by graphics or out of frame")
    if stalls > limits.stalls * count / 60:
        said.append(f"the stream keeps freezing ({stalls} times in {count / 60:.0f} seconds), so the timing can't be trusted")
    return said


def _lost(calibration: Calibration, spans: Mapping[str, Spans], least: float) -> list[str]:
    """Views whose camera position is known for less than the share least of the time.

    spans are the parts to check: what to call each, and its frame ranges. Only the first problem of each view is named.
    """
    said = []
    for view in VIEWS:
        periods = calibration.periods.get(view, ())
        for when, parts in spans.items():
            placed = sum(max(min(one.stop, stop) - max(one.start, start), 0) for one in periods for start, stop in parts)
            length = sum(stop - start for start, stop in parts)
            if placed < least * length:
                said.append(f"the camera of the {VIEW_NAMES[view]} could only be located {placed / length:.0%} of the time{when}; it may keep moving" if periods else _unseen(view))
                break
    return said


def _unseen(view: str) -> str:
    return f"the {VIEW_NAMES[view]} doesn't show enough AprilTags to locate its camera"


def _during(phase: Phase, base: TimeBase, first: int) -> Spans:
    start, stop = first + np.searchsorted(base.time[:, 0] / 60, (phase.start, phase.stop))
    return [(int(start), int(stop))]
