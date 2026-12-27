"""When the lights on top of the HUB turn on.

By the rules, the lights around the top of a HUB show its alliance color while it is active and are off while it is
inactive. So when they turn on, the period has really changed on the field.

Period boundaries come from the match clock, but the broadcast draws that clock over the picture, and it isn't always in
sync with the cameras. At most events the filmed field is about 0.2 s behind the clock; at the Championship there is
almost no difference. A dozen or so balls can drop out of a HUB in one second, so 0.2 s is enough to put one or two
balls around a change into the wrong period. After the whole video has been read, the moments around each change are
looked at once more, and the lights tell how big the difference is. This looks at whether a HUB is active, not at the
score.
"""
from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np

from . import calibrate, scoreboard
from .calibrate import CalibrationError, Lens, Stay
from .camera import VIEW_RECTS, Camera
from .field import ALLIANCES, HUB_HALF_WIDTH, hub_center
from .scoreboard import Reading
from .video import Frames

_FIRST = ("SHIFT2", "SHIFT3", "SHIFT4", "ENDGAME")      # when these periods start, the lights of one alliance turn on
_NEAR = 1.6                    # look this long before and after each change (s)
_SETTLED = 0.45                # this far from the change (s), the lights already look like the period before or after
_LOW, _HIGH = 1.22, 1.9        # height of the lights above the floor, from and to (m)
_GRID = 2
_OWN = {"blue": 0, "red": 2}   # color channel of each alliance (frames are blue, green, red)
_COLOURED = 30.0               # a pixel is a light if its own channel gains this many levels more than the other two
_FEWEST = 20
_NOISE = 9.0                   # noise of the picture itself (variance)
_SHARP = 0.6                   # how much of the change "off before, on after" must explain; flickering doesn't count


def look(frames: Frames, stays: dict[str, list[Stay]], readings: Sequence[Reading], lenses: Sequence[Lens],
         cancelled: Callable[[], bool] = lambda: False) -> tuple[int, ...]:
    """Frames in which the lights of a HUB turn on.

    stays and readings are the AprilTags and scoreboards seen the first time through the video. They tell where the HUBs
    are and roughly when the periods change.
    """
    board = scoreboard.fit(readings, lambda frame: (frame - frames.start) / frames.fps)
    phases = () if board is None else board.phases
    changes = [frames.start + round(phase.start * frames.fps) for phase in phases if phase.name in _FIRST]
    if not changes:
        return ()
    try:
        calibration = calibrate.solve({"main": stays["main"]}, lenses)
    except CalibrationError:
        return ()
    near, found = round(_NEAR * frames.fps), []
    for change in changes:
        if (period := calibration.at("main", change)) is None:
            continue
        start, stop = max(change - near, frames.start), min(change + near, frames.stop)
        spots = {alliance: _top(period.camera, alliance) for alliance in ALLIANCES}
        seen = {alliance: [] for alliance in ALLIANCES}
        with frames.again(start, stop) as part:
            for image in part:
                if cancelled():
                    raise InterruptedError
                for alliance, spot in spots.items():
                    seen[alliance].append(image[spot].reshape(-1, 3))
        for alliance, pixels in seen.items():
            moment = (np.arange(len(pixels)) + start - change) / frames.fps
            if (k := _lit(alliance, moment, np.array(pixels, dtype=np.float32))) is not None:
                found.append(start + k)
    return tuple(found)


def _top(camera: Camera, alliance: str) -> tuple[slice, slice]:
    """Where the lights on top of the HUB are in the main view."""
    (x, y), half = hub_center(alliance), HUB_HALF_WIDTH
    corners = np.array([[x + dx, y + dy, z] for dx in (-half, half) for dy in (-half, half) for z in (_LOW, _HIGH)])
    left, top, wide, tall = VIEW_RECTS["main"]
    uv = np.clip(camera.project(corners)[0], (left, top), (left + wide, top + tall)).astype(int)
    (x0, y0), (x1, y1) = uv.min(axis=0), uv.max(axis=0)
    return np.s_[y0:y1:_GRID, x0:x1:_GRID]


def _lit(alliance: str, moment: np.ndarray, pixels: np.ndarray) -> int | None:
    """Frame where the lights turn on; None if they go off, are already on or can't be seen clearly.

    moment is the time of each frame relative to the change (s), and pixels is (frames, pixels, 3). First find the
    pixels that differ before and after, then check for every frame which side those pixels look more like.
    """
    early, late = pixels[moment < -_SETTLED], pixels[moment > _SETTLED]
    if not len(early) or not len(late):
        return None
    dark = early.mean(axis=0)
    change, own = late.mean(axis=0) - dark, _OWN[alliance]
    others = np.delete(change, own, axis=1).mean(axis=1)
    # Its own color must get brighter too: when a yellow ball leaves, only the other two get darker.
    lamp = change[:, own] - np.maximum(others, 0) > _COLOURED
    if lamp.sum() < _FEWEST:
        return None
    weight = (change / (early.var(axis=0) + late.var(axis=0) + _NOISE))[lamp]
    level = ((pixels[:, lamp] - dark[lamp]) * weight).sum(axis=(1, 2)) / (change[lamp] * weight).sum()
    if_dark, if_lit = (np.cumsum(np.append(0, (level - value) ** 2)) for value in (0, 1))
    wrong = if_dark + if_lit[-1] - if_lit                    # how badly it fits if the lights turn on at frame k
    return int(wrong.argmin()) if wrong.min() < (1 - _SHARP) * min(if_dark[-1], if_lit[-1]) else None
