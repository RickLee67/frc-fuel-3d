"""Find the robots in the three views and read the numbers on their bumpers.

The detector (YOLO26n, fine-tuned on frames from 24 events that an AI assistant labeled) boxes the robots and their
numbers. A second small network reads the digits in a number box: for each of 32 positions from left to right, it gives
the probability of 0-9 or blank (CTC). The scoreboard says which six teams are playing, so we only ask how likely each
of their numbers is for a given crop. That way it also works for teams it has never seen. See training/robotnet for how
the detector was trained.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .camera import VIEW_RECTS, VIEWS
from .inference import MODELS, Network

ROBOT_MODEL, NUMBER_MODEL = MODELS / "robotnet.onnx", MODELS / "numbernet.onnx"
NUMBER_SIZE = 32, 128                # every number is stretched to this size (height, width) for the network
CANVAS = 352, 960                    # detector input (height, width), padded with gray
_MAIN_SCALE = 0.6                    # the main view is too wide: shrink it, then split it into two overlapping tiles
_GREY = 114
EVERY = 6                            # look for robots once every this many frames
_ROBOT, _NUMBER = 0, 1
_SURE = 0.25
_ALIKE = 0.6                         # boxes with more IoU than this are the same object
_CUT = 3                             # a box this close (px) to the cut edge is cut off; the other tile sees all of it
_WIDEST = 400                        # no robot in the main view is this wide (px)
# Bumper colors in OpenCV HSV: vivid and bright enough, with a hue near red or blue. Red wraps around.
_VIVID, _BRIGHT = 100, 45
_RED, _BLUE = (168, 9), (98, 128)


@dataclass(frozen=True)
class Sightings:
    """Robots and numbers seen in one view, in frame order. Boxes are x0, y0, x1, y1 in full-frame pixels."""

    frame: np.ndarray                # (n,)
    box: np.ndarray                  # (n, 4) robots
    score: np.ndarray
    paint: np.ndarray                # (n, 2) share of the lower half of the box that is red, and that is blue
    number_frame: np.ndarray         # (m,)
    number_box: np.ndarray           # (m, 4)
    number_chance: np.ndarray        # (m, 32, 11) log-probability of blank and the ten digits, left to right


def cut(image: np.ndarray, box: Sequence[float]) -> np.ndarray:
    """Stretch the inside of a box to NUMBER_SIZE. Parts outside the image repeat the edge color."""
    height, width = NUMBER_SIZE
    x0, y0, x1, y1 = (float(v) for v in box)
    x1, y1 = max(x1, x0 + 2), max(y1, y0 + 2)
    scale = np.array([[(x1 - x0) / width, 0, x0], [0, (y1 - y0) / height, y0]], np.float32)
    scale[:, 2] += 0.5 * np.array([scale[0, 0], scale[1, 1]]) - 0.5
    return cv2.warpAffine(image, scale, (width, height), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)


def chances(chance: np.ndarray, numbers: Sequence[str]) -> np.ndarray:
    """Log-probability of each number for each crop (m, numbers).

    CTC: a digit can take up several positions, and there can be blanks between digits. This adds up every path that
    spells the number.
    """
    result = np.empty((len(chance), len(numbers)))
    for k, number in enumerate(numbers):
        letters = np.zeros(2 * len(number) + 1, dtype=int)           # blank, digit, blank, digit ... blank
        letters[1::2] = [int(digit) + 1 for digit in number]
        reached = np.full((len(chance), len(letters)), -np.inf)
        reached[:, :2] = chance[:, 0, letters[:2]]
        skips = np.zeros(len(letters), dtype=bool)                   # the blank between equal digits can't be skipped
        skips[3::2] = letters[3::2] != letters[1:-2:2]
        for step in range(1, chance.shape[1]):
            before = reached.copy()
            before[:, 1:] = np.logaddexp(before[:, 1:], reached[:, :-1])
            before[:, skips] = np.logaddexp(before[:, skips], reached[:, np.flatnonzero(skips) - 2])
            reached = before + chance[:, step, letters]
        result[:, k] = np.logaddexp(reached[:, -1], reached[:, -2])
    return result


class RobotWatcher:
    """Finds robots and their numbers in the three views while the video is being read."""

    def __init__(self, robots: Path = ROBOT_MODEL, numbers: Path = NUMBER_MODEL):
        self._find, self._read = Network(robots, "robot detection"), Network(numbers, "team number")
        self._found: dict[str, list[tuple[int, np.ndarray, np.ndarray, np.ndarray]]] = {view: [] for view in VIEWS}

    def update(self, frame: int, image: np.ndarray) -> None:
        if frame % EVERY:
            return
        waiting = {view: [(tile, self._find.start(tile.canvas(image))) for tile in tiles] for view, tiles in _TILES.items()}
        for view, tiles in waiting.items():
            boxes = _distinct(np.concatenate([tile.boxes(wait()[0]) for tile, wait in tiles]))
            read = [self._read.start(_tensor(cut(image, box[:4]))) for box in boxes[boxes[:, 5] == _NUMBER]]
            paint = [_paint(image, box) for box in boxes[boxes[:, 5] == _ROBOT]]
            self._found[view].append((frame, boxes, np.array(paint, dtype=float).reshape(-1, 2),
                                      np.array([one()[0] for one in read], dtype=np.float16).reshape(-1, 32, 11)))

    def result(self) -> dict[str, Sightings]:
        sightings = {}
        for view, found in self._found.items():
            frame = np.concatenate([np.full(len(boxes), k) for k, boxes, *_ in found] or [np.zeros(0, int)])
            boxes = np.concatenate([boxes for _, boxes, *_ in found] or [np.zeros((0, 6))])
            robot = boxes[:, 5] == _ROBOT
            sightings[view] = Sightings(frame[robot], boxes[robot, :4], boxes[robot, 4],
                                        np.concatenate([paint for *_, paint, _ in found] or [np.zeros((0, 2))]),
                                        frame[~robot], boxes[~robot, :4],
                                        np.concatenate([read for *_, read in found] or [np.zeros((0, 32, 11), np.float16)]))
        return sightings


@dataclass(frozen=True)
class _Tile:
    """A piece of a view for the detector: its area in the frame, its scale, and which sides cut through the view."""

    x: int
    y: int
    wide: int
    high: int
    scale: float = 1.0
    cut_left: bool = False
    cut_right: bool = False

    @property
    def _size(self) -> tuple[int, int]:
        """(width, height) after scaling."""
        return round(self.wide * self.scale), round(self.high * self.scale)

    @property
    def _corner(self) -> tuple[int, int]:
        """Left and top of the piece in the detector input, where it is centered."""
        return (CANVAS[1] - self._size[0]) // 2, (CANVAS[0] - self._size[1]) // 2

    def canvas(self, image: np.ndarray) -> np.ndarray:
        """This piece as detector input. The detector wants RGB."""
        part = image[self.y:self.y + self.high, self.x:self.x + self.wide]
        if self.scale != 1:
            part = cv2.resize(part, self._size, interpolation=cv2.INTER_AREA)
        canvas = np.full((*CANVAS, 3), _GREY, np.uint8)
        left, top = self._corner
        canvas[top:top + part.shape[0], left:left + part.shape[1]] = part
        return _tensor(canvas[..., ::-1])

    def boxes(self, output: np.ndarray) -> np.ndarray:
        """Turn the detector output into boxes in full-frame pixels, without low scores and cut-off boxes.

        Each row is x0, y0, x1, y1, score, class.
        """
        rows = output[output[:, 4] >= _SURE].astype(float)
        rows[:, :4] -= np.tile(self._corner, 2)
        whole = ~(self.cut_left & (rows[:, 0] < _CUT) | self.cut_right & (rows[:, 2] > self._size[0] - _CUT))
        if self.cut_left or self.cut_right:
            whole &= rows[:, 2] - rows[:, 0] < _WIDEST * self.scale
        rows = rows[whole]
        rows[:, :4] = np.clip(rows[:, :4] / self.scale, 0, (self.wide, self.high) * 2) + np.tile((self.x, self.y), 2)
        return rows


def _tiles() -> dict[str, list[_Tile]]:
    tiles = {view: [_Tile(*VIEW_RECTS[view])] for view in VIEWS}
    x, y, wide, high = VIEW_RECTS["main"]
    each = round(CANVAS[1] / _MAIN_SCALE)
    tiles["main"] = [_Tile(x, y, each, high, _MAIN_SCALE, cut_right=True), _Tile(x + wide - each, y, each, high, _MAIN_SCALE, cut_left=True)]
    return tiles


_TILES = _tiles()


def _paint(image: np.ndarray, box: np.ndarray) -> tuple[float, float]:
    """How much of the lower half of a box, where the bumper is, is red and how much is blue."""
    x0, y0, x1, y1 = np.rint(box[:4]).astype(int)
    hue, vivid, bright = cv2.split(cv2.cvtColor(image[max((y0 + y1) // 2, 0):max(y1, 1), max(x0, 0):max(x1, 1)], cv2.COLOR_BGR2HSV))
    clear = (vivid > _VIVID) & (bright > _BRIGHT)
    return float((clear & ((hue > _RED[0]) | (hue < _RED[1]))).mean()), float((clear & (hue > _BLUE[0]) & (hue < _BLUE[1])).mean())


def _tensor(picture: np.ndarray) -> np.ndarray:
    """(height, width, 3) -> (1, 3, height, width), with values from 0 to 1.

    The color order stays as it is, because the number reader was trained on BGR images.
    """
    return np.ascontiguousarray(picture.transpose(2, 0, 1)[None], dtype=np.float32) / 255


def _distinct(rows: np.ndarray) -> np.ndarray:
    """Drop extra boxes on the same object and keep the one with the highest score."""
    kept: list[np.ndarray] = []
    for row in rows[np.argsort(-rows[:, 4], kind="stable")]:
        if not any(row[5] == other[5] and _overlap(row, other) > _ALIKE for other in kept):
            kept.append(row)
    return np.array(kept, dtype=float).reshape(-1, 6)


def _overlap(a: np.ndarray, b: np.ndarray) -> float:
    """Intersection over union of two boxes."""
    wide, high = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    if wide <= 0 or high <= 0:
        return 0.0
    both = wide * high
    return both / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - both)
