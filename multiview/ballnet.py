"""Run the ball detection network: consecutive frames in, position, radius and confidence of every ball out.

To judge one frame, the network also looks at the one before and the one after, so it needs two more frames than it
gives results for. Its output is four maps at half the resolution. Cell (i, j) stands for pixel (2j, 2i), and its four
numbers are the log-odds that a ball center is here, the x and y of the center from the cell (px), and log(radius / 8).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from ._jit import njit
from .inference import MODELS, Network

MODEL_PATH = MODELS / "ballnet.onnx"


@njit(cache=True)
def _is_peak(score: np.ndarray, i: int, j: int) -> bool:
    """Whether this cell is the highest around it. Of two equal neighbors, only the first one counts."""
    height, width = score.shape
    for a in range(max(i - 1, 0), min(i + 2, height)):
        for b in range(max(j - 1, 0), min(j + 2, width)):
            if score[a, b] > score[i, j] or (score[a, b] == score[i, j] and (a, b) < (i, j)):
                return False
    return True


@njit(cache=True)
def find_peaks(maps: np.ndarray, threshold: float) -> np.ndarray:
    """Turn the output for one region (4, h, w) into rows of (x, y, radius, confidence).

    Coordinates start at the top left corner of the region.
    """
    limit = np.log(threshold / (1 - threshold))
    score = maps[0]
    height, width = score.shape
    found = []
    for i in range(height):
        for j in range(width):
            value = score[i, j]
            if value <= limit or not _is_peak(score, i, j):
                continue
            found.append((2 * j + maps[1, i, j], 2 * i + maps[2, i, j], 8 * np.exp(maps[3, i, j]), 1 / (1 + np.exp(-value))))
    out = np.empty((len(found), 4), dtype=np.float32)
    for k in range(len(found)):
        for c in range(4):
            out[k, c] = found[k][c]
    return out


class BallNet(Network):
    """The ball detection network.

    Takes a run of frames (n + 2 * around, h, w, 3), with h and w multiples of 4, and returns the output for the middle
    n of them (n, 4, h/2, w/2).
    """

    def __init__(self, path: Path = MODEL_PATH):
        super().__init__(path, "ball detection")
        probe = np.zeros((5, 32, 32, 3), dtype=np.uint8)
        self.around = (len(probe) - len(self.start(probe)())) // 2       # frames it looks at on each side of a frame
