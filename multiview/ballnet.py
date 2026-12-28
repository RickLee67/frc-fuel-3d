"""Run the ball center network: a stretch of consecutive pictures goes in, the position, radius and confidence of every
ball come out.

The network looks at one picture before and one after the one it judges, so the first and last can only be neighbors. It
can also do just some of the pictures.

The output is four half-resolution maps. Grid point (i, j) is (2j, 2i) in the picture, and its four numbers are the
log-odds that a ball center is here, the x and y offset of the center from the grid point (pixels), and the log of the
radius divided by 8.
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
    """The ball center network. Takes consecutive pictures (n, h, w, 3), where h and w are multiples of 4, and which of
    them to do (k,). Returns the output for those, (k, 4, h/2, w/2).
    """

    around = 1                  # frames it looks at on each side of a frame

    def __init__(self, path: Path = MODEL_PATH):
        super().__init__(path, "ball detection")
