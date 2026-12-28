"""Very small neural networks: direct weights plus one hidden layer.

They are used in two places: whether a ball seen at the opening went in (entries), and whether a ball really dropped out
of an exit (exits). The weights are stored in data/{name}.npz. The input is a set of named columns, and the names must
match the ones used in training.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np

FOLDER = Path(__file__).parent / "data"


def score(name: str, columns: dict[str, np.ndarray]) -> np.ndarray:
    """The score (log-odds) of each entry."""
    net = weights(name)
    if list(net["names"]) != list(columns):
        raise ValueError(f"data/{name}.npz was trained with different features; use the one that came with this version")
    values = (np.stack(list(columns.values()), axis=1) - net["mean"]) / net["spread"]
    return net["bias"] + values @ net["direct"] + np.tanh(values @ net["into"] + net["offset"]) @ net["out"]


@lru_cache(maxsize=None)
def weights(name: str) -> dict[str, np.ndarray]:
    with np.load(FOLDER / f"{name}.npz", allow_pickle=False) as file:
        return {key: file[key] for key in file.files}
