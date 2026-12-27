"""Save the result of one match in a single file (match.npz).

Team numbers can be corrected later from this file, without reading the video again.
All arrays of one dtype are joined into one long strip. How the objects are put together, and which part of which strip
each array uses, is written as JSON. It doesn't use pickle, so opening a file from someone else can't run code in it.
"""
from __future__ import annotations

import io
import json
import zipfile
import zlib
from collections.abc import Callable
from dataclasses import fields, replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from .clocks import ViewClock
from .calibrate import Calibration, Lens, Period, ViewReport
from .camera import Camera
from .events import Arrival, Launch, Shot
from .exits import Exits
from .extend import BallFlight
from .flight import Flight
from .reconstruct import Reconstruction
from .result import MatchResult
from .robotnet import Sightings
from .robots import Corrections, Earlier, Shooters
from .scoreboard import Phase, Scoreboard
from .selfcal import Place, Refinement
from .shooters import Volley
from .timebase import TimeBase
from .whereabouts import Pin, Tracks, Whereabouts

NAME = "match.npz"
_KINDS = {kind.__name__: kind for kind in (
    MatchResult, TimeBase, Reconstruction, Calibration, Period, ViewReport, Lens, Camera, ViewClock, Refinement, Place, BallFlight, Flight,
    Shot, Launch, Arrival, Exits, Volley, Scoreboard, Phase, Tracks, Sightings, Corrections, Pin, Shooters, Whereabouts)}
_LAYOUT = {name: [one.name for one in fields(kind)] for name, kind in _KINDS.items()}
# what reading a damaged file can raise
_BROKEN = (OSError, EOFError, ValueError, LookupError, TypeError, RecursionError, zipfile.BadZipFile, zlib.error)


class ArchiveError(Exception):
    """The file can't be opened. The message can be shown to the user as is."""


def pack(result: MatchResult) -> bytes:
    """Contents of the file.

    The detections of all views would take up nine tenths of it and are not needed again, so they are left out.
    """
    packer = _Packer()
    match = packer.pack(replace(result, found=replace(result.found, points={})))
    text = json.dumps({"layout": _LAYOUT, "match": match}, ensure_ascii=False, separators=(",", ":"))
    content = io.BytesIO()
    np.savez_compressed(content, match=np.frombuffer(text.encode("utf-8"), np.uint8), **packer.strips())
    return content.getvalue()


def load(path: Path) -> MatchResult:
    """Read back a saved result. Raises ArchiveError if it can't be understood."""
    try:
        content, strips = _read(path)
        if content["layout"] != _LAYOUT:
            raise ArchiveError("this result was saved by a different version of the program; analyze the video again")
        match = _unpack(content["match"], strips, lambda kind, values: _KINDS[kind](*values))
    except _BROKEN as error:
        raise ArchiveError(f"{path.name} can't be opened and may be damaged; analyze the video again") from error
    if not isinstance(match, MatchResult):
        raise ArchiveError(f"{path.name} is not an analysis result")
    return match


def earlier(path: Path) -> Earlier | None:
    """What the user corrected the last time this video was analyzed, or None.

    None also if there is no such file. Files from other versions of the program work too.
    """
    try:
        content, strips = _read(path)
        old = _unpack(content["match"], strips, lambda kind, values: SimpleNamespace(**dict(zip(content["layout"][kind], values))))
        said, seconds = old.corrections, old.base.time[:, 0] / 60
        if not (said.teams or said.pins or said.shooters):
            return None
        fired = {number: np.array([(np.searchsorted(seconds, old.shots[i].launch.time), *old.shots[i].launch.place[:2])
                                   for i in old.volleys[number].shots]) for number in said.shooters}
        pins = tuple(Pin(pin.view, pin.frame, pin.xy, pin.team) for pin in said.pins)
        return Earlier(len(seconds), Corrections(said.teams, pins, said.shooters), fired)
    except (*_BROKEN, AttributeError):
        return None


def _read(path: Path) -> tuple[dict, dict[str, np.ndarray]]:
    """The JSON part of the file, and the strip of joined arrays for each dtype."""
    with np.load(path, allow_pickle=False) as file:
        strips = {name: file[name] for name in file.files}
    return json.loads(strips.pop("match").tobytes()), strips


class _Packer:
    """Turns objects into something JSON can hold, with the arrays collected separately.

    Lists and plain values stay as they are. Everything else becomes an object with a single key that says what it is.
    """

    def __init__(self):
        self._arrays: dict[str, list[np.ndarray]] = {}         # dtype -> arrays in the order they were added
        self._length: dict[str, int] = {}
        # id(array) -> its place, so each array is stored only once
        self._put: dict[int, list] = {}

    def pack(self, value: object) -> object:
        if value is None or isinstance(value, (bool, int, float, str)):
            return value
        if isinstance(value, np.generic):
            return value.item()
        if isinstance(value, np.ndarray):
            return {"array": self._place(value)}
        if isinstance(value, list):
            return [self.pack(each) for each in value]
        if isinstance(value, tuple):
            return {"tuple": [self.pack(each) for each in value]}
        if isinstance(value, dict):
            return {"dict": [[self.pack(key), self.pack(each)] for key, each in value.items()]}
        name = type(value).__name__
        if _KINDS.get(name) is not type(value):
            raise TypeError(f"don't know how to save {name}")
        return {name: [self.pack(getattr(value, key)) for key in _LAYOUT[name]]}

    def _place(self, array: np.ndarray) -> list:
        """Store an array and return [dtype, start in the strip, *shape]."""
        if array.dtype.hasobject:
            raise TypeError("can't save an array of objects")
        if id(array) not in self._put:
            kind = array.dtype.str[1:]
            start = self._length.get(kind, 0)
            self._arrays.setdefault(kind, []).append(array)
            self._length[kind] = start + array.size
            self._put[id(array)] = [kind, start, *array.shape]
        return self._put[id(array)]

    def strips(self) -> dict[str, np.ndarray]:
        return {kind: np.concatenate([array.ravel() for array in arrays]) for kind, arrays in self._arrays.items()}


def _unpack(value: object, strips: dict[str, np.ndarray], make: Callable[[str, list], object]) -> object:
    """The reverse of _Packer.pack. make builds an object from its kind and the values of its fields."""
    if isinstance(value, list):
        return [_unpack(each, strips, make) for each in value]
    if not isinstance(value, dict):
        return value
    (kind, content), = value.items()
    if kind == "array":
        strip, start, *shape = content
        return strips[strip][start:start + int(np.prod(shape))].reshape(shape)
    if kind == "tuple":
        return tuple(_unpack(each, strips, make) for each in content)
    if kind == "dict":
        return {_unpack(key, strips, make): _unpack(each, strips, make) for key, each in content}
    return make(kind, [_unpack(each, strips, make) for each in content])
