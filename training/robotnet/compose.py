"""Turn labeled frames into training images for YOLO.

The small views are much wider than high (938x332), so three of them are stacked into one 960x960 image and seen at
once. The main view (1920x580) is scaled by 0.6, the same as when looking for robots, and a random part of it is used
each time. Class 0 is a robot and 1 is a team number.

The label files hold {image name: [{"box": the robot's box, "number": one or more number boxes, or null, "ignore": can't
be made out}, ...]}, and an image name is match_view_frame.
"""
from __future__ import annotations

import json
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

SIDE, HEIGHT = 960, 320              # side of a training image, and the height each frame gets (px)
STACK = SIDE // HEIGHT
_GREY = (114, 114, 114)
_SHOWN = {0: 0.35, 1: 0.8}           # by class: keep a cropped box if more than this share of it is left
_FIT = {"main": 0.6}                 # scale of each view, same as in multiview.robotnet; 1 if not listed
NAMES = ("robot", "number")
Box = tuple[int, float, float, float, float]          # class, left, top, right, bottom


def match_of(name: str) -> str:
    return name.rsplit("_", 2)[0]


def _fit(name: str) -> float:
    return _FIT.get(name.rsplit("_", 2)[1], 1.0)


def load(labels: Path) -> dict[str, list[dict]]:
    found = {}
    for path in sorted(labels.glob("*.json")):
        found.update(json.loads(path.read_text(encoding="utf-8")))
    return found


def prepare(image: np.ndarray, robots: Sequence[dict]) -> tuple[np.ndarray, list[Box]]:
    """Collect the boxes to learn, and blur what can't be made out so the network learns neither yes nor no from it."""
    image, boxes = image.copy(), []
    for robot in robots:
        if robot["ignore"]:
            x0, y0, x1, y1 = (round(v) for v in robot["box"])
            part = image[y0:y1, x0:x1]
            if part.size:
                blur = cv2.resize(part, (2, 2), interpolation=cv2.INTER_AREA)
                image[y0:y1, x0:x1] = cv2.resize(blur, (part.shape[1], part.shape[0]), interpolation=cv2.INTER_LINEAR)
            continue
        boxes.append((0, *robot["box"]))
        boxes += [(1, *number) for number in np.reshape(robot["number"] or [], (-1, 4)).tolist()]
    return image, boxes


def place(image: np.ndarray, boxes: Sequence[Box], scale: float, flip: bool, shift: tuple[float, float]) -> tuple[np.ndarray, list[Box]]:
    """Scale, flip and shift an image into a SIDE x HEIGHT tile, and move its boxes along."""
    wide = image.shape[1]
    if flip:
        image = image[:, ::-1]
    move = np.array([[scale, 0, shift[0]], [0, scale, shift[1]]], np.float32)
    tile = cv2.warpAffine(image, move, (SIDE, HEIGHT), flags=cv2.INTER_AREA if scale < 0.8 else cv2.INTER_LINEAR, borderValue=_GREY)
    kept = []
    for kind, x0, y0, x1, y1 in boxes:
        if flip:
            x0, x1 = wide - x1, wide - x0
        whole = np.array([x0, y0, x1, y1]) * scale + np.tile(shift, 2)
        shown = np.clip(whole, 0, [SIDE, HEIGHT, SIDE, HEIGHT])
        size = np.maximum(shown[2:] - shown[:2], 0)
        if size.min() > 3 and np.prod(size) > _SHOWN[kind] * np.prod(whole[2:] - whole[:2]):
            kept.append((kind, *shown.tolist()))
    return tile, kept


def varied(image: np.ndarray, boxes: Sequence[Box], rng: np.random.Generator, fit: float = 1.0) -> tuple[np.ndarray, list[Box]]:
    """One random variation of a frame. fit is the usual scale of its view."""
    high, wide = image.shape[:2]
    scale = fit * float(np.exp(rng.uniform(np.log(0.72), np.log(1.4))))
    room = SIDE - wide * scale, HEIGHT - high * scale
    shift = tuple(float(rng.uniform(min(0, free), max(0, free))) for free in room)
    return place(_tone(image, rng), boxes, scale, rng.random() < 0.5, shift)


def _tone(image: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Vary brightness, contrast, color, compression and motion blur, which differ from venue to venue."""
    look = np.clip(image.astype(np.float32) / 255, 1e-4, 1) ** float(np.exp(rng.normal(0, 0.25)))
    grey = look.mean(axis=2, keepdims=True)
    look = grey + (look - grey) * float(np.exp(rng.normal(0, 0.25)))
    look = look * np.exp(rng.normal(0, 0.06, 3)).astype(np.float32)
    look = (look - 0.5) * float(np.exp(rng.normal(0, 0.15))) + 0.5 + float(rng.normal(0, 0.04))
    image = (np.clip(look, 0, 1) * 255).astype(np.uint8)
    high, wide = image.shape[:2]
    if rng.random() < 0.3:
        length = int(rng.integers(3, 12))
        line = np.zeros((length, length), np.float32)
        line[length // 2] = 1
        middle = (length / 2 - 0.5,) * 2
        line = cv2.warpAffine(line, cv2.getRotationMatrix2D(middle, float(rng.normal(0, 25)), 1), (length, length))
        image = cv2.filter2D(image, -1, line / line.sum())
    if rng.random() < 0.25:
        share = float(rng.uniform(0.4, 0.8))
        small = cv2.resize(image, None, fx=share, fy=share, interpolation=cv2.INTER_AREA)
        image = cv2.resize(small, (wide, high), interpolation=cv2.INTER_LINEAR)
    if rng.random() < 0.5:
        quality = [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(25, 80))]
        image = cv2.imdecode(cv2.imencode(".jpg", image, quality)[1], cv2.IMREAD_COLOR)
    return image


def plain(image: np.ndarray, boxes: Sequence[Box], fit: float) -> list[tuple[np.ndarray, list[Box]]]:
    """Tiles for evaluation, without random changes. A wide image gives a left and a right tile."""
    spare, top = SIDE - image.shape[1] * fit, (HEIGHT - image.shape[0] * fit) / 2
    return [place(image, boxes, fit, False, (left, top)) for left in ([0.0] if spare >= 0 else [0.0, spare])]


def stack(tiles: Sequence[tuple[np.ndarray, list[Box]]]) -> tuple[np.ndarray, str]:
    """Stack up to three tiles into one image, with its YOLO labels.

    The labels are class, center, width and height, divided by the side of the image.
    """
    picture = np.full((SIDE, SIDE, 3), _GREY, np.uint8)
    lines = []
    for k, (tile, boxes) in enumerate(tiles):
        picture[k * HEIGHT:(k + 1) * HEIGHT] = tile
        for kind, x0, y0, x1, y1 in boxes:
            numbers = (x0 + x1) / 2, (y0 + y1) / 2 + k * HEIGHT, x1 - x0, y1 - y0
            lines.append(f"{kind} " + " ".join(f"{v / SIDE:.6f}" for v in numbers))
    return picture, "\n".join(lines)


def order(names: Sequence[str], count: int, rng: np.random.Generator) -> list[str]:
    """Draw count frames for training.

    The main view and small views of every match take turns, and so do the frames of one match, so matches with many
    frames don't take over.
    """

    def shuffled(some: Sequence[str]) -> list[str]:
        return [some[k] for k in rng.permutation(len(some))]

    matches: dict[tuple[str, float], list[str]] = {}
    for name in sorted(names):
        matches.setdefault((match_of(name), _fit(name)), []).append(name)
    waiting: dict[tuple[str, float], list[str]] = {match: [] for match in matches}
    turn, drawn = [], []
    while len(drawn) < count:
        turn = turn or shuffled(sorted(matches))
        match = turn.pop()
        waiting[match] = waiting[match] or shuffled(matches[match])
        drawn.append(waiting[match].pop())
    return drawn


def _write(job: tuple[Path, Path, str, int, list[tuple[str, list[dict]]]]) -> None:
    images, folder, name, seed, chosen = job
    rng = np.random.default_rng((seed, int(name)))
    tiles = [varied(*prepare(cv2.imread(str(images / f"{shot}.png")), robots), rng, _fit(shot)) for shot, robots in chosen]
    picture, text = stack(tiles)
    cv2.imwrite(str(folder / "images/train" / f"{name}.jpg"), picture, [cv2.IMWRITE_JPEG_QUALITY, 95])
    (folder / "labels/train" / f"{name}.txt").write_text(text, encoding="utf-8")


def compose(images: Path, labels: dict[str, list[dict]], folder: Path, count: int, held: Sequence[str], seed: int = 0,
            workers: int = 3) -> tuple[int, int]:
    """Write count training images and the evaluation images. The matches in held are only used for evaluation.

    Returns (number of frames for training, number of frames for evaluation).
    """
    for kind in ("images", "labels"):
        for part in ("train", "val"):
            (folder / kind / part).mkdir(parents=True, exist_ok=True)
    taught = [name for name in labels if match_of(name) not in held]
    judged = sorted(name for name in labels if match_of(name) in held)
    if not taught:
        raise ValueError("no screenshots left to train on: all of them were held out")
    drawn = order(taught, STACK * count, np.random.default_rng(seed))
    jobs = [(images, folder, f"{k:05d}", seed, [(name, labels[name]) for name in drawn[STACK * k:STACK * (k + 1)]]) for k in range(count)]
    with ProcessPoolExecutor(workers) as pool:
        list(pool.map(_write, jobs, chunksize=16))
    tiles = [tile for name in judged for tile in plain(*prepare(cv2.imread(str(images / f"{name}.png")), labels[name]), _fit(name))]
    for k in range(0, len(tiles), STACK):
        picture, text = stack(tiles[k:k + STACK])
        cv2.imwrite(str(folder / "images/val" / f"{k // STACK:03d}.png"), picture)
        (folder / "labels/val" / f"{k // STACK:03d}.txt").write_text(text, encoding="utf-8")
    kinds = "\n".join(f"  {k}: {name}" for k, name in enumerate(NAMES))
    (folder / "data.yaml").write_text(f"path: {folder.resolve().as_posix()}\ntrain: images/train\nval: images/val\nnames:\n{kinds}\n",
                                      encoding="utf-8")
    return len(taught), len(judged)
