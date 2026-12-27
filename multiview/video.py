"""Read a video frame by frame. Decoding runs on another thread, so the computation doesn't wait for it."""
from __future__ import annotations

import queue
import threading
from collections.abc import Callable, Iterable, Iterator
from pathlib import Path

import cv2
import numpy as np

from .camera import FRAME_SIZE


class VideoError(ValueError):
    """The video can't be opened or has the wrong format. The message can be shown to the user as is."""


class Frames:
    """Frames start to stop of a video, stop not included. The default is the whole video.

    Use it in a with block. Raises VideoError unless the video is 1920x1080 at 60 fps.
    """

    def __init__(self, video: str | Path, start: int = 0, stop: int | None = None):
        self._capture = cv2.VideoCapture(str(video))
        if not self._capture.isOpened():
            raise VideoError(f"the video can't be opened: {video}")
        size = tuple(int(self._capture.get(code)) for code in (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT))
        if size != FRAME_SIZE:
            self._capture.release()
            raise VideoError(f"the video must be 1920x1080, but this one is {size[0]}x{size[1]}")
        self._video = video
        total = int(self._capture.get(cv2.CAP_PROP_FRAME_COUNT))
        self.fps = float(self._capture.get(cv2.CAP_PROP_FPS))
        if not 59 <= self.fps <= 61:
            self._capture.release()
            raise VideoError(f"the video must be 60 fps, but this one is {self.fps:.4g} fps; download it as 1080p60")
        self.start = start
        self.stop = total if stop is None else min(stop, total)
        self._count = 0
        self._pipe = _Pipe(8)
        self._error: Exception | None = None
        self._thread = threading.Thread(target=self._read, daemon=True)

    def again(self, start: int, stop: int) -> Frames:
        """Another part of the same video."""
        return Frames(self._video, start, stop)

    def _read(self) -> None:
        try:
            self._capture.set(cv2.CAP_PROP_POS_FRAMES, self.start)
            for _ in range(self.start, self.stop):
                ok, image = self._capture.read()
                if not ok or not self._pipe.put(image):
                    break
                self._count += 1
        except Exception as error:               # noqa: BLE001 - raised again in __iter__
            self._error = error
        self._pipe.put(None)

    def __iter__(self) -> Iterator[np.ndarray]:
        yield from self._pipe.items()
        if self._error is not None:
            raise VideoError(f"reading the video failed partway: {self._error}") from self._error

    @property
    def lost(self) -> float:
        """Seconds at the end of the video that can't be read. Only ask after reading as far as it goes."""
        return (self.stop - self.start - self._count) / self.fps

    def __enter__(self) -> Frames:
        self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self._pipe.close()
        self._thread.join()
        self._capture.release()


class Follower:
    """Lets another job see the same frames: calls work(frame number, image) in order on its own thread.

    Leaving the with block waits for it to finish. If it fails, the error is raised on the caller's thread, in along()
    or when the block ends.
    """

    def __init__(self, work: Callable[[int, np.ndarray], None], start: int = 0):
        self._work, self._next = work, start
        self._pipe = _Pipe(16)
        self._error: BaseException | None = None
        self._thread = threading.Thread(target=self._run, daemon=True)

    def along(self, images: Iterable[np.ndarray]) -> Iterator[np.ndarray]:
        """Yield every frame unchanged and hand it to the other job as well."""
        for image in images:
            self._pipe.put(image)
            self._raise()
            yield image

    def _run(self) -> None:
        try:
            for image in self._pipe.items():
                self._work(self._next, image)
                self._next += 1
        except BaseException as error:           # noqa: BLE001 - raised again on the main thread
            self._error = error
            self._pipe.close()

    def _raise(self) -> None:
        if self._error is not None:
            raise self._error

    def __enter__(self) -> Follower:
        self._thread.start()
        return self

    def __exit__(self, kind, *exc) -> None:
        if kind is not None:                     # failed or cancelled: skip what is left
            self._pipe.close()
        self._pipe.put(None)
        self._thread.join()
        if kind is None:
            self._raise()


class _Pipe:
    """Bounded queue. Once the other end is closed, put() gives up instead of waiting forever."""

    def __init__(self, size: int):
        self._queue: queue.Queue[np.ndarray | None] = queue.Queue(maxsize=size)
        self._closed = threading.Event()

    def put(self, item: np.ndarray | None) -> bool:
        while not self._closed.is_set():
            try:
                self._queue.put(item, timeout=0.2)
                return True
            except queue.Full:
                continue
        return False

    def items(self) -> Iterator[np.ndarray]:
        while not self._closed.is_set():
            try:
                item = self._queue.get(timeout=0.2)
            except queue.Empty:
                continue
            if item is None:
                return
            yield item

    def close(self) -> None:
        self._closed.set()
