"""From one broadcast video to the 3D flight, launch and score of every ball.

It first samples a few short parts to see whether the video can be analyzed at all. Then it reads the video once: while
looking for balls it also follows the AprilTags, reads the scoreboard, and finds robots and their team numbers. Only two
parts are read again: around each period change, to see when the HUB lights come on, and the seconds after the match if
the broadcast cut to full screen. After that it works out where the cameras are, when each frame was really captured and
how every ball flew, and finally which team launched from where, whether the ball scored and where the six robots were
all match. The result is compared with the official score on the screen.

Everything needed to name the teams stays in the result, so after the user corrects a team number, correct() works it
out again without reading the video.
"""
from __future__ import annotations

import os
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import ProcessPoolExecutor, wait
from dataclasses import dataclass, field, replace
from pathlib import Path

import cv2
import numpy as np

from . import (archive, ballnet, calibrate, detect, events, exits, finale, lights, paths, reconstruct, robotnet, robots, scoreboard,
               shooters, suitable, timebase, viewer)
from .ballnet import BallNet
from .calibrate import CalibrationError, Lens, Stay, Watcher
from .camera import VIEW_NAMES, VIEWS
from .detect import DetectionSet
from .reconstruct import Reconstruction
from .events import Shot
from .finale import Border, Finale
from .result import MatchResult, covered, put
from .robotnet import RobotWatcher, Sightings
from .robots import Corrections, Earlier
from .scoreboard import Reading, Scoreboard, ScoreboardWatcher, Tick
from .shooters import Volley
from .timebase import TimeBase
from .video import Follower, Frames, VideoError
from .whereabouts import Tracks

Progress = Callable[[float, str], None]         # share done (0 to 1), and what is being done
_READING = 0.62                                 # reading the video takes about this share of the total time
_ROUGH = 1.0                                    # warn the user if the AprilTag residual is above this (px)
_GLANCE = 0.5                                   # how often to check whether the user wants to stop while waiting (s)
_ROUTE = 0.2                                    # time between recorded robot positions (s)
_SHORT = 1.0                                    # warn if more than this at the end can't be read (s), see also _again
_WORTH_A_GLANCE = 60.0                          # videos longer than this are sampled first, see suitable.glance (s)
MOST_WORKERS = 61                               # Windows can't wait for more processes than this at once


class AnalysisError(Exception):
    """The video can't be analyzed. The message can be shown to the user as is."""


class UnsuitableError(AnalysisError):
    """The video is too poor for the numbers to be of any use. Options.anyway analyzes it regardless."""

    def __init__(self, problems: list[str]):
        super().__init__("the video isn't good enough: " + "; ".join(problems))
        self.problems = problems


@dataclass(frozen=True)
class Options:
    workers: int = field(default_factory=lambda: min(max((os.cpu_count() or 2) - 2, 1), MOST_WORKERS))
    model: Path = ballnet.MODEL_PATH
    cameras: Path = calibrate.LIBRARY_PATH
    robots: Path | None = robotnet.ROBOT_MODEL              # None: don't work out which team shot each ball
    numbers: Path = robotnet.NUMBER_MODEL
    anyway: bool = False                                    # analyze even if the video isn't good enough


@dataclass(frozen=True)
class Seen:
    """What is known after reading the video from start to end."""

    detections: DetectionSet
    stays: dict[str, list[Stay]]                 # which AprilTags each view saw, and when
    readings: list[Reading]
    teams: dict[str, tuple[str | None, ...]]     # team numbers on the scoreboard; None where one can't be read
    robots: dict[str, Sightings] | None
    lost: float = 0.0                            # seconds at the end of the video that can't be read
    finales: tuple[Finale, ...] = ()             # stretches where the broadcast cut to full screen
    lights: tuple[int, ...] = ()                 # frames in which the HUB lights came on
    ticks: tuple[Tick, ...] = ()                 # the frames where the match timer changed


def analyze(video: str | Path, options: Options = Options(), progress: Progress = lambda share, text: None,
            cancelled: Callable[[], bool] = lambda: False, before: Earlier | None = None) -> MatchResult:
    """Analyze a whole video.

    Raises AnalysisError if it can't be analyzed, and InterruptedError when cancelled() turns True. before holds the
    corrections from last time, which are used again.
    """
    lenses = calibrate.load_library(options.cameras)
    try:
        # open the video first, so a bad file is reported without waiting for the models to load
        with Frames(video) as frames:
            if not options.anyway and frames.stop > _WORTH_A_GLANCE * frames.fps:
                progress(0.0, "Checking the video")
                if wrong := suitable.glance(video, lenses, cancelled):
                    raise UnsuitableError(wrong)
            net = BallNet(options.model)
            watcher = RobotWatcher(options.robots, options.numbers) if options.robots is not None else None
            seen = observe(frames, net, lenses, watcher,
                           lambda share: progress(_READING * share, "Finding balls, robots and field tags" if share < 1 else "Looking again at the period changes and the end"),
                           cancelled)
        return interpret(Path(video).name, seen, lenses, options.workers,
                         lambda share, text: progress(_READING + (1 - _READING) * share, text), cancelled, before, options.anyway)
    except (VideoError, CalibrationError, FileNotFoundError) as error:
        raise AnalysisError(str(error)) from error


def correct(result: MatchResult, corrections: Corrections) -> MatchResult:
    """Work out again which team shot each ball and where the six robots were, using the user's corrections.

    The flights and scores don't change, so the video isn't read again.
    """
    result = replace(result, corrections=corrections, volleys=robots.by_whom(result.shots, result.volleys, corrections),
                     shooters=None, robots=None)
    teams = {alliance: tuple(team for team in names if team is not None) for alliance, names in result.lineup.items()}
    if result.tracks is None or not all(teams.values()):
        return result
    moments = np.arange(0, result.base.time[-1, 0] / 60 + _ROUTE, _ROUTE)
    who, where = robots.identify(result.found.balls, result.shots, result.volleys, result.tracks, teams, moments, corrections)
    return replace(result, shooters=who, robots=where)


def check_writable(folder: str | Path) -> None:
    """Raise AnalysisError if the results can't be written to this folder.

    A whole match takes half an hour, too long to find out only at the end.
    """
    folder = Path(folder)
    place = next((one for one in (folder, *folder.parents) if one.exists()), None)
    if place is None:
        raise AnalysisError(f"{folder.anchor} does not exist, so the results can't be written to {folder}")
    probe = place / f"{folder.name}.tmp"
    try:
        probe.write_bytes(b"")
        probe.unlink()
    except OSError as error:
        raise AnalysisError(f"can't write the results to {folder} ({error})") from error


def save(result: MatchResult, folder: str | Path, video: str | Path) -> list[str]:
    """Write the tables, the 3D replay (replay.html), the AUTO paths (auto_paths.html) and match.npz to the folder.

    match.npz is needed to correct team numbers later.
    Returns what the user should be told, for example that a table was open in another program and was saved under
    another name. Raises OSError if saving fails, and then the old files are untouched.
    """
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    named = {archive.NAME: archive.pack(result), viewer.NAME: viewer.page(result, folder, video), paths.NAME: paths.page(result)}
    return put({folder / name: content for name, content in (named | result.tables()).items()}, fixed=[folder / name for name in named])


def earlier(folder: str | Path) -> Earlier | None:
    """What the user corrected in the last result in this folder, or None.

    Get it before analyzing again and pass it to analyze.
    """
    return archive.earlier(Path(folder) / archive.NAME)


def observe(frames: Frames, net: BallNet, lenses: list[Lens], watcher: RobotWatcher | None,
            progress: Callable[[float], None], cancelled: Callable[[], bool]) -> Seen:
    """Read the whole video and find the balls, AprilTags, scoreboard and robots in every frame."""
    tags, board, border = Watcher(lenses), ScoreboardWatcher(), Border()

    def look(frame: int, image: np.ndarray) -> None:
        tags.update(frame, image)
        board.update(frame, image)
        border.update(image)
        if watcher is not None:
            watcher.update(frame, image)

    with Follower(look, frames.start) as follower:
        detections = detect.detect(follower.along(frames), net, frames, progress, cancelled)
    # the whole video has been read; only the few seconds to look at again are left
    progress(1.0)
    stays, readings = tags.result(), board.result()
    return Seen(detections, stays, readings, board.teams(), None if watcher is None else watcher.result(), frames.lost,
                finale.look(frames, border, net, lenses, cancelled), lights.look(frames, stays, readings, lenses, cancelled), tuple(board.ticks()))


def interpret(name: str, seen: Seen, lenses: list[Lens], workers: int, progress: Progress = lambda share, text: None,
              cancelled: Callable[[], bool] = lambda: False, before: Earlier | None = None, anyway: bool = False) -> MatchResult:
    """Work out what happened in the match from what was seen.

    before holds the corrections from last time, and anyway analyzes a video that isn't good enough.
    """

    def step(share: float, text: str) -> None:
        if cancelled():
            raise InterruptedError
        progress(share, text)

    step(0.0, "Locating the cameras")
    detections = seen.detections
    calibration = calibrate.solve(seen.stays, lenses)
    step(0.02, "Working out when each frame was taken")
    base = reconstruct.time_base(detections)

    def shown(frame: np.ndarray) -> np.ndarray:
        """Time of this main-view frame (s)."""
        return base.time[frame - detections.first, 0] / 60

    board = scoreboard.fit(seen.readings, shown, seen.ticks)
    if board is not None:
        board = board.lit(shown(np.array(seen.lights, dtype=int)))
    wrong = suitable.problems(calibration, base, detections.first, detections.boxes, board)
    if wrong and not anyway:
        raise UnsuitableError(wrong)
    gaps = [] if wrong or board is None else suitable.gaps(calibration, base, detections.first, board)
    with _Workers(workers, cancelled) as pool:
        found = reconstruct.reconstruct(detections, base, calibration, pool, finales=seen.finales,
                                        progress=lambda share: step(0.05 + 0.89 * share, "Rebuilding the 3D flights"))
    step(0.95, "Finding launches and scores")
    shots = events.read(found.balls, found.visible, found.sightings, found.hidden, found.aloft, found.overlooked, found.rejoined)
    until = np.inf if board is None else board.cut_short(base.time[timebase.cuts(detections.changes), 0] / 60)
    left = exits.read(base, found, shots, detections.first, until)
    if board is not None:
        board = board.taking_turns(shots, left)
    volleys = shooters.volleys(shots)
    tracks = None
    if seen.robots is not None:
        step(0.97, "Following the robots and working out who shot each ball")

        def clock(view: str, frame: np.ndarray) -> np.ndarray:
            return found.seconds(view, base.time[frame - detections.first, VIEWS.index(view)])

        tracks = Tracks.of(seen.robots, found.calibration.usual, clock, found.boxes)
    notes, said = _notes(found, board, seen.lost, wrong, gaps), Corrections()
    if before is not None:
        said, note = _again(before, shots, volleys, base)
        notes.append(note)
    result = correct(MatchResult(name, len(base.time) / detections.fps, base, found, shots, volleys, board, notes, seen.teams, tracks,
                                 coverage=covered(found, shots), exits=left), said)
    progress(1.0, "Done")
    return result


class _Workers(ProcessPoolExecutor):
    """Worker processes. When the user wants to stop, it doesn't wait for the work in progress."""

    def __init__(self, count: int, cancelled: Callable[[], bool]):
        super().__init__(count, initializer=cv2.setNumThreads, initargs=(1,))
        self._cancelled = cancelled

    def map(self, function: Callable, *arguments: Iterable) -> Iterator:
        for waiting in [self.submit(function, *each) for each in zip(*arguments)]:
            while not wait([waiting], _GLANCE).done:
                if self._cancelled():
                    self._stop()
                    raise InterruptedError
            yield waiting.result()

    def __exit__(self, kind, *exc) -> bool | None:
        if kind is not None:
            self._stop()
        return super().__exit__(kind, *exc)

    def _stop(self) -> None:
        # new in Python 3.14; older versions can only stop handing out new work
        if hasattr(self, "terminate_workers"):
            self.terminate_workers()
        else:
            self.shutdown(wait=False, cancel_futures=True)


def _again(before: Earlier, shots: list[Shot], volleys: list[Volley], base: TimeBase) -> tuple[Corrections, str]:
    """Renumber the corrections from last time to fit this analysis. Also returns what to tell the user."""
    if abs(before.frames - len(base.time)) > _SHORT * 60:
        return Corrections(), "This video is not the same length as last time, so the earlier team corrections were not reused"
    said, lost = before.renumbered(shots, volleys, base.time[:, 0] / 60)
    return said, "The earlier team corrections were reused" if not lost else f"The earlier team corrections were reused, but {lost} of the volleys could not be found this time; check them again"


def _notes(found: Reconstruction, board: Scoreboard | None, lost: float, wrong: list[str], gaps: list[str]) -> list[str]:
    """What the user should know: which parts are missing and where the numbers may be off.

    lost is how many seconds at the end can't be read, wrong is why the video isn't good enough, and gaps are the
    periods with missing video or a view that could not be used.
    """
    notes = [f"Don't trust these counts, the video isn't good enough: {'; '.join(wrong)}"] if wrong else []
    notes += [f"One period may be undercounted: {gap}" for gap in gaps]
    if lost > _SHORT:
        notes.append(f"The last {lost:.0f} seconds of the video could not be read and were not analyzed; the download may be incomplete")
    for view, report in found.calibration.reports.items():
        if report.residual > _ROUGH:
            notes.append(f"AprilTags in the {VIEW_NAMES[view]} are off by {report.residual:.1f} pixels after calibration, which is more than usual")
    if board is None:
        notes.append("The on-screen scoreboard could not be read, so there are no periods and nothing to compare with the official score")
    if not found.balls:
        notes.append("No balls were found in the air")
    return notes
