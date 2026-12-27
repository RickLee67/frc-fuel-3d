"""The command line.

Analyze a video: python -m multiview VIDEO --out FOLDER
Only check whether videos can be analyzed: python -m multiview --check VIDEO VIDEO ...
Once analyzed, write a video with the 3D drawn over the broadcast: python -m multiview --film auto VIDEO
"""
from __future__ import annotations

import argparse
import sys
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

from . import archive, calibrate, overlay, suitable
from .pipeline import MOST_WORKERS, AnalysisError, Options, analyze, check_writable, earlier, save
from .result import CLEAR, MatchResult
from .video import VideoError


def main(arguments: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m multiview", description="Count FUEL in an FRC match video and work out who shot it")
    parser.add_argument("videos", type=Path, nargs="+", metavar="VIDEO", help="match video: 1920x1080, 60 fps, one main view and two small views; if you give several, the ones that can't be analyzed are skipped")
    instead = parser.add_mutually_exclusive_group()
    instead.add_argument("--check", action="store_true", help="only look at a few short parts and say whether the video can be analyzed")
    instead.add_argument("--film", choices=("auto", "whole"),
                         help="use the saved result to write a video with the 3D drawn over the broadcast, without analyzing again; auto is AUTO only, whole is the whole match")
    parser.add_argument("--out", type=Path, help="output folder; the default is a folder named like the video plus _3d, next to the video; only for a single video")
    parser.add_argument("--workers", type=int, default=Options().workers, help="number of worker processes")
    parser.add_argument("--no-teams", action="store_true", help="don't work out which team shot each ball; faster, and doesn't need the robot models")
    parser.add_argument("--anyway", action="store_true", help="analyze even if the video isn't good enough (camera keeps moving, HUB opening hidden by graphics, ...)")
    args = parser.parse_args(arguments)
    if not 1 <= args.workers <= MOST_WORKERS:
        parser.error(f"--workers must be between 1 and {MOST_WORKERS}")
    if args.out and len(args.videos) > 1:
        parser.error("--out only works with a single video")
    options = Options(workers=args.workers, anyway=args.anyway)
    if args.no_teams:
        options = replace(options, robots=None)
    jobs = [(video, args.out or video.with_name(video.stem + "_3d")) for video in args.videos]
    try:
        if args.check:
            done = [_check(video) for video in args.videos]
        elif args.film:
            done = [_film(video, folder, args.film == "whole") for video, folder in jobs]
        else:
            done = [_analyze(video, folder, options) for video, folder in jobs]
    except KeyboardInterrupt:
        print("Stopped. Nothing was written for this video.", file=sys.stderr)
        return 130
    return 0 if all(done) else 1


def _check(video: Path) -> bool:
    """Print whether a video can be analyzed, and return True if it can."""
    try:
        wrong = suitable.glance(video, calibrate.load_library())
    except VideoError as error:
        wrong = [str(error)]
    print(f"{video.name}: {'; '.join(wrong) or 'looks fine'}", flush=True)
    return not wrong


def _progress() -> Callable[[float, str], None]:
    """Return a function that prints a line every 5% and whenever the step changes."""
    last_percent, last_text = -1, ""

    def progress(share: float, text: str) -> None:
        nonlocal last_percent, last_text
        percent = int(100 * share)
        if percent >= last_percent + 5 or text != last_text:
            last_percent, last_text = percent, text
            print(f"{percent:3d}%  {text}", flush=True)

    return progress


def _film(video: Path, folder: Path, whole: bool) -> bool:
    """Write a video with the 3D drawn over it, using the results in folder. Returns whether it finished."""
    print(video.name, flush=True)
    saved, to = folder / archive.NAME, folder / overlay.file_name(video, whole)
    if not saved.is_file():
        print(f"{video.name} has not been analyzed yet. Run python -m multiview on it first.", file=sys.stderr)
        return False
    try:
        notes = overlay.write(archive.load(saved), video, to, whole, _progress())
    except (archive.ArchiveError, ValueError, OSError) as error:           # VideoError is a ValueError too
        print(f"No video was saved: {error}", file=sys.stderr)
        return False
    for note in notes:
        print(f"Note: {note}")
    print(f"Video saved to {to}")
    return True


def _analyze(video: Path, folder: Path, options: Options) -> bool:
    """Analyze one video and write the results to folder. Returns whether it finished."""
    print(video.name, flush=True)
    try:
        check_writable(folder)
        result = analyze(video, options, _progress(), before=earlier(folder))
    except AnalysisError as error:
        print(f"Can't analyze {video.name}: {error}", file=sys.stderr)
        return False
    _report(result)
    try:
        for note in save(result, folder, video):
            print(f"Note: {note}")
    except OSError as error:
        print(f"Can't write the results to {folder}: {error}", file=sys.stderr)
        return False
    print(f"Results are in {folder}. Open replay.html in a browser for the 3D replay, or auto_paths.html for the AUTO paths.")
    return True


def _report(result: MatchResult) -> None:
    for warning in result.warnings:
        print(f"Note: {warning}")
    for phase in result.phases:
        least = "at least " if phase["unfinished"] else ""
        sides = [f"{name} {phase['count'][alliance]} (official {least}{phase['official'][alliance]})"
                 for alliance, name in (("blue", "blue"), ("red", "red")) if alliance in phase["count"]]
        print(f"{phase['name']:10s} {', '.join(sides)}")
    print(f"FUEL that went into each HUB, active or not: blue about {result.goals('blue'):.0f}, red about {result.goals('red'):.0f}")
    if result.coverage is not None:
        print(f"{result.coverage:.0%} of the scored FUEL was seen by two or more views at once (most accurate at {CLEAR:.0%} or more)")
    for row in result.team_rows():
        print("  ".join(f"{name} {value}" for name, value in row.items() if value is not None))


if __name__ == "__main__":
    sys.exit(main())
