"""Read the scoreboard at the top of the broadcast: match clock, period, live scores and team numbers.

The layout is the same at every FIRST event and the digits normally don't touch, so they can be cut apart and matched
against templates. The clock tells which period each moment belongs to. The small boxes at both sides of the screen show
the official ball count so far, a check that has nothing to do with the 3D analysis. If they are covered or missing, the
count comes from the score instead: every ball adds 1 point while the HUB is active, so the score minus foul and TOWER
points is the ball count.

Three things matter when comparing with the official count:
- The official sensors are at the HUB exits, and a ball rolls for about a second and a half before it gets there. The
  HUB lets out only a dozen or so balls per second, so when many go in at once, the later ones queue inside for several
  more seconds.
- Balls that go in while the HUB is inactive don't count. AUTO is the cleanest period: both HUBs are active, the robots
  stop afterwards, and balls still inside keep counting until TELEOP starts, so the number at that moment is the real
  count. Single seconds during AUTO can't be compared, because balls are still rolling inside.
- The match also ends with 3 seconds for the last balls to come out, but the numbers on the screen freeze when time runs
  out. Those balls only show in the final score on the FIRST website.
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from functools import lru_cache
from itertools import pairwise
from math import lgamma
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple

import cv2
import numpy as np
from scipy.special import gdtr, ndtr

from .countdown import Countdown
from .field import ALLIANCES

if TYPE_CHECKING:
    from .events import Shot
    from .exits import Exits

AUTO, TELEOP = 20, 140
# Each TELEOP period and how many seconds into TELEOP it starts.
_TELEOP_PHASES = (("TRANSITION", 0), ("SHIFT1", 10), ("SHIFT2", 35), ("SHIFT3", 60), ("SHIFT4", 85), ("ENDGAME", 110))
# frames between readings. The clock is also read on every frame, to see on which frame it changes
_EVERY = 6
# a period change is timed from the clock changes this close to it (s). Any that differ from the rough
# time by more than this (s) were misread, or the video has a cut
_REACH, _SLIP = 3.2, 0.3

# Where each field is on the screen: x, y, width, height.
_TIMER, _PERIOD = (900, 60, 118, 58), (904, 132, 26, 30)
_POINTS = ((780, 60, 118, 58), (1022, 60, 116, 58))
_FUEL = ((88, 76, 136, 32), (1743, 76, 136, 32))        # side box FUEL counts; qualification matches add "/ target"
_GLYPH = (16, 24)
_WIDE = 0.75                                    # approximate width of a digit relative to its height
_ENOUGH = 0.5                                   # use the side boxes if at least this share of readings have them
_TRANSIT, _TRANSIT_SPREAD = 1.41, 0.5            # turn to roll out -> score on screen (s, mean, SD); see pairing.py
# exit -> score on screen (s, mean, SD). The frame of a period change is known, so this was worked out backward
# from the official scores of each period in 89 matches: the values that explain them best
_SHOWN = 0.02, 0.12
# The broadcast adds the clock on top of the picture, so it is a fraction of a second off from what the cameras
# film, by a different amount at each event. The HUB lights (lights.py) tell how much.
_LIT = 0.08                                     # lights show this long after scoring moves to the next period (s)
_SURE = 0.035                                   # SD from exit to score once that offset is known (s)
_LIGHTS, _AGREE = 2, 0.1                        # need at least this many light changes this close to their median (s)
# After a HUB goes inactive, balls still inside count for 3 more seconds (game manual, section 6.5). On 49 full
# matches everything from 2.9 to 3.15 s fits equally well, so this is the 3 s from the manual. The screen
# sometimes takes a little longer to finish adding, so readings wait _LATE longer.
_GRACE, _LATE = 3.0, 0.4
# Balls count for AUTO until the moment TELEOP starts, usually this long after AUTO ends (s). The official
# sensors switch slightly later than the clock on screen (also worked out backward from the official scores)
_PAUSE, _HANDOVER = 4.0, 0.06
# The number on screen takes a little longer to catch up, so the AUTO total is read this long after the
# on-screen clock finishes AUTO, or at most _AUTO_LATE after TELEOP starts (s). Read at this moment, 291 of 298
# AUTO totals in 149 matches equal the one on the FIRST website and the rest are off by only 1. Read at 3 s,
# only 230 do
_AUTO_GRACE, _AUTO_LATE = 4.2, 0.5
_AT_ONCE = 0.1                                  # a cut just as the clock hits zero may be timed this much too early (s)
_BONUS = (5, 10, 15, 20, 30)                    # points a foul or a climb adds at once
_BONUS_ODDS = 0.002                             # probability of such a bonus at a reading; about three per match
_AUTO_BONUS = 0.03                              # times this before AUTO ends, when bonuses are much rarer
_STALL_ODDS = 0.01                              # probability of a stall, up to _STALL readings, that then catches up
_STALL = 20
_FROZEN_ODDS = 3e-5                             # probability per reading that a frozen score jumps; once in 63 AUTOs
_BUSIEST = 2                                    # a frozen score catches up by at most this many balls per reading
_ALIKE = 0.12                                   # max mean difference from a template; same digit ~0.06, others >= 0.19
_ALIKE_SMALL = 0.15                             # small, blurry digits: same digit up to 0.15 (6173 read, none wrong)
_TEMPLATES = Path(__file__).parent / "data" / "digits.png"
_FUEL_TEMPLATES = Path(__file__).parent / "data" / "fuel_digits.png"

# The six team numbers are each centered in a cell, the left three for one alliance and the right three for the
# other. These are the x of each cell center, the top and height of the digits, and half the width of a cell.
_TEAM_CELLS = ((523.0, 632.5, 742.0), (1213.0, 1322.5, 1432.0))
_TEAM_TOP, _TEAM_TALL, _TEAM_HALF = 89, 19, 31
_PITCH, _FINER = 11.25, 4                       # width of a digit (px), and how much to stretch sideways for matching
_TEAMS_EVERY = 600
_TEAM_SHIFTS = np.arange(-2.75, 2.76, 0.25)     # a disconnected team gets a yellow frame that shifts its number 2-3 px
_TEAM_DROPS = (0, -1, 1)                        # at some events only this row is 1 px off (in Istanbul, 1 px lower)
_LEFTOVER = 200.0                               # largest misfit that counts as a match; at most 124 on real frames
_TEAM_TEMPLATES = Path(__file__).parent / "data" / "team_digits.png"


@dataclass(frozen=True)
class Reading:
    """The scoreboard as read from one frame."""

    frame: int
    timer: int                     # seconds left on the clock
    period: int | None             # which TELEOP period (1 to 6); not shown during AUTO
    points: dict[str, int]
    fuel: dict[str, int] | None = None


class Tick(NamedTuple):
    """The match clock changed by one second."""

    frame: int                     # the first frame that shows the new number
    timer: int                     # seconds left


@dataclass(frozen=True)
class Phase:
    """One period of the match, in seconds, and the alliances whose HUB is active in it."""

    name: str
    start: float
    stop: float
    active: tuple[str, ...]
    skipped: float = 0.0           # about how many seconds are missing: cut out, started late or ended early


@dataclass(frozen=True)
class Scoreboard:
    time: np.ndarray               # time of each reading (s)
    goals: dict[str, np.ndarray]   # official ball count of each alliance up to then
    phases: tuple[Phase, ...]
    late: float | None = None      # how far the lights lag the clock at period changes (s); None if unclear

    def lit(self, moments: np.ndarray) -> Scoreboard:
        """Compare when the HUB lights turned on (moments, in s) with the clock to find how late the picture is."""
        starts = np.array([phase.start for phase in self.phases])
        late = np.array([moment - starts[np.abs(starts - moment).argmin()] for moment in moments])
        if len(late) < _LIGHTS:
            return self
        usual = float(np.median(late))
        if (np.abs(late - usual) < _AGREE).sum() < _LIGHTS:
            return self
        return replace(self, late=usual)

    def gained(self, alliance: str, start: float, stop: float) -> int:
        before, after = np.searchsorted(self.time, (start, stop), side="right") - 1
        goals = self.goals[alliance]
        return int(goals[max(after, 0)] - goals[max(before, 0)])

    def taking_turns(self, shots: Sequence[Shot], left: Exits) -> Scoreboard:
        """Work out which alliance is active in each of SHIFT 1-4.

        Almost nobody shoots into an inactive HUB, so the alliance with balls in the odd shifts goes first. shots and
        left are the balls this program saw going in and coming out. By the rules, the alliance that scored fewer balls
        in AUTO goes first. But the FMS chooses if they are tied, and this program's own count may differ from the
        official one, so AUTO isn't used. The score on the screen must not be used either, because that is the answer to
        check against.
        """
        entered = [shot for shot in shots if shot.arrival is not None]
        time = np.array([shot.arrival.time for shot in entered] + [*left.time])
        alliance = np.array([shot.arrival.alliance for shot in entered] + [*left.alliance])
        chance = np.array([shot.goal for shot in entered] + [*left.chance])
        odd = dict.fromkeys(ALLIANCES, 0.0)
        for phase in self.phases:
            if turn := _turn(phase.name):
                # Right after a change, the balls coming out were shot in the shift before.
                settled = (time > phase.start + _GRACE) & (time < phase.stop - _TRANSIT)
                for side in ALLIANCES:
                    odd[side] += (1 if turn % 2 else -1) * chance[settled & (alliance == side)].sum()
        first, second = sorted(ALLIANCES, key=odd.get, reverse=True)
        active = {1: (first,), 2: (second,), 3: (first,), 4: (second,)}
        return replace(self, phases=tuple(replace(phase, active=active.get(_turn(phase.name), phase.active)) for phase in self.phases))

    def official(self, alliance: str, phase: Phase) -> int:
        """How many balls officially count for a period."""
        return self.gained(alliance, *self.counting(alliance, phase)) if alliance in phase.active else 0

    def unfinished(self, phase: Phase) -> bool:
        """Whether the number on the screen is not final for this period.

        It freezes when the match ends. Balls that come out after that only show on the FIRST website.
        """
        return phase.name == "ENDGAME"

    def cut_short(self, cuts: np.ndarray) -> float:
        """When the whole picture changes right after the match ends (s), or infinity if it doesn't.

        cuts are all the times when the whole picture changes (s), see timebase.cuts. The last balls are still inside
        the HUB then, and they officially count for _GRACE more seconds. A cut during the match makes the clock jump,
        but after the match it stays at 0:00, so only the picture can tell. Sometimes it isn't a cut but the field
        lights suddenly changing color, and then the balls can't be seen reliably either.
        """
        if self.phases[-1].name != "ENDGAME":
            return np.inf
        over = self.phases[-1].stop
        return float(cuts[(cuts > over - _AT_ONCE) & (cuts < over + _GRACE)].min(initial=np.inf))

    def chance(self, alliance: str, phase: Phase, time: np.ndarray) -> np.ndarray:
        """Probability that balls entering the HUB at these times officially count in this period.

        If the HUB is backed up, pass the times when it is each ball's turn to roll out.
        """
        time = np.asarray(time, dtype=float)
        if alliance not in phase.active:
            return np.zeros_like(time)
        shape = (_TRANSIT / _TRANSIT_SPREAD) ** 2
        start, stop = (gdtr(shape / _TRANSIT, shape, np.maximum(edge + self._behind - time, 0)) for edge in self._sensed(alliance, phase))
        return stop - start

    def chance_out(self, alliance: str, phase: Phase, time: np.ndarray) -> np.ndarray:
        """Probability that balls dropping out of an exit at these times officially count in this period."""
        time = np.asarray(time, dtype=float)
        if alliance not in phase.active:
            return np.zeros_like(time)
        mean, spread = _SHOWN
        if self.late is not None:
            spread = _SURE
        start, stop = (ndtr((edge + self._behind - time - mean) / spread) for edge in self._sensed(alliance, phase))
        return stop - start

    @property
    def _behind(self) -> float:
        """How long after the clock the period really changes in the picture (s)."""
        return 0.0 if self.late is None else self.late - _LIT

    def counting(self, alliance: str, phase: Phase) -> tuple[float, float]:
        """From when to when points added on the screen belong to this period."""
        phases = {one.name: one for one in self.phases}
        over = phases["AUTO"].stop + _AUTO_GRACE if "AUTO" in phases else -np.inf
        # if the video has a cut in between, switch as soon as TELEOP appears
        if "TRANSITION" in phases:
            over = min(over, phases["TRANSITION"].start + _AUTO_LATE)
        start, stop = self._until(over, alliance, phase)
        return start, stop + (_LATE if phase.name != "AUTO" and stop == phase.stop + _GRACE else 0.0)

    def _sensed(self, alliance: str, phase: Phase) -> tuple[float, float]:
        """From when to when balls counted by the official sensors belong to this period, both as shown on the on-screen
        clock.
        """
        phases = {one.name: one for one in self.phases}
        if "TRANSITION" in phases:
            over = phases["TRANSITION"].start + _HANDOVER
        elif "AUTO" in phases:                           # the video doesn't show TELEOP starting
            over = phases["AUTO"].stop + _PAUSE
        else:
            over = -np.inf
        return self._until(over, alliance, phase)

    def _until(self, over: float, alliance: str, phase: Phase) -> tuple[float, float]:
        """From when to when this period counts. over is when AUTO stops counting (-inf if unknown): the next period takes
        over at that moment, so no points are lost in between.

        After a HUB goes inactive, balls still inside count for a few more seconds. If the same alliance's HUB becomes
        active again, they count for the next period from then on.
        """
        later = self.phases[[one.name for one in self.phases].index(phase.name) + 1:]
        again = [after.start for after in later if alliance in after.active]
        start, stop = phase.start, max(min([phase.stop + _GRACE, *again]), phase.stop)
        if np.isfinite(over):
            if phase.name == "AUTO":
                stop = over
            elif phase.name == "TRANSITION":
                start = over
            else:
                start = max(start, over)
        return start, max(start, stop)


@lru_cache(maxsize=1)
def templates() -> np.ndarray:
    """Templates for 0 to 9, shape (10, 24, 16): strokes are 1, background is 0."""
    return _glyphs(_TEMPLATES)


@lru_cache(maxsize=1)
def fuel_templates() -> np.ndarray:
    """Separate templates for the smaller text in the side boxes, shape (11, 24, 16); the last one is a slash."""
    return _glyphs(_FUEL_TEMPLATES, 11)


@lru_cache(maxsize=1)
def team_templates() -> np.ndarray:
    """Separate templates for the smaller team numbers, shape (10, 19, 45), already stretched sideways."""
    return _glyphs(_TEAM_TEMPLATES)


def _glyphs(path: Path, count: int = 10) -> np.ndarray:
    """Cut a picture of 0 to 9 from left to right (some end with a slash) into one image per character.

    Not read with cv2.imread, which can't open paths with Chinese characters.
    """
    strip = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255
    return np.stack(np.hsplit(strip, count))


def read_teams(image: np.ndarray) -> dict[str, tuple[str | None, ...]] | None:
    """Read the three team numbers of each alliance from left to right.

    A number that can't be read is None. If none of them can be read, the result is None.
    """
    found = {}
    for cells in _TEAM_CELLS:
        left, right = int(cells[0]) - _TEAM_HALF, int(cells[2]) + _TEAM_HALF
        alliance = _alliance(image[_TEAM_TOP:_TEAM_TOP + _TEAM_TALL, left:right])
        found[alliance] = tuple(_team(image, centre) for centre in cells)
    return found if len(found) == 2 and any(number for numbers in found.values() for number in numbers) else None


def _team(image: np.ndarray, centre: float) -> str | None:
    leftover, number = min(_team_at(image, centre, _TEAM_TOP + drop) for drop in _TEAM_DROPS)
    return number if leftover < _LEFTOVER else None


def _team_at(image: np.ndarray, centre: float, top: int) -> tuple[float, str]:
    """How far off the best matching team number is, and that number, if the digits start at row top.

    Infinite if there is no text. All digits are equally wide, so this tries 1 to 5 of them and keeps the layout that
    leaves the least ink unexplained.
    """
    white = image[top:top + _TEAM_TALL].min(axis=2).astype(np.float32)
    place = np.array([[1 / _FINER, 0, centre - _TEAM_HALF + 0.5 / _FINER], [0, 1, 0]])
    ink = cv2.warpAffine(white, place, (2 * _TEAM_HALF * _FINER, _TEAM_TALL), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                         borderMode=cv2.BORDER_REPLICATE)
    paper, pen = np.median(ink), np.percentile(ink, 99.5)
    if pen - paper < 60:
        return np.inf, ""
    ink = np.clip((ink - paper) / (pen - paper), 0, 1)
    glyphs = team_templates()
    wide = glyphs.shape[2]
    total = np.concatenate([[0], np.cumsum((ink**2).sum(axis=0))])
    best = np.inf, ""
    for count in range(1, 6):
        for shift in _TEAM_SHIFTS:
            left = [round((_TEAM_HALF + shift + (k - count / 2) * _PITCH) * _FINER) for k in range(count)]
            apart = np.array([((ink[:, x:x + wide] - glyphs) ** 2).sum(axis=(1, 2)) for x in left])
            apart[0, 0] = np.inf                                               # team numbers don't start with 0
            beside = total[left[0]] + total[-1] - total[left[-1] + wide]
            leftover = float(apart.min(axis=1).sum() + beside)
            best = min(best, (leftover, "".join(map(str, apart.argmin(axis=1)))))
    return best


def read(image: np.ndarray, frame: int = 0) -> Reading | None:
    """Read one broadcast frame; None if there is no scoreboard, or the clock or a score can't be read."""
    timer = read_timer(image)
    if timer is None:
        return None
    points = {}
    for box in _POINTS:
        value = _digits(image, box, dark=False)
        if value is None:
            return None
        points[_alliance(_crop(image, box))] = int(value)
    if len(points) < 2:
        return None
    period = _digits(image, _PERIOD, dark=True)
    return Reading(frame, timer, int(period) if period and len(period) == 1 else None, points, _fuel(image))


def read_timer(image: np.ndarray) -> int | None:
    """Seconds left on the match clock, or None if it can't be read."""
    text = _digits(image, _TIMER, dark=True)
    if text is None or len(text) != 3:
        return None
    return 60 * int(text[0]) + int(text[1:])


def _fuel(image: np.ndarray) -> dict[str, int] | None:
    """FUEL counts in the side boxes; None if there are no boxes or either one can't be read."""
    fuel = {}
    for box in _FUEL:
        count = (_digits(image, box, dark=False, small=True) or "").split("/")[0]
        if count:
            fuel[_alliance(_crop(image, box))] = int(count)
    return fuel if len(fuel) == 2 else None


def _alliance(part: np.ndarray) -> str:
    """Which alliance this background color belongs to."""
    blue, _, red = np.median(part.reshape(-1, 3), axis=0)
    return "blue" if blue > red else "red"


def _crop(image: np.ndarray, box: tuple[int, int, int, int]) -> np.ndarray:
    x, y, w, h = box
    return image[y:y + h, x:x + w]


def _digits(image: np.ndarray, box: tuple[int, int, int, int], dark: bool, small: bool = False) -> str | None:
    """Read the digits in box; None if the background is wrong, there are no digits or one can't be read.

    dark means black text on white, otherwise it is white text on a color. small is for the side boxes, which may also
    contain a slash.
    """
    glyphs, alike = (fuel_templates(), _ALIKE_SMALL) if small else (templates(), _ALIKE)
    part = _crop(image, box)
    ink = 255 - part.max(axis=2) if dark else part.min(axis=2)
    paper, pen = float(np.median(ink)), float(ink.max())
    if paper > 80:
        return None
    count, _, stats, _ = cv2.connectedComponentsWithStats((ink > 145).astype(np.uint8))
    text = ""
    for x, y, w, h, _ in sorted(map(tuple, stats[1:count])):
        if h < 14:                              # the colon
            continue
        letters = max(round(w / (_WIDE * h)), 1)                      # small digits may touch; the width shows how many
        cuts = np.linspace(x, x + w, letters + 1).round().astype(int)
        for left, right in pairwise(cuts):
            glyph = np.clip((ink[y:y + h, left:right] - paper) / (pen - paper), 0, 1).astype(np.float32)
            apart = np.abs(glyphs - cv2.resize(glyph, _GLYPH, interpolation=cv2.INTER_AREA)).mean(axis=(1, 2))
            if apart.min() > alike:
                return None
            text += "0123456789/"[apart.argmin()]
    return text or None


class ScoreboardWatcher:
    def __init__(self):
        self._found: list[Reading] = []
        self._ticks: list[Tick] = []
        # number of the previous frame, and its seconds left
        self._last: tuple[int, int | None] = (-1, None)
        self._teams: list[dict[str, tuple[str | None, ...]]] = []

    def update(self, frame: int, image: np.ndarray) -> None:
        timer = read_timer(image)
        if timer is not None and self._last == (frame - 1, timer + 1):
            self._ticks.append(Tick(frame, timer))
        self._last = frame, timer
        if frame % _EVERY == 0 and (seen := read(image, frame)) is not None:
            self._found.append(seen)
        if frame % _TEAMS_EVERY == 0 and (teams := read_teams(image)) is not None:
            self._teams.append(teams)

    def result(self) -> list[Reading]:
        return self._found

    def ticks(self) -> list[Tick]:
        """The frames where the clock was seen to drop by exactly one second from one frame to the next."""
        return self._ticks

    def teams(self) -> dict[str, tuple[str | None, ...]]:
        """Team numbers on the scoreboard, left to right: the most common reading of each cell, None if never read."""

        def usual(alliance: str, cell: int) -> str | None:
            votes = Counter(teams[alliance][cell] for teams in self._teams)
            del votes[None]
            return votes.most_common(1)[0][0] if votes else None

        return {alliance: tuple(usual(alliance, cell) for cell in range(len(_TEAM_CELLS[0]))) for alliance in ALLIANCES}


def fit(found: Sequence[Reading], seconds: Callable[[np.ndarray], np.ndarray], ticks: Sequence[Tick] = ()) -> Scoreboard | None:
    """Work out the periods from all readings; None if the clock can't be read. seconds converts frame numbers to seconds
    from the start of the video.

    Readings are only 0.1 s apart, so a period change can be off by up to 0.05 s. With ticks, the clock changes seen
    frame by frame, it is timed more closely. Which alliance is active in SHIFT 1-4 is only known after looking at the
    balls, see Scoreboard.taking_turns.
    """
    if not found:
        return None
    time = np.asarray(seconds(np.array([one.frame for one in found])), dtype=float)
    timer = np.array([one.timer for one in found])
    later = np.array([one.period is not None or one.timer > AUTO for one in found])
    over = timer == 0
    over[-1] = True
    teleop = Countdown.of(time[later], timer[later], TELEOP, earlier=time[~later], following=time[over])
    before = ~later & (time < (np.inf if teleop is None else teleop.at(TELEOP)))
    auto = Countdown.of(time[before], timer[before], AUTO, earlier=time[:0], following=time[over | later])
    if auto is None and teleop is None:
        return None
    goals = {alliance: _counted(found, alliance, in_auto=~later & (timer > 0)) for alliance in ALLIANCES}
    starts = [*_TELEOP_PHASES, ("", TELEOP)]
    spans = [(auto, "AUTO", AUTO, 0)]
    spans += [(teleop, name, TELEOP - start, TELEOP - stop) for (name, start), (_, stop) in pairwise(starts)]
    exactly = _exactly(ticks, seconds)
    phases = [Phase(name, exactly(clock.at(start), start), exactly(clock.at(stop), stop), () if _turn(name) else ALLIANCES, clock.lost(start, stop))
              for clock, name, start, stop in spans if clock is not None]
    return Scoreboard(time, goals, tuple(phase for phase in phases if phase.stop > time[0] and phase.start < time[-1]))


def _exactly(ticks: Sequence[Tick], seconds: Callable[[np.ndarray], np.ndarray]) -> Callable[[float, float], float]:
    """Turn the rough time when the clock had left seconds remaining into an exact one: every clock change nearby gives its
    own estimate, and the median is used. The screen is sometimes a few frames late, so a single change can't be
    trusted.
    """
    frame, timer = np.array(ticks, dtype=int).reshape(-1, 2).T
    when = (seconds(frame - 1) + seconds(frame)) / 2

    def exactly(rough: float, left: float) -> float:
        there = when + timer - left
        near = (np.abs(when - rough) < _REACH) & (np.abs(there - rough) < _SLIP)
        return float(np.median(there[near])) if near.any() else rough
    return exactly


def _counted(found: Sequence[Reading], alliance: str, in_auto: np.ndarray) -> np.ndarray:
    """Ball count at each reading: from the side boxes, or from the score if the boxes are mostly unreadable."""
    seen = [one.fuel for one in found if one.fuel is not None]
    if len(seen) < _ENOUGH * len(found):
        return _goals(np.array([one.points[alliance] for one in found]), in_auto)
    fuel, numbers = seen[0], []
    for one in found:
        fuel = one.fuel or fuel
        numbers.append(fuel[alliance])
    return _steady(np.array(numbers))


def _steady(numbers: np.ndarray) -> np.ndarray:
    """Replace each reading with the median of itself and the two on each side, to drop occasional misreadings."""
    return np.median(np.lib.stride_tricks.sliding_window_view(np.pad(numbers, 2, mode="edge"), 5), axis=1).astype(int)


def _goals(points: np.ndarray, in_auto: np.ndarray | None = None) -> np.ndarray:
    """Ball count from the score, without foul and TOWER points.

    in_auto tells which readings came before AUTO ended.
    """
    steady = _steady(points)
    step = np.diff(steady, prepend=steady[0])
    for k in np.flatnonzero(step >= min(_BONUS)):
        step[k] -= _likeliest_bonus(step, k, in_auto is not None and in_auto[k])
    return np.cumsum(step)


def _likeliest_bonus(step: np.ndarray, k: int, in_auto: bool) -> int:
    """How many of the points added at reading k are most likely from a foul or a climb.

    step is how many points each reading added, with the bonuses before k already removed. Bonuses come in multiples of
    5, but when many balls go in at once, five or six can really score between two readings. With a bad network at the
    venue, the number can also freeze for several seconds and then catch up at once. This picks the most likely
    explanation.
    """
    gained = step[k]
    around = np.delete(step[max(k - 10, 0):k + 11], min(k, 10))
    usual = around[around < min(_BONUS)]
    rate = max(float(usual.mean()), 0.05) if len(usual) else 0.05
    odds = _BONUS_ODDS * (_AUTO_BONUS if in_auto else 1)
    choices = {bonus: np.log(odds) + _log_poisson(gained - bonus, rate) for bonus in _BONUS if bonus <= gained}
    waited = k - np.flatnonzero(step[:k])[-1] if step[:k].any() else max(k, 1)
    choices[0] = max(_log_poisson(gained, rate), np.log(_STALL_ODDS) + _log_poisson(gained, rate * min(waited, _STALL)))
    if gained <= _BUSIEST * waited:
        choices[0] = max(choices[0], np.log(_FROZEN_ODDS / (_BUSIEST * waited + 1)))
    return max(choices, key=choices.get)


def _log_poisson(count: int, rate: float) -> float:
    return count * np.log(rate) - rate - lgamma(count + 1)


def _turn(name: str) -> int:
    """Which SHIFT this is (1-4); 0 for the other periods, when both alliances are active."""
    return int(name[-1]) if name.startswith("SHIFT") else 0
