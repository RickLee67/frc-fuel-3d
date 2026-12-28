"""The result of analyzing one match, and how it is written to files."""
from __future__ import annotations

import csv
import io
import json
import os
import time
from collections import Counter
from collections.abc import Collection, Iterable, Iterator, Sequence
from contextlib import suppress
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
from typing import NamedTuple

import numpy as np

from . import entries, pairing
from .camera import VIEWS
from .events import Arrival, Shot, landing
from .exits import NONE, Exits
from .field import ALLIANCES
from .reconstruct import Reconstruction
from .robots import Corrections, Shooters
from .scoreboard import Phase, Scoreboard
from .shooters import Volley
from .timebase import TimeBase
from .whereabouts import Tracks, Whereabouts

ROBOTS = 3
_ALLIANCE = {"blue": "blue", "red": "red"}
_TARGET = {"hub": "shot", "pass": "pass"}
_SOURCE = {"human": "human player", "unknown": "launch not seen"}
_AROUND = 0.35                         # a view saw a ball go in if it saw it within this many seconds of that moment
CLEAR = 0.85                           # a MatchResult.coverage this high means the match was filmed clearly
# Balls seen only at an exit are shared among the balls due out within about _TOGETHER seconds of them. The rest
# get a tiny share, _ANYWHERE, however far off they are. Tested by hiding the shooter of balls where it was
# known, this width gave the most balls to the right team.
_TOGETHER, _ANYWHERE = 0.5, 0.001
# if less than this share of a period's goals was seen going in, don't split the exit ones by them
_FAINT = 0.05
_TRIES, _PAUSE = 25, 0.1               # if a file is open elsewhere, try again every 0.1 s, at most this many times


def covered(found: Reconstruction, shots: Sequence[Shot]) -> float | None:
    """Share of the scored balls that two or more views saw at the moment they went into the HUB.

    The higher it is, the more accurate the count. None if no ball went in.
    """
    moments = {view: found.seconds(view, seen.time) for view, seen in found.points.items()}
    total = clear = 0.0
    for shot in shots:
        if shot.arrival is not None:
            near = {view for k in shot.flights for view, index in found.balls[k].points.items()
                    if (np.abs(moments[view][index] - shot.arrival.time) < _AROUND).any()}
            total += shot.goal
            clear += shot.goal * (len(near) > 1)
    return clear / total if total > 0 else None


class Goal(NamedTuple):
    """One ball added to the count, see MatchResult.tally."""

    time: float                            # when it went into the HUB (s)
    alliance: str
    source: str                            # who gets it: robot, human or unknown, as in MatchResult.teams
    team: str | None
    phase: str | None                      # the period it counts in; None if the scoreboard can't be read


@dataclass(frozen=True)
class MatchResult:
    """Everything found in one match.

    Times are in seconds from the first frame of the video. Positions are in meters from the center of the field at
    floor level, with blue on the +x side.
    """

    video: str
    seconds: float
    base: TimeBase
    found: Reconstruction
    shots: list[Shot]
    volleys: list[Volley]
    board: Scoreboard | None
    notes: list[str] = field(default_factory=list)
    # team numbers on the scoreboard; None where one can't be read
    roster: dict[str, tuple[str | None, ...]] = field(default_factory=dict)
    tracks: Tracks | None = None           # robots in the three views; None if they were not looked for
    corrections: Corrections = Corrections()
    coverage: float | None = None          # how clearly it was filmed, see covered; None if no ball went in
    exits: Exits = NONE
    # Worked out from the fields above, see pipeline.correct.
    shooters: Shooters | None = None
    robots: Whereabouts | None = None

    @property
    def lineup(self) -> dict[str, tuple[str | None, ...]]:
        """The teams of both alliances, from the scoreboard or as corrected by the user. None for an unknown one."""
        return {alliance: self.corrections.teams.get(alliance) or self.roster.get(alliance) or (None,) * ROBOTS for alliance in ALLIANCES}

    @property
    def warnings(self) -> list[str]:
        """What the user should know: missing views, numbers that may be off, team numbers that can't be read."""
        if self.tracks is None:
            return self.notes
        missing = {alliance: [place + 1 for place, team in enumerate(teams) if team is None] for alliance, teams in self.lineup.items()}
        if any(len(places) == ROBOTS for places in missing.values()):
            return [*self.notes, "The team numbers on the scoreboard could not be read, so shots can't be given to teams"]
        return self.notes + [f"On the scoreboard, {_ALLIANCE[alliance]} team number {place} from the left could not be read, so its shots will go to other teams"
                             for alliance, places in missing.items() for place in places]

    @cached_property
    def volley_of(self) -> dict[int, int]:
        """Which volley each shot belongs to, by shot index."""
        return {shot: number for number, volley in enumerate(self.volleys) for shot in volley.shots}

    @cached_property
    def kept(self) -> list[int]:
        """Shots worth listing: they reached a HUB or belong to a volley. Most others are bounces off the floor."""
        return [i for i, shot in enumerate(self.shots) if shot.arrival is not None or i in self.volley_of]

    @cached_property
    def landings(self) -> list[Arrival | None]:
        """Where each shot came down on a HUB. Shots at a HUB that were lost in mid-flight are followed forward. None for
        passes and shots that fell short.
        """
        def lost(i: int, shot: Shot) -> Arrival | None:
            if i not in self.volley_of or self.target(i) != "hub":
                return None
            return landing(self.found.balls[shot.flights[-1]], shot.launch.alliance)
        return [shot.arrival or lost(i, shot) for i, shot in enumerate(self.shots)]

    def hit(self, shot: int) -> Arrival | None:
        """Where this shot came down on a HUB, or None if it never got there. A shot lost in mid-flight only counts as
        getting there if it is estimated to have gone in.
        """
        return self.shots[shot].arrival or (self.landings[shot] if self.scored[shot] > 0.5 else None)

    @cached_property
    def pairs(self) -> dict[str, pairing.Pairs]:
        """For each alliance, the balls seen going in matched with the balls seen coming out."""
        found = {}
        for alliance in ALLIANCES:
            here, mine = np.flatnonzero(self.entering(alliance)), self.exits.alliance == alliance
            seen = entries.read(self.found.balls, [self.shots[i] for i in here], [self.landings[i] for i in here])
            found[alliance] = pairing.pair(seen.time, seen.chance, self.exits.time[mine], self.exits.chance[mine], seen.clear,
                                           dark=self.exits.unfilmed(alliance))
        return found

    def goals(self, alliance: str) -> float:
        """Balls that went into one alliance's HUB in the whole match, including while it was inactive."""
        pairs = self.pairs[alliance]
        return float(pairs.entered.sum() + pairs.alone.sum() + pairs.unseen.sum())

    def entering(self, alliance: str) -> np.ndarray:
        """Whether each shot reached this alliance's HUB."""
        return np.array([hit is not None and hit.alliance == alliance for hit in self.landings], dtype=bool)

    def _spans(self, alliance: str) -> dict[Phase | None, tuple[np.ndarray, np.ndarray]]:
        """Probability that each ball seen going in, and each seen coming out, counts in each period for this alliance.

        Balls that go in while the HUB is inactive don't score, so they count in no period. Without the scoreboard we
        can't tell when that is, so everything counts, under the key None.
        """
        leaving, left = self.pairs[alliance].leaving, self.exits.time[self.exits.alliance == alliance]
        if self.board is None:
            return {None: (np.ones(len(leaving)), np.ones(len(left)))}
        return {phase: (self.board.chance(alliance, phase, leaving), self.board.chance_out(alliance, phase, left))
                for phase in self.board.phases if alliance in phase.active}

    @cached_property
    def phases(self) -> list[dict]:
        """The goals the official score should count for both alliances in each phase, and what the on-screen score
        counted. Empty if the scoreboard can't be read.

        entered and left are the expected numbers of real balls seen at the opening and at the exits. goals is the
        estimate that combines both, see Pairs.total. count is the number to report: goals are whole balls, so it is the
        nearest integer. unfinished means the on-screen score was not final yet (the last phase), and the official total
        will be a few balls higher. skipped is how many seconds of the phase were not filmed.
        """
        if self.board is None:
            return []
        rows, spans = [], {alliance: self._spans(alliance) for alliance in ALLIANCES}
        for phase in self.board.phases:
            goals, entered, left = {}, {}, {}
            for alliance in phase.active:
                pairs, (into, out) = self.pairs[alliance], spans[alliance][phase]
                entered[alliance], left[alliance] = float(pairs.entered @ into), float(pairs.left @ out)
                goals[alliance] = pairs.total(into, out)
            rows.append({
                "name": phase.name, "start": phase.start, "stop": phase.stop,
                "goals": goals, "count": {alliance: _whole(total) for alliance, total in goals.items()}, "entered": entered, "left": left,
                "official": {alliance: self.board.official(alliance, phase) for alliance in phase.active},
                "unfinished": self.board.unfinished(phase), "skipped": phase.skipped,
            })
        return rows

    @cached_property
    def _worth(self) -> dict[str, dict[Phase | None, np.ndarray]]:
        """worth split by period: how much each ball seen going in counts in each period, for both alliances.

        Periods where almost nothing was seen going in are left out, see _alone_in and _unclaimed.
        """
        found = {alliance: {} for alliance in ALLIANCES}
        for alliance in ALLIANCES:
            pairs, left = self.pairs[alliance], self.exits.time[self.exits.alliance == alliance]
            for phase, (into, out) in self._spans(alliance).items():
                entered, total = pairs.entered * into, pairs.total(into, out)
                if entered.sum() > _FAINT * total:
                    part = entered + pairs.unseen * into + _shared(pairs.alone * out, left, pairs.leaving + pairing.HABITS.roll, entered)
                    found[alliance][phase] = part * total / part.sum()
        return found

    @cached_property
    def _alone_in(self) -> dict[str, dict[Phase | None, np.ndarray]]:
        """In periods where almost nothing was seen going in, how much the one or two balls that were seen count.

        Balls also seen at an exit are already counted in _unclaimed, so only the others are here.
        """
        return {alliance: {phase: (pairs.entered - pairs.both + pairs.unseen) * into for phase, (into, _) in self._spans(alliance).items()
                           if phase not in self._worth[alliance]} for alliance, pairs in self.pairs.items()}

    @cached_property
    def _unclaimed(self) -> dict[str, dict[Phase | None, np.ndarray]]:
        """In periods where almost nothing was seen going in, how much each ball seen at an exit counts.

        There are no shots to give them to, so they go down as launch not seen.
        """
        return {alliance: {phase: self.pairs[alliance].left * out for phase, (_, out) in self._spans(alliance).items()
                           if phase not in self._worth[alliance]} for alliance in ALLIANCES}

    @cached_property
    def worth(self) -> np.ndarray:
        """How many goals each shot is worth: the probability that it scored, plus its share of balls not seen going in.

        It is 0 for balls that go in while the HUB is inactive, because those don't score. A ball seen only at an exit
        has no known shooter, so it is shared among the same alliance's balls that were due out at that time, see
        _shared. The sum of worth plus _unclaimed is the number of goals.
        """
        worth = self.scored.copy()
        for alliance in ALLIANCES:
            worth[self.entering(alliance)] = sum([*self._worth[alliance].values(), *self._alone_in[alliance].values()])
        return worth

    def _owners(self, alliance: str) -> tuple[list[tuple[str, str | None]], np.ndarray]:
        """Who can get this alliance's goals, as (source, team), and the probability of each for every shot.

        The probabilities have shape (shot, owner) and every row adds up to 1. Robots of the other alliance don't score
        in this HUB, so shots that look like theirs are put with the ones whose launch was not seen.
        """
        if self.shooters is None:
            teams, chance = [], np.zeros((len(self.shots), 0))
            human = np.array([self.by_human(i) for i in range(len(self.shots))], dtype=float)
        else:
            mine = [column for column, side in enumerate(self.shooters.sides) if side == alliance]
            teams, chance = [self.shooters.teams[column] for column in mine], self.shooters.chance[:, mine]
            human = self.shooters.human
        unknown = np.maximum(1.0 - human - chance.sum(axis=1), 0.0)
        share = np.column_stack([chance, human, unknown])
        owners = [*(("robot", team) for team in teams), ("human", None), ("unknown", None)]
        return owners, share / share.sum(axis=1, keepdims=True)

    @cached_property
    def tally(self) -> list[Goal]:
        """Goals credited to teams one whole ball at a time, in the order they went into the HUB.

        worth is a probability, so sums of it have decimals, but a goal is always a whole ball. Each time an alliance's
        total for a period rounds up to one more, the count goes up by one and the team that is owed the most at that
        point gets it. So at any moment the teams add up to the alliance's total, and at the end of a period that total
        equals count in phases. Balls that go in while the HUB is inactive don't score and go to nobody.
        """
        goals = []
        for alliance in ALLIANCES:
            here = np.flatnonzero(self.entering(alliance))
            owners, share = self._owners(alliance)
            unknown = np.array([source == "unknown" for source, _ in owners], dtype=float)
            # about when the balls seen at an exit went in
            begun = self.exits.time[self.exits.alliance == alliance] - pairing.HABITS.roll
            when = np.concatenate([[self.landings[i].time for i in here], begun])
            for phase, worth in {**self._worth[alliance], **self._alone_in[alliance]}.items():
                # in other periods these are already shared among the balls seen going in
                unclaimed = self._unclaimed[alliance].get(phase, np.zeros(len(begun)))
                owed = np.concatenate([worth[:, None] * share[here], unclaimed[:, None] * unknown])
                goals += [Goal(moment, alliance, *owners[who], phase and phase.name) for moment, who in _credit(when, owed)]
        return sorted(goals, key=lambda goal: goal.time)

    @cached_property
    def scored(self) -> np.ndarray:
        """Probability that each shot really scored: how it fell into the opening, and whether a ball came out later."""
        goal = np.array([shot.goal for shot in self.shots], dtype=float)
        for alliance in ALLIANCES:
            goal[self.entering(alliance)] = self.pairs[alliance].entered
        return goal

    @cached_property
    def teams(self) -> list[dict]:
        """Shots and goals of each team. Empty if the teams were not worked out.

        These are expected values: a ball that could belong to several teams is split by probability. source is robot,
        human (thrown by a human player) or unknown (launch not seen). auto is the goals shot during AUTO. shots are the
        shots at the HUB that were seen and made is how many of them went in, including while the HUB was inactive.
        goals has only what scores officially, plus balls that were not seen going in. count and auto_count are the
        whole numbers to report, see tally.
        """
        if self.shooters is None:
            return []
        human, unknown = np.zeros((2, len(self.shots), len(ALLIANCES)))
        for i in self.kept:
            alliance = self.volleys[self.volley_of[i]].alliance if i in self.volley_of else self.shots[i].arrival.alliance
            human[i, ALLIANCES.index(alliance)] = self.shooters.human[i]
            unknown[i, ALLIANCES.index(alliance)] = max(1.0 - self.shooters.human[i] - self.shooters.chance[i].sum(), 0.0)
        phase = next((one for one in self.board.phases if one.name == "AUTO"), None) if self.board else None
        at_hub = np.array([self.target(i) == "hub" for i in range(len(self.shots))], dtype=bool)
        # A ball already in the funnel when first seen is either a new ball that was missed earlier or the
        # previous one bouncing: count it as a shot by its chance of being new
        inside = np.array([shot.arrival is not None and shot.arrival.surface == "funnel" for shot in self.shots], dtype=bool)
        tried = at_hub * np.where(inside, self.scored, 1.0)
        early = np.array([phase is not None and self.found.balls[shot.flights[0]].start < phase.stop for shot in self.shots], dtype=bool)
        count = Counter((goal.alliance, goal.source, goal.team) for goal in self.tally)
        auto_count = Counter((goal.alliance, goal.source, goal.team) for goal in self.tally if goal.phase == "AUTO")
        owned = {alliance: self._owners(alliance) for alliance in ALLIANCES}
        rows = []
        for source, share, teams, sides in (("robot", self.shooters.chance, self.shooters.teams, self.shooters.sides),
                                            ("human", human, (None, None), ALLIANCES), ("unknown", unknown, (None, None), ALLIANCES)):
            for mine, team, alliance in zip(share.T, teams, sides):
                here, who = self.entering(alliance), (alliance, source, team)
                owners, theirs = owned[alliance]
                goals = theirs[:, owners.index((source, team))] * np.where(here, self.worth, 0.0)
                unclaimed = {one: worth.sum() for one, worth in self._unclaimed[alliance].items()} if source == "unknown" else {}
                more = sum(unclaimed.values())
                if team is None and mine.sum() + goals.sum() + more < 0.05:
                    continue
                rows.append({"team": team, "alliance": alliance, "source": source, "shots": float(mine @ tried),
                             "made": float(mine[at_hub & here] @ self.scored[at_hub & here]), "goals": float(goals.sum() + more),
                             "auto": float(goals[early].sum() + unclaimed.get(phase, 0.0)) if phase is not None else None,
                             "passes": float(mine[~at_hub].sum()),
                             "count": count[who], "auto_count": auto_count[who] if phase is not None else None})
        return rows

    def target(self, shot: int) -> str:
        """Whether a shot was aimed at the HUB ("hub") or was a pass ("pass"), taken from its volley.

        A shot outside any volley counts as "hub", because it was only kept for reaching the HUB.
        """
        return self.volleys[self.volley_of[shot]].target if shot in self.volley_of else "hub"

    def by_human(self, shot: int) -> bool:
        """Whether a human player threw this ball.

        A ball whose launch was not seen has no volley; it counts as thrown if that is more than half likely.
        """
        if shot in self.volley_of:
            return self.volleys[self.volley_of[shot]].human
        if self.shooters is not None:
            return bool(self.shooters.human[shot] > 0.5)
        return self.shots[shot].launch is not None and self.shots[shot].launch.human

    def shooter(self, volley: int) -> tuple[str | None, float]:
        """The most likely team for a volley, and how sure that is."""
        return (None, 0.0) if self.shooters is None else self.shooters.team(self.volleys[volley].shots)

    def shooter_of(self, shot: int) -> tuple[str | None, float]:
        """The most likely team for one shot, and how sure that is. A ball thrown by a human player has no team.

        Two robots sometimes share a volley, so every shot is looked at by itself.
        """
        return (None, 0.0) if self.shooters is None or self.by_human(shot) else self.shooters.team([shot])

    def summary(self) -> dict:
        views, calibration = {}, self.found.calibration.usual
        for view, report in calibration.reports.items():
            if not (periods := calibration.periods[view]):         # tags were only seen after the broadcast cut away
                continue
            camera = periods[0].camera
            views[view] = {"lens": report.lens.name if report.lens else None, "tag_residual_px": report.residual,
                           "tags": len(periods[0].corners), "periods": len(periods), "position_m": camera.center,
                           "focal_px": camera.f}
        return {
            "video": self.video, "seconds": self.seconds, "views": views, "warnings": self.warnings,
            "flights": len(self.found.balls),
            "multi_view_flights": sum(len(ball.views) > 1 for ball in self.found.balls),
            "goals": {alliance: self.goals(alliance) for alliance in ALLIANCES}, "coverage": self.coverage,
            "phases": self.phases, "teams": self.teams,
            "shots_at_hub": {alliance: sum(len(volley.shots) for volley in self.volleys
                                           if volley.alliance == alliance and volley.target == "hub") for alliance in ALLIANCES},
        }

    def tables(self) -> dict[str, bytes]:
        """result.json and the CSV tables, as file name -> contents."""
        ready = {
            "result.json": json.dumps(_plain(self._everything()), ensure_ascii=False, separators=(",", ":")),
            "shots.csv": _table(self._shot_rows()),
            "volleys.csv": _table(self._volley_rows()),
            "phases.csv": _table(self._phase_rows()),
            "teams.csv": _table(self.team_rows()),
            "robots.csv": _table(self._robot_rows()),
        }
        # Excel needs a BOM to recognize UTF-8.
        return {name: text.encode("utf-8-sig" if name.endswith(".csv") else "utf-8") for name, text in ready.items()}

    def _everything(self) -> dict:
        numbers = {shot: k for k, shot in enumerate(self.kept)}
        return {
            **self.summary(),
            "shots": [self._shot(i) for i in self.kept],
            "volleys": [{"alliance": volley.alliance, "target": volley.target, "human": volley.human,
                         "team": team, "team_chance": sure, "shots": [numbers[i] for i in volley.shots], "path": volley.path}
                        for volley, (team, sure) in zip(self.volleys, map(self.shooter, range(len(self.volleys))))],
        }

    def _shot(self, i: int) -> dict:
        shot = self.shots[i]
        first, last = self.found.balls[shot.flights[0]], self.found.balls[shot.flights[-1]]
        team, sure = self.shooter_of(i)
        one = {"volley": self.volley_of.get(i), "team": team, "team_chance": sure, "goal": self.scored[i],
               "views": [view for view in VIEWS if view in first.views], "seen": [first.start, last.end], "launch": None, "arrival": None}
        if (launch := shot.launch) is not None:
            one["launch"] = {"time": launch.time, "place": launch.place, "velocity": launch.velocity, "speed": launch.speed,
                             "elevation": launch.elevation, "distance": launch.distance, "alliance": launch.alliance,
                             "observed": launch.seen, "human": self.by_human(i)}
        if (arrival := self.hit(i)) is not None:
            one["arrival"] = {"time": arrival.time, "alliance": arrival.alliance, "surface": arrival.surface,
                              "place": arrival.place, "margin": arrival.margin, "angle": arrival.angle, "sigma": arrival.sigma}
        return one

    def _phase_rows(self) -> Iterable[dict]:
        for phase in self.phases:
            row = {"period": phase["name"], "start (s)": round(phase["start"], 1), "end (s)": round(phase["stop"], 1)}
            for alliance, name in _ALLIANCE.items():
                row[f"{name} scored"] = phase["count"].get(alliance)
                for part, title in (("goals", "scored (expected)"), ("entered", "counted going in"), ("left", "counted coming out")):
                    row[f"{name} {title}"] = round(phase[part][alliance], 1) if alliance in phase[part] else None
                row[f"{name} official"] = phase["official"].get(alliance)
            notes = []
            if phase["unfinished"]:
                notes.append("the official number is from when the timer ran out; balls that come out in the next 3 seconds are added on the FIRST website")
            if phase["skipped"]:
                notes.append(f"about {phase['skipped']:.0f} seconds are missing from the video, so this is an undercount")
            row["note"] = "; ".join(notes) or None
            yield row

    def team_rows(self) -> Iterable[dict]:
        """Rows of teams.csv, one per team."""
        for row in self.teams:
            yield {
                "team": row["team"] or _SOURCE[row["source"]], "alliance": _ALLIANCE[row["alliance"]], "scored": row["count"], "scored in AUTO": row["auto_count"],
                "shots": round(row["shots"]), "accuracy (%)": round(100 * row["made"] / row["shots"]) if row["shots"] > 0.5 else None,
                "passes": round(row["passes"]), "scored (expected)": round(row["goals"], 1),
            }

    def _robot_rows(self) -> Iterable[dict]:
        """Where each robot was at regular intervals. A team that was never seen has no rows."""
        if self.robots is None:
            return
        where = self.robots
        for k, time in enumerate(where.time):
            for team, (name, side) in enumerate(zip(self.shooters.teams, self.shooters.sides)):
                if np.isfinite(where.place[team, k, 0]):
                    yield {
                        "time (s)": round(float(time), 1), "team": name, "alliance": _ALLIANCE[side],
                        "x (m)": round(float(where.place[team, k, 0]), 2), "y (m)": round(float(where.place[team, k, 1]), 2),
                        "error (m)": round(float(where.sigma[team, k]), 2), "seen": "yes" if where.seen[team, k] else "",
                        "team confidence (%)": round(100 * float(where.sure[team, k])),
                    }

    def _shot_rows(self) -> Iterable[dict]:
        for number, i in enumerate(self.kept):
            shot, volley, (team, sure) = self.shots[i], self.volley_of.get(i), self.shooter_of(i)
            launch, arrival = shot.launch, self.hit(i)
            yield {
                "id": number, "alliance": _ALLIANCE[(arrival or launch).alliance],
                "team": team, "team confidence (%)": round(100 * sure) if team else None,
                "volley": "" if volley is None else volley,
                "type": _TARGET[self.target(i)],
                "human player": "yes" if self.by_human(i) else "",
                "launch time (s)": launch and round(launch.time, 2), "launch x (m)": launch and round(launch.place[0], 2),
                "launch y (m)": launch and round(launch.place[1], 2), "distance to HUB (m)": launch and round(launch.distance, 2),
                "launch speed (m/s)": launch and round(launch.speed, 2), "launch angle (deg)": launch and round(launch.elevation, 1),
                "launch seen": "yes" if launch and launch.seen else "",
                "arrival time (s)": arrival and round(arrival.time, 2), "landing toward wall (cm)": arrival and round(100 * arrival.place[0], 1),
                "landing sideways (cm)": arrival and round(100 * arrival.place[1], 1), "entry angle (deg)": arrival and round(arrival.angle, 1),
                "landing error (cm)": arrival and round(100 * arrival.sigma, 1), "chance it scored": round(float(self.scored[i]), 2),
                "views": len(self.found.balls[shot.flights[0]].views),
            }

    def _volley_rows(self) -> Iterable[dict]:
        for number, volley in enumerate(self.volleys):
            launches = [self.shots[i].launch for i in volley.shots]
            goals, seconds = sum(self.worth[i] for i in volley.shots), launches[-1].time - launches[0].time
            team, sure = self.shooter(number)
            yield {
                "volley": number, "alliance": _ALLIANCE[volley.alliance], "type": _TARGET[volley.target],
                "team": team, "team confidence (%)": round(100 * sure) if team else None,
                "human player": "yes" if volley.human else "", "start (s)": round(launches[0].time, 1), "end (s)": round(launches[-1].time, 1),
                "balls": len(launches), "balls per second": round((len(launches) - 1) / seconds, 1) if seconds > 0.5 else "",
                "scored (expected)": round(goals, 1) if volley.target == "hub" else "",
                "accuracy (%)": round(100 * np.mean(self.scored[list(volley.shots)])) if volley.target == "hub" else "",
                "mean distance (m)": round(float(np.mean([launch.distance for launch in launches])), 2),
                "start x (m)": round(volley.path[0, 0], 2), "start y (m)": round(volley.path[0, 1], 2),
                "end x (m)": round(volley.path[-1, 0], 2), "end y (m)": round(volley.path[-1, 1], 2),
            }


def _shared(alone: np.ndarray, left: np.ndarray, due: np.ndarray, entered: np.ndarray) -> np.ndarray:
    """How much each ball seen going in gets of the balls seen only at an exit.

    Balls due out at about that time get the most; if there are none nearby, all of them share it in proportion to
    entered. alone is the probability that each exit ball is of this kind, left is when it came out, due is when each
    ball seen going in should come out, and entered is the probability that it scored.
    """
    share = entered * (np.exp(-0.5 * ((left[:, None] - due) / _TOGETHER) ** 2) + _ANYWHERE)
    return alone @ (share / share.sum(axis=1, keepdims=True))


def _whole(goals: float) -> int:
    """Nearest integer, with halves rounded up."""
    return int(np.floor(goals + 0.5))


def _credit(when: np.ndarray, owed: np.ndarray) -> Iterator[tuple[float, int]]:
    """Turn one alliance's goals in one period into whole balls, see MatchResult.tally.

    Yields when each one went in and which owner gets it. when is the time each ball went into the HUB, and owed is how
    much of it each owner should get, with decimals.
    """
    order = np.argsort(when, kind="stable")
    when, owed = when[order], np.cumsum(owed[order], axis=0)
    total, given = owed.sum(axis=1), np.zeros(owed.shape[1])
    for k in range(_whole(total[-1]) if len(total) else 0):
        at = int(np.searchsorted(total, k + 0.5))             # the ball that brings the rounded total to k + 1
        who = int(np.argmax(owed[at] - given))
        given[who] += 1
        yield float(when[at]), who


def put(files: dict[Path, bytes], fixed: Collection[Path] = ()) -> list[str]:
    """Write several files without mixing old and new ones.

    Everything goes into temporary files first, which are renamed only when all of them are written, so the old files
    survive a failure halfway. If an old file can't be replaced because another program has it open (usually Excel), the
    new one gets another name, and the returned list tells the user. fixed are files that must keep their name because
    they are looked up by it later. If one of those can't be replaced, PermissionError is raised and nothing is changed.
    """
    drafts = {path: path.with_name(path.name + ".tmp") for path in files}
    try:
        for path, content in files.items():
            drafts[path].write_bytes(content)
        for path in fixed:
            # renaming it to itself shows whether it can be replaced
            if path.exists() and not _rename(path, path, _TRIES):
                raise PermissionError(f"{path.name} is open in another program")
        said = [put_in_place(drafts[path], path) for path in sorted(files, key=lambda path: path not in fixed)]
        return [note for note in said if note]
    finally:
        for draft in drafts.values():
            with suppress(OSError):
                draft.unlink(missing_ok=True)


def put_in_place(draft: Path, path: Path) -> str | None:
    """Replace path with draft, or save it under another name and return what to tell the user."""
    if _rename(draft, path, _TRIES):
        return None
    for number in range(2, 21):
        other = path.with_stem(f"{path.stem}_{number}")
        if _rename(draft, other):
            return f"{path.name} is open in another program, so this one was saved as {other.name}"
    raise PermissionError(f"can't write to {path.parent}")


def _rename(source: Path, target: Path, tries: int = 1) -> bool:
    """Rename a file, replacing the target. Returns whether it worked.

    Antivirus software scans files that were just written and blocks renaming, usually only for a moment, so it tries
    several times.
    """
    for left in reversed(range(tries)):
        try:
            os.replace(source, target)
            return True
        except PermissionError:
            if left:
                time.sleep(_PAUSE)
    return False


def _plain(value: object) -> object:
    """Convert to types JSON understands. Three decimals are enough: millimeters and milliseconds."""
    if isinstance(value, dict):
        return {key: _plain(each) for key, each in value.items()}
    if isinstance(value, np.ndarray):
        return _plain(value.tolist())
    if isinstance(value, (list, tuple)):
        return [_plain(each) for each in value]
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (float, np.floating)):
        return round(float(value), 3)
    return int(value) if isinstance(value, np.integer) else value


def _table(rows: Iterable[dict]) -> str:
    """CSV text with the column names in the first row. Empty if there are no rows."""
    rows = list(rows)
    if not rows:
        return ""
    text = io.StringIO(newline="")
    writer = csv.DictWriter(text, list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    return text.getvalue()
