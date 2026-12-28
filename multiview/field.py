"""The 2026 REBUILT field.

Field coordinates are in meters: origin on the floor at the center of the field, x along the long side (red at -x, blue
at +x), z up. The dimensions come from sections 5.4 and 5.10.1 of the game manual and the official field drawing
GE-26300, and the AprilTag positions from WPILib.
"""
import json
from functools import lru_cache
from pathlib import Path

import numpy as np

INCH = 0.0254

BALL_RADIUS = 5.91 * INCH / 2
BALL_MASS = 0.215                      # middle of the official range, 0.203-0.227 kg

FIELD_LENGTH = 16.541
FIELD_WIDTH = 8.069
HALF_LENGTH = FIELD_LENGTH / 2
HALF_WIDTH = FIELD_WIDTH / 2

TAG_SIZE = 6.5 * INCH                  # outer side of the black square

HUB_X = 3.645
HUB_HALF_WIDTH = 47.0 * INCH / 2
HUB_OPENING_HEIGHT = 72.0 * INCH
HUB_OPENING_WIDTH = 41.7 * INCH        # flat to flat across the hexagon
HUB_TOUCH_HEIGHT = HUB_OPENING_HEIGHT + BALL_RADIUS        # height of a ball's center when it touches the opening

# On the side facing the center of the field, the HUB has a net that opens upward and stops balls that fly too
# far. Most balls that hit it slide down outside the funnel, see events._NET_HOLDS. Distances are from the HUB
# center and heights from the floor, measured on sheet 4 of drawing GE-26300.
NET_BOTTOM, NET_TOP = 65.0 * INCH, 120.36 * INCH
_NET_BACK = (-26.7 * INCH, -33.76 * INCH)                  # how far behind the HUB the bottom and top edges are
_NET_HALF_WIDTH = (21.1 * INCH, 27.6 * INCH)

# Balls that drop into the HUB come out on the side facing the center of the field. There are four exit lanes
# next to each other, each with a sensor that counts the balls. Heights are measured on sheet 4 of drawing
# GE-26300; the spacing and width of the lanes are given on GE-26402-01.
EXIT_BOTTOM, EXIT_TOP = 30.13 * INCH, 38.9 * INCH
EXIT_PITCH, EXIT_WIDTH = 10.531 * INCH, 8.531 * INCH

# A TRENCH is a bar from the guardrail toward the HUB that robots drive under. A panel with AprilTags stands on
# top of the bar (manual 5.6 and 5.11).
TRENCH_WIDTH, TRENCH_HEIGHT = 65.65 * INCH, 40.25 * INCH
_TRENCH_CLEAR, _TRENCH_PANEL = 22.25 * INCH, 10.5 * INCH    # height under the bar, side of the tag panel
_TRENCH_PANEL_Y, _TRENCH_HALF_DEEP = 3.39, 0.1              # y of the panel, and about half the thickness of the bar

# A robot may only shoot at its HUB while its bumpers are at least partly inside its own ALLIANCE ZONE (manual
# G407). A ball launched from anywhere else is a pass back to its own side. The zone starts 4.24 m from the
# center line. A robot is about 0.9 m long with bumpers and its position is not exact, so from 3.05 to 3.8 m it
# could be either.
ZONE_OUTSIDE, ZONE_INSIDE = 3.05, 3.8

# Sizes of the other areas (manual 5.2 to 5.9), used to draw the field.
_ZONE_DEEP = 158.6 * INCH
_BUMP_WIDTH, _BUMP_DEEP = 73.0 * INCH, 44.4 * INCH          # one on each side of the HUB, then the TRENCH
_TRENCH_DEEP = 47.0 * INCH
_TOWER_WIDTH, _TOWER_DEEP, _TOWER_Y = 49.25 * INCH, 45.0 * INCH, 0.289          # Y: its middle, + toward the OUTPOST
_DEPOT_WIDTH, _DEPOT_DEEP, _DEPOT_Y = 42.0 * INCH, 27.0 * INCH, -75.93 * INCH
# the human player's opening in the wall; its depth is only for drawing
_OUTPOST_WIDTH, _OUTPOST_DEEP, _OUTPOST_Y = 31.8 * INCH, 0.12, 3.369

ALLIANCES = ("red", "blue")

_TAG_FILE = Path(__file__).parent / "data" / "rebuilt2026_welded.json"
_HUB_SIGN = {"red": -1.0, "blue": 1.0}
# The opening has corners toward +/-x, so its six edges have normals at 30, 90, 150, ... deg.
_EDGE_ANGLES = np.radians(30 + 60 * np.arange(6))
_EDGE_NORMALS = np.stack([np.cos(_EDGE_ANGLES), np.sin(_EDGE_ANGLES)], axis=1)


def _quaternion_to_matrix(w: float, x: float, y: float, z: float) -> np.ndarray:
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


@lru_cache(maxsize=1)
def _tags() -> dict[int, np.ndarray]:
    h = TAG_SIZE / 2
    # The tag's own coordinates: x out of the tag, y to the right seen from the front, z up.
    local = np.array([[0, -h, h], [0, h, h], [0, h, -h], [0, -h, -h]])
    layout = json.loads(_TAG_FILE.read_text(encoding="utf-8"))
    tags = {}
    for tag in layout["field-tags"]:
        position = tag["pose"]["translation"]
        q = tag["pose"]["rotation"]["quaternion"]
        rotation = _quaternion_to_matrix(q["W"], q["X"], q["Y"], q["Z"])
        corners = np.array([position["x"], position["y"], position["z"]]) + local @ rotation.T
        corners.setflags(write=False)
        tags[int(tag["ID"])] = corners
    return tags


def load_tags() -> dict[int, np.ndarray]:
    """The corners (4, 3) of each tag: top left, top right, bottom right, bottom left, seen from the front."""
    return dict(_tags())


def behind_hub(eye: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Whether the body of a HUB is between eye and each of these points (..., 3)."""
    toward, hidden = points - eye, np.zeros(points.shape[:-1], dtype=bool)
    for middle in (HUB_X, -HUB_X):
        low = np.array([middle - HUB_HALF_WIDTH, -HUB_HALF_WIDTH, 0.0])
        high = np.array([middle + HUB_HALF_WIDTH, HUB_HALF_WIDTH, HUB_OPENING_HEIGHT])
        with np.errstate(divide="ignore", invalid="ignore"):
            one, other = (low - eye) / toward, (high - eye) / toward
        enters, leaves = np.minimum(one, other).max(axis=-1), np.maximum(one, other).min(axis=-1)
        hidden |= (enters < leaves) & (leaves > 0) & (enters < 0.985)        # points right on its front are not hidden
    return hidden


def above_hub(alliance: str) -> np.ndarray:
    """Points (n, 3) in the space above the HUB opening, which every ball that goes in passes through."""
    side, height = np.linspace(-0.35, 0.35, 5), HUB_OPENING_HEIGHT + np.linspace(0.05, 0.8, 6)
    return np.stack(np.meshgrid(side, side, height), axis=-1).reshape(-1, 3) + np.append(hub_center(alliance), 0.0)


def hub_center(alliance: str) -> np.ndarray:
    if alliance not in _HUB_SIGN:
        raise ValueError(f"unknown alliance: {alliance!r}; must be red or blue")
    return np.array([_HUB_SIGN[alliance] * HUB_X, 0.0])


def hub_hexagon(alliance: str) -> np.ndarray:
    """The six corners (6, 3) of the HUB opening, counterclockwise, starting with the one toward +x."""
    radius = HUB_OPENING_WIDTH / 2 / np.cos(np.pi / 6)
    angles = np.radians(60 * np.arange(6))
    x, y = hub_center(alliance)
    return np.stack([x + radius * np.cos(angles), y + radius * np.sin(angles),
                     np.full(6, HUB_OPENING_HEIGHT)], axis=1)


def hub_exits(alliance: str) -> np.ndarray:
    """The corners of the four exits (4, 4, 3)."""
    side, half = _HUB_SIGN[alliance], EXIT_WIDTH / 2
    middles = side * EXIT_PITCH * np.array([-1.5, -0.5, 0.5, 1.5])
    return np.array([[(side * (HUB_X - HUB_HALF_WIDTH), middle + y, z)
                      for y, z in ((-half, EXIT_BOTTOM), (half, EXIT_BOTTOM), (half, EXIT_TOP), (-half, EXIT_TOP))] for middle in middles])


def trenches() -> np.ndarray:
    """Outline points of the bar and the tag panel of all four TRENCHES (4, 12, 3)."""
    top = TRENCH_HEIGHT - _TRENCH_PANEL          # top of the bar, where the panel starts
    bar = [(x, y, z) for x in (-_TRENCH_HALF_DEEP, _TRENCH_HALF_DEEP) for y in (HALF_WIDTH - TRENCH_WIDTH, HALF_WIDTH)
           for z in (_TRENCH_CLEAR, top)]
    panel = [(0.0, _TRENCH_PANEL_Y + y, z) for y in (-_TRENCH_PANEL / 2, _TRENCH_PANEL / 2) for z in (top, TRENCH_HEIGHT)]
    one = np.array(bar + panel) + (HUB_X, 0.0, 0.0)
    return np.stack([one * (x, y, 1) for x in (-1, 1) for y in (-1, 1)])


def areas(alliance: str) -> list[tuple[str, np.ndarray]]:
    """The areas on one alliance's side: name, and rectangle seen from above (x0, y0, x1, y1)."""
    hub, bump = HUB_HALF_WIDTH, HUB_HALF_WIDTH + _BUMP_WIDTH

    def at_wall(name: str, deep: float, middle: float, wide: float) -> tuple[str, tuple[float, ...]]:
        return name, (HALF_LENGTH - deep, middle - wide / 2, HALF_LENGTH, middle + wide / 2)

    def beside(name: str, deep: float, low: float, high: float) -> list[tuple[str, tuple[float, ...]]]:
        return [(name, (HUB_X - deep / 2, y0, HUB_X + deep / 2, y1)) for y0, y1 in ((low, high), (-high, -low))]

    # Written for the side with its alliance wall at +x; the other side is the same turned by 180 deg.
    boxes = [at_wall("ZONE", _ZONE_DEEP, 0.0, FIELD_WIDTH), ("HUB", (HUB_X - hub, -hub, HUB_X + hub, hub)),
             *beside("BUMP", _BUMP_DEEP, hub, bump), *beside("TRENCH", _TRENCH_DEEP, bump, HALF_WIDTH),
             at_wall("TOWER", _TOWER_DEEP, _TOWER_Y, _TOWER_WIDTH), at_wall("DEPOT", _DEPOT_DEEP, _DEPOT_Y, _DEPOT_WIDTH),
             at_wall("OUTPOST", _OUTPOST_DEEP, _OUTPOST_Y, _OUTPOST_WIDTH)]
    return [(name, np.array(box) if _HUB_SIGN[alliance] > 0 else -np.array(box)[[2, 3, 0, 1]]) for name, box in boxes]


def to_hub(points: np.ndarray, alliance: str) -> np.ndarray:
    """Convert to HUB coordinates, with the origin at the HUB center.

    The first axis points to that alliance's wall, the second is horizontal, and the third is still the height above the
    floor.
    """
    points = np.asarray(points, dtype=float)
    side = _HUB_SIGN[alliance]
    return np.stack([side * points[..., 0] - HUB_X, side * points[..., 1], points[..., 2]], axis=-1)


def from_hub(points: np.ndarray, alliance: str) -> np.ndarray:
    """The reverse of to_hub: from coordinates centered on the HUB back to field coordinates."""
    points = np.asarray(points, dtype=float)
    side = _HUB_SIGN[alliance]
    return np.stack([side * (points[..., 0] + HUB_X), side * points[..., 1], points[..., 2]], axis=-1)


def homeward(points: np.ndarray, alliance: str) -> np.ndarray:
    """Meters from the center line toward the alliance's own wall; negative in the opponents' half."""
    return _HUB_SIGN[alliance] * np.asarray(points, dtype=float)[..., 0]


def net_at(height: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """How far behind the HUB the net is at this height (negative), and its half width."""
    share = (np.asarray(height, dtype=float) - NET_BOTTOM) / (NET_TOP - NET_BOTTOM)
    return (_NET_BACK[0] + share * (_NET_BACK[1] - _NET_BACK[0]),
            _NET_HALF_WIDTH[0] + share * (_NET_HALF_WIDTH[1] - _NET_HALF_WIDTH[0]))


def net_side(height: np.ndarray) -> np.ndarray:
    """How far behind the HUB the side nets start at this height.

    The posts on both sides lean back and up from the middle of the HUB.
    """
    foot = 49.75 * INCH
    return _NET_BACK[1] * (np.asarray(height, dtype=float) - foot) / (NET_TOP - foot)


def _to_edge(offset: np.ndarray) -> np.ndarray:
    """Distance to the edge of the hexagonal opening, positive inside; offset is measured from the HUB center."""
    return HUB_OPENING_WIDTH / 2 - (offset @ _EDGE_NORMALS.T).max(axis=-1)


def catch_margin(offset: np.ndarray) -> np.ndarray:
    """Distance of a ball's center from the edge of the opening at the moment its bottom touches the opening.

    offset is in HUB coordinates. Positive is inside: the ball falls into the funnel. A ball flying forward bounces back
    off the front edge but is stopped by the back edge and drops in, so the place where it comes down to the height of
    the opening is not the one that counts. Checked against the exits with 19,000 accurately located balls from 195
    matches, this moment puts the boundary at 0 for the front, side and back edges. Of the balls landing between the
    back edge and the net, almost none came out of an exit.
    """
    return _to_edge(np.asarray(offset, dtype=float)[..., :2])


def opening_margin(xy: np.ndarray, alliance: str) -> np.ndarray:
    """Distance from these positions to the edge of the opening (m), positive inside and negative outside."""
    return _to_edge(np.asarray(xy, dtype=float)[..., :2] - hub_center(alliance))
