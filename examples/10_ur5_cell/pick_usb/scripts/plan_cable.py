# SPDX-License-Identifier: Apache-2.0
"""Hand poses over and at the cord, ``along`` behind the plug's housing.

The point is ``along`` down the cord the locator followed out of the plug's
back, and the jaws close across the cord there: at right angles to its run, or
up to ``skew`` off it, whichever asks the wrist to turn least from where it is
(a 5.5 mm cord is closed on cleanly 25 degrees off square, and squared, a plug
lying at 60 degrees asked this cell's wrist 3 for -83, past the -81 its cables
allow). Close to the plug, the cord's course is the plug's:
the place step sets the plug down by the ``offset`` from this point to the
plug's centre, measured here.

The cord is 5.5 mm across and lies on the table, so, as for the plug, the hand
is set by the table: the tool centre goes ``above_table`` over it. ``lift`` is
low on purpose: the plug is dragged along rather than swung, so it keeps its
offset from the hand.
"""

import math
from typing import TypedDict

import numpy as np
from gap import NodeContext


class Output(TypedDict):
    above: dict
    grasp: dict
    offset: dict
    heading_deg: float
    turn_deg: float


def _angle(a: dict, b: dict) -> float:
    """The angle between two rotations [deg]."""
    dot = abs(sum(float(a[k]) * float(b[k]) for k in "wxyz"))
    return math.degrees(2.0 * math.acos(min(1.0, dot)))


def run(
    ctx: NodeContext,
    plug: dict,
    cord: list,
    table_z: float,
    along: float = 0.045,
    above_table: float = 0.017,
    lift: float = 0.05,
    skew: float = 25.0,
) -> Output:
    path = np.asarray(cord, dtype=np.float64)
    if len(path) < 2:
        raise RuntimeError("the cord could not be followed out of the plug's back")
    steps = np.linalg.norm(np.diff(path, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(steps)])
    if s[-1] < along:
        raise RuntimeError(f"the cord was followed only {s[-1] * 1000:.0f} mm out of the plug, not {along * 1000:.0f}")
    at = np.array([np.interp(along, s, path[:, 0]), np.interp(along, s, path[:, 1])])
    k = int(np.searchsorted(s, along))
    lo, hi = max(k - 2, 0), min(k + 2, len(path) - 1)
    run_deg = math.degrees(math.atan2(path[hi, 1] - path[lo, 1], path[hi, 0] - path[lo, 0]))
    now = ctx.tool("robot.get_ee_pose")["pose"]["rotation"]
    options = []
    for heading in [run_deg + side + off for side in (90.0, -90.0) for off in np.arange(-skew, skew + 0.1, 5.0)]:
        rotation = ctx.tool("robot.grasp_frame", close_heading_deg=heading)["rotation"]
        options.append((_angle(rotation, now), heading, rotation))
    turn, heading, rotation = min(options, key=lambda o: o[0])
    p = plug["position"]
    pose = lambda z: {"position": {"x": float(at[0]), "y": float(at[1]), "z": z}, "rotation": rotation}  # noqa: E731
    return {
        "above": pose(table_z + above_table + lift),
        "grasp": pose(table_z + above_table),
        "offset": {"x": float(p["x"] - at[0]), "y": float(p["y"] - at[1]), "z": 0.0},
        "heading_deg": heading,
        "turn_deg": turn,
    }
