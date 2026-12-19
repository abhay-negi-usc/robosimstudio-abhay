# SPDX-License-Identifier: Apache-2.0
"""Hand poses over and at the plug's housing, the jaws closing across its width.

The jaws must close across the housing's 16 mm, so they close at right angles
to its long axis; the 2F-85's jaws repeat every 180 degrees, so two headings
make the same grasp, and this takes the one whose hand rotation is nearest the
hand's now (the cube's rule: it is what keeps wrist 3 inside its cables).

The housing is 8 mm thick, far less than a pad is tall, so the hand is set by
the table rather than by the housing: the tool centre goes ``above_table`` over
it. The pads ride down their four-bar as they close; at 17 mm the twin's reach
the table (lowest corner -0.06 mm, measured through a run), and the real
2F-85's pinch point is 3.5 mm nearer the flange than the twin's (233.9 against
237.4 mm), so the real pads stop about 3.4 mm over the bench and close on the
housing's upper 4.6 mm. Higher would leave the real jaws a sliver of an 8 mm part.
"""

import math
from typing import TypedDict

from gap import NodeContext


class Output(TypedDict):
    above: dict
    grasp: dict
    heading_deg: float
    turn_deg: float


def _angle(a: dict, b: dict) -> float:
    """The angle between two rotations [deg]."""
    dot = abs(sum(float(a[k]) * float(b[k]) for k in "wxyz"))
    return math.degrees(2.0 * math.acos(min(1.0, dot)))


def run(
    ctx: NodeContext, plug: dict, axis_deg: float, table_z: float, above_table: float = 0.017, clearance: float = 0.12
) -> Output:
    p = plug["position"]
    now = ctx.tool("robot.get_ee_pose")["pose"]["rotation"]
    options = []
    for heading in (axis_deg + 90.0, axis_deg - 90.0):
        rotation = ctx.tool("robot.grasp_frame", close_heading_deg=heading)["rotation"]
        options.append((_angle(rotation, now), heading, rotation))
    turn, heading, rotation = min(options, key=lambda o: o[0])
    at = lambda z: {"position": {"x": p["x"], "y": p["y"], "z": z}, "rotation": rotation}  # noqa: E731
    return {
        "above": at(table_z + above_table + clearance),
        "grasp": at(table_z + above_table),
        "heading_deg": heading,
        "turn_deg": turn,
    }
