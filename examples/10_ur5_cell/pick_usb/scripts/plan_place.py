# SPDX-License-Identifier: Apache-2.0
"""Hand poses over and onto the place spot, keeping the hand's rotation.

The hand is at the pick's ``above`` pose, ``clearance`` over where it gripped,
so the set-down height is read off it: back down to the height it gripped at,
``gap`` higher, and let go there. ``x`` and ``y`` are where the plug's centre
is to go, in the work-surface frame (the world's in x and y); the hand goes
there less ``offset``, the plug's centre from the grip as the pick measured it
-- zero when the plug itself is held.
"""

from typing import TypedDict

from gap import NodeContext


class Output(TypedDict):
    over: dict
    drop: dict


def run(
    ctx: NodeContext,
    hand: dict,
    offset: dict | None = None,
    x: float = 0.04,
    y: float = 0.09,
    clearance: float = 0.12,
    gap: float = 0.003,
) -> Output:
    h = hand["position"]
    dx, dy = (float(offset["x"]), float(offset["y"])) if offset else (0.0, 0.0)
    at = lambda z: {"position": {"x": x - dx, "y": y - dy, "z": z}, "rotation": hand["rotation"]}  # noqa: E731
    return {"over": at(h["z"]), "drop": at(h["z"] - clearance + gap)}
