# SPDX-License-Identifier: Apache-2.0
"""Raise unless the jaws stopped on something.

1 is open. On the plug's 16 mm housing a 2F-85 stops about 0.19 open, on the
5.5 mm cord about 0.06; shut on nothing it reads 0 -- the twin's jaws, and the
real run's too, which reads a close the Robotiq ended without its contact flag
as fully shut (``real.RealFacade``): the real hand's own stop on air, near 230
of 255 counts, is 0.1 open, above the cord's reading. ``least`` is 0.12 on the
plug and 0.03 on the cord (``workflow.json``).
"""

from typing import TypedDict

from gap import NodeContext


class Output(TypedDict):
    open_fraction: float


def run(ctx: NodeContext, least: float = 0.12) -> Output:
    reading = float(ctx.tool("robot.get_gripper")["position"])
    if reading < least:
        raise RuntimeError(f"the jaws closed on nothing ({reading:.2f} open)")
    return {"open_fraction": reading}
