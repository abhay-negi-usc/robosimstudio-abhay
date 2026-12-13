# SPDX-License-Identifier: Apache-2.0
"""What a world's plate is doing: seated on the bed, gripped, dropped, or faulted.

One transition function, written once as a Warp function so the entity's kernel and the CPU test run the
same code. The numbers it takes are placeholders until the real gripper is measured.
"""

from __future__ import annotations

import warp as wp

__all__ = ["DROPPED", "FAULT", "GRIPPED", "SEATED", "next_mode"]

SEATED = wp.constant(0)
"""Held on the bed by the seat spring; the finite elements idle."""
GRIPPED = wp.constant(1)
"""Pinched between two pads: the patch holds the finite elements, whose reaction loads the proxy body."""
DROPPED = wp.constant(2)
"""Let go while nothing held it to the bed. Terminal until a reset."""
FAULT = wp.constant(3)
"""The world's plate went non-finite: it puts nothing on the proxy body and its elements idle. Terminal until a reset."""


@wp.func
def next_mode(
    mode: int,
    pinch_run: int,
    free_run: int,
    pinched: int,
    attached: float,
    entry_steps: int,
    release_steps: int,
    min_attached: float,
):
    """The mode after one substep, and the two run counters.

    ``pinched`` is 1 when pads touch the plate from both faces. A pinch held for ``entry_steps`` substeps
    grips it. Once ``release_steps`` substeps pass with no pinch, a plate that still has ``min_attached`` of
    its area on the bed snaps back and is seated again; one that has none was carried, and falls.
    """
    if pinched == 1:
        pinch_run += 1
        free_run = 0
    else:
        pinch_run = 0
        free_run += 1
    if mode == SEATED and pinch_run >= entry_steps:
        mode = GRIPPED
    elif mode == GRIPPED and free_run >= release_steps:
        if attached > min_attached:
            mode = SEATED
        else:
            mode = DROPPED
    return mode, pinch_run, free_run
