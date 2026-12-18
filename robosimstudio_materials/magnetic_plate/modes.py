# SPDX-License-Identifier: Apache-2.0
"""What a world's plate is doing: seated on the bed, gripped, carried, let go while peeled, dropped, or faulted.

One transition function, written once as a Warp function so the entity's kernel and the CPU test run the
same code. The numbers it takes are placeholders until the real gripper is measured.
"""

from __future__ import annotations

import warp as wp

__all__ = ["CARRIED", "DROPPED", "FAULT", "GRIPPED", "RELEASED", "SEATED", "next_mode"]

SEATED = wp.constant(0)
"""Held on the bed by the seat spring; the finite elements idle and flat."""
GRIPPED = wp.constant(1)
"""Welded to a finger: the patch holds the finite elements, whose reaction loads the proxy body."""
DROPPED = wp.constant(2)
"""Let go while nothing held it to the bed. Terminal until a reset."""
FAULT = wp.constant(3)
"""The world's plate went non-finite: it puts nothing on the proxy body and its elements idle. Terminal until a reset."""
CARRIED = wp.constant(4)
"""Welded to a finger with nothing left on the bed, or bent past what the elements describe: a rigid body of the
sheet's own mass, its elements idle. Terminal until the pinch is lost or a reset."""
RELEASED = wp.constant(5)
"""Let go while still on the bed: the elements step on in a frame that stands still, the proxy body on its seat, and
the fingers touch the sheet in its own shape. Seated again once every node is back on the bed; a pinch grips it
again."""


@wp.func
def next_mode(
    mode: int,
    pinch_run: int,
    free_run: int,
    bare_run: int,
    flat_run: int,
    pinched: int,
    touching: int,
    attached: float,
    flat: int,
    entry_steps: int,
    release_steps: int,
    carry_steps: int,
    min_attached: float,
):
    """The mode after one substep, and the four run counters.

    ``pinched`` is 1 while the pads hold the plate with at least the grip threshold, and ``touching`` while the pad
    the weld is not on still touches it (a released plate: while a pad under the sheet holds it up). A pinch held for
    ``entry_steps`` substeps grips a seated or a released plate. Once ``release_steps`` substeps pass with no pinch, a
    gripped plate that still has ``min_attached`` of its area on the bed is released as soon as that pad is off it
    (the sheet, let go, starts clear of the pad it does not rest on, and a pinch just taken over from the sheet has
    those substeps and more to build); any other falls. A gripped plate with none of its area on the bed for
    ``carry_steps`` substeps is carried, and a released one falls unless a pad holds it up (jaws closing on a lip
    they have lifted clear grip it there). A released plate ``flat`` (every node on the bed) for ``release_steps``
    substeps is seated.

    A grip is a closing. The sheet let go springs back to its own shape, which can press the pad that is opening
    before that pad has gone far enough; until the pinch has let go once, a released plate's ``pinch_run`` stays
    below zero and no pinch grips it again.
    """
    if pinched == 1:
        if pinch_run >= 0:
            pinch_run += 1
        free_run = 0
    else:
        pinch_run = 0
        free_run += 1
    if attached > 0.0:
        bare_run = 0
    else:
        bare_run += 1
    if flat == 1:
        flat_run += 1
    else:
        flat_run = 0
    if (mode == SEATED or mode == RELEASED) and pinch_run >= entry_steps:
        mode = GRIPPED
        bare_run = 0
    elif (mode == GRIPPED or mode == CARRIED) and free_run >= release_steps:
        if mode == GRIPPED and attached > min_attached:
            if touching == 0:
                mode = RELEASED
                flat_run = 0
                pinch_run = -1
        else:
            mode = DROPPED
    elif mode == GRIPPED and bare_run >= carry_steps:
        mode = CARRIED
    elif mode == RELEASED and flat_run >= release_steps:
        mode = SEATED
    elif mode == RELEASED and bare_run >= carry_steps and touching == 0:
        mode = DROPPED
    return mode, pinch_run, free_run, bare_run, flat_run
