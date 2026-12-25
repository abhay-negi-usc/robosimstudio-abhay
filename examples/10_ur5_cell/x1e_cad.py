# SPDX-License-Identifier: Apache-2.0
"""The X1E as the user's SolidWorks model has it (BambuSim.STEP, 2026-12-16): the plate scene's printer.

Every box is in the printer's frame (origin on the table at the case's bottom-front centre, +x out of the front, +y
to the right looking at the door, +z up) [m], read off the STEP with rays and plane cuts: x = SW z - 194.5 (the
frame's face), y = SW x, z = SW y + 14 (the feet). The model's walls are 2 mm sheets, and each box keeps the sheet's
inner face. The case, the door's glass and its handle live in :mod:`printer_door`, which the door sims and this plate
scene share; this module adds the bed, its stops and the plate.

The bed moves. :data:`BED_BOXES` and :data:`STOP_BOXES` are given from the magnetic pad's top, which :func:`bed`
puts at the height it is given. The STEP has the bed near its top, with the pad's top at :data:`PAD_TOP_Z_CAD`.
"""

from __future__ import annotations

import math

import printer_door

import robosimstudio as rss

Box = printer_door.Box

PAD_TOP_Z_CAD = 0.2798
"""The magnetic pad's top over the table in the STEP [m], 29 mm under the toolhead: the bed as modelled, not where
the robot takes the plate off."""

BED_BOXES: dict[str, Box] = {
    "bed": ((-0.295, -0.130, -0.017), (-0.035, 0.130, -0.002)),
    "bed_arm_hinge_side": ((-0.0875, -0.1814, -0.027), (-0.045, -0.130, -0.002)),
    "bed_arm_handle_side": ((-0.0875, 0.130, -0.027), (-0.045, 0.1814, -0.002)),
    "bed_arm_back": ((-0.355, -0.015, -0.027), (-0.295, 0.015, -0.011)),
    "bed_pad": ((-0.294, -0.129, -0.002), (-0.036, 0.129, 0.0)),
}
"""The heated bed, its arms round the lead screws, and the magnetic pad, z from the pad's top. The plate rests on the
pad through its own magnet model, so these build before the plate and do not touch it."""

STOP_BOXES: dict[str, Box] = {
    "bed_post_hinge_side": ((-0.298, -0.123, -0.007), (-0.295, -0.108, 0.001)),
    "bed_post_handle_side": ((-0.298, 0.108, -0.007), (-0.295, 0.123, 0.001)),
    "bed_guide_hinge_side": ((-0.286, -0.138, -0.007), (-0.261, -0.130, 0.001)),
    "bed_guide_handle_side": ((-0.286, 0.130, -0.007), (-0.261, 0.138, 0.001)),
}
"""The positioning posts behind the plate's rear edge and the guides beside its rear corners, z from the pad's top.
Each stands 1 mm over the pad. These build after the plate so the plate hits them."""

BED_FRONT_X = -0.035
"""The bed's front face [m]. The pad's front edge is 1 mm behind it."""

PLATE_WIDTH = 0.258
PLATE_THICKNESS = 0.0007
PLATE_COATING = 0.0002
"""The STEP's plate [m]: 0.7 mm in all, which includes the PEI coating (0.2 mm, the user's). The steel under it is
0.5 mm, and it bends like a 0.5 mm plate."""

PLATE_LIP_FRONT_X = -0.0266
PLATE_LIP_Y = (-0.055, 0.129)
"""The lip on the plate's front edge: its front edge and its span across the bed [m]. It is the only part of the
plate that stands out past the bed's front face, by 8.4 mm."""

PLATE_FRONT_X, PLATE_REAR_X = -0.0372, -0.2928
"""The plate's main front and rear edges [m]."""

PLATE_TAB_REAR_X = -0.304
PLATE_TAB_Y = (-0.026, 0.026)
"""The tab on the plate's rear edge: its rear edge and its span across the bed [m], 52 mm wide."""

PLATE_OUTLINE: tuple[tuple[float, float, float, float], ...] = (
    (PLATE_REAR_X, PLATE_FRONT_X, -0.5 * PLATE_WIDTH, 0.5 * PLATE_WIDTH),
    (PLATE_FRONT_X, PLATE_LIP_FRONT_X, *PLATE_LIP_Y),
    (PLATE_TAB_REAR_X, PLATE_REAR_X, *PLATE_TAB_Y),
)
"""The plate's outline as rectangles ``(x0, x1, y0, y1)`` in the printer's frame [m]: the main body, the front lip
and the rear tab. They touch and do not overlap."""


def _slabs(boxes: dict[str, Box], pad_top_z: float) -> list[rss.StaticSpec]:
    from cell import base_to_work

    yaw = printer_door.placement()[1]
    quat = (0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2))
    out = []
    for name, (lo, hi) in boxes.items():
        mid = [(a + b) / 2 for a, b in zip(lo, hi, strict=True)]
        mid[2] += pad_top_z
        at = base_to_work(printer_door.printer_point_in_base(mid))
        half = tuple((b - a) / 2 for a, b in zip(lo, hi, strict=True))
        out.append(rss.slab(name=name, half=half, at=(*(float(v) for v in at), *quat)))
    return out


def bed(pad_top_z: float) -> list[rss.StaticSpec]:
    """The bed and its pad with the pad's top ``pad_top_z`` over the table [m]: build these before the plate."""
    return _slabs(BED_BOXES, pad_top_z)


def stops(pad_top_z: float) -> list[rss.StaticSpec]:
    """The positioning posts and guides at the same bed height: build these after the plate."""
    return _slabs(STOP_BOXES, pad_top_z)
