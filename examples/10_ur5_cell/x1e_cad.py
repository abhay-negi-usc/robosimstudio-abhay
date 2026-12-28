# SPDX-License-Identifier: Apache-2.0
"""The X1E as the user's SolidWorks model has it (BambuSim.STEP, 2026-12-16): the plate scene's printer.

Every box is in the printer's frame (origin on the table at the case's bottom-front centre, +x out of the front, +y
to the right looking at the door, +z up) [m], read off the STEP with rays and plane cuts: x = SW z - 194.5 (the
frame's face), y = SW x, z = SW y + 14 (the feet). The model's walls are 2 mm sheets, and each box keeps the sheet's
inner face. The door twin (:mod:`printer_door`) keeps its own measured printer, because its policies were trained on
it.

The bed moves. :data:`BED_BOXES` and :data:`STOP_BOXES` are given from the magnetic pad's top, which :func:`bed`
puts at the height it is given. The STEP has the bed near its top, with the pad's top at :data:`PAD_TOP_Z_CAD`.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import printer_door

import robosimstudio as rss
from robosimstudio.specs import JointSpec

HERE = Path(__file__).resolve().parent

Box = tuple[tuple[float, float, float], tuple[float, float, float]]

CASE_BOXES: dict[str, Box] = {
    "wall_hinge_side": ((-0.389, -0.1945, 0.0), (0.0, -0.1925, 0.456)),
    "wall_handle_side": ((-0.389, 0.1925, 0.0), (0.0, 0.1945, 0.456)),
    "back": ((-0.389, -0.1945, 0.0), (-0.387, 0.1945, 0.456)),
    "floor": ((-0.387, -0.1925, 0.009), (-0.008, 0.1925, 0.030)),
    "sill": ((-0.008, -0.1945, 0.0), (0.0, 0.1945, 0.042)),
    "post_hinge_side": ((-0.008, -0.1945, 0.042), (0.0, -0.161, 0.398)),
    "post_handle_side": ((-0.008, 0.1515, 0.042), (0.0, 0.1945, 0.398)),
    "top_bar": ((-0.050, -0.1945, 0.398), (0.0, 0.1945, 0.461)),
    "top_bar_lip": ((-0.050, -0.1925, 0.3885), (-0.008, 0.1925, 0.398)),
    "sill_rim": ((-0.008, -0.161, 0.042), (-0.004, 0.1515, 0.052)),
    "top_rim": ((-0.008, -0.161, 0.388), (-0.004, 0.1515, 0.398)),
    "lid": ((-0.386, -0.192, 0.456), (-0.050, 0.192, 0.461)),
    "fan": ((-0.3005, -0.1925, 0.060), (-0.073, -0.1495, 0.2899)),
    "rod_front_hinge_side": ((-0.059, -0.159, 0.026), (-0.051, -0.151, 0.310)),
    "rod_front_handle_side": ((-0.059, 0.151, 0.030), (-0.051, 0.159, 0.314)),
    "rod_back": ((-0.349, -0.004, 0.026), (-0.341, 0.004, 0.310)),
    "rail_hinge_side": ((-0.3625, -0.1825, 0.354), (-0.0225, -0.1705, 0.366)),
    "rail_handle_side": ((-0.3625, 0.1705, 0.354), (-0.0225, 0.1825, 0.366)),
    "carriage_hinge_side": ((-0.3168, -0.1833, 0.325), (-0.2468, -0.1533, 0.395)),
    "carriage_handle_side": ((-0.3168, 0.1533, 0.325), (-0.2468, 0.1833, 0.395)),
    "gantry_upper": ((-0.2858, -0.1783, 0.378), (-0.2778, 0.1717, 0.386)),
    "gantry_lower": ((-0.2858, -0.1783, 0.326), (-0.2778, 0.1717, 0.334)),
    "toolhead": ((-0.3168, -0.0179, 0.3096), (-0.2368, 0.0421, 0.4099)),
    "hinge_top": ((-0.009, -0.153, 0.389), (0.0109, -0.1188, 0.398)),
    "hinge_bottom": ((-0.009, -0.153, 0.042), (0.0109, -0.1188, 0.051)),
}
"""The case's collision boxes, which cover every part of the STEP's case within 2 mm except behind the inner back
panel at x = -0.31 (left out: the plate's rear stops at the posts in front of it) and the frame's returns beside the
opening. The opening's bottom edge is the rim's top, 52 mm over the table. The STEP's front shelf (a full-width slab 300-310 mm over the
table, 45-95 mm inside the opening, about 32 mm over the bed where the plate comes off) is left out: the real plate never
touched anything above it in the 12 demos (the user, 2026-12-17), where the sheet would have pressed into the slab. The AMS is the door twin's; the STEP has
none, and no nozzle."""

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
Each stands 1 mm over the pad, so the sheet touches them, where the bed's boxes under it are the plate's bed plane."""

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

HINGE = (0.0049, -0.1618)
"""The door's pin, x and y [m]: on the glass's back face at its hinge-side edge, so the open glass stays outside the
opening. The STEP's knuckle stands 29.7 mm further in, at (0.0047, -0.1321): a pin there swings the glass's last 29.7 mm
into the opening past 90 deg, through the space the real plate leaves by in the demos without touching anything. The pin
stands at the edge until the real hinge is measured."""

GLASS: Box = ((0.0049, -0.1618, 0.0425), (0.0082, 0.1562, 0.3975))
"""The door's glass shut [m]: 3.3 mm thick."""

HANDLE_AXIS = (0.0509, 0.1375)
HANDLE_R = 0.016
HANDLE_Z = (0.226, 0.264)
HANDLE_FOOT_Z = (0.210, 0.226)
"""The handle with the door shut [m]: a cylinder on a bearing (the STEP has a pin on its axis), on a foot that holds
it to the glass. The STEP models the door 24 deg open. These are its parts turned shut about the STEP's
knuckle (see :data:`HINGE`), about 2 mm good."""

STAGE_FORMAT = 1
"""Bumped whenever :func:`write_usd` writes something the dimensions above do not say."""


def _params() -> dict:
    keys = ("CASE_BOXES", "HINGE", "GLASS", "HANDLE_AXIS", "HANDLE_R", "HANDLE_Z", "HANDLE_FOOT_Z")
    door = ("DOOR_MASS", "OPEN_LIMIT_DEG", "HANDLE_MASS", "AMS", "CASE_COLOR", "GLASS_COLOR", "HANDLE_COLOR")
    return {k: globals()[k] for k in keys} | {k: getattr(printer_door, k) for k in door} | {"format": STAGE_FORMAT}


def write_usd(path: Path | None = None) -> Path:
    """Write the case and door's stage (once per set of dimensions) and return its path.

    It has the door twin's prims (``case``, ``door``, ``handle_body``, the ``door_hinge`` and ``handle_spin`` joints),
    so its entity (:class:`printer_door.MagnetPrinter`) builds it. The door's mass and the handle's bearing are the
    twin's; the magnet's lever is the twin's too, and it acts only within a few millimetres of shut.
    """
    from pxr import Gf, Usd, UsdGeom, UsdPhysics

    params = _params()
    digest = hashlib.sha1(json.dumps(params, sort_keys=True).encode()).hexdigest()[:10]
    path = path or HERE / "assets" / f"x1e_cad_{digest}.usda"
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    pd = printer_door
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    root = UsdGeom.Xform.Define(stage, "/RootNode").GetPrim()
    stage.SetDefaultPrim(root)
    looks = "/RootNode/Looks"
    case_m = pd._material(stage, f"{looks}/case", pd.CASE_COLOR, 0.55, 0.3)
    glass_m = pd._material(stage, f"{looks}/glass", pd.GLASS_COLOR, 0.08)
    handle_m = pd._material(stage, f"{looks}/handle", pd.HANDLE_COLOR, 0.7)
    ams_m = pd._material(stage, f"{looks}/ams", pd.AMS_COLOR, 0.5)

    c = "/RootNode/Geometry/case"
    case = UsdGeom.Xform.Define(stage, c)
    UsdPhysics.RigidBodyAPI.Apply(case.GetPrim())
    UsdPhysics.MassAPI.Apply(case.GetPrim()).CreateMassAttr(20.0)
    for name, (lo, hi) in CASE_BOXES.items():
        pd._box(stage, f"{c}/{name}", lo, hi, case_m)
    d, top = 0.389, CASE_BOXES["top_bar"][1][2]
    a = pd.AMS
    pd._box(stage, f"{c}/ams", (-(d + a[0]) / 2, -a[1] / 2, top), (-(d - a[0]) / 2, a[1] / 2, top + a[2]), ams_m)

    dpath = "/RootNode/Geometry/door"
    prim = UsdGeom.Xform.Define(stage, dpath).GetPrim()
    UsdPhysics.RigidBodyAPI.Apply(prim)
    mass = UsdPhysics.MassAPI.Apply(prim)
    mass.CreateMassAttr(pd.DOOR_MASS)
    (x0, y0, z0), (x1, y1, z1) = GLASS
    gx, gw, gh = x1 - x0, y1 - y0, z1 - z0
    mass.CreateCenterOfMassAttr(Gf.Vec3f((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2))
    m = pd.DOOR_MASS
    mass.CreateDiagonalInertiaAttr(
        Gf.Vec3f(m * (gw**2 + gh**2) / 12, m * (gh**2 + gx**2) / 12, m * (gw**2 + gx**2) / 12)
    )
    pd._box(stage, f"{dpath}/glass", GLASS[0], GLASS[1], glass_m)
    hx, hy = HANDLE_AXIS
    pd._box(
        stage,
        f"{dpath}/handle_foot",
        (x1, hy - HANDLE_R, HANDLE_FOOT_Z[0]),
        (hx + HANDLE_R, hy + HANDLE_R, HANDLE_FOOT_Z[1]),
        handle_m,
    )

    hpath = "/RootNode/Geometry/handle_body"
    hbody = UsdGeom.Xform.Define(stage, hpath).GetPrim()
    UsdPhysics.RigidBodyAPI.Apply(hbody)
    hmass = UsdPhysics.MassAPI.Apply(hbody)
    hmass.CreateMassAttr(pd.HANDLE_MASS)
    hh = HANDLE_Z[1] - HANDLE_Z[0]
    hc = Gf.Vec3f(hx, hy, (HANDLE_Z[0] + HANDLE_Z[1]) / 2)
    hmass.CreateCenterOfMassAttr(hc)
    i_side = pd.HANDLE_MASS * (3 * HANDLE_R**2 + hh**2) / 12
    hmass.CreateDiagonalInertiaAttr(Gf.Vec3f(i_side, i_side, pd.HANDLE_MASS * HANDLE_R**2 / 2))
    pd._cylinder(stage, f"{hpath}/handle", tuple(hc), HANDLE_R, hh, handle_m)
    spin = UsdPhysics.RevoluteJoint.Define(stage, "/RootNode/Joints/handle_spin")
    spin.CreateAxisAttr("Z")
    spin.CreateBody0Rel().SetTargets([dpath])
    spin.CreateBody1Rel().SetTargets([hpath])
    spin.CreateLocalPos0Attr(hc)
    spin.CreateLocalPos1Attr(hc)

    hinge = UsdPhysics.RevoluteJoint.Define(stage, "/RootNode/Joints/door_hinge")
    hinge.CreateAxisAttr("Z")
    hinge.CreateLowerLimitAttr(0.0)
    hinge.CreateUpperLimitAttr(pd.OPEN_LIMIT_DEG)
    hinge.CreateBody0Rel().SetTargets([c])
    hinge.CreateBody1Rel().SetTargets([dpath])
    anchor = Gf.Vec3f(HINGE[0], HINGE[1], (z0 + z1) / 2)
    hinge.CreateLocalPos0Attr(anchor)
    hinge.CreateLocalPos1Attr(anchor)
    # Half a turn about x in both frames points the joint's z down: opening is then positive, as on the door twin.
    hinge.CreateLocalRot0Attr(Gf.Quatf(0.0, 1.0, 0.0, 0.0))
    hinge.CreateLocalRot1Attr(Gf.Quatf(0.0, 1.0, 0.0, 0.0))
    stage.GetRootLayer().Save()
    return path


def printer(name: str = "printer", door_deg: float = 0.0) -> rss.ArticulatedSpec:
    """The case and door, standing where the door twin's printer stands, the door ``door_deg`` open."""
    from cell import base_to_work

    origin, yaw = printer_door.placement()
    at = base_to_work(origin)
    return rss.articulated(
        name=name,
        asset=str(write_usd()),
        at=(float(at[0]), float(at[1]), 0.0),
        quat=(0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2)),
        joints=(
            JointSpec(
                name="door_hinge",
                q=math.radians(door_deg),
                friction=printer_door.DOOR_FRICTION,
                damping=printer_door.DOOR_DAMPING,
            ),
            JointSpec(
                name="handle_spin",
                q=0.0,
                friction=0.0,
                damping=printer_door.HANDLE_SPIN_DAMPING,
                armature=printer_door.HANDLE_SPIN_ARMATURE,
            ),
        ),
        entity="x1e_printer",
    )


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
    """The positioning posts and guides at the same bed height."""
    return _slabs(STOP_BOXES, pad_top_z)
