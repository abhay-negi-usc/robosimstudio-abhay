# SPDX-License-Identifier: Apache-2.0
"""The X1E as the user's SolidWorks model has it (BambuSim.STEP, 2026-12-16): the plate scene's printer.

Every box is in the printer's frame (origin on the table at the case's bottom-front centre, +x out of the front, +y
to the right looking at the door, +z up) [m], read off the STEP with rays and plane cuts: x = SW z - 194.5 (the
frame's face), y = SW x, z = SW y + 14 (the feet). The model's walls are 2 mm sheets, and each box keeps the sheet's
inner face. The door twin (:mod:`printer_door`) keeps its own measured printer, because its policies were trained on
it.

The bed moves. :data:`BED_BOXES`, :data:`STOP_BOXES` and :data:`GUIDE_PIECES` are given from the magnetic pad's top,
which :func:`bed` and :func:`stops` put at the height they are given. The STEP has the bed near its top, with the pad's top
at :data:`PAD_TOP_Z_CAD`. Its bed is two bodies: the magnetic pad (a 258 mm square sheet, 2 mm thick, with 6 mm corner
radii, black in SolidWorks), and the rest, which is not magnetic, with the posts and guides that stop the plate.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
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
    "back_panel_hinge_side": ((-0.311, -0.1925, 0.030), (-0.309, -0.0161, 0.3061)),
    "back_panel_handle_side": ((-0.311, 0.0159, 0.030), (-0.309, 0.1925, 0.3061)),
    "back_panel_block": ((-0.309, -0.0867, 0.2319), (-0.299, -0.0484, 0.3119)),
    "floor": ((-0.387, -0.1925, 0.009), (-0.008, 0.1925, 0.030)),
    "sill": ((-0.008, -0.1945, 0.0), (0.0, 0.1945, 0.042)),
    "post_hinge_side": ((-0.008, -0.1945, 0.042), (0.0, -0.161, 0.398)),
    "post_handle_side": ((-0.008, 0.1515, 0.042), (-0.004, 0.1945, 0.398)),
    "post_handle_side_face": ((-0.004, 0.161, 0.042), (0.0, 0.1945, 0.398)),
    "top_bar": ((-0.050, -0.1945, 0.398), (0.0, 0.1945, 0.461)),
    "top_bar_lip_hinge_side": ((-0.050, -0.1925, 0.3885), (-0.008, -0.161, 0.398)),
    "top_bar_lip": ((-0.050, -0.143, 0.3885), (-0.008, 0.1925, 0.398)),
    "sill_rim": ((-0.008, -0.143, 0.042), (-0.004, 0.1515, 0.052)),
    "top_rim": ((-0.008, -0.143, 0.388), (-0.004, 0.1515, 0.398)),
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
    "toolhead": ((-0.3168, -0.1533, 0.3096), (-0.2368, -0.0933, 0.4099)),
}
"""The case's collision boxes, which cover every part of the STEP's case within 2 mm except behind the inner back panel
and the frame's returns beside the opening. The inner back panel's face is 309 mm in, 5 mm behind the plate's rear
tab, from the floor to 306 mm over the table, with a slot 32 mm wide in the middle for the bed's rear arm (the tab is
52 mm wide, so its corners meet the panel), and a block 10 mm proud of it on the hinge side, 6 mm behind the plate's
rear edge: what stops the plate sliding back once its rear rides over the posts (the user, 2026-12-21). The opening's
bottom edge is the rim's top, 52 mm over the table. The handle-side post has a rebate 4 mm deep from 151.5 mm across,
where the shut glass's edge sits, and the rims and the top bar's lip stop 18 mm short of the hinge-side post, where
the glass's hinge-side strip swings back into the opening. The STEP's front shelf (a full-width slab 300-310 mm over
the table, 45-95 mm inside the opening, about 32 mm over the bed where the plate comes off) is left out: the real
plate never touched anything above it in the 12 demos (the user, 2026-12-17), where the sheet would have pressed into
the slab. The AMS is the door twin's; the STEP has none, and no nozzle.

The toolhead is parked out of the way, at the gantry's hinge-side end against its carriage: the user's printer for the
demos is broken with its toolhead stuck in the print area (the STEP has it 12 mm to the handle side of the middle; the
user's photos put the nozzle some 50-70 mm to the handle side, 20-40 mm in front of the plate's rear edge, roughly), and
the printer the policy serves will park it out of the way (the user, 2026-12-21). A policy is tried once with the
toolhead at its real, measured place before it is deployed."""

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
pad through its own magnet model, so these build before the plate and do not touch it. The pad is the STEP's magnetic
body, square to its corners' 6 mm radii (7.7 mm^2 a corner), and the magnet's extent: the plate's
:func:`x1e_plate.magnet_rect`."""

STOP_BOXES: dict[str, Box] = {
    "bed_post_hinge_side": ((-0.298, -0.114, -0.002), (-0.295, -0.108, 0.0017)),
    "bed_post_handle_side": ((-0.298, 0.108, -0.002), (-0.295, 0.114, 0.0017)),
}
"""The two posts (tabs) behind the plate's rear edge, z from the pad's top: 3 mm deep and 6 mm wide, 1 mm behind the
pad's rear edge, standing from the bed's top (the pad's underside) to 1.7 mm over the pad, 1 mm over the 0.7 mm plate
(the user, from the real ones, 2026-12-21; the STEP has them 1 mm over the pad), so the sheet touches them, where the
bed's boxes under it are the plate's bed plane. The real plate, lifted at its front, hinges on them (the user); a rear
edge lifted past their top rides over them."""

GUIDE_PIECES: tuple[tuple[tuple[float, float], ...], ...] = (
    ((-0.286, 0.130), (-0.28284, 0.130), (-0.27820, 0.13069), (-0.27303, 0.13331), (-0.27303, 0.138), (-0.286, 0.138)),
    ((-0.27303, 0.13331), (-0.261, 0.136), (-0.261, 0.138), (-0.27303, 0.138)),
)
"""The side guide beside the plate's handle-side rear corner as two convex outlines ``(x, y)`` in the printer's frame
[m], standing as the posts do (the user: they are as tall); the hinge side's is its mirror in y. The STEP's guide is 25 mm long and 8 mm thick. Its
face toward the plate stands 1 mm off the plate's side for its rear 3.2 mm, then curves out on two 16 mm radii to 7 mm
off at its front, a lead-in. The first outline follows that face to within 0.3 mm. The second spans the outer curve's
hollow with one chord, as a convex piece must, up to 1.1 mm proud of it."""

BED_FRONT_X = -0.035
"""The bed's front face [m]. The pad's front edge is 1 mm behind it."""

PLATE_WIDTH = 0.258
PLATE_THICKNESS = 0.0007
PLATE_COATING = 0.0002
"""The STEP's plate [m]: 0.7 mm in all, which includes the PEI coating (0.2 mm, the user's). The steel under it is
0.5 mm, and it bends like a 0.5 mm plate."""

PLATE_LIP_FRONT_X = -0.026
PLATE_LIP_Y = (-0.051, 0.129)
"""The lip on the plate's front edge: its front edge and its span across the bed [m]. It is the only part of the
plate that stands out past the bed's front face, by 9 mm. Its hinge-side end is a 45 deg slope between 5 mm radii, from
58.1 mm off the centre at the main front edge to 43.9 mm at the lip's own; 51 mm is its mean."""

PLATE_FRONT_X, PLATE_REAR_X = -0.036, -0.294
"""The plate's main front and rear edges [m]: a 258 mm square, flush with the pad's edges."""

PLATE_TAB_REAR_X = -0.304
PLATE_TAB_Y = (-0.030, 0.030)
"""The tab on the plate's rear edge: its rear edge and its span across the bed [m]. It narrows from 74 mm at the main
rear edge to 46 mm at its own on 45 deg sides between 5 mm radii; 60 mm is its mean width. It stands past the pad and
over the posts' gap, between them."""

PLATE_OUTLINE: tuple[tuple[float, float, float, float], ...] = (
    (PLATE_REAR_X, PLATE_FRONT_X, -0.5 * PLATE_WIDTH, 0.5 * PLATE_WIDTH),
    (PLATE_FRONT_X, PLATE_LIP_FRONT_X, *PLATE_LIP_Y),
    (PLATE_TAB_REAR_X, PLATE_REAR_X, *PLATE_TAB_Y),
)
"""The plate's outline as rectangles ``(x0, x1, y0, y1)`` in the printer's frame [m]: the main body, the front lip
and the rear tab. They touch and do not overlap. The plate's own CAD (Bambu_PEI_Plate.STEP, the user's, 2026-12-21) has
this outline with 5 mm corner radii and three cutouts the twin leaves out: a 44 x 2 mm slot across the tab's base just
behind the main rear edge (the user: it has almost no effect on the plate), and two holes of about 12 x 7 mm in the
lip's handle-side end, at y 95-108 and 108-120 mm, together under a gram of the plate's 271 g."""

HINGE = (-0.0050, -0.1555)
"""The door's pin, x and y [m]: the 3 mm holes in the top bar and the sill that the door's two hinge brackets pin into
(the user's updated STEP, 2026-12-22, from their measurements). Each bracket is an L of 1 mm sheet on the glass's back
face whose 90 deg bend runs over the glass's top (bottom) edge to the pin. The pin stands 5 mm behind the frame's face,
1.3 mm behind the glass's back face, 3 mm in from its hinge-side edge and 5.5 mm in from the opening's. With the door
at 90 deg the glass's outer face stands 1.0 mm in from the frame's inside edge, as the user measured. Through the swing
the glass clears the frame by 0.1 mm at 60 deg, 0.5 mm at 95 deg and 0.05 mm at 100 deg, where it meets the frame's
front corner. The brackets are not modelled: they sit behind the glass in the hinge-side corners, where neither the arm
nor the plate goes, and in the STEP their leaves stand 0.7 mm into the rims."""

GLASS: Box = ((-0.0037, -0.1585, 0.0425), (-0.0005, 0.1595, 0.3975))
"""The door's glass shut [m]: 3.2 mm thick and 318 mm wide, set into the frame, its front face 0.5 mm behind the
frame's face, its hinge-side edge 2.5 mm in from the opening's and its other edge in the handle-side post's rebate (the
user's STEP, 2026-12-22, which models the door 17.9 deg open, turned shut about :data:`HINGE`)."""

HANDLE_AXIS = (0.0425, 0.1407)
HANDLE_R = 0.016
HANDLE_Z = (0.2445, 0.279)
HANDLE_FOOT_Z = (0.225, 0.2445)
"""The handle with the door shut [m]: a cylinder on a bearing (the STEP has a pin on its axis), on a foot that holds
it to the glass, turned shut with the glass. Its x and y are the STEP's; its heights are the STEP's raised 15 mm, as
the user measured on the real handle (2026-12-22), which puts its top 236.5 mm over the glass's bottom edge where the
fingertip touches of six printer-pose fits read 235.6 to 239.5."""

STAGE_FORMAT = 1
"""Bumped whenever :func:`write_usd` writes something the dimensions above do not say."""


def _params(open_limit_deg: float | None = None) -> dict:
    keys = ("CASE_BOXES", "HINGE", "GLASS", "HANDLE_AXIS", "HANDLE_R", "HANDLE_Z", "HANDLE_FOOT_Z")
    door = ("DOOR_MASS", "OPEN_LIMIT_DEG", "HANDLE_MASS", "AMS", "CASE_COLOR", "GLASS_COLOR", "HANDLE_COLOR")
    params = {k: globals()[k] for k in keys} | {k: getattr(printer_door, k) for k in door} | {"format": STAGE_FORMAT}
    if open_limit_deg is not None:
        params["OPEN_LIMIT_DEG"] = open_limit_deg
    return params


def write_usd(path: Path | None = None, open_limit_deg: float | None = None) -> Path:
    """Write the case and door's stage (once per set of dimensions) and return its path.

    It has the door twin's prims (``case``, ``door``, ``handle_body``, the ``door_hinge`` and ``handle_spin`` joints),
    so its entity (:class:`printer_door.MagnetPrinter`) builds it. The door's mass and the handle's bearing are the
    twin's; the magnet's lever is the twin's too, and it acts only within a few millimetres of shut.
    ``open_limit_deg`` is the hinge's upper limit [deg] (:data:`printer_door.OPEN_LIMIT_DEG` when ``None``).
    """
    from pxr import Gf, Usd, UsdGeom, UsdPhysics

    params = _params(open_limit_deg)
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
    hinge.CreateUpperLimitAttr(params["OPEN_LIMIT_DEG"])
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


def printer(name: str = "printer", door_deg: float = 0.0, open_limit_deg: float | None = None) -> rss.ArticulatedSpec:
    """The case and door, standing where the door twin's printer stands, the door ``door_deg`` open, its hinge's upper
    limit ``open_limit_deg`` [deg] (:data:`printer_door.OPEN_LIMIT_DEG` when ``None``)."""
    from cell import base_to_work

    origin, yaw = printer_door.placement()
    at = base_to_work(origin)
    return rss.articulated(
        name=name,
        asset=str(write_usd(open_limit_deg=open_limit_deg)),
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


def _prism(name: str, outline: tuple[tuple[float, float], ...], pad_top_z: float) -> rss.StaticSpec:
    """A convex outline in the printer's frame standing as the posts do, as a static mesh (its file written once)."""
    from cell import base_to_work

    (_, _, z0), (_, _, z1) = STOP_BOXES["bed_post_handle_side"]
    xs, ys = [x for x, _ in outline], [y for _, y in outline]
    cx, cy, cz = 0.5 * (min(xs) + max(xs)), 0.5 * (min(ys) + max(ys)), 0.5 * (z0 + z1)
    n = len(outline)
    rows = [f"v {x - cx:.6f} {y - cy:.6f} {z - cz:.6f}" for z in (z0, z1) for x, y in outline]
    rows += [f"f 1 {k + 1} {k + 2}" for k in range(1, n - 1)]
    rows += [f"f {n + 1} {n + k + 1} {n + k + 2}" for k in range(1, n - 1)]
    rows += [f"f {k + 1} {(k + 1) % n + 1} {(k + 1) % n + n + 1} {k + n + 1}" for k in range(n)]
    text = "\n".join(rows) + "\n"
    path = HERE / "assets" / f"x1e_stop_{hashlib.sha1(text.encode()).hexdigest()[:10]}.obj"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_suffix(f".{os.getpid()}.part")
        part.write_text(text)
        part.replace(path)
    yaw = printer_door.placement()[1]
    at = base_to_work(printer_door.printer_point_in_base((cx, cy, cz + pad_top_z)))
    quat = (0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2))
    return rss.StaticSpec(name=name, asset=rss.AssetSpec(path=str(path)), xform=(*(float(v) for v in at), *quat))


def stops(pad_top_z: float) -> list[rss.StaticSpec]:
    """The posts and the guides at the same bed height."""
    guides = [
        _prism(f"bed_guide_{side}_{k}", tuple((x, sign * y) for x, y in piece), pad_top_z)
        for side, sign in (("hinge_side", -1.0), ("handle_side", 1.0))
        for k, piece in enumerate(GUIDE_PIECES)
    ]
    return _slabs(STOP_BOXES, pad_top_z) + guides
