# SPDX-License-Identifier: Apache-2.0
"""The cell's Bambu Lab X1E and its front door: a hinged glass door held shut by a magnet.

**The printer's own geometry is ur5-workspace's** (``config.py`` and
``scene_real.xml``, measured on this printer): the 389 x 389 x 462 mm case with
its 35 and 45 mm side walls, 90 mm back and front frame; the 224 mm AMS on top;
the door panel 320 x 355 mm, its bottom edge 33 mm over the table, 8 mm thick
and 4 mm proud of the frame, hinged at its left edge (looking at the door) with
a 95 degree stop. Its frame is scene_real.xml's printer frame turned to face the
robot: origin at the bottom-front centre (the frame's face, on the table), +x
out of the front, +y along the front to the right looking at the door (towards
the handle), +z up.

**Where it stands** is :data:`PLACEMENT`:

* ``"canonical"``: where scene_real.xml stands it from the UR mount (the printer
  frame's origin 0.95 m in front of the base and 0.25 m to its side, square to
  the table), which is the layout the cell was built to.
* ``"measured"``: where the robot's own wrist camera put it in the 2026-11-06
  door demos (episode 8 of ``20261106-031031_demo``): rays through the case's
  bottom-front corners met with the table plane, 8.6 degrees off square. The
  corner pixels are the weak link (a few pixels is centimetres along the table
  at that grazing angle).

**The handle is not scene_real.xml's**: the door now carries a cyan 3D-printed
one, a 28 mm cylinder about 50 mm tall on a foot glued to the glass by its free
edge. The wrist camera triangulates it at (0.860, -0.328, 0.237) m in ``base``
(302 frames, median ray miss 8.8 mm) and the frames that see the door edge-on put
its axis 30 to 40 mm in front of the glass.

**How hard the door is to open** is read off the demo's Axia80, gravity-
compensated by a fit over the free motion before contact: 4.7 to 9 N as the
fingers catch the free edge and the door comes off its magnet (33.5 to 34.5 s),
then a mean 1.49 N along the hand's motion while they drag it at about 7 degrees
a second (40 to 49 s). The hinge friction is fitted to that drag: the twin's
replay of the same joints reads 1.40 N at 0.30 N m, 1.54 N at 0.32 and 1.99 N at
0.45 (``run/drag_force.py`` in the twin).

The magnet is the one mechanism here that is not a joint: a closing torque on
the door that only exists within a few millimetres of shut, as a door magnet's
pull does (:class:`MagnetPrinter`). It acts on the door alone, never on the
robot, so the hand still opens the door only through its own contact.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np
import warp as wp

import robosimstudio as rss
from robosimstudio.domains.articulated.entity import EntityArticulated
from robosimstudio.scene.registry import register_entity
from robosimstudio.specs import JointSpec

HERE = Path(__file__).resolve().parent

# ---------------------------------------------------------------- where it stands, in the UR base frame

TABLE_Z_IN_BASE = -0.0173
"""The table top in ``base`` [m] (``cell.WORK_IN_BASE``)."""

PLACEMENTS = {
    # The printer frame's origin (x, y) in ``base``, and the yaw of its +x (out of the front) [deg].
    # scene_real.xml: base x = printer-frame y + 0.95, base y = -(printer-frame x + 0.25), so the
    # front faces -x.
    "canonical": ((0.950, -0.250), 180.0),
    # The wrist rays: the glass's front at (0.9021, -0.1934), facing (-0.989, 0.149); the frame's face
    # is 16 mm behind the glass's front.
    "measured": ((0.9179, -0.1958), 171.43),
}

PLACEMENT = "measured"
"""Which of :data:`PLACEMENTS` the twin uses; see the twin's REPORT.md for what decided it."""


NUDGE = (0.0, 0.0)
"""A shift of the printer in its own frame [m], x out of the front and y towards the handle, on top of
:data:`PLACEMENT`: what the replay of the real arm's path says the placement still misses."""


def placement() -> tuple[np.ndarray, float]:
    """The printer frame's origin in ``base`` [m] and its yaw [rad]."""
    (x, y), yaw = PLACEMENTS[PLACEMENT]
    yaw = math.radians(yaw)
    dx, dy = NUDGE
    x += math.cos(yaw) * dx - math.sin(yaw) * dy
    y += math.sin(yaw) * dx + math.cos(yaw) * dy
    return np.array([x, y, TABLE_Z_IN_BASE]), yaw


# ---------------------------------------------------------------- the printer, in its own frame (see above)

CASE = (0.389, 0.389, 0.462)
"""Depth, width, height to the lid's top [m]: published 389 x 389, height measured (ur5-workspace)."""

SIDE_WALLS = (0.035, 0.045)
"""Hinge-side (left looking at the door) and handle-side wall thickness [m], measured."""

BACK_WALL = 0.090
"""[m], measured."""

FRAME = (0.034, 0.042, 0.053, 0.073)
"""The front frame: its depth, the side posts' width, the sill's height and the top bar's height [m]
(scene_real.xml's pr_front_*: the opening is 305 mm wide, from 53 to 389 mm over the table)."""

AMS = (0.2794, 0.3683, 0.224)
"""The AMS on top: depth, width, height [m], measured."""

GLASS = (0.008, 0.320, 0.355)
"""The door panel's thickness, width, height [m], measured (scene_real.xml's door_glass)."""

GLASS_Z0 = 0.033
"""The panel's bottom edge over the table [m] (scene_real.xml)."""

GLASS_PROUD = 0.008
"""The panel's back face in front of the frame's face [m]: scene_real.xml hinges the door 8 mm out."""

HINGE = (GLASS_PROUD, -GLASS[1] / 2)
"""The hinge axis, x and y in the printer frame [m]: the panel's back face, its left edge."""

HANDLE_Y = GLASS[1] / 2 - 0.018
"""The handle's axis along the front [m]: 18 mm in from the free edge, triangulated."""

HANDLE_R, HANDLE_H, HANDLE_Z0 = 0.014, 0.050, 0.229
"""The cylinder's radius, height and bottom over the table [m]; 254 mm to its middle, triangulated."""

HANDLE_STANDOFF = 0.036
"""The cylinder's axis in front of the panel's front face [m]. The wrist frames that see the door edge-on
(28.6 and 30.8 s) put it 30 to 40 mm out; the triangulated centroid of every cyan pixel says 22, pulled
towards the glass by the foot. In the clip a 2F-85 finger (about 20 mm thick at the pad) passes behind the
cylinder at 22.8 to 24.5 s at 4 to 6 N without moving the door, which needs the 22 mm gap 36 leaves."""

HANDLE_MASS = 0.03
"""The cyan cylinder [kg], turning on its own bearing (estimated)."""
HANDLE_SPIN_DAMPING = 1e-4
"""The handle's bearing [N m s/rad]: it turns freely, so one finger pushing across it spins it rather than
dragging the door; squeezed between two, the pushes turn it opposite ways, cancel, and friction holds."""
HANDLE_SPIN_ARMATURE = 2e-5
"""Added inertia about the bearing [kg m^2]: the cylinder's own is 3e-6, too little to step at 2 ms."""

DOOR_MASS = 1.2
"""Estimated [kg]: tempered glass of 4 mm, which an X1's door is, over 0.32 x 0.355 m, and the handle."""

DOOR_FRICTION = 0.32
"""Hinge friction [N m], fitted: the replay of the demo's joints drags the door with 1.54 N along the hand's
motion over 40 to 49 s, where the real Axia80 read 1.49 N (mean; median 1.63, quartiles 1.23 to 1.98)."""

DOOR_DAMPING = 0.3
"""Hinge damping [N m s/rad]: small next to the friction at the 7 deg/s of the clip."""

OPEN_LIMIT_DEG = 100.0
"""The door's hard stop [deg]: about 100 on the real printer (ur5-workspace's config.py says 95, the angle
it measured the door stopping at)."""

MAGNET_FORCE = 7.0
"""The magnet's pull at the free edge when shut [N]. The door comes ajar at 33.5 to 34.5 s, when the
fingers catch its free edge, at 4.7 to 9 N on the Axia80: 7 N of magnet and the hinge's 0.32 N m take
8 N at the edge's 0.31 m to break."""

MAGNET_REACH = 0.0015
"""The gap over which the pull falls by e [m]: a door magnet is gone by about 5 mm."""

MAGNET_LEVER = GLASS[1] - 0.010
"""Where the magnet sits from the hinge [m]: at the free edge."""

GLASS_COLOR = (0.10, 0.09, 0.085)
CASE_COLOR = (0.21, 0.21, 0.22)
AMS_COLOR = (0.80, 0.80, 0.81)
HANDLE_COLOR = (0.30, 0.80, 0.88)


STAGE_FORMAT = 3
"""Bumped whenever write_usd writes something the dimensions above do not say (an inertia, a collider)."""


def _params() -> dict:
    keys = (
        "CASE",
        "SIDE_WALLS",
        "BACK_WALL",
        "FRAME",
        "AMS",
        "GLASS",
        "GLASS_Z0",
        "GLASS_PROUD",
        "HANDLE_Y",
        "HANDLE_R",
        "HANDLE_H",
        "HANDLE_Z0",
        "HANDLE_STANDOFF",
        "HANDLE_MASS",
        "DOOR_MASS",
        "OPEN_LIMIT_DEG",
        "GLASS_COLOR",
        "CASE_COLOR",
        "AMS_COLOR",
        "HANDLE_COLOR",
    )
    return {k: globals()[k] for k in keys} | {"format": STAGE_FORMAT}


# ---------------------------------------------------------------- the USD stage


def _material(stage, path: str, color, roughness: float, metallic: float = 0.0):
    from pxr import Gf, Sdf, UsdShade

    material = UsdShade.Material.Define(stage, path)
    shader = UsdShade.Shader.Define(stage, f"{path}/surface")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(roughness)
    shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(metallic)
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    return material


def _box(stage, path: str, lo, hi, material) -> None:
    """A box collider from corner ``lo`` to ``hi`` in its body's frame."""
    from pxr import UsdGeom, UsdPhysics, UsdShade

    mesh = UsdGeom.Mesh.Define(stage, path)
    corners = [(x, y, z) for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])]
    mesh.CreatePointsAttr(corners)
    faces = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    mesh.CreateFaceVertexCountsAttr([4] * 6)
    mesh.CreateFaceVertexIndicesAttr([i for f in faces for i in f])
    UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
    UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim()).CreateApproximationAttr("convexHull")
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)


def _cylinder(stage, path: str, centre, radius: float, height: float, material, sides: int = 24) -> None:
    """An upright cylinder collider, as a convex mesh, in its body's frame."""
    from pxr import UsdGeom, UsdPhysics, UsdShade

    cx, cy, cz = centre
    ring = [
        (cx + radius * math.cos(2 * math.pi * k / sides), cy + radius * math.sin(2 * math.pi * k / sides))
        for k in range(sides)
    ]
    points = [(x, y, cz - height / 2) for x, y in ring] + [(x, y, cz + height / 2) for x, y in ring]
    counts, idx = [sides, sides], [*reversed(range(sides)), *range(sides, 2 * sides)]
    for k in range(sides):
        n = (k + 1) % sides
        counts.append(4)
        idx += [k, n, sides + n, sides + k]
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr(points)
    mesh.CreateFaceVertexCountsAttr(counts)
    mesh.CreateFaceVertexIndicesAttr(idx)
    UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
    UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim()).CreateApproximationAttr("convexHull")
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)


def write_usd(path: Path | None = None) -> Path:
    """Write the printer's stage (once per set of dimensions) and return its path."""
    from pxr import Gf, Usd, UsdGeom, UsdPhysics

    params = _params()
    digest = hashlib.sha1(json.dumps(params, sort_keys=True).encode()).hexdigest()[:10]
    path = path or HERE / "assets" / f"x1e_printer_{digest}.usda"
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    root = UsdGeom.Xform.Define(stage, "/RootNode").GetPrim()
    stage.SetDefaultPrim(root)
    looks = "/RootNode/Looks"
    case_m = _material(stage, f"{looks}/case", CASE_COLOR, 0.55, 0.3)
    glass_m = _material(stage, f"{looks}/glass", GLASS_COLOR, 0.08)
    handle_m = _material(stage, f"{looks}/handle", HANDLE_COLOR, 0.7)
    inside_m = _material(stage, f"{looks}/inside", (0.05, 0.05, 0.055), 0.8)

    d, w, h = CASE
    gx, gw, gh = GLASS
    wl, wr = SIDE_WALLS
    fd, fw, sill, top = FRAME
    ams_m = _material(stage, f"{looks}/ams", AMS_COLOR, 0.5)
    case = UsdGeom.Xform.Define(stage, "/RootNode/Geometry/case")
    UsdPhysics.RigidBodyAPI.Apply(case.GetPrim())
    UsdPhysics.MassAPI.Apply(case.GetPrim()).CreateMassAttr(20.0)
    c = "/RootNode/Geometry/case"
    # The shell, behind the frame's face at x = 0: -y is the hinge side, +y the handle side.
    _box(stage, f"{c}/back", (-d, -w / 2, 0), (-d + BACK_WALL, w / 2, h), case_m)
    _box(stage, f"{c}/wall_hinge_side", (-d, -w / 2, 0), (0.0, -w / 2 + wl, h), case_m)
    _box(stage, f"{c}/wall_handle_side", (-d, w / 2 - wr, 0), (0.0, w / 2, h), case_m)
    _box(stage, f"{c}/lid", (-d, -w / 2, h - 0.002), (0.0, w / 2, h), case_m)
    # The front frame round the opening.
    _box(stage, f"{c}/post_hinge_side", (-fd, -w / 2, 0), (0.0, -w / 2 + fw, h), case_m)
    _box(stage, f"{c}/post_handle_side", (-fd, w / 2 - fw, 0), (0.0, w / 2, h), case_m)
    _box(stage, f"{c}/sill", (-fd, -w / 2, 0), (0.0, w / 2, sill), case_m)
    _box(stage, f"{c}/top_bar", (-fd, -w / 2, h - top), (0.0, w / 2, h), case_m)
    _box(stage, f"{c}/floor", (-d, -w / 2, 0), (-fd, w / 2, sill), inside_m)
    _box(
        stage,
        f"{c}/chamber_back",
        (-d + BACK_WALL, -w / 2 + wl, sill),
        (-d + BACK_WALL + 0.004, w / 2 - wr, h - top),
        inside_m,
    )
    _box(stage, f"{c}/ams", (-(d + AMS[0]) / 2, -AMS[1] / 2, h), (-(d - AMS[0]) / 2, AMS[1] / 2, h + AMS[2]), ams_m)

    door = UsdGeom.Xform.Define(stage, "/RootNode/Geometry/door")
    prim = door.GetPrim()
    UsdPhysics.RigidBodyAPI.Apply(prim)
    mass = UsdPhysics.MassAPI.Apply(prim)
    mass.CreateMassAttr(DOOR_MASS)
    x_back, x_front = GLASS_PROUD, GLASS_PROUD + gx
    mass.CreateCenterOfMassAttr(Gf.Vec3f((x_back + x_front) / 2, 0.0, GLASS_Z0 + gh / 2))
    # A plate's inertia about its own middle, its thickness included (MuJoCo wants A + B >= C strictly).
    mass.CreateDiagonalInertiaAttr(
        Gf.Vec3f(DOOR_MASS * (gw**2 + gh**2) / 12, DOOR_MASS * (gh**2 + gx**2) / 12, DOOR_MASS * (gw**2 + gx**2) / 12)
    )
    dpath = "/RootNode/Geometry/door"
    _box(stage, f"{dpath}/glass", (x_back, -gw / 2, GLASS_Z0), (x_front, gw / 2, GLASS_Z0 + gh), glass_m)
    hx = x_front + HANDLE_STANDOFF
    _box(
        stage,
        f"{dpath}/handle_foot",
        (x_front, HANDLE_Y - HANDLE_R, HANDLE_Z0 - 0.010),
        (hx + HANDLE_R, HANDLE_Y + HANDLE_R, HANDLE_Z0),
        handle_m,
    )
    # The cylinder is a body of its own on a bearing about its axis, the foot it turns on is the door's.
    hpath = "/RootNode/Geometry/handle_body"
    hbody = UsdGeom.Xform.Define(stage, hpath).GetPrim()
    UsdPhysics.RigidBodyAPI.Apply(hbody)
    hmass = UsdPhysics.MassAPI.Apply(hbody)
    hmass.CreateMassAttr(HANDLE_MASS)
    hc = Gf.Vec3f(hx, HANDLE_Y, HANDLE_Z0 + HANDLE_H / 2)
    hmass.CreateCenterOfMassAttr(hc)
    i_axis = HANDLE_MASS * HANDLE_R**2 / 2
    i_side = HANDLE_MASS * (3 * HANDLE_R**2 + HANDLE_H**2) / 12
    hmass.CreateDiagonalInertiaAttr(Gf.Vec3f(i_side, i_side, i_axis))
    _cylinder(stage, f"{hpath}/handle", (hx, HANDLE_Y, HANDLE_Z0 + HANDLE_H / 2), HANDLE_R, HANDLE_H, handle_m)
    spin = UsdPhysics.RevoluteJoint.Define(stage, "/RootNode/Joints/handle_spin")
    spin.CreateAxisAttr("Z")
    spin.CreateBody0Rel().SetTargets([dpath])
    spin.CreateBody1Rel().SetTargets([hpath])
    spin.CreateLocalPos0Attr(hc)
    spin.CreateLocalPos1Attr(hc)

    hinge = UsdPhysics.RevoluteJoint.Define(stage, "/RootNode/Joints/door_hinge")
    hinge.CreateAxisAttr("Z")
    hinge.CreateLowerLimitAttr(0.0)
    hinge.CreateUpperLimitAttr(OPEN_LIMIT_DEG)
    hinge.CreateBody0Rel().SetTargets([c])
    hinge.CreateBody1Rel().SetTargets([dpath])
    anchor = Gf.Vec3f(HINGE[0], HINGE[1], GLASS_Z0 + gh / 2)
    hinge.CreateLocalPos0Attr(anchor)
    hinge.CreateLocalPos1Attr(anchor)
    # Half a turn about x in both frames points the joint's z down: opening is then positive.
    hinge.CreateLocalRot0Attr(Gf.Quatf(0.0, 1.0, 0.0, 0.0))
    hinge.CreateLocalRot1Attr(Gf.Quatf(0.0, 1.0, 0.0, 0.0))
    stage.GetRootLayer().Save()
    return path


# ---------------------------------------------------------------- the magnet


@wp.kernel
def _magnet(
    joint_q: wp.array(dtype=wp.float32),
    body_f: wp.array(dtype=wp.spatial_vector),
    coord: int,
    body: int,
    coord_stride: int,
    body_stride: int,
    pull: wp.array(dtype=wp.float32),
    reach: float,
    lever: float,
):
    # One thread per world. The free edge's gap from shut is lever * sin(q); the pull falls off with it
    # and closes the door. The door opens about the world's -z, so the closing couple is about +z.
    w = wp.tid()
    c = coord + w * coord_stride
    b = body + w * body_stride
    q = joint_q[c]
    gap = lever * wp.sin(wp.max(q, 0.0))
    torque = pull[w] * lever * wp.exp(-gap / reach)
    if gap > 8.0 * reach:
        torque = 0.0
    body_f[b] = body_f[b] + wp.spatial_vector(wp.vec3(0.0, 0.0, 0.0), wp.vec3(0.0, 0.0, torque))


@register_entity("x1e_printer")
class MagnetPrinter(EntityArticulated):
    """The printer as the articulated entity builds it, and the door magnet's pull inside every substep.

    A pure couple about the hinge, applied to the door body only. Its axis is the
    world's z, which the hinge's is (pointing down): the printer stands on the table.
    """

    magnet_force: float = MAGNET_FORCE
    world_aware = True
    """Its kernel runs one thread per world, off each world's own rows: a replicated scene may hold it."""
    built: MagnetPrinter | None = None
    """The last one built (a training fleet finds its magnets here)."""

    def contribute_hooks(self, hooks) -> None:
        super().contribute_hooks(hooks)
        if "door_hinge" not in self._coords:
            raise KeyError(f"x1e_printer: no door_hinge coordinate among {list(self._coords)}")
        self.door_body, self.door_coord = int(self.parts["door"]), int(self._coords["door_hinge"])
        worlds = getattr(self, "worlds", None)
        n = worlds.num_worlds if worlds is not None else 1
        coord_stride = worlds.coords_per_world if worlds is not None else 0
        body_stride = worlds.bodies_per_world if worlds is not None else 0
        self.pull = wp.full(n, float(self.magnet_force), dtype=wp.float32)
        """Each world's magnet pull [N]: written in place (a captured graph reads it) to vary it per world."""
        MagnetPrinter.built = self

        def stage(state, dt) -> None:
            del dt
            wp.launch(
                _magnet,
                dim=n,
                inputs=[
                    state.joint_q,
                    state.body_f,
                    self.door_coord,
                    self.door_body,
                    coord_stride,
                    body_stride,
                    self.pull,
                    MAGNET_REACH,
                    MAGNET_LEVER,
                ],
                device=state.joint_q.device,
            )

        hooks.add("rigid_force", stage, name=f"door-magnet:{self.name}")


def printer(
    name: str = "printer", door_deg: float = 0.0, *, friction: float = DOOR_FRICTION, damping: float = DOOR_DAMPING
) -> rss.ArticulatedSpec:
    """The printer, standing at :data:`PLACEMENT`, its door ``door_deg`` open."""
    from cell import base_to_work

    origin, yaw = placement()
    at = base_to_work(origin)
    return rss.articulated(
        name=name,
        asset=str(write_usd()),
        at=(float(at[0]), float(at[1]), 0.0),
        quat=(0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2)),
        joints=(
            JointSpec(name="door_hinge", q=math.radians(door_deg), friction=friction, damping=damping),
            JointSpec(
                name="handle_spin", q=0.0, friction=0.0, damping=HANDLE_SPIN_DAMPING, armature=HANDLE_SPIN_ARMATURE
            ),
        ),
        entity="x1e_printer",
    )


def printer_point_in_base(local) -> np.ndarray:
    """A point given in the printer frame, in the UR base frame."""
    origin, yaw = placement()
    p = np.asarray(local, dtype=float)
    cy, sy = math.cos(yaw), math.sin(yaw)
    return origin + np.array([cy * p[0] - sy * p[1], sy * p[0] + cy * p[1], p[2]])


def door_point_in_base(local, door_rad: float = 0.0) -> np.ndarray:
    """A point given in the printer frame on the door, at that door angle, in the UR base frame."""
    p = np.asarray(local, dtype=float)
    hx, hy = HINGE
    c, s = math.cos(-door_rad), math.sin(-door_rad)  # opening turns about -z
    rel = np.array([p[0] - hx, p[1] - hy])
    return printer_point_in_base((hx + c * rel[0] - s * rel[1], hy + s * rel[0] + c * rel[1], p[2]))


def handle_centre(door_rad: float = 0.0) -> np.ndarray:
    """The handle cylinder's middle in ``base`` [m]."""
    x = GLASS_PROUD + GLASS[0] + HANDLE_STANDOFF
    return door_point_in_base((x, HANDLE_Y, HANDLE_Z0 + HANDLE_H / 2), door_rad)
