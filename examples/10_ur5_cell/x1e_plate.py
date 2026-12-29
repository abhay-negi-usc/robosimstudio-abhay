# SPDX-License-Identifier: Apache-2.0
"""The X1E's magnetic build plate in the UR5 cell's twin, and a scripted pinch-and-lift that takes it out.

The scene is the cell's: the UR5 CB3 with the user's casings on its 2F-85 (``door_env.casing_gripper``), the
printer as the user's CAD has it (:mod:`x1e_cad`: the case, the door on its inset hinge, fully open, the heated bed,
its magnetic pad, and the posts and guides round the plate's rear), and a ``rss.magnetic_plate`` seated on the pad,
with the CAD's outline: the main body, the front lip and the rear tab. The plate's weld fingers are the 2F-85's two pad bodies, so the casings'
contacts are what pinch it. The Axia80 is read here the way the door environment reads it (every contact on the
tool-side shapes, about the sensor's tool face, in the flange's axes), plus the weld's share, which is a
constraint and not a contact (:class:`Rig`).

Every number marked PLACEHOLDER waits on the user: the bed's height and the magnet. Run this file for the
corner and middle episodes (``--help``); ``run`` takes one world or many and renders world 0 through
``render_world0``. Needs ``PYTHONPATH`` at the ``magnetic-plate`` worktree.
"""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import warp as wp

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "door_rl"))

import cell
import door_env
import printer_door
import x1e_cad
from axia_twin import SENSOR_OFFSET

import robosimstudio as rss
from robosimstudio.core.schedule import Stage
from robosimstudio.robots.registry import get_embodiment
from robosimstudio_materials.magnetic_plate import MagnetSpec, PlateSpec, magnetic_plate

# ---------------------------------------------------------------- placeholders: all in the printer's frame
# (origin bottom-front centre on the table, +x out of the front, +y to the right looking at the door, +z up)

DOOR_DEG = 95.0
"""The door fully open [deg]: the twin's own stop for the door's angle is 100, ur5-workspace measured 95. MEASURED
(ur5-workspace)."""

BED_TOP_Z = 0.268
"""The magnetic pad's top over the table where the robot takes the plate off [m], estimated from the 2026-12-17 plate
demos: the first clamps put the pad's top at 269.5 mm, and the full-twin replays of all 12 match the real grip's onset
best at 267-268.5 mm (the casings' pinch geometry is ~1.5 mm off). The CAD has it at 0.280 (:data:`x1e_cad.PAD_TOP_Z_CAD`)."""

PLATE_SIDE = x1e_cad.PLATE_WIDTH
"""The plate model's main square [m], the CAD's: its cells' size sets the mesh. The mesh's columns are fitted to the
outline along x (the rear tab and the front lip are the outline's)."""

PLATE_THICKNESS = 0.5e-3
"""The plate's steel [m]: it sets the bending stiffness (it goes as the cube), the membrane stiffness and the mass. The
user says the plate is 0.7 mm and bends like a 0.5 mm plate, the rest being the coating."""

PLATE_COATING = x1e_cad.PLATE_COATING
"""The coating over the steel [m], 0.2 mm: it thickens what collides and what rests on the bed, and bends nothing."""

CONTACT_THICKNESS = PLATE_THICKNESS + PLATE_COATING
"""The plate's thickness for contact [m]: 0.7 mm, the CAD's."""

PLATE_OVERHANG = x1e_cad.PLATE_LIP_FRONT_X - x1e_cad.BED_FRONT_X
"""How far the plate's lip stands out past the bed's front face [m]: the CAD's lip, 9 mm. Another value is the plate
sitting that far out on the bed: it moves rigidly, mesh and all. Earlier, on the
placeholder bed and a square plate, at 100 N of pinch and pitch -4: 12 mm with a 5 mm bite and 5 mm with a 4 mm bite took
the plate out; at 5 mm a 5 mm bite put the lower casing on the bed's front face (about 47 N) and a 3 mm bite dropped the
plate. ``main`` bites ``min(5 mm, overhang - 1 mm)``.

The real plate's place: in the 12 leader demos of 2026-12-17 the plate's lip stood at ``PLATE_OVERHANG`` 8.4 to 12.4 mm,
none 2 mm or more behind 8.4. FITTED from where the twin grips each demo, not measured: at 8.4 mm 10 of the 12 grip, at
12.4 mm all 12 (013844 ep_006 and 012504 ep_001 only at 12.4), and at 6.4 mm four of them lose their grip. That fit was
made against a twin whose plate outline was 1.2 mm short at each end, its lip 0.6 mm behind the CAD's. A placement range
for a policy trained on this plate should cover at least 8.4 to 12.4 mm, and the plate's rear, at the CAD's 9 mm, stands
1 mm clear of the posts."""


FRONT_GRADE = 0.5
"""The lip's columns' width as a share of the others' [1], over ``FRONT_SPAN``: the pad holds a few millimetres of the
lip, so its moment is the sheet's bending within a cell or two of it. The pinch's preload at pitch -4 was 3.07 N m on
10.75 mm columns, 3.61 on 5.4 and 3.77 on 2.69: the grade takes 77% of the way for 1.6 times the cost of a step."""

FRONT_SPAN = 0.02
"""How far from the lip's front edge the columns are graded [m]."""


def plate_spec() -> PlateSpec:
    """The plate's spec: the CAD's outline and thickness, the lip's columns half as wide as the sheet's."""
    base = PlateSpec(side=PLATE_SIDE, outline=plate_outline(), thickness=PLATE_THICKNESS, coating=PLATE_COATING)
    return replace(base, front_spacing=FRONT_GRADE * base.spacing, front_span=FRONT_SPAN)


def plate_front_x() -> float:
    """The plate's front edge, the lip's, in the printer's frame [m]."""
    return x1e_cad.BED_FRONT_X + PLATE_OVERHANG


def plate_origin_x() -> float:
    """The plate body's origin in the printer's frame [m]: the main square's centre, its front edge on the main body's."""
    return plate_front_x() - (x1e_cad.PLATE_LIP_FRONT_X - x1e_cad.PLATE_FRONT_X) - 0.5 * PLATE_SIDE


def plate_outline() -> tuple[tuple[float, float, float, float], ...]:
    """The plate's outline in its own frame [m]: the CAD's rectangles about the body's origin on the CAD's place. An
    overhang moves the plate on the bed, the body with its mesh and not the outline in the body's frame, so the mesh is the
    same at every overhang."""
    ox = x1e_cad.PLATE_FRONT_X - 0.5 * PLATE_SIDE
    return tuple((x0 - ox, x1 - ox, y0, y1) for x0, x1, y0, y1 in x1e_cad.PLATE_OUTLINE)


def magnet_rect() -> tuple[float, float, float, float]:
    """The pad's rectangle in the plate's frame [m]. Whatever of the plate lies past it holds nothing."""
    (x0, y0, _), (x1, y1, _) = x1e_cad.BED_BOXES["bed_pad"]
    ox = plate_origin_x()
    return (x0 - ox, x1 - ox, y0, y1)


CLOSED_CMD = 0.8
"""The 2F-85 driver's fully closed angle [rad]: the fingers close to it at the scripted rate."""

GRIP_CMD = 1.8
"""The drivers' target once closed [rad], past closed: the casings stop on the sheet near 0.75, so the servo's pull
(20 N m/rad times the shortfall) passes any effort limit and the limit (:meth:`Rig.set_grip`) sets the pinch."""

PINCH_PER_TORQUE, PINCH_AT_ZERO = 17.27, 14.4
"""The pinch on the sheet's faces against each driver's effort limit: ``pinch = 17.27 N/(N m) * limit + 14.4 N``,
MEASURED in this scene over the last 0.3 s of the hold. The slope is from 2 to 12 N m (44 to 217 N) at pitch 0; the
offset is the default motion's (pitch -4, 9.4 N at pitch 0). 1 N m gave 33 N, and 0.5 N m lost the plate.
STALE: measured on a square 0.5 mm box. The plate is now the outline's boxes, 0.7 mm thick for contact, so the casings
stop on it at another angle. Re-measure this fit before using it."""

GRIP_FORCE = 100.0
"""The commanded pinch [N]. The real gripper's force is set on the user's controller, 20 to 235 N."""

APPROACH_GAP_DRIVER = 0.60
"""The driver angle the fingers pass through the opening at: tight enough that the lower casing clears the sill.
PLACEHOLDER with the bed's height; MEASURED clearance in the results."""

LIFT_SPEED = 0.02
"""[m/s], the user's: the leader arm lifted at about 2 cm/s."""

F_LIMIT, TAU_LIMIT = door_env.F_LIMIT, door_env.TAU_LIMIT
"""Per axis, at the Axia80: 100 N and 5 N m. The real robot's."""

BODY_FINGERS = ("left_pad", "right_pad")
"""The 2F-85's finger bodies the weld names (the casings' bodies)."""


def printer_to_work(local) -> np.ndarray:
    """A point in the printer's frame, in the work-surface frame the scene is built in [m]."""
    return cell.base_to_work(printer_door.printer_point_in_base(local))


def plate_pose(bed_z: float | None = None) -> tuple[np.ndarray, tuple[float, float, float, float]]:
    """The plate body's origin in the work-surface frame and its orientation (the printer's yaw), xyzw; ``bed_z`` the
    pad's top over the table (:data:`BED_TOP_Z` when ``None``)."""
    bed_z = BED_TOP_Z if bed_z is None else bed_z
    centre = printer_to_work((plate_origin_x(), 0.0, bed_z + 0.5 * CONTACT_THICKNESS))
    yaw = printer_door.placement()[1]
    return centre, (0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2))


def build(
    num_worlds: int = 1,
    *,
    foam: bool = False,
    door_deg: float = DOOR_DEG,
    plate_kwargs: dict | None = None,
    bed_z: float | None = None,
    open_limit_deg: float | None = None,
):
    """:func:`make_scene`, ``num_worlds`` copies in one model."""
    scene = make_scene(
        foam=foam, door_deg=door_deg, plate_kwargs=plate_kwargs, bed_z=bed_z, open_limit_deg=open_limit_deg
    )
    return scene.build(num_worlds=num_worlds, control_mode="joint_position")


def make_scene(
    *,
    foam: bool = False,
    door_deg: float = DOOR_DEG,
    plate_kwargs: dict | None = None,
    bed_z: float | None = None,
    open_limit_deg: float | None = None,
) -> rss.Scene:
    """The cell with the printer's door open, the bed, and the plate on it.

    Build order matters to the plate: of the bodies that move, it touches its fingers among those built before it,
    and everything built after it. So the robot builds first (its pads are the fingers), then the plate and the
    printer, whose frame and sill the carried plate can hit. The bed and pad lie under the plate and are its bed
    plane; the posts and guides stand over the pad and stop it. ``plate_kwargs`` may carry its own ``plate`` and
    ``magnet``; a magnet without a rectangle gets the pad's. ``bed_z`` is the pad's top over the table in this scene
    (:data:`BED_TOP_Z` when ``None``): the scene's truth, which a script that plans from :data:`BED_TOP_Z` does not
    know. ``open_limit_deg`` is the door hinge's upper limit [deg] for this scene
    (:data:`printer_door.OPEN_LIMIT_DEG` when ``None``).
    """
    bed_z = BED_TOP_Z if bed_z is None else bed_z
    ur5 = get_embodiment("ur5_cb3_cell")
    arm = replace(ur5.arms[0], gripper=door_env.casing_gripper(foam))
    robot = replace(ur5, enable_self_collisions=True, arms=(arm,))
    scene = rss.Scene(cell="ur5_table", physics=rss.MUJOCO_500HZ, name="x1e_plate")
    scene.add(rss.robot(robot))
    for spec in x1e_cad.bed(bed_z):
        scene.add(spec)
    centre, quat = plate_pose(bed_z)
    kwargs = dict(plate_kwargs or {})
    kwargs.setdefault("plate", plate_spec())
    magnet = kwargs.get("magnet") or MagnetSpec()
    kwargs["magnet"] = magnet if magnet.rect is not None else replace(magnet, rect=magnet_rect())
    plate = magnetic_plate(
        name="plate",
        at=(*(float(v) for v in centre), *quat),
        friction=1.0,
        fingers=BODY_FINGERS,
        **kwargs,
    )
    scene.add(plate)
    for spec in x1e_cad.stops(bed_z):
        scene.add(spec)
    scene.add(x1e_cad.printer(door_deg=door_deg, open_limit_deg=open_limit_deg))
    return scene


# ---------------------------------------------------------------- the Axia80 and the contact classes, on the device

CLASS_TOOL, CLASS_ARM, CLASS_PRINTER, CLASS_PLATE, CLASS_TABLE, CLASS_BED = 1, 2, 3, 4, 5, 6
"""What a MuJoCo geom is, for the sensor's kernel: the hand and what is past the Axia80 (tool), the rest of the
robot (arm), the case and door, the plate's proxy body, the table and floor, the bed."""

REAR_COLUMNS = 3
"""The plate's rear edge for the clearance record: its first three columns of nodes, the tab's side."""
FINGER_CMDS = np.linspace(0.0, 0.8, 9)
"""The drivers' commands at which :meth:`Rig.finger_table` measures the casings."""


def door_centre_y(door_deg: float = DOOR_DEG) -> float:
    """Where across the front the plate stands midway between the opening's two sides [m]: the case's handle-side post,
    and on the hinge side whichever stands further in of the case's hinge-side post and the open door's glass.

    A pin set in from the glass's hinge-side edge swings that flap back into the opening past 90 deg, its plate-side face
    at ``HINGE y - flap * cos(door) - offset * sin(door)``, the offset being the pin's depth behind the back face. With
    the pin 3 mm in and 1.3 mm behind (:data:`x1e_cad.HINGE`) the flap stands 4.5 mm in of the hinge-side post at 95
    deg and bounds the opening."""
    th = math.radians(door_deg)
    flap = x1e_cad.HINGE[1] - x1e_cad.GLASS[0][1]
    offset = x1e_cad.GLASS[0][0] - x1e_cad.HINGE[0]
    glass = x1e_cad.HINGE[1] - flap * math.cos(th) - offset * math.sin(th)
    side = max(glass, x1e_cad.CASE_BOXES["post_hinge_side"][1][1])
    post = x1e_cad.CASE_BOXES["post_handle_side"][0][1]
    return 0.5 * (post + side)


PRESS_NAMES = ("tool_printer", "arm_printer", "plate_printer", "robot_table", "tool_bed", "arm_bed", "self",
               "casing_printer", "casing_bed")  # fmt: skip
"""The summed contact force [N] between these pairs of classes, a control step's mean, per world. The last two are the
casings' (the fingers') share of ``tool_printer`` and ``tool_bed``; what is left of those is the hand's other shapes.
``plate_printer`` is the sheet's push on the printer, which touches the sheet in its own shape, not the proxy."""


@wp.kernel
def _sense(
    nacon: wp.array[int],
    geom: wp.array[wp.vec2i],
    worldid: wp.array[int],
    pos: wp.array[wp.vec3],
    force: wp.array[wp.spatial_vector],
    cls: wp.array[int],
    casing: wp.array[int],
    body_q: wp.array[wp.transform],
    flange: int,
    bpw: int,
    offset: float,
    wrench: wp.array2d[float],
    press: wp.array2d[float],
):
    # One thread a contact. MuJoCo's force acts on the pair's second geom; the first takes it reversed. The tool's
    # wrench is every contact on a tool-side shape (the plate's, the case's, the bed's), about the sensor's tool face,
    # in world axes; the flange's rotation is applied by _flange.
    i = wp.tid()
    if i >= nacon[0]:
        return
    g = geom[i]
    a = cls[g[0]]
    b = cls[g[1]]
    sv = force[i]
    f = wp.vec3(sv[0], sv[1], sv[2])
    mag = wp.length(f)
    w = worldid[i]
    lo = wp.min(a, b)
    hi = wp.max(a, b)
    finger = casing[g[0]]
    if b == 1:
        finger = casing[g[1]]
    if lo == 1 and hi == 3:
        wp.atomic_add(press, w, 0, mag)
        if finger == 1:
            wp.atomic_add(press, w, 7, mag)
    if lo == 2 and hi == 3:
        wp.atomic_add(press, w, 1, mag)
    if lo == 3 and hi == 4:
        wp.atomic_add(press, w, 2, mag)
    if (lo == 1 or lo == 2) and hi == 5:
        wp.atomic_add(press, w, 3, mag)
    if lo == 1 and hi == 6:
        wp.atomic_add(press, w, 4, mag)
        if finger == 1:
            wp.atomic_add(press, w, 8, mag)
    if lo == 2 and hi == 6:
        wp.atomic_add(press, w, 5, mag)
    if lo >= 1 and hi <= 2 and (a == 2 or b == 2):
        wp.atomic_add(press, w, 6, mag)
    if (a == 1) == (b == 1):
        return
    if b != 1:
        f = -f  # now the force on the tool
    tf = body_q[flange + w * bpw]
    origin = wp.transform_point(tf, wp.vec3(0.0, 0.0, offset))
    m = wp.cross(pos[i] - origin, f)
    for k in range(3):
        wp.atomic_add(wrench, w, k, f[k])
        wp.atomic_add(wrench, w, 3 + k, m[k])


@wp.kernel
def _sheet_sense(
    nobs: wp.array[int],
    shape: wp.array2d[int],
    pressed: wp.array2d[wp.spatial_vector],
    cls: wp.array[int],
    body_q: wp.array[wp.transform],
    flange: int,
    bpw: int,
    offset: float,
    wrench: wp.array2d[float],
    press: wp.array2d[float],
):
    # One thread a world and shape the plate's sheet touches in its own shape (its elements', not MuJoCo's): its push
    # on a tool-side shape (a released lip resting on a finger) is on the sensor too, about its tool face; on the
    # printer's, it is the plate-printer contact.
    w, k = wp.tid()
    if k >= nobs[w]:
        return
    c = cls[shape[w, k]]
    sv = pressed[w, k]
    f = wp.spatial_top(sv)
    if c == 3:  # the printer
        wp.atomic_add(press, w, 2, wp.length(f))
    if c != 1:  # the tool
        return
    origin = wp.transform_point(body_q[flange + w * bpw], wp.vec3(0.0, 0.0, offset))
    m = wp.spatial_bottom(sv) - wp.cross(origin, f)
    for i in range(3):
        wp.atomic_add(wrench, w, i, f[i])
        wp.atomic_add(wrench, w, 3 + i, m[i])


@wp.kernel
def _flange(
    clamp: wp.array2d[float],
    body_q: wp.array[wp.transform],
    flange: int,
    bpw: int,
    offset: float,
    wrench: wp.array2d[float],
    mean: wp.array2d[float],
    peak: wp.array2d[float],
):
    # One thread a world: add the pair's clamp (what the sheet puts on the fingers, a force at no contact: its force and its
    # moment about the pair's centre), turn the sum into the flange's axes, and keep a control step's sum and the substep peaks.
    w = wp.tid()
    tf = body_q[flange + w * bpw]
    origin = wp.transform_point(tf, wp.vec3(0.0, 0.0, offset))
    q = wp.transform_get_rotation(tf)
    fc = wp.vec3(clamp[w, 0], clamp[w, 1], clamp[w, 2])
    f = wp.vec3(wrench[w, 0], wrench[w, 1], wrench[w, 2]) + fc
    a = wp.vec3(clamp[w, 6], clamp[w, 7], clamp[w, 8])
    m = wp.vec3(wrench[w, 3], wrench[w, 4], wrench[w, 5])
    m = m + wp.cross(a - origin, fc) + wp.vec3(clamp[w, 3], clamp[w, 4], clamp[w, 5])
    fl = wp.quat_rotate_inv(q, f)
    ml = wp.quat_rotate_inv(q, m)
    for k in range(3):
        mean[w, k] = mean[w, k] + fl[k]
        mean[w, 3 + k] = mean[w, 3 + k] + ml[k]
        peak[w, k] = wp.max(peak[w, k], wp.abs(fl[k]))
        peak[w, 3 + k] = wp.max(peak[w, 3 + k], wp.abs(ml[k]))
        wrench[w, k] = 0.0
        wrench[w, 3 + k] = 0.0


class Rig:
    """A built scene's arm, gripper, Axia80 reading and plate: the handles a scripted motion needs.

    ``read()`` after a control step gives, per world, the Axia80's contact wrench (flange axes, about the sensor's tool
    face, weld and the released sheet's push on the fingers included) averaged over the step, and ``peak`` the largest substep value of each axis since the last
    :meth:`clear`.
    """

    def __init__(self, sim, num_worlds: int) -> None:
        import mujoco_warp as mjw

        self.sim, self.n = sim, num_worlds
        self.mjw = mjw
        model = sim.model
        self.model = model
        self.device = model.device
        worlds = sim.scene.worlds
        if worlds is None:  # one world is built unreplicated
            from types import SimpleNamespace

            worlds = SimpleNamespace(
                num_worlds=1, coords_per_world=model.joint_coord_count, dofs_per_world=model.joint_dof_count,
                bodies_per_world=model.body_count, joints_per_world=model.joint_count,
                shapes_per_world=model.shape_count,
            )  # fmt: skip
        self.cpw, self.dpw, self.bpw = worlds.coords_per_world, worlds.dofs_per_world, worlds.bodies_per_world
        jpw, spw = worlds.joints_per_world, worlds.shapes_per_world
        labels = [str(x).rsplit("/", 1)[-1] for x in list(model.joint_label)[:jpw]]
        self.joint_labels = labels
        qs = model.joint_q_start.numpy()
        self.arm = np.array([qs[labels.index(n)] for n in cell.JOINTS])
        self.drivers = np.array([qs[labels.index("right_driver_joint")], qs[labels.index("left_driver_joint")]])
        self.door_q = int(qs[labels.index("door_hinge")])
        ds = model.joint_qd_start.numpy()
        self.driver_dofs = np.array([ds[labels.index("right_driver_joint")], ds[labels.index("left_driver_joint")]])
        self.dpw_ = worlds.dofs_per_world
        body_labels = [str(b).rsplit("/", 1)[-1] for b in list(model.body_label)[: self.bpw]]
        self.flange = body_labels.index("wrist_3_link")
        self.pad_bodies = [body_labels.index(n) for n in BODY_FINGERS]
        self.body_names = body_labels
        self.plate = sim["plate"].entity
        self.substeps = int(sim.pipeline.substeps)
        self.control_dt = 1.0 / sim.scene.arrangement.control_hz if hasattr(sim.scene, "arrangement") else 0.02
        self._classify(body_labels, spw)
        dev = self.device
        self.solver = sim.scene.program.mujoco_solver
        data = self.solver.mjw_data
        cap = int(data.contact.geom.shape[0])
        self._ids = wp.array(np.arange(cap, dtype=np.int32), dtype=wp.int32, device=dev)
        self._cforce = wp.zeros(cap, dtype=wp.spatial_vector, device=dev)
        self._wrench = wp.zeros((num_worlds, 6), dtype=float, device=dev)
        self._press = wp.zeros((num_worlds, len(PRESS_NAMES)), dtype=float, device=dev)
        self._mean = wp.zeros((num_worlds, 6), dtype=float, device=dev)
        self._peak = wp.zeros((num_worlds, 6), dtype=float, device=dev)
        self._press_mean = wp.zeros((num_worlds, len(PRESS_NAMES)), dtype=float, device=dev)
        self._press_peak = wp.zeros((num_worlds, len(PRESS_NAMES)), dtype=float, device=dev)
        sim.pipeline.schedule.add(Stage(name="axia80-plate", fn=self._stage, phase="post_solve"))
        target = sim.pipeline.control.joint_target_q
        self._arm_coords = wp.array(
            ((np.arange(num_worlds) * self.cpw)[:, None] + self.arm[None, :]).ravel(), dtype=wp.int32, device=dev
        )
        self._goal = wp.clone(target)
        self._held = wp.clone(target)
        self._ramp_step = wp.zeros(1, dtype=wp.int32, device=dev)
        schedule = sim.pipeline.schedule
        schedule.add(Stage(name="arm-ramp-begin", fn=self._ramp_begin, phase="before"))
        schedule.add(Stage(name="arm-ramp", fn=self._ramp, phase="pre_solve"))
        schedule.add(Stage(name="arm-ramp-end", fn=self._ramp_end, phase="after"))
        sim.pipeline.invalidate_graph()
        self._targets = target.numpy().copy()
        self.tip_z = self._casing_tip_along_flange()

    def _classify(self, body_labels, spw) -> None:
        model = self.model
        shape_body = model.shape_body.numpy()
        shape_label = [str(s).rsplit("/", 1)[-1] for s in model.shape_label]
        parent, child = model.joint_parent.numpy(), model.joint_child.numpy()
        kids: dict[int, list[int]] = {}
        for p, c in zip(parent, child, strict=True):
            kids.setdefault(int(p), []).append(int(c))
        below, stack = set(), list(kids.get(self.flange, []))
        while stack:
            b = stack.pop()
            if b not in below:
                below.add(b)
                stack.extend(kids.get(b, []))
        root = body_labels.index("base_link")
        robot, stack = {root}, [root]
        while stack:
            b = stack.pop()
            for c in kids.get(b, []):
                if c not in robot:
                    robot.add(c)
                    stack.append(c)
        printer = {i for i, b in enumerate(body_labels) if b in ("case", "door", "handle_body")}
        from axia_twin import TOOL_SIDE_GEOMS

        cls_shape = np.zeros(len(shape_body), dtype=np.int32)
        for s, (b, name) in enumerate(zip(shape_body, shape_label, strict=True)):
            body = int(b) % self.bpw if int(b) >= 0 else -1
            if body in below or (body == self.flange and any(name.startswith(g) for g in TOOL_SIDE_GEOMS)):
                cls_shape[s] = CLASS_TOOL
            elif body in robot:
                cls_shape[s] = CLASS_ARM
            elif body in printer:
                cls_shape[s] = CLASS_PRINTER
            elif b == body_labels.index("plate"):
                cls_shape[s] = CLASS_PLATE
            elif name.startswith("bed"):
                cls_shape[s] = CLASS_BED
            elif name in door_env.TABLE_SHAPES or b == -1:
                cls_shape[s] = CLASS_TABLE
        self.shape_class = cls_shape
        self._cls_shape = wp.array(cls_shape, dtype=wp.int32, device=self.device)
        g2s = self.sim.scene.program.mujoco_solver.mjc_geom_to_newton_shape.numpy()[0]
        self._cls = wp.array([int(cls_shape[s]) if s >= 0 else 0 for s in g2s], dtype=wp.int32, device=self.device)
        fingers = set(door_env.CASING_NAMES) | set(door_env.CASING_FOAM_NAMES)
        is_casing = np.array([int(label in fingers) for label in shape_label], dtype=np.int32)
        self._casing = wp.array([int(is_casing[s]) if s >= 0 else 0 for s in g2s], dtype=wp.int32, device=self.device)
        self.shape_label = shape_label

    def _stage(self, state, dt) -> None:
        del dt
        data = self.solver.mjw_data
        with wp.ScopedDevice(self.device):
            self.mjw.contact_force(self.solver.mjw_model, data, self._ids, True, self._cforce)
        wp.launch(
            _sense, dim=len(self._ids), device=self.device,
            inputs=[
                data.nacon, data.contact.geom, data.contact.worldid, data.contact.pos, self._cforce, self._cls,
                self._casing, state.body_q, self.flange, self.bpw, SENSOR_OFFSET, self._wrench, self._press,
            ],
        )  # fmt: skip
        plate = self.plate
        wp.launch(
            _sheet_sense, dim=(self.n, plate.obstacle_shape.shape[1]), device=self.device,
            inputs=[
                plate.shell.nobs, plate.obstacle_shape, plate.obstacle_press, self._cls_shape, state.body_q, self.flange,
                self.bpw, SENSOR_OFFSET, self._wrench, self._press,
            ],
        )  # fmt: skip
        wp.launch(
            _flange, dim=self.n, device=self.device,
            inputs=[
                self.plate.clamp, state.body_q, self.flange, self.bpw, SENSOR_OFFSET, self._wrench, self._mean,
                self._peak,
            ],
        )  # fmt: skip
        wp.launch(
            _fold, dim=(self.n, len(PRESS_NAMES)), device=self.device,
            inputs=[self._press, self._press_mean, self._press_peak],
        )  # fmt: skip

    # The arm's targets ramp over a control step's substeps, from the last step's to the new ones, as a real UR5's
    # servo interpolates its setpoints. Held for the step, a new target is a step in the stiffened servo's torque at
    # the first substep: on the 12 plate replays it jolted the hand every control step (the plate kicked 120 mm/s in
    # one substep), the pads rang on the plate (the upper one let go of it for a substep in 42% of the gripped
    # steps), and MuJoCo's solver stopped at its iteration cap, where the forces it reports (the pads' contacts, the
    # weld) miss what moved the bodies by 300-1000 N: the single-substep spikes on the Axia80.
    def _ramp_begin(self, state, dt) -> None:
        del state, dt
        wp.launch(
            _arm_goal, dim=len(self._arm_coords), device=self.device,
            inputs=[self._arm_coords, self.sim.pipeline.control.joint_target_q, self._goal, self._ramp_step],
        )  # fmt: skip

    def _ramp(self, state, dt) -> None:
        del state, dt
        wp.launch(
            _arm_ramp, dim=len(self._arm_coords), device=self.device,
            inputs=[self._arm_coords, self._goal, self._held, self._ramp_step, 1.0 / self.substeps,
                    self.sim.pipeline.control.joint_target_q],
        )  # fmt: skip
        wp.launch(_arm_ramp_count, dim=1, device=self.device, inputs=[self._ramp_step])

    def _ramp_end(self, state, dt) -> None:
        del state, dt
        wp.launch(
            _arm_hold, dim=len(self._arm_coords), device=self.device,
            inputs=[self._arm_coords, self._goal, self._held, self.sim.pipeline.control.joint_target_q],
        )  # fmt: skip

    def hold_ramp(self, q: np.ndarray) -> None:
        """Start the arm's next ramp from ``q [n, 6]``: for an arm put at ``q`` at rest, not driven there."""
        held = self._held.numpy()
        held[self._arm_coords.numpy()] = np.asarray(q, dtype=np.float32).ravel()
        self._held.assign(held)

    def contacts(self, world: int = 0, top: int = 8) -> list[tuple[str, str, float]]:
        """The ``top`` largest contacts of ``world`` at the last substep, ``(shape, shape, force [N])`` by label."""
        data = self.solver.mjw_data
        n = int(data.nacon.numpy()[0])
        if n == 0:
            return []
        with wp.ScopedDevice(self.device):
            self.mjw.contact_force(self.solver.mjw_model, data, self._ids[:n], True, self._cforce[:n])
        geom = data.contact.geom.numpy()[:n]
        wid = data.contact.worldid.numpy()[:n]
        f = np.linalg.norm(self._cforce.numpy()[:n, :3], axis=1)
        g2s = self.solver.mjc_geom_to_newton_shape.numpy()[0]
        rows = [
            (self.shape_label[g2s[a]], self.shape_label[g2s[b]], float(x))
            for (a, b), w, x in zip(geom, wid, f, strict=True)
            if w == world and x > 0.1
        ]
        return sorted(rows, key=lambda r: -r[2])[:top]

    def touching(
        self, world: int = 0, within: float = 0.0005, top: int = 6
    ) -> list[tuple[str, str, float, np.ndarray]]:
        """World ``world``'s contacts between a tool or arm shape and the printer or bed (or the plate and the
        printer), at the last substep: ``(shape, shape, signed distance [m], point in the printer's frame [m])``,
        the deepest first."""
        data = self.solver.mjw_data
        n = int(data.nacon.numpy()[0])
        if n == 0:
            return []
        geom, wid = data.contact.geom.numpy()[:n], data.contact.worldid.numpy()[:n]
        dist, pos = data.contact.dist.numpy()[:n], data.contact.pos.numpy()[:n]
        g2s = self.solver.mjc_geom_to_newton_shape.numpy()[0]
        out = []
        for (a, b), w, dd, pp in zip(geom, wid, dist, pos, strict=True):
            if w != world or dd > within:
                continue
            ca, cb = int(self.shape_class[g2s[a]]), int(self.shape_class[g2s[b]])
            lo, hi = min(ca, cb), max(ca, cb)
            if (lo in (CLASS_TOOL, CLASS_ARM) and hi in (CLASS_PRINTER, CLASS_BED)) or (
                lo == CLASS_PRINTER and hi == CLASS_PLATE
            ):
                out.append((self.shape_label[g2s[a]], self.shape_label[g2s[b]], float(dd),
                            base_to_printer(cell.work_to_base(pp - np.array([0.0, 0.0, cell.SURFACE_Z])))))  # fmt: skip
        return sorted(out, key=lambda r: r[2])[:top]

    def set_grip(self, force) -> None:
        """Each world's commanded pinch [N] (one number, or one per world): the drivers' effort limit, so a command
        past closed squeezes the plate's faces with ``force`` and no harder, as the real 2F-85's force setting
        (20 to 235 N) does. The servo's stiffness stays the cell's: it only tracks the closing ramp."""
        import newton

        tau = np.broadcast_to((np.asarray(force, dtype=float) - PINCH_AT_ZERO) / PINCH_PER_TORQUE, (self.n,))
        lim = self.model.joint_effort_limit.numpy().copy()
        for w in range(self.n):
            lim[self.driver_dofs + w * self.dpw_] = tau[w]
        self.model.joint_effort_limit.assign(lim)
        self.solver.notify_model_changed(int(newton.ModelFlags.JOINT_DOF_FORCE_PROPERTIES))

    def stiffen_arm(self, gain: float) -> None:
        """Scale the arm's position servos (ke and kd, every world) by ``gain``: a real UR5 follows its target to a
        millimetre, which the cell's soft servo does not under a pinch's load."""
        import newton

        ke = self.model.joint_target_ke.numpy().copy()
        kd = self.model.joint_target_kd.numpy().copy()
        ds = self.model.joint_qd_start.numpy()
        dofs = np.array([ds[self.joint_labels.index(j)] for j in cell.JOINTS])
        for w in range(self.n):
            ke[dofs + w * self.dpw_] *= gain
            kd[dofs + w * self.dpw_] *= gain
        self.model.joint_target_ke.assign(ke)
        self.model.joint_target_kd.assign(kd)
        self.solver.notify_model_changed(int(newton.ModelFlags.JOINT_DOF_FORCE_PROPERTIES))

    def clear(self) -> None:
        for a in (self._mean, self._peak, self._press_mean, self._press_peak):
            a.zero_()

    def read(self) -> np.ndarray:
        """Each world's wrench on the tool over the last control step [N, N m], ``(n, 6)``, flange axes."""
        return self._mean.numpy() / self.substeps

    def peak(self) -> np.ndarray:
        """The largest absolute value of each axis over a substep since :meth:`clear`, ``(n, 6)``."""
        return self._peak.numpy()

    def presses(self) -> tuple[np.ndarray, np.ndarray]:
        """``(mean, peak)`` since the last :meth:`clear`, of each of :data:`PRESS_NAMES`, ``(n, k)`` [N]."""
        return self._press_mean.numpy() / self.substeps, self._press_peak.numpy()

    def finger_table(self, cmds=FINGER_CMDS, steps: int = 40) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The casings' tips along the flange's z, and the gap between their inner faces, at each driver command, free
        in the air: ``(cmds, tip_z[m], gap[m])``. The four-bar swings the tips as it closes. Leaves world 0's drivers
        at the last command."""
        tips, gaps = [], []
        for c in cmds:
            self._targets[:] = self.sim.pipeline.control.joint_target_q.numpy()
            for w in range(self.n):
                self._targets[w * self.cpw + self.drivers] = c
            self.sim.pipeline.control.joint_target_q.assign(self._targets)
            for _ in range(steps):
                self.sim.step_teleop()
            bq = self.sim.pipeline.state_0.body_q.numpy().reshape(self.n, self.bpw, 7)[0]
            f = bq[self.flange]
            R = _rot(f[3:7])
            tip_pts, inner = [], []
            for b in self.pad_bodies:
                pb = bq[b]
                Rp = _rot(pb[3:7])
                tip_pts.append(float((pb[:3] + Rp @ np.array([0, 0, 0.0445]) - f[:3]) @ R[:, 2]))
                inner.append(float((pb[:3] + Rp @ np.array([0, 0.0004 - 0.0085, 0.02225]) - f[:3]) @ R[:, 0]))
            tips.append(float(np.mean(tip_pts)))
            # the faces that face each other: the casing centres' separation along the closing axis less the thickness
            centres = [
                float((bq[b][:3] + _rot(bq[b][3:7]) @ np.array([0, 0.0004, 0.02225]) - f[:3]) @ R[:, 0])
                for b in self.pad_bodies
            ]
            gaps.append(abs(centres[0] - centres[1]) - 2 * door_env.CASING_HALF[1])
        return np.asarray(cmds, float), np.array(tips), np.array(gaps)

    def _casing_tip_along_flange(self) -> float:
        """How far the casings' tips stand out along the flange's z, the gripper open [m]."""
        bq = self.sim.pipeline.state_0.body_q.numpy()
        f = bq[self.flange]
        z = _rot(f[3:7])[:, 2]
        tops = []
        for b in self.pad_bodies:
            p = bq[b]
            tip = p[:3] + _rot(p[3:7]) @ np.array([0.0, 0.0, door_env.CASING_POS[2] + door_env.CASING_HALF[2]])
            tops.append(float((tip - f[:3]) @ z))
        return float(np.mean(tops))


@wp.kernel
def _arm_goal(coords: wp.array[wp.int32], target: wp.array[float], goal: wp.array[float], step: wp.array[wp.int32]):
    # Before a control step: the targets the caller wrote are where the arm's ramp goes.
    i = coords[wp.tid()]
    goal[i] = target[i]
    if wp.tid() == 0:
        step[0] = 0


@wp.kernel
def _arm_ramp(coords: wp.array[wp.int32], goal: wp.array[float], held: wp.array[float], step: wp.array[wp.int32],
          share: float, target: wp.array[float]):  # fmt: skip
    i = coords[wp.tid()]
    f = wp.min(float(step[0] + 1) * share, 1.0)
    target[i] = held[i] + f * (goal[i] - held[i])


@wp.kernel
def _arm_ramp_count(step: wp.array[wp.int32]):
    step[0] = step[0] + 1


@wp.kernel
def _arm_hold(coords: wp.array[wp.int32], goal: wp.array[float], held: wp.array[float], target: wp.array[float]):
    # After a control step the targets are the caller's again, and the next ramp starts from them.
    i = coords[wp.tid()]
    held[i] = goal[i]
    target[i] = goal[i]


@wp.kernel
def _fold(press: wp.array2d[float], mean: wp.array2d[float], peak: wp.array2d[float]):
    w, k = wp.tid()
    mean[w, k] = mean[w, k] + press[w, k]
    peak[w, k] = wp.max(peak[w, k], press[w, k])
    press[w, k] = 0.0


def _rot(q) -> np.ndarray:
    x, y, z, w = (float(v) for v in q)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


# ---------------------------------------------------------------- the arm's kinematics, the tool horizontal


TIP_Z = 0.2622
"""The casings' tips along the flange's z at the approach command [m]. MEASURED (:meth:`Rig.finger_table`): the
four-bar swings the tips 11 mm out as it closes, from 251 mm open to 262 mm."""

SENSOR_LEVER = TIP_Z - 0.002 - SENSOR_OFFSET
"""From the sensor's tool face to where a pinch on the lip lifts, 2 mm behind the casings' tips, along the flange's z
[m]: 0.2068, not the door cell's TCP (0.1616 from the sensor). A lift force F makes F times this (times the cosine
of the tool's pitch) about the lip's axis at the sensor. MEASURED over the X1E's recorded peels: the moment there
was 1.02 times that plus 0.15 N m (0.10 N m of it the reading's bias in free air at that pose, before the fingers
touch), the twin's 1.00 times it, and about this point the lift's own moment is under 1 mm times the lift in both."""


def printer_dir_to_base(d) -> np.ndarray:
    """A direction in the printer's frame, in ``base``."""
    yaw = printer_door.placement()[1]
    c, s = math.cos(yaw), math.sin(yaw)
    d = np.asarray(d, dtype=float)
    return np.array([c * d[0] - s * d[1], s * d[0] + c * d[1], d[2]])


def base_to_printer(p) -> np.ndarray:
    """Points ``[..., 3]`` in ``base``, in the printer's frame."""
    origin, yaw = printer_door.placement()
    c, sn = math.cos(yaw), math.sin(yaw)
    d = np.asarray(p, dtype=float) - origin
    return np.stack([c * d[..., 0] + sn * d[..., 1], -sn * d[..., 0] + c * d[..., 1], d[..., 2]], axis=-1)


def tool_rotation(pitch_deg: float = 0.0, flip: int = 1, yaw_deg: float = 0.0) -> np.ndarray:
    """The tool's axes in ``base`` for a horizontal tool pointing into the printer, its closing axis vertical.

    The flange's z points into the printer, raised ``pitch_deg`` (the tip up is positive) and turned ``yaw_deg``
    about the vertical. The 2F-85's fingers close along the flange's x (measured: its two casings are apart along
    it), which is up (``flip`` 1) or down (``flip`` -1); the flange's y is then sideways.
    """
    yaw = math.radians(yaw_deg)
    into = printer_dir_to_base((-math.cos(yaw), -math.sin(yaw), 0.0))
    up = np.array([0.0, 0.0, 1.0])
    p = math.radians(pitch_deg)
    z = math.cos(p) * into + math.sin(p) * up
    x = flip * (up - (up @ z) * z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    return np.stack([x, y, z], axis=1)


def tip_pose(q: np.ndarray, tip_z: float = TIP_Z) -> tuple[np.ndarray, np.ndarray]:
    """The tip point ``[N, 3]`` and tool axes ``[N, 3, 3]`` in ``base`` at joints ``q`` ``[N, 6]``."""
    F = door_env.fk_frames(np.asarray(q, dtype=np.float64))[-1]
    return F[:, :3, 3] + F[:, :3, 2] * tip_z, F[:, :3, :3]


def solve_ik(
    p: np.ndarray,
    R: np.ndarray,
    q0: np.ndarray,
    iters: int = 30,
    tol: float = 1e-5,
    tip_z: float = TIP_Z,
    damping: float = 0.02,
) -> tuple[np.ndarray, np.ndarray]:
    """Joints ``[N, 6]`` that put the tip at ``p`` ``[N, 3]`` with axes ``R`` ``[N, 3, 3]``, by damped least squares
    from ``q0``, and the final error's norm ``[N]`` (position, then rotation, in m and rad)."""
    q = np.array(q0, dtype=np.float64)
    eye = np.eye(6) * damping**2
    err = np.zeros(len(q))
    for _ in range(iters):
        frames = door_env.fk_frames(q)
        F = frames[-1]
        pos = F[:, :3, 3] + F[:, :3, 2] * tip_z
        J = np.zeros((len(q), 6, 6))
        for i in range(6):
            z, o = frames[i][:, :3, 2], frames[i][:, :3, 3]
            J[:, :3, i] = np.cross(z, pos - o)
            J[:, 3:, i] = z
        e = np.concatenate([p - pos, door_env._rotvec(R @ np.transpose(F[:, :3, :3], (0, 2, 1)))], 1)
        err = np.linalg.norm(e, axis=1)
        if err.max() < tol:
            break
        Jt = np.transpose(J, (0, 2, 1))
        dq = np.einsum("nij,nj->ni", Jt, np.linalg.solve(J @ Jt + eye, e[..., None])[..., 0])
        q = q + np.clip(dq, -0.3, 0.3)
    return q, err


UR_LIMIT = np.radians(360.0)
"""The UR5's joint range, +-360 degrees each [rad]."""

JOINT_BOX_DEG = np.array([cell.JOINT_MIN_DEG, cell.JOINT_MAX_DEG])
"""The box the cube skill was proven inside on this cell (``engineered.yaml``) [deg]: a tighter bound than the UR's,
for what the real run's safety refuses. The plate's poses are far outside it, as the door's were."""

SEEDS_DEG = (
    (-9.0, -110.0, -37.0, -122.0, 90.0, -9.0),
    (0.0, -90.0, -90.0, -90.0, 90.0, 0.0),
    (-20.0, -70.0, -100.0, -100.0, 90.0, 0.0),
    (-9.0, -60.0, -80.0, -130.0, 90.0, -9.0),
    (-9.0, -100.0, -60.0, -110.0, -90.0, -9.0),
    (30.0, -90.0, -90.0, -90.0, -90.0, 0.0),
)
"""Starting joints for the IK [deg]: the cell's home, the standard pose, and others with the elbow up and the wrist
turned either way."""


def solve_pose(p: np.ndarray, R: np.ndarray, seeds=SEEDS_DEG, tip_z: float = TIP_Z) -> tuple[np.ndarray, float]:
    """The best IK solution for one pose over the seeds: ``(q, residual)``, preferring the least travel of the base,
    shoulder, elbow and first wrist joints from home (the first seed); the last two wrist joints turn freely."""
    best, home = None, np.radians(seeds[0])[:4]
    travel = lambda q: float(np.linalg.norm(q[:4] - home))  # noqa: E731
    for s in seeds:
        q, e = solve_ik(p[None], R[None], np.radians(s)[None], iters=80, tip_z=tip_z)
        if e[0] < 2e-4 and (best is None or travel(q[0]) < travel(best[0])):
            best = (q[0], float(e[0]))
    return best if best is not None else (np.radians(seeds[0]), 1.0)


# ---------------------------------------------------------------- how close the arm and the plate come to the case


class Clearance:
    """The closest approach of the robot's collision shapes, and of the plate's proxy body, to the printer's.

    The robot is its shapes' mesh vertices and box corners; the printer is each collision shape's oriented box (the
    case's shapes are boxes, the handle a cylinder taken by its box); the plate is its outline, a point every 5 mm.
    The distance is a box's signed one, taken at the points only: a thin shape grazing a box's face between two
    points reads a little high, by under the vertex spacing of the meshes (a few millimetres).
    """

    def __init__(self, rig: Rig) -> None:
        import newton

        model = rig.model
        self.rig = rig
        flags = model.shape_flags.numpy()
        collide = (flags & int(newton.ShapeFlags.COLLIDE_SHAPES)) != 0
        body = model.shape_body.numpy()
        xf = model.shape_transform.numpy()
        scale = model.shape_scale.numpy()
        kind = model.shape_type.numpy()
        self.robot_pts, self.robot_body, self.robot_xf = [], [], []
        self.boxes = []  # (body, centre, half, rotation) in the body's frame
        for s in range(rig.shape_class.size):
            cl = int(rig.shape_class[s])
            if not collide[s] or cl not in (CLASS_TOOL, CLASS_ARM, CLASS_PRINTER) or not 0 <= int(body[s]) < rig.bpw:
                continue  # world 0's shapes only: every world's are the same, posed by its own bodies in measure()
            pts = self._points(model, s, kind[s], scale[s])
            if pts is None:
                continue
            b = int(body[s]) % rig.bpw
            t, q = xf[s][:3], xf[s][3:7]
            local = pts @ _rot(q).T + t
            if cl == CLASS_PRINTER:
                lo, hi = local.min(0), local.max(0)
                self.boxes.append((b, 0.5 * (lo + hi), 0.5 * (hi - lo)))
            else:
                self.robot_pts.append(local)
                self.robot_body.append(np.full(len(local), b))
        self.robot_pts = np.concatenate(self.robot_pts)
        self.robot_body = np.concatenate(self.robot_body)
        rim = []
        for x0, x1, y0, y1 in plate_outline():
            ex, ey = np.linspace(x0, x1, int((x1 - x0) / 0.005) + 2), np.linspace(y0, y1, int((y1 - y0) / 0.005) + 2)
            for x, y in ((ex, np.full_like(ex, y0)), (ex, np.full_like(ex, y1)),
                         (np.full_like(ey, x0), ey), (np.full_like(ey, x1), ey)):  # fmt: skip
                rim.append(np.stack([x, y, np.zeros_like(x)], 1))
        self.plate_pts = np.concatenate(rim)  # the rectangles' edges, shared ones twice
        self.plate_body = rig.pad_bodies and body_index(rig, "plate")

    @staticmethod
    def _points(model, s, kind, scale):
        import newton

        if kind == int(newton.GeoType.BOX):
            h = scale
            return np.array([[x, y, z] for x in (-h[0], h[0]) for y in (-h[1], h[1]) for z in (-h[2], h[2])])
        mesh = model.shape_source[s]
        if mesh is None:
            return None
        return np.asarray(mesh.vertices, dtype=np.float64) * scale

    def measure(self, body_q: np.ndarray, world: int) -> tuple[float, float, float]:
        """``(arm, plate, door)``: the robot's and the plate's closest distances to the case's boxes [m], and the
        robot's to the door's, at this world's ``body_q`` (the whole array)."""
        bq = body_q.reshape(-1, 7) if body_q.ndim == 1 else body_q
        base = world * self.rig.bpw

        def world_pts(pts, bodies):
            out = np.empty_like(pts)
            for b in np.unique(bodies):
                m = bodies == b
                f = bq[base + int(b)]
                out[m] = pts[m] @ _rot(f[3:7]).T + f[:3]
            return out

        robot = world_pts(self.robot_pts, self.robot_body)
        plate_f = bq[base + self.plate_body]
        plate = self.plate_pts @ _rot(plate_f[3:7]).T + plate_f[:3]
        arm_case, plate_case, arm_door = np.inf, np.inf, np.inf
        for b, c, h in self.boxes:
            f = bq[base + b]
            R = _rot(f[3:7])
            centre = f[:3] + R @ c
            for pts, name in ((robot, "arm"), (plate, "plate")):
                d = (pts - centre) @ R
                out = np.abs(d) - h
                dist = np.where(np.all(out < 0, 1), out.max(1), np.linalg.norm(np.maximum(out, 0), axis=1)).min()
                is_door = b != 0 and self.rig.body_names[b] in ("door", "handle_body")
                if name == "arm" and is_door:
                    arm_door = min(arm_door, dist)
                elif name == "arm":
                    arm_case = min(arm_case, dist)
                elif not is_door:
                    plate_case = min(plate_case, dist)
        return float(arm_case), float(plate_case), float(arm_door)


def table_gap(self, body_q: np.ndarray, world: int, skip=("base_link", "shoulder_link")) -> float:
    """The lowest point of the robot over the table's top [m], not counting the base and the shoulder that stand on it."""
    bq = body_q.reshape(-1, 7)
    base = world * self.rig.bpw
    low = np.inf
    for b in np.unique(self.robot_body):
        if self.rig.body_names[int(b)] in skip:
            continue
        m = self.robot_body == b
        f = bq[base + int(b)]
        z = (self.robot_pts[m] @ _rot(f[3:7]).T + f[:3])[:, 2]
        low = min(low, float(z.min()))
    return low - cell.SURFACE_Z


Clearance.table_gap = table_gap


def body_index(rig: Rig, name: str) -> int:
    return rig.body_names.index(name)


# ---------------------------------------------------------------- the scripted pinch and lift


@dataclass(frozen=True)
class Motion:
    """The scripted pinch-and-lift: where the tip goes and how fast, all in the printer's frame.

    ``pitch_deg`` tips the tool's nose up (positive): -4 lifts the lower finger's follower link clear of the case's
    sill, which at 0 it rests on at about 100 N from the bite until the fingers close. ``yaw_deg`` turns the tool about
    the vertical; ``flip`` is which way
    the fingers' closing axis points (1 up). ``bite`` is how far the casings' tips reach past the plate's front edge.
    """

    pitch_deg: float = -4.0
    yaw_deg: float = 0.0
    flip: int = 1
    bite: float = 0.005
    start_out: float = 0.08
    fast: float = 0.05
    slow: float = 0.02
    settle: float = 0.6
    close_time: float = 0.8
    squeeze_time: float = 0.4
    hold: float = 0.6
    lift: float = 0.06
    lift_speed: float = LIFT_SPEED
    pull: float = 0.30
    pull_speed: float = 0.04
    grip_cmd: float = GRIP_CMD
    open_cmd: float = APPROACH_GAP_DRIVER


ARM_GAIN = 20.0
"""The routine's scale on the arm's servo gains: a real UR5 follows its target to about a millimetre, where the cell's
servo sags 5 to 20 mm under a pinch and a lift. The plate replays used the same 20."""

PHASES = ("settle", "approach", "bite", "close", "lift", "pull", "end")


def timeline(motion: Motion, pinch_y: np.ndarray, dt: float) -> dict[str, np.ndarray]:
    """The tip's path ``tip[T, n, 3]`` (printer frame), the gripper command ``grip[T]`` and the phase ``phase[T]``."""
    n = len(pinch_y)
    x_f, z_p = plate_front_x(), BED_TOP_Z + 0.5 * CONTACT_THICKNESS
    x_in = x_f - motion.bite + 0.5 * 2 * door_env.CASING_HALF[0] * abs(math.sin(math.radians(motion.yaw_deg)))
    x_pre = x_f + 0.01
    x0 = motion.start_out
    segs = []  # (phase, duration, x0, x1, z0, z1, grip0, grip1)
    segs.append((0, motion.settle, x0, x0, z_p, z_p, motion.open_cmd, motion.open_cmd))
    segs.append((1, (x0 - x_pre) / motion.fast, x0, x_pre, z_p, z_p, motion.open_cmd, motion.open_cmd))
    segs.append((2, (x_pre - x_in) / motion.slow, x_pre, x_in, z_p, z_p, motion.open_cmd, motion.open_cmd))
    segs.append((3, 0.3, x_in, x_in, z_p, z_p, motion.open_cmd, motion.open_cmd))
    segs.append((3, motion.close_time, x_in, x_in, z_p, z_p, motion.open_cmd, CLOSED_CMD))
    segs.append((3, motion.squeeze_time, x_in, x_in, z_p, z_p, CLOSED_CMD, motion.grip_cmd))
    segs.append((3, motion.hold, x_in, x_in, z_p, z_p, motion.grip_cmd, motion.grip_cmd))
    segs.append(
        (4, motion.lift / motion.lift_speed, x_in, x_in, z_p, z_p + motion.lift, motion.grip_cmd, motion.grip_cmd)
    )
    segs.append((4, 0.3, x_in, x_in, z_p + motion.lift, z_p + motion.lift, motion.grip_cmd, motion.grip_cmd))
    segs.append((5, motion.pull / motion.pull_speed, x_in, x_in + motion.pull, z_p + motion.lift, z_p + motion.lift,
                 motion.grip_cmd, motion.grip_cmd))  # fmt: skip
    segs.append((6, 0.3, x_in + motion.pull, x_in + motion.pull, z_p + motion.lift, z_p + motion.lift,
                 motion.grip_cmd, motion.grip_cmd))  # fmt: skip
    xs, zs, gs, ph = [], [], [], []
    for phase, dur, a, b, c, d, g0, g1 in segs:
        k = max(int(round(dur / dt)), 1)
        u = (np.arange(k) + 1) / k
        xs.append(a + (b - a) * u)
        zs.append(c + (d - c) * u)
        gs.append(g0 + (g1 - g0) * u)
        ph.append(np.full(k, phase))
    x, z, g, ph = (np.concatenate(v) for v in (xs, zs, gs, ph))
    tip = np.zeros((len(x), n, 3))
    tip[:, :, 0] = x[:, None]
    tip[:, :, 1] = np.asarray(pinch_y)[None, :]
    tip[:, :, 2] = z[:, None]
    return {"tip": tip, "grip": g, "phase": ph}


def joint_path(motion: Motion, tip: np.ndarray, tip_z: float = TIP_Z) -> tuple[np.ndarray, float]:
    """The joints that follow ``tip[T, n, 3]``, the tool held at ``motion``'s pose: ``(q[T, n, 6], worst residual)``."""
    R = tool_rotation(motion.pitch_deg, motion.flip, motion.yaw_deg)
    n = tip.shape[1]
    base = np.array([[printer_door.printer_point_in_base(p) for p in row] for row in tip[[0]]])[0]
    q0 = np.stack([solve_pose(p, R, tip_z=tip_z)[0] for p in base])
    path, worst = [], 0.0
    q = q0
    for row in tip:
        p = np.array([printer_door.printer_point_in_base(v) for v in row])
        q, err = solve_ik(p, np.broadcast_to(R, (n, 3, 3)).copy(), q, iters=6, tip_z=tip_z)
        worst = max(worst, float(err.max()))
        path.append(q.copy())
    return np.array(path), worst


CORNER_RIGHT_Y = 0.5 * PLATE_SIDE - door_env.CASING_HALF[0] - 0.001
"""The front-right corner pinch, the door-free one: the casing's 36 mm side 1 mm in from the plate's right edge (right
looking at the door is +y) [m]. The lip runs to that edge. The plate has no lip at the left corner, so the real plate
has nothing there to pinch and the scene does not try."""
MIDDLE_Y = 0.0


def _set_start(sim, rig: Rig, q0: np.ndarray, grip: float) -> None:
    """Every world's arm at ``q0 [n, 6]`` and its fingers at ``grip``, at rest; the plate seated."""
    import newton

    pipe = sim.pipeline
    jq = pipe.state_0.joint_q.numpy().copy()
    jqd = np.zeros(sim.model.joint_dof_count, dtype=np.float32)
    for w in range(rig.n):
        jq[w * rig.cpw + rig.arm] = q0[w]
        jq[w * rig.cpw + rig.drivers] = grip
    for state in (pipe.state_0, pipe.state_1):
        state.joint_q.assign(jq)
        state.joint_qd.assign(jqd)
    newton.eval_fk(sim.model, pipe.state_0.joint_q, pipe.state_0.joint_qd, pipe.state_0)
    wp.copy(pipe.state_1.body_q, pipe.state_0.body_q)
    wp.copy(pipe.state_1.body_qd, pipe.state_0.body_qd)
    mark = getattr(pipe, "mark_dirty", None)
    if callable(mark):
        mark()
    for w in range(rig.n):
        rig.plate.reset(pipe, None, world=w)
    rig._targets[:] = pipe.control.joint_target_q.numpy()
    rig.hold_ramp(q0)


def _write_targets(sim, rig: Rig, q: np.ndarray, grip: float) -> None:
    base = (np.arange(rig.n) * rig.cpw)[:, None]
    rig._targets[(base + rig.arm[None, :]).ravel()] = q.ravel()
    rig._targets[(base + rig.drivers[None, :]).ravel()] = np.repeat(
        np.broadcast_to(np.asarray(grip, float), (rig.n,)), 2
    )
    sim.pipeline.control.joint_target_q.assign(rig._targets)


DEFAULT_MOTION = Motion()


def run(
    pinch_y,
    motion: Motion = DEFAULT_MOTION,
    *,
    clip: str | None = None,
    clip_every: int = 3,
    settle_steps: int = 60,
    clearance_worlds: int = 2,
    camera=None,
    verbose: bool = True,
    debug_every: int = 0,
    grip_force=GRIP_FORCE,
    plate_kwargs: dict | None = None,
    trim: bool = True,
) -> dict:
    """Run the scripted pinch-and-lift in ``len(pinch_y)`` worlds, world ``i`` pinching at ``pinch_y[i]``.

    Returns the per-control-step records (``wrench`` is the Axia80's mean over the step, flange axes, ``peak`` the
    largest substep value per axis in that step, ``mode`` the plate's mode, and so on) and the run's summary.
    With ``clip``, world 0 is rendered every ``clip_every`` control steps into that file (a webp).
    """
    pinch_y = np.asarray(pinch_y, dtype=float)
    n = len(pinch_y)
    sim = build(n, plate_kwargs=plate_kwargs)
    rig = Rig(sim, n)
    rig.set_grip(grip_force)
    clear = Clearance(rig)
    dt = 1.0 / 50.0
    tl = timeline(motion, pinch_y, dt)
    R_goal = np.broadcast_to(tool_rotation(motion.pitch_deg, motion.flip, motion.yaw_deg), (n, 3, 3)).copy()
    cmds, tips, _ = rig.finger_table()
    tip_z = lambda g: float(np.interp(g, cmds, tips))  # noqa: E731
    q_path, worst = joint_path(motion, tl["tip"][:1], tip_z=tip_z(tl["grip"][0]))
    q_cmd = [q_path[0]]
    _set_start(sim, rig, q_path[0], tl["grip"][0])
    _write_targets(sim, rig, q_path[0], tl["grip"][0])
    for _ in range(settle_steps):
        sim.step_teleop()
    rig.clear()
    T = len(tl["grip"])
    t_close = int(np.flatnonzero(tl["grip"] > tl["grip"][0] + 1e-9)[0])
    offset = np.zeros((n, 3))
    q_now = q_path[0]
    keys = ("wrench", "peak", "mode", "grip", "plate_pos", "plate_quat", "q", "faults", "press",
            "press_peak", "attached")  # fmt: skip
    rec = {k: [] for k in keys}
    rec["clear"] = []
    frames = []
    if clip:
        camera = camera or default_camera()
    for t in range(T):
        if trim and t < t_close:  # the servo's sag and the gripper's own offset: walk the target until the tip is on it
            act = base_to_printer(
                tip_pose(sim.pipeline.state_0.joint_q.numpy().reshape(n, rig.cpw)[:, rig.arm], tip_z(tl["grip"][t]))[0]
            )
            offset += 0.5 * (tl["tip"][t] - act)
            offset = np.clip(offset, -0.01, 0.01)
        p = np.array([[printer_door.printer_point_in_base(v) for v in row] for row in (tl["tip"][t] + offset)[None]])[0]
        q_now, err = solve_ik(p, R_goal, q_now, iters=6, tip_z=tip_z(tl["grip"][t]))
        worst = max(worst, float(err.max()))
        q_cmd.append(q_now.copy())
        _write_targets(sim, rig, q_now, tl["grip"][t])
        sim.step_teleop()
        rd = rig.plate.readings()
        bq = sim.pipeline.state_0.body_q.numpy().reshape(n, rig.bpw, 7)
        jq = sim.pipeline.state_0.joint_q.numpy().reshape(n, rig.cpw)
        pm, pk = rig.presses()
        wrench = rig.read()
        rec["wrench"].append(wrench)
        rec["peak"].append(rig.peak())
        rec["press"].append(pm)
        rec["press_peak"].append(pk)
        rig.clear()
        rec["mode"].append(rd["phase"])
        rec["grip"].append(rd["grip"])
        rec["attached"].append(rd["attached_area"])
        rec["faults"].append(rd["faults"])
        pp, pq = rig.plate.pose()
        rec["plate_pos"].append(pp)
        rec["plate_quat"].append(pq)
        rec["q"].append(jq[:, rig.arm].copy())
        if t % 5 == 0:
            rec["clear"].append([clear.measure(bq[w], 0) for w in range(min(clearance_worlds, n))])
        else:
            rec["clear"].append(rec["clear"][-1])
        if clip and t % clip_every == 0:
            frames.append(render_world0(sim, camera))
        if verbose and debug_every and t % debug_every == 0:
            for w in range(min(n, 2)):
                print(f"   w{w} contacts:", rig.contacts(w, 5))
        if verbose and t % 100 == 0:
            print(
                f"  t={t * dt:5.1f}s phase={PHASES[tl['phase'][t]]:8s} phase={rd['phase'][:4]} "
                f"F={np.abs(rec['wrench'][-1][:, :3]).max():6.1f} N tau={np.abs(rec['wrench'][-1][:, 3:]).max():5.2f} N m"
            )
    out = {k: np.array(v) for k, v in rec.items()}
    out.update(
        phase=tl["phase"],
        grip_cmd=tl["grip"],
        tip_cmd=tl["tip"],
        q_cmd=np.array(q_cmd[1:]),
        ik_residual=worst,
        dt=dt,
        trim=offset,
        pinch_y=pinch_y,
        rig=rig,
        sim=sim,
        motion=motion,
    )
    if clip:
        save_clip(frames, clip, fps=int(round(1.0 / (dt * clip_every))))
    return out


# ---------------------------------------------------------------- the plate-removal routine

CAMERA_X_IS_FLANGE_X = True
"""The D415's image x axis is the flange's x axis to 0.3 deg (:data:`cell.T_FLANGE_CAM`, first row). So with the flange's
x level the camera is horizontal, and the 2F-85's fingers (which close along the flange's x) close sideways; with the
flange's x vertical they close up and down."""


@dataclass(frozen=True)
class Routine:
    """The user's scripted plate removal (2026-12-17), every number named. Printer frame; ``s`` is a distance along the
    flange's z (into the printer), zero at the bite point: the casings' tips ``bite`` past the lip's front edge.

    1. ``approach``: the tool roll is ``roll_sign * camera_roll_deg`` about the flange's z (the camera's x axis level),
       the jaws open to ``approach_gap``; the tip goes from ``start_dist`` to ``standoff`` in front of the bite point.
    2. ``turn`` the tool ``camera_roll_deg`` about the flange's z (fingers vertical) at ``turn_rate_deg``, then
       ``forward`` along the flange's z to the bite.
    3. ``pinch`` the lip at ``pinch_y`` (0: the plate's centre), ``lift1`` 4.5 cm (the real demos lifted the edge 4 to 5
       cm before they re-gripped).
    4. ``release`` and ``open`` the jaws ``opening`` past the pinch's closure while the hand rises so the lower pad's
       inner face stays ``support_gap`` under the lifted lip (the sheet, let go, rests on it), then ``advance`` along
       the flange's z until the pads' whole area (``pad_depth`` + ``over_margin``) is past the plate's front edge.
    5. ``close2`` the gripper at the plate at the first close's speed (the hand sinking as it closes), ``lift2``
       until the plate separates (the sim's CARRIED mode, or ``lift2_cap``), ``carried_hold`` with the hand rising
       ``carry_clear`` more so the plate's rear edge clears the bed.
    6. ``pull`` back along the flange's -z until the plate's rear is ``pull_clear`` out of the case's front plane.
    """

    pitch_deg: float = -4.0
    pinch_y: float = 0.0
    roll_sign: int = 1
    camera_roll_deg: float = 90.0
    start_dist: float = 0.15
    standoff: float = 0.04
    bite: float = 0.002
    approach_gap: float = 0.060
    approach_speed: float = 0.04
    turn_rate_deg: float = 15.0
    forward_speed: float = 0.02
    settle: float = 0.6
    close_time: float = 1.2
    """The first close, from ``approach_gap`` to closed [s]. The second closes at the same speed: a real 2F-85 runs at
    its speed setting whatever the distance, and on contact its force builds as fast as the command runs past."""
    squeeze_time: float = 0.4
    hold: float = 0.6
    lift1: float = 0.045
    """How far the first pinch lifts the lip before the re-grip [m]. The real demos lifted it 4 to 5 cm. At 3 cm the re-grip
    caught the free sheet late in 6 of 8 hands perturbed by 1 mm and 0.5 deg, and the sheet came away skewed by up to 9 deg
    or dropped; at 4.5 cm all 8 carried it square (yaw under 1 deg)."""
    lift_speed: float = 0.02
    release_time: float = 0.3
    opening: float = 0.010
    """How far the jaws open past the pinch's closure (the plate's thickness) for the re-grip [m]. The user said 10 cm;
    the 2F-85 opens 85 mm at most, and past about 40 mm its upper finger's links meet the case's top rim over the
    lifted lip."""
    open_time: float = 1.5
    support_gap: float = 0.0
    pad_depth: float = 2 * door_env.CASING_HALF[2]
    over_margin: float = 0.004
    advance_speed: float = 0.02
    lift2_cap: float = 0.15
    lift2_speed: float = 0.02
    carried_hold: float = 0.5
    carry_clear: float | tuple[float, ...] = 0.004
    """How far the hand rises past the separation height while the plate is carried, before the pull [m], one number or
    one per world. The plate's rear edge leaves the magnet last, so at the separation it still just grazes the bed; this
    lifts it clear of the bed for the pull-out."""
    carry_y: float | tuple[float, ...] | None = None
    """How far the hand moves sideways (+y, toward the handle) while the plate is carried, before the pull [m], one
    number or one per world. ``None`` centres the plate in the door's opening at the door angle the scene is built
    with (:func:`door_centre_y`)."""
    carry_y_speed: float = 0.02
    pull_speed: float = 0.04
    pull_clear: float = 0.03
    end_hold: float = 0.4
    grip_cmd: float = GRIP_CMD
    closed_cmd: float = CLOSED_CMD
    regrip: bool = True
    """Steps 4 and 5: open, advance and close again. ``False`` keeps the first pinch and lifts it on to separation."""
    lower_pad_under_lip: bool = True
    """Keep the lower pad's inner face under the lifted lip while opening (``False``: open about the lip's height)."""
    peel_tilt: float | tuple[float, ...] = 0.0
    """How far the tool tips its nose down while it lifts the gripped plate off the bed, one number or one per world:
    a share of the slope from the bite point down to the plate's rear edge. At 1 the held edge lies along that chord
    and the pads put no moment into the sheet, so its rear rests on the bed as on a hinge and never lifts. The user,
    2026-12-21: held level, the sheet bends hard at the pads, and its rear flicks off the bed and lands back."""
    peel_tilt_deg: float | tuple[float, ...] = 0.0
    """More nose-down tilt on top of ``peel_tilt`` [deg], one number or one per world: a preload that presses the sheet
    toward the bed (the user, 2026-12-21: 2 to 10 deg). The tool turns about the casings' tips at ``turn_rate_deg`` at
    most, and back to ``pitch_deg`` once ``peel_level_area`` is all that is left on the bed, the plate is carried, or
    the jaws open for the re-grip; coming back level turns the rear up off the bed."""
    peel_level_area: float = 5.0e-4
    """The sheet's area on the bed [m^2] under which the nose comes back to ``pitch_deg``: the sheet no longer lies flat
    on the bed anywhere, only its rear edge rests on it (the user's "no part of the plate tangent to the bed", 2026-12-21).
    The rear edge's line along the whole width reads about 3 cm^2."""


ROUTINE_PHASES = ("settle", "approach", "turn", "forward", "pinch", "lift1", "open", "advance", "close2", "lift2",
                  "carried", "pull", "end")  # fmt: skip
"""The routine's phases in order; a record's ``phase`` indexes these."""


def routine_dir(r: Routine) -> np.ndarray:
    """The flange's z in the printer frame, a unit vector: into the printer, raised ``pitch_deg``."""
    p = math.radians(r.pitch_deg)
    return np.array([-math.cos(p), 0.0, math.sin(p)])


def rolled_rotation(r: Routine, roll_deg, tilt_deg=0.0) -> np.ndarray:
    """The tool's axes in ``base`` with the tool turned ``roll_deg`` about its own z from fingers-vertical and its nose
    tipped ``tilt_deg`` up from ``pitch_deg``: ``[n, 3, 3]`` for per-world arrays."""
    a = np.radians(np.atleast_1d(np.asarray(roll_deg, float)))
    tilt = np.broadcast_to(np.asarray(tilt_deg, float), a.shape)
    base = np.stack([tool_rotation(r.pitch_deg + t, 1, 0.0) for t in tilt])
    c, s = np.cos(a), np.sin(a)
    Rz = np.zeros((len(a), 3, 3))
    Rz[:, 0, 0], Rz[:, 0, 1], Rz[:, 1, 0], Rz[:, 1, 1], Rz[:, 2, 2] = c, -s, s, c, 1.0
    return base @ Rz


def _rotvec_matrix(rv) -> np.ndarray:
    """Rotation matrices ``[n, 3, 3]`` of rotation vectors ``rv`` ``[n, 3]`` [rad] (Rodrigues)."""
    rv = np.asarray(rv, float)
    th = np.linalg.norm(rv, axis=1)
    k = rv / np.where(th > 0, th, 1.0)[:, None]
    K = np.zeros((len(rv), 3, 3))
    K[:, 0, 1], K[:, 0, 2], K[:, 1, 0], K[:, 1, 2], K[:, 2, 0], K[:, 2, 1] = (
        -k[:, 2],
        k[:, 1],
        k[:, 2],
        -k[:, 0],
        -k[:, 1],
        k[:, 0],
    )
    s, c = np.sin(th)[:, None, None], np.cos(th)[:, None, None]
    return np.eye(3)[None] + s * K + (1.0 - c) * (K @ K)


def seeded_jitter(n: int, seed: int = 0, pos: float = 0.001, angle_deg: float = 0.5) -> np.ndarray:
    """``[n, 6]`` hand offsets for :func:`run_routine`: each of x, y, z uniform in ``+-pos`` [m] and each rotation
    component uniform in ``+-angle_deg``. World 0 is left at the nominal pose."""
    rng = np.random.default_rng(seed)
    out = np.concatenate([rng.uniform(-pos, pos, (n, 3)), np.radians(rng.uniform(-angle_deg, angle_deg, (n, 3)))], 1)
    out[0] = 0.0
    return out


def sheet_yaw(shell) -> np.ndarray:
    """Each world's yaw of the sheet [deg]: the mean slope of its two long edges (the first and last rows of nodes)
    in the plate's frame, ``[n]``. Zero for a sheet lying square."""
    pos = shell.positions()
    ex = shell.grid.exists
    angles = []
    for j in (0, ex.shape[0] - 1):
        cols = np.flatnonzero(ex[j])
        row = pos[:, j, cols, :2]
        angles.append(np.arctan2(row[:, -1, 1] - row[:, 0, 1], row[:, -1, 0] - row[:, 0, 0]))
    return np.degrees(0.5 * (angles[0] + angles[1]))


def routine_script(r: Routine, bed_z: float, gap_of, cmd_of_gap, dt: float) -> dict:
    """The fixed part of the routine, up to the second grip's hold: per control step the tip in the printer frame
    (``[T, 3]``), the tool roll [deg], the gripper command and the phase. ``bed_z`` is the pad's top as the script
    believes it; ``gap_of(cmd)`` the casings' inner gap [m] at a driver command, ``cmd_of_gap`` its inverse."""
    d = routine_dir(r)
    lip_z = bed_z + 0.5 * CONTACT_THICKNESS
    # the bite point: the tip is ``bite`` past the lip's front along the flange's z, at the lip's mid height
    bite_pt = np.array([plate_front_x(), r.pinch_y, lip_z]) + d * r.bite
    roll0 = r.roll_sign * r.camera_roll_deg
    g_app = float(cmd_of_gap(r.approach_gap))
    g_open = float(cmd_of_gap(CONTACT_THICKNESS + r.opening))

    # the hand's height while the jaws open or close under a lifted lip: the lower pad's inner face stays put
    def support_dz(g):
        if not r.lower_pad_under_lip:
            return r.lift1
        return r.lift1 - r.support_gap + 0.5 * max(float(gap_of(g)) - CONTACT_THICKNESS, 0.0)

    segs = []  # (phase, duration, s0, s1, roll0, roll1, g0, g1, dz kind: float, or "support")
    s_start, s_stand = -r.start_dist, -r.standoff
    s_adv = r.pad_depth + r.over_margin - r.bite if r.regrip else 0.0
    segs.append((0, r.settle, s_start, s_start, roll0, roll0, g_app, g_app, 0.0))
    segs.append((1, (s_stand - s_start) / r.approach_speed, s_start, s_stand, roll0, roll0, g_app, g_app, 0.0))
    segs.append((2, abs(roll0) / r.turn_rate_deg, s_stand, s_stand, roll0, 0.0, g_app, g_app, 0.0))
    segs.append((3, (0.0 - s_stand) / r.forward_speed, s_stand, 0.0, 0.0, 0.0, g_app, g_app, 0.0))
    segs.append((4, 0.3, 0.0, 0.0, 0.0, 0.0, g_app, g_app, 0.0))
    segs.append((4, r.close_time, 0.0, 0.0, 0.0, 0.0, g_app, r.closed_cmd, 0.0))
    segs.append((4, r.squeeze_time, 0.0, 0.0, 0.0, 0.0, r.closed_cmd, r.grip_cmd, 0.0))
    segs.append((4, r.hold, 0.0, 0.0, 0.0, 0.0, r.grip_cmd, r.grip_cmd, 0.0))
    segs.append((5, r.lift1 / r.lift_speed, 0.0, 0.0, 0.0, 0.0, r.grip_cmd, r.grip_cmd, ("ramp", 0.0, r.lift1)))
    segs.append((5, 0.3, 0.0, 0.0, 0.0, 0.0, r.grip_cmd, r.grip_cmd, r.lift1))
    if r.regrip:
        segs.append((6, r.release_time, 0.0, 0.0, 0.0, 0.0, r.grip_cmd, r.closed_cmd, "support"))
        segs.append((6, r.open_time, 0.0, 0.0, 0.0, 0.0, r.closed_cmd, g_open, "support"))
        segs.append((7, s_adv / r.advance_speed, 0.0, s_adv, 0.0, 0.0, g_open, g_open, "support"))
        segs.append((7, 0.3, s_adv, s_adv, 0.0, 0.0, g_open, g_open, "support"))
        close2_time = r.close_time * (r.closed_cmd - g_open) / (r.closed_cmd - g_app)
        segs.append((8, close2_time, s_adv, s_adv, 0.0, 0.0, g_open, r.closed_cmd, "support"))
        segs.append((8, r.squeeze_time, s_adv, s_adv, 0.0, 0.0, r.closed_cmd, r.grip_cmd, "support"))
        segs.append((8, r.hold, s_adv, s_adv, 0.0, 0.0, r.grip_cmd, r.grip_cmd, "support"))
    s, dz, roll, g, ph = [], [], [], [], []
    for phase, dur, a, b, ra, rb, g0, g1, kind in segs:
        k = max(int(round(dur / dt)), 1)
        u = (np.arange(k) + 1) / k
        gg = g0 + (g1 - g0) * u
        s.append(a + (b - a) * u)
        roll.append(ra + (rb - ra) * u)
        g.append(gg)
        ph.append(np.full(k, phase))
        if kind == "support":
            dz.append(np.array([support_dz(x) for x in gg]))
        elif isinstance(kind, tuple):
            dz.append(kind[1] + (kind[2] - kind[1]) * u)
        else:
            dz.append(np.full(k, float(kind)))
    s, dz, roll, g, ph = (np.concatenate(v) for v in (s, dz, roll, g, ph))
    tip = bite_pt[None] + d[None] * s[:, None] + np.array([0.0, 0.0, 1.0])[None] * dz[:, None]
    return {"tip": tip, "roll": roll, "grip": g, "phase": ph, "dz": dz, "s": s, "bite_pt": bite_pt, "dir": d,
            "s_adv": s_adv, "dz_end": float(dz[-1])}  # fmt: skip


ROUTINE_CAMERA_EYE = (-0.10, -0.42, 1.32)
"""Back and up from the plate's path, so the pulled plate (its centre at x = 0.23 at the end, 0.56 at the start)
stays in the picture to the end of the clip."""


def _routine_camera():
    return default_camera(eye=ROUTINE_CAMERA_EYE, target=(0.40, 0.0, 1.03))


DEFAULT_ROUTINE = Routine()


def run_routine(
    r: Routine = DEFAULT_ROUTINE,
    *,
    n: int = 1,
    bed_true=None,
    p0=13.0e3,
    clip: str | None = None,
    clip_every: int = 6,
    verbose: bool = True,
    grip_force=GRIP_FORCE,
    max_extra_steps: int = 2400,
    foam: bool = False,
    stop_phase: int | None = None,
    y_off=0.0,
    jitter=None,
    door_deg: float = DOOR_DEG,
    arm_gain: float = ARM_GAIN,
    protective_stop: bool = False,
    camera=None,
    clearance_every: int = 5,
) -> dict:
    """Run :class:`Routine` in ``n`` worlds of one scene whose pad stands ``bed_true`` over the table (the script
    plans from :data:`BED_TOP_Z`), the magnet's pressure ``p0`` [Pa] a number or one per world. Returns per-control-step
    records (``[T, n, ...]``) and the ``stage`` each world ended in. ``jitter`` ``[n, 6]`` is each world's hand offset
    (x, y, z [m] in the printer's frame, then a rotation vector [rad] in ``base``) held through the whole run:
    :func:`seeded_jitter`. The door stands ``door_deg`` open."""
    from robosimstudio_materials.magnetic_plate import MagnetSpec

    p0 = np.broadcast_to(np.asarray(p0, float), (n,)).copy()
    y_off = np.broadcast_to(np.asarray(y_off, float), (n,)).copy()
    ref = float(np.median(p0))
    magnet = MagnetSpec(pressure=ref, pressure_range=(float(p0.min() / ref), float(p0.max() / ref)))
    jitter = np.zeros((n, 6)) if jitter is None else np.broadcast_to(np.asarray(jitter, float), (n, 6)).copy()
    sim = build(n, plate_kwargs={"magnet": magnet}, bed_z=bed_true, foam=foam, door_deg=door_deg)
    steps = routine_steps(
        sim,
        r,
        n=n,
        bed_true=bed_true,
        p0=p0,
        clip=clip,
        clip_every=clip_every,
        verbose=verbose,
        grip_force=grip_force,
        max_extra_steps=max_extra_steps,
        stop_phase=stop_phase,
        y_off=y_off,
        jitter=jitter,
        door_deg=door_deg,
        arm_gain=arm_gain,
        protective_stop=protective_stop,
        camera=camera,
        clearance_every=clearance_every,
    )
    while True:
        try:
            next(steps)
        except StopIteration as done:
            return done.value


def routine_steps(
    sim,
    r: Routine = DEFAULT_ROUTINE,
    *,
    n: int = 1,
    bed_true=None,
    p0=13.0e3,
    clip: str | None = None,
    clip_every: int = 6,
    verbose: bool = True,
    grip_force=GRIP_FORCE,
    max_extra_steps: int = 2400,
    stop_phase: int | None = None,
    y_off=0.0,
    jitter=None,
    door_deg: float = DOOR_DEG,
    arm_gain: float = ARM_GAIN,
    protective_stop: bool = False,
    camera=None,
    clearance_every: int = 5,
):
    """:func:`run_routine` in a scene already built (:func:`make_scene`), one control step a ``next()``: a generator
    for the live page, which draws each step. Its value at the end (``StopIteration.value``) is run_routine's."""
    p0 = np.broadcast_to(np.asarray(p0, float), (n,)).copy()
    y_off = np.broadcast_to(np.asarray(y_off, float), (n,)).copy()
    jitter = np.zeros((n, 6)) if jitter is None else np.broadcast_to(np.asarray(jitter, float), (n, 6)).copy()
    rig = Rig(sim, n)
    rig.set_grip(grip_force)
    rig.stiffen_arm(arm_gain)
    clear = Clearance(rig)
    dt = 1.0 / 50.0
    cmds, tips, gaps = rig.finger_table()
    order = np.argsort(gaps)
    tip_z = lambda g: float(np.interp(g, cmds, tips))  # noqa: E731
    gap_of = lambda g: float(np.interp(g, cmds, gaps))  # noqa: E731
    cmd_of_gap = lambda x: float(np.interp(x, gaps[order], cmds[order]))  # noqa: E731
    sc = routine_script(r, BED_TOP_Z, gap_of, cmd_of_gap, dt)
    K = len(sc["grip"])
    d = sc["dir"]
    cap_h = r.lift2_cap if r.regrip else r.lift2_cap - r.lift1
    pull_total = 0.5 * 0.0 + (-x1e_cad.PLATE_TAB_REAR_X) + r.pull_clear
    pull_dist = pull_total / abs(d[0])
    # start: every world's arm at the script's first pose
    tip0 = np.broadcast_to(sc["tip"][0], (n, 3)) + np.stack([np.zeros(n), y_off, np.zeros(n)], 1) + jitter[:, :3]
    R_jit = _rotvec_matrix(jitter[:, 3:])
    R0 = R_jit @ rolled_rotation(r, np.full(n, sc["roll"][0]))
    base0 = np.array([printer_door.printer_point_in_base(p) for p in tip0])
    q_start = np.stack([solve_pose(base0[i], R0[i], tip_z=tip_z(sc["grip"][0]))[0] for i in range(n)])
    _set_start(sim, rig, q_start, sc["grip"][0])
    shell = rig.plate.shell
    wpar = shell.wpar.numpy().reshape(n, 8)
    wpar[:, 0] = p0
    shell.wpar.assign(wpar.ravel())
    _write_targets(sim, rig, q_start, sc["grip"][0])
    for _ in range(60):
        sim.step_teleop()
        yield
    rig.clear()
    camera = (camera or _routine_camera()) if clip else None
    keys = ("wrench", "peak", "mode", "grip", "plate_pos", "plate_quat", "q", "faults", "press",
            "press_peak", "attached", "phase", "lift", "pads", "tip", "sheet_lift", "rear_z", "min_z", "yaw", "depth",
            "speed", "tilt")  # fmt: skip
    rec = {k: [] for k in keys}
    rec["clear"] = []
    rec["plate_hits"] = []
    frames = []
    offset = np.zeros((n, 3))
    q_now = q_start.copy()
    stage = np.zeros(n, int)  # 0 script, 1 lift2, 2 carried hold, 3 pull, 4 end hold, 5 done / gave up
    lift_h = np.zeros(n)
    sep_lift = np.full(n, np.nan)
    carry_clear = np.broadcast_to(np.asarray(r.carry_clear, float), (n,))
    carry_y = np.broadcast_to(np.asarray(door_centre_y(door_deg) if r.carry_y is None else r.carry_y, float), (n,))
    shift_y = np.zeros(n)
    pulled = np.zeros(n)
    timer = np.zeros(n)
    last_mode = np.zeros(n, int)
    hold_g = r.grip_cmd
    t = 0
    t_trim_end = int(np.flatnonzero(sc["phase"] >= 4)[0])
    stopped = np.zeros(n, bool)
    stop_step = np.full(n, -1)
    g_hold = np.full(n, sc["grip"][0])
    peel_tilt = np.broadcast_to(np.asarray(r.peel_tilt, float), (n,))
    tilt_deg = np.broadcast_to(np.asarray(r.peel_tilt_deg, float), (n,))
    att_last = np.full(n, np.inf)
    levelled = np.zeros(n, bool)
    chord = sc["bite_pt"][0] - x1e_cad.PLATE_TAB_REAR_X  # the bite to the plate's rear edge, along the printer's x [m]
    tilt = np.zeros(n)
    while True:
        if stop_phase is not None and t < K and int(sc["phase"][t]) > stop_phase:
            break
        if t < K:
            tip = np.broadcast_to(sc["tip"][t], (n, 3)).copy()
            roll = np.full(n, sc["roll"][t])
            g = np.full(n, sc["grip"][t])
            phase = np.full(n, int(sc["phase"][t]))
            lift_now = np.zeros(n)
        else:
            stage[stopped] = 5
            for w in range(n):
                if stage[w] == 0:
                    stage[w] = 1
                if stage[w] == 1:
                    if last_mode[w] == CARRIED:
                        sep_lift[w] = lift_h[w]
                        stage[w], timer[w] = 2, 0.0
                    elif lift_h[w] >= cap_h - 1e-9 or last_mode[w] == FREE:
                        stage[w] = 5
                    else:
                        lift_h[w] = min(lift_h[w] + r.lift2_speed * dt, cap_h)
                if stage[w] == 2:
                    target = sep_lift[w] + carry_clear[w]
                    lift_h[w] = min(lift_h[w] + r.lift2_speed * dt, target)
                    shift_y[w] += np.clip(carry_y[w] - shift_y[w], -r.carry_y_speed * dt, r.carry_y_speed * dt)
                    timer[w] += dt
                    if (
                        timer[w] >= r.carried_hold
                        and lift_h[w] >= target - 1e-9
                        and abs(shift_y[w] - carry_y[w]) < 1e-9
                    ):
                        stage[w], timer[w] = 3, 0.0
                if stage[w] == 3:
                    pulled[w] = min(pulled[w] + r.pull_speed * dt, pull_dist)
                    if pulled[w] >= pull_dist - 1e-9:
                        stage[w], timer[w] = 4, 0.0
                if stage[w] == 4:
                    timer[w] += dt
                    if timer[w] >= r.end_hold:
                        stage[w] = 5
            if (stage == 5).all() or t - K > max_extra_steps:
                break
            dz_w = sc["dz_end"] + lift_h
            tip = sc["tip"][-1][None] + np.array([0, 0, 1.0])[None] * lift_h[:, None] - d[None] * pulled[:, None]
            tip[:, 1] += shift_y
            roll = np.zeros(n)
            g = np.full(n, hold_g)
            phase = np.array([{0: 9, 1: 9, 2: 10, 3: 11, 4: 12, 5: 12}[int(x)] for x in stage])
            lift_now = lift_h
            del dz_w
        tip[:, 1] += y_off
        tip += jitter[:, :3]
        gm = float(g[~stopped][0]) if (~stopped).any() else float(g[0])
        if t < t_trim_end:  # the servo's sag: walk the target until the tip is on it
            act = base_to_printer(
                tip_pose(sim.pipeline.state_0.joint_q.numpy().reshape(n, rig.cpw)[:, rig.arm], tip_z(gm))[0]
            )
            offset += 0.5 * (tip - act)
            offset = np.clip(offset, -0.01, 0.01)
        p = np.array([printer_door.printer_point_in_base(v) for v in (tip + offset)])
        lifting = phase == 9 if t >= K else np.full(n, int(sc["phase"][t]) == 5)  # the gripped plate going up
        h = np.full(n, sc["dz"][t]) if t < K else sc["dz_end"] + lift_now
        slope = np.degrees(np.arctan2(np.maximum(h, 0.0), chord))
        levelled |= lifting & (att_last < r.peel_level_area)
        goal = np.where(lifting & ~levelled, -(peel_tilt * slope + tilt_deg), 0.0)
        tilt += np.clip(goal - tilt, -r.turn_rate_deg * dt, r.turn_rate_deg * dt)
        R_goal = R_jit @ rolled_rotation(r, roll, tilt)
        q_new, _ = solve_ik(p, R_goal, q_now, iters=6, tip_z=tip_z(gm))
        q_now = np.where(stopped[:, None], q_now, q_new)
        g = np.where(stopped, g_hold, g)
        g_hold = g
        _write_targets(sim, rig, q_now, g)
        sim.step_teleop()
        yield
        rd = rig.plate.readings()
        last_mode = np.asarray(rd["phase"]).astype(int)
        att_last = np.asarray(rd["attached_area"], float)
        bq = sim.pipeline.state_0.body_q.numpy().reshape(n, rig.bpw, 7)
        jq = sim.pipeline.state_0.joint_q.numpy().reshape(n, rig.cpw)
        pm, pk = rig.presses()
        wrench = rig.read()
        if protective_stop:  # the real arm stops at 100 N or 5 N m on any axis: this world holds still from here
            over = (np.abs(wrench[:, :3]).max(1) > F_LIMIT) | (np.abs(wrench[:, 3:]).max(1) > TAU_LIMIT)
            stop_step[over & ~stopped] = t
            stopped |= over
            stage[stopped & (t >= K)] = 5
        rec["wrench"].append(wrench)
        rec["peak"].append(rig.peak())
        rec["press"].append(pm)
        rec["press_peak"].append(pk)
        rig.clear()
        rec["mode"].append(rd["phase"])
        rec["grip"].append(rd["grip"])
        rec["attached"].append(rd["attached_area"])
        rec["sheet_lift"].append(rd["lift"])
        z_nodes = rig.plate.shell.positions()[..., 2]
        rec["rear_z"].append(z_nodes[:, :, :REAR_COLUMNS][:, rig.plate.shell.grid.exists[:, :REAR_COLUMNS]].min(axis=1))
        rec["min_z"].append(np.where(rig.plate.shell.grid.exists[None], z_nodes, np.inf).reshape(n, -1).min(axis=1))
        rec["faults"].append(rd["faults"])
        rec["yaw"].append(sheet_yaw(rig.plate.shell))
        rec["depth"].append(rd["depth"])
        rec["speed"].append(rd["speed"])
        rec["phase"].append(phase)
        rec["lift"].append(lift_now.copy())
        rec["tilt"].append(tilt.copy())
        pp, pq = rig.plate.pose()
        rec["plate_pos"].append(pp)
        rec["plate_quat"].append(pq)
        rec["q"].append(jq[:, rig.arm].copy())
        rec["pads"].append(np.stack([base_to_printer(cell.work_to_base(bq[:, b, :3] - np.array([0.0, 0.0, cell.SURFACE_Z])))
                                     for b in rig.pad_bodies], 1))  # fmt: skip
        rec["tip"].append(base_to_printer(tip_pose(jq[:, rig.arm], tip_z(gm))[0]))
        if clearance_every and t % clearance_every == 0:
            rec["clear"].append([clear.measure(bq[w], 0) for w in range(min(2, n))])
        else:
            rec["clear"].append(rec["clear"][-1] if rec["clear"] else [(np.nan,) * 3])
        rec["plate_hits"].append(rig.touching(0) if pm[0, [0, 1, 2, 4, 5]].max() > 1.0 else [])
        if clip and t % clip_every == 0:
            peak = np.abs(rec["wrench"][-1][0])
            text = (f"{t * dt:5.1f} s  {ROUTINE_PHASES[int(phase[0])]:8s} plate {MODE_NAMES[int(rd['phase'][0])]:8s}"
                    f"  wrist |F| {peak[:3].max():5.1f} N  |tau| {peak[3:].max():4.2f} N m  (orange: the sheet)")  # fmt: skip
            bed_z = BED_TOP_Z if bed_true is None else bed_true
            frames.append(sheet_frame(render_world0(sim, camera), sim, rig, camera, text, r.pinch_y + y_off[0], bed_z))
        if verbose and t % 100 == 0:
            print(
                f"  t={t * dt:5.1f}s {ROUTINE_PHASES[int(phase[0])] if phase[0] < 13 else '?':8s} phase={rd['phase'][:4]} "
                f"F={np.abs(rec['wrench'][-1][:, :3]).max():6.1f} N tau={np.abs(rec['wrench'][-1][:, 3:]).max():5.2f} N m",
                flush=True,
            )
        t += 1
    out = {k: np.array(v, dtype=object if k == "plate_hits" else None) for k, v in rec.items()}
    out.update(
        stage=stage,
        stop_step=stop_step,
        sep_lift=sep_lift,
        dt=dt,
        routine=r,
        rig=rig,
        sim=sim,
        script=sc,
        bed_true=bed_true,
        p0=p0,
        pull_dist=pull_dist,
    )
    if clip:
        save_clip(frames, clip, fps=int(round(1.0 / (dt * clip_every))))
    return out


def routine_table(o: dict, w: int = 0) -> list[dict]:
    """Per phase for world ``w``: the Axia80's peak per-axis force [N] and torque [N m] (control-step means, and the
    substep peak), the hand's and the arm's contact forces on the printer (the casings'), the plate-printer contact,
    the slips gained, the plate's mode at the phase's end and the lowest height of its rear nodes over the bed [m]."""
    ph = o["phase"][:, w]
    rows = []
    wr, pk = np.abs(o["wrench"][:, w]), o["peak"][:, w]
    pp = o["press_peak"][:, w]
    for i, name in enumerate(ROUTINE_PHASES):
        m = ph == i
        if not m.any():
            continue
        last = np.flatnonzero(m)[-1]
        rows.append({
            "phase": name, "steps": int(m.sum()), "F_axis": float(wr[m, :3].max()), "tau_axis": float(wr[m, 3:].max()),
            "F_sub": float(pk[m, :3].max()), "tau_sub": float(pk[m, 3:].max()),
            "casing_printer": float(pp[m, 7].max()), "casing_bed": float(pp[m, 8].max()),
            "hand_printer": float(pp[m, 0].max() - 0.0), "arm_printer": float(pp[m, 1].max()),
            "hand_bed": float(pp[m, 4].max()), "arm_bed": float(pp[m, 5].max()),
            "plate_printer": float(pp[m, 2].max()),
            "mode_end": int(o["mode"][last, w]),
            "rear_gap_min": float(o["rear_z"][m, w].min()),
        })  # fmt: skip
    return rows


def default_camera(eye=(0.10, -0.42, 1.10), target=(0.45, -0.03, 0.84)):
    """A view into the opening from the robot's side and a little above, in world axes (the table's top at
    :data:`cell.SURFACE_Z`)."""
    from robosimstudio.core.cameras import CameraSpec

    return CameraSpec(name="view", width=640, height=480, fov_y=50.0, eye=eye, look_at=target, up=(0.0, 0.0, 1.0),
                      near=0.01, far=8.0)  # fmt: skip


def render_world0(sim, camera) -> np.ndarray:
    """World 0's picture through ``camera``. A replicated model's worlds are superimposed at the origin and
    ``sim.render`` photographs them with an offset camera; ``render_worlds`` is the single-world frame."""
    if getattr(sim, "_still_renderer", None) is None:
        sim.render(camera)  # builds the stage, once
    sim.sync()
    frame = sim._still_renderer.render_worlds(sim.state, [0])[0][camera.name]
    return np.asarray(frame["rgb"])[..., :3]


MODE_NAMES = ("on bed", "held", "carried", "free")
"""The plate's phases by number (``readings()["phase"]``)."""
CARRIED, FREE = 2, 3


def _project(camera, points: np.ndarray) -> np.ndarray:
    """World points' pixels through ``camera``, a pinhole set by its eye, aim, up and vertical field of view. A point
    behind the eye has no pixel: ``nan``."""
    eye = np.asarray(camera.eye, float)
    fwd = np.asarray(camera.look_at, float) - eye
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, camera.up)
    right /= np.linalg.norm(right)
    up = np.cross(right, fwd)
    d = points - eye
    depth = d @ fwd
    f = 0.5 * camera.height / math.tan(math.radians(camera.fov_y) / 2)
    with np.errstate(divide="ignore", invalid="ignore"):
        px = np.stack([0.5 * camera.width + f * (d @ right) / depth, 0.5 * camera.height - f * (d @ up) / depth], -1)
    return np.where((depth > camera.near)[:, None], px, np.nan)


def _edge_pixels(camera, nodes: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """The pixels of each edge's two ends, ``[k, 2, 2]``, with an edge that crosses the camera's near plane cut at it
    and one wholly behind it left ``nan`` (projected through a point behind the eye, a line flips across the image)."""
    eye = np.asarray(camera.eye, float)
    fwd = np.asarray(camera.look_at, float) - eye
    fwd /= np.linalg.norm(fwd)
    a, b = nodes[edges[:, 0]], nodes[edges[:, 1]]
    da, db = (a - eye) @ fwd - camera.near, (b - eye) @ fwd - camera.near
    cross = (da > 0) != (db > 0)
    t = np.where(cross, da / np.where(cross, da - db, 1.0), 0.0)[:, None]
    cut = a + t * (b - a)
    a = np.where((cross & (da <= 0))[:, None], cut, a)
    b = np.where((cross & (db <= 0))[:, None], cut, b)
    return np.stack([_project(camera, a), _project(camera, b)], 1)


def _to_printer(points: np.ndarray) -> np.ndarray:
    return base_to_printer(cell.work_to_base(points - np.array([0.0, 0.0, cell.SURFACE_Z])))


def sheet_frame(frame: np.ndarray, sim, rig: Rig, camera, text: str, y: float, bed_z: float) -> np.ndarray:
    """World 0's ``frame`` with the plate's sheet drawn on it as it is (the render draws the proxy's flat boxes, which
    stand on the seat while the plate is released and turn rigidly with the pinch while it is gripped), an inset of
    the sheet's profile along the printer's x at ``y`` with the casings and the bed at ``bed_z`` (side on, the robot to
    the left), and ``text``."""
    from PIL import Image, ImageDraw

    entity = rig.plate
    grid = entity.shell.grid
    nodes = sim["plate"].sheet()[0]
    index = -np.ones(grid.exists.shape, int)
    index[grid.exists] = np.arange(int(grid.exists.sum()))
    right = (index[:, :-1] >= 0) & (index[:, 1:] >= 0)
    down = (index[:-1] >= 0) & (index[1:] >= 0)
    edges = np.concatenate([
        np.stack([index[:, :-1][right], index[:, 1:][right]], 1), np.stack([index[:-1][down], index[1:][down]], 1)
    ])  # fmt: skip
    image = Image.fromarray(np.ascontiguousarray(frame))
    draw = ImageDraw.Draw(image)
    for a, b in _edge_pixels(camera, nodes, edges):
        if np.isfinite(a).all() and np.isfinite(b).all():
            draw.line([tuple(a), tuple(b)], fill=(255, 140, 0), width=1)
    # the inset: printer x and z, 800 px a metre
    scale, x_max, z_min = 800.0, plate_front_x() + 0.08, bed_z - 0.01
    box = (8, 8, 8 + 290, 8 + 140)
    draw.rectangle(box, fill=(250, 250, 250), outline=(60, 60, 60))

    def at(p):
        return (box[0] + (x_max - p[0]) * scale, box[3] - (p[2] - z_min) * scale)

    draw.line([at((x_max, 0, bed_z)), at((x_max - 0.36, 0, bed_z))], fill=(120, 120, 120), width=2)
    local = _to_printer(nodes)
    cols = np.unique(np.round(local[:, 1], 4))
    col = np.abs(local[:, 1] - cols[np.argmin(np.abs(cols - y))]) < 1e-3
    profile = local[col][np.argsort(-local[col, 0])]
    draw.line([at(p) for p in profile], fill=(255, 120, 0), width=2)
    bq = sim.pipeline.state_0.body_q.numpy()
    corners = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
    for b in rig.pad_bodies:
        pose = bq[b]
        world = pose[:3] + (_rot(pose[3:7]) @ (np.asarray(door_env.CASING_POS) + corners * door_env.CASING_HALF).T).T
        c = _to_printer(world)
        for i in range(8):
            for j in range(i + 1, 8):
                if np.abs(corners[i] - corners[j]).sum() == 2:
                    draw.line([at(c[i]), at(c[j])], fill=(40, 90, 200), width=1)
    draw.rectangle((0, frame.shape[0] - 22, frame.shape[1], frame.shape[0]), fill=(0, 0, 0))
    draw.text((6, frame.shape[0] - 18), text, fill=(255, 255, 255))
    return np.asarray(image)


def save_clip(frames, path: str, fps: int) -> None:
    import imageio.v3 as iio

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    iio.imwrite(path, np.stack(frames), duration=int(1000 / fps), loop=0)


def survey(motions: list[Motion], ys=(CORNER_RIGHT_Y, MIDDLE_Y), stations=(0.08, 0.0, -0.03)) -> list[dict]:
    """The arm's closest approaches at stations along the approach, for each motion's tool pose: no stepping, the
    arm placed by its joints. ``stations`` are tip x in the printer's frame [m]. Returns one row per motion and y."""
    sim = build(1)
    rig = Rig(sim, 1)
    clear = Clearance(rig)
    rows = []
    for m in motions:
        R = tool_rotation(m.pitch_deg, m.flip, m.yaw_deg)
        for y in ys:
            worst = {"arm_case": np.inf, "arm_door": np.inf, "table": np.inf, "ik": 0.0}
            q_prev = None
            for x in stations:
                p = printer_door.printer_point_in_base((x, y, BED_TOP_Z + 0.5 * CONTACT_THICKNESS))
                if q_prev is None:
                    q, e = solve_pose(p, R)
                else:
                    qq, ee = solve_ik(p[None], R[None], q_prev[None], iters=40)
                    q, e = qq[0], float(ee[0])
                q_prev = q
                worst["ik"] = max(worst["ik"], e)
                _set_start(sim, rig, q[None], m.open_cmd)
                _write_targets(sim, rig, q[None], m.open_cmd)
                for _ in range(30):  # the fingers' linkage closes only by stepping
                    sim.step_teleop()
                bq = sim.pipeline.state_0.body_q.numpy()
                ac, _, ad = clear.measure(bq, 0)
                worst["arm_case"] = min(worst["arm_case"], ac)
                worst["arm_door"] = min(worst["arm_door"], ad)
                worst["table"] = min(worst["table"], clear.table_gap(bq, 0))
                worst["q"] = np.degrees(q).round(0)
            rows.append({"motion": m, "y": y, **worst})
    return rows


def summarize(r: dict, w: int = 0) -> dict:
    """One world's figures from a :func:`run`: the Axia80's peaks (flange axes, per axis), the mode sequence, the
    closest clearances and what the plate did."""
    wr = np.abs(r["wrench"][:, w])
    ph = r["phase"]
    after = ph >= 3
    mode = r["mode"][:, w]
    seq = [int(mode[0])] + [int(m) for t, m in enumerate(mode[1:], 1) if m != mode[t - 1]]
    clear = np.array(r["clear"])[:, min(w, np.array(r["clear"]).shape[1] - 1)]
    plate_p = base_to_printer(cell.work_to_base(r["plate_pos"][:, w] - np.array([0.0, 0.0, cell.SURFACE_Z])))
    return {
        "F_axis_peak": float(wr[after, :3].max()),
        "tau_axis_peak": float(wr[after, 3:].max()),
        "F_peak_substep": float(r["peak"][after, w, :3].max()),
        "tau_peak_substep": float(r["peak"][after, w, 3:].max()),
        "F_lift": float(wr[ph == 4, :3].max()) if (ph == 4).any() else 0.0,
        "tau_lift": float(wr[ph == 4, 3:].max()) if (ph == 4).any() else 0.0,
        "F_pull": float(wr[ph == 5, :3].max()) if (ph == 5).any() else 0.0,
        "tau_pull": float(wr[ph == 5, 3:].max()) if (ph == 5).any() else 0.0,
        "modes": seq,
        "grip_max": float(r["grip"][:, w].max()),
        "arm_case_min": float(clear[:, 0].min()),
        "plate_case_min": float(clear[:, 1].min()),
        "arm_door_min": float(clear[:, 2].min()),
        "press_peak": dict(zip(PRESS_NAMES, (float(v) for v in r["press_peak"][:, w].max(0)), strict=True)),
        "plate_end_x": float(plate_p[-1, 0]),
        "plate_end_z": float(plate_p[-1, 2]),
        "plate_lift_max": float(plate_p[:, 2].max() - plate_p[0, 2]),
        "q_min_deg": np.degrees(r["q"][:, w].min(0)),
        "q_max_deg": np.degrees(r["q"][:, w].max(0)),
    }


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--cases", nargs="+", default=["corner_right", "middle"],
                    choices=["corner_right", "middle"])  # fmt: skip
    ap.add_argument("--clips", type=Path, default=None, help="folder to write one webp clip of world 0 per case")
    ap.add_argument("--yaw", type=float, default=None, help="tool yaw about the vertical [deg]")
    ap.add_argument("--overhang", type=float, default=PLATE_OVERHANG, help="the lip past the bed's face [m]")
    ap.add_argument("--bed-z", type=float, default=BED_TOP_Z, help="the pad's top over the table [m]")
    ap.add_argument("--bite", type=float, default=None, help="[m]; min(5 mm, overhang - 1 mm) when not given")
    ap.add_argument("--pitch", type=float, default=Motion.pitch_deg)
    ap.add_argument("--grip", type=float, default=GRIP_FORCE, help="commanded pinch [N], 20 to 235 on the real gripper")
    args = ap.parse_args()
    globals()["PLATE_OVERHANG"] = args.overhang
    globals()["BED_TOP_Z"] = args.bed_z
    bite = args.bite if args.bite is not None else min(Motion.bite, args.overhang - 0.001)
    ys = {"corner_right": CORNER_RIGHT_Y, "middle": MIDDLE_Y}
    for name in args.cases:
        yaw = args.yaw if args.yaw is not None else 0.0
        clip = str(args.clips / f"x1e_plate_{name}.webp") if args.clips else None
        r = run(
            [ys[name]],
            Motion(yaw_deg=yaw, bite=bite, pitch_deg=args.pitch),
            clip=clip,
            verbose=False,
            grip_force=args.grip,
        )
        print(name, {k: (np.round(v, 3).tolist() if isinstance(v, np.ndarray) else v) for k, v in summarize(r).items()})


if __name__ == "__main__":
    main()
