# SPDX-License-Identifier: Apache-2.0
"""Magnetic plate: peel a build plate off its bed

A flexible steel plate lies on a magnetic bed with its front edge 12 mm over the bed's. Two pads
(19.8 x 7.9 mm, 4 kg, driven in position, 235 N of grip each, like a servo gripper) close on the middle of
that edge in world 0 and on a corner in world 1, then lift at 2 cm/s. The clip is world 0, rendered headless.

The plate is a proxy body of the sheet's own 0.26 kg that the pads really touch (MuJoCo contacts with
friction) and that a weld holds to the pad with the stronger touch once they pinch it, up to what the pinch's
friction can carry; behind it a Kirchhoff plate on a 25 x 25 node grid, in its own frame, holds the contact patch,
bends, and feels the bed's magnet through a per-cell pressure that falls off with the gap. Its normal force and
torque go onto the proxy body, and the sheet beside the pinch rests on the bottom pad's face, so what the pads feel
is read off their contacts, the weld and the sheet's own push on them, the way a force sensor behind them would:
this script prints that reading beside the finite elements' own (their force on the proxy body and their press on
the pads), as ``F`` (the lift force) and ``tau`` (the moment at a sensor 161.6 mm behind the pads) against the 100 N
and 5 N m the real sensor can carry.

Every number about the plate and the magnet is a placeholder (``rss.magnetic_plate``'s docstring says
which), chosen so the middle of the edge is out of reach of the sensor and a corner is within it.
"""

from __future__ import annotations

import sys

import numpy as np
import warp as wp

import robosimstudio as rss
from robosimstudio.core.schedule import Stage

SIDE, THICK = 0.257, 0.5e-3
"""The plate [m]."""
BED_TOP = 0.20
"""Height of the bed's top [m]."""
OVERHANG = 0.012
"""How far the plate's front edge stands out over the bed's [m]."""
PAD_HALF = (0.0099, 0.00395, 0.075)
"""A pad's half extents [m]: 19.8 x 7.9 mm on the plate, a 150 mm finger above it."""
PAD_MASS = 4.0
"""One pad's mass [kg]."""
OPEN_GAP = 0.003
"""How far each pad starts from the plate's face [m]."""
PAD_Y = -0.5 * SIDE + PAD_HALF[1]
"""The pads' y [m]: their inner faces flush with the plate's front edge."""
PAD_TOP_Z = BED_TOP + THICK + PAD_HALF[2] + OPEN_GAP
PAD_BOTTOM_Z = BED_TOP - PAD_HALF[2] - OPEN_GAP
"""Where the pads start: each a gap off its face of the plate."""
GRIP_FORCE = 235.0
"""Force limit on each pad's closing drive [N]: a 2F-85's strongest grip (it grips at 20 to 235 N). The sheet turns
about the pinch line, so the pinch carries the lift and the pull in the plane, not a moment about the edge."""
LEVER = 0.1616
"""From the pads to the sensor [m], as in the finite-element reference."""
LIFT_SPEED = 0.02
"""Lift speed [m/s]."""
CLOSE_TIME, DWELL_TIME = 0.5, 0.2
"""Seconds to close the pads, and to hold them closed before the lift."""


@wp.kernel
def _drive(
    body_q: wp.array[wp.transform],
    body_qd: wp.array[wp.spatial_vector],
    body_mass: wp.array[float],
    top: int,
    bot: int,
    bpw: int,
    where: wp.array[float],
    clock: wp.array[float],
    plate_z: float,
    plate_y: float,
    dt: float,
    grip: float,
    lift_speed: float,
    close_time: float,
    dwell: float,
    open_gap: float,
    half_pad: float,
    tilt_stiffness: float,
    body_f: wp.array[wp.spatial_vector],
):
    # Both pads of a world: the pair's common height follows a lift ramp, its gap a closing ramp limited to
    # ``grip`` newtons, and each pad is held in x, y and in orientation by a spring. A servo gripper's behaviour.
    w = wp.tid()
    bt = top + w * bpw
    bb = bot + w * bpw
    qt, qb = body_q[bt], body_q[bb]
    pt, pb = wp.transform_get_translation(qt), wp.transform_get_translation(qb)
    vt, vb = wp.spatial_top(body_qd[bt]), wp.spatial_top(body_qd[bb])
    mass = body_mass[bt]
    t = clock[w]
    clock[w] = t + dt
    half_plate = 0.5 * 0.5e-3
    closed = half_plate + half_pad
    # The gap between the pad centres, aimed 10 mm past the plate's faces so the closing drive stalls on the plate at
    # its force limit: a servo gripper set to a grip force.
    s = wp.min(wp.max(t / close_time, 0.0), 1.0)
    gap_t = 2.0 * (closed + open_gap * (1.0 - s)) - 0.01 * s
    lift = wp.max(t - close_time - dwell, 0.0) * lift_speed
    zc_t = plate_z + lift
    omega = 0.5 / dt
    zc = 0.5 * (pt[2] + pb[2])
    vc = 0.5 * (vt[2] + vb[2])
    gap = pt[2] - pb[2]
    vg = vt[2] - vb[2]
    kc = 2.0 * mass * omega * omega * 0.2
    fc = kc * (zc_t - zc) - 2.0 * wp.sqrt(kc * 2.0 * mass) * vc
    kg = 0.5 * mass * omega * omega * 1.2
    fg = kg * (gap_t - gap) - 2.0 * wp.sqrt(kg * 0.5 * mass) * vg
    fg = wp.min(wp.max(fg, -grip), grip)
    kx = mass * omega * omega * 0.2
    cx = 2.0 * wp.sqrt(kx * mass)
    x_t = where[w]
    ft = wp.vec3(kx * (x_t - pt[0]) - cx * vt[0], kx * (plate_y - pt[1]) - cx * vt[1], 0.5 * fc + fg + mass * 9.81)
    fb = wp.vec3(kx * (x_t - pb[0]) - cx * vb[0], kx * (plate_y - pb[1]) - cx * vb[1], 0.5 * fc - fg + mass * 9.81)
    # The orientation hold is implicit in the pad's angular velocity, so it can be as stiff as a robot arm's
    # wrist without the 2 ms step undoing it: the torque that brings the next velocity to the damped target.
    ixy = mass * (0.0079 * 0.0079 + 4.0 * half_pad * half_pad) / 12.0
    iz = mass * (0.0198 * 0.0198 + 0.0079 * 0.0079) / 12.0
    inertia = wp.vec3(ixy, ixy, iz)
    for k in range(2):
        b = bt
        q = qt
        f = ft
        if k == 1:
            b = bb
            q = qb
            f = fb
        om = wp.spatial_bottom(body_qd[b])
        qr = wp.transform_get_rotation(q)
        rv = wp.vec3(qr[0], qr[1], qr[2]) * (2.0 * wp.sign(qr[3]))
        tq = wp.vec3(0.0)
        for i in range(3):
            ct = 2.0 * wp.sqrt(tilt_stiffness * inertia[i])
            tq[i] = -(tilt_stiffness * rv[i] + (ct + dt * tilt_stiffness) * om[i]) / (
                1.0 + dt * ct / inertia[i] + dt * dt * tilt_stiffness / inertia[i]
            )
        body_f[b] = body_f[b] + wp.spatial_vector(f, tq)


@wp.kernel
def _pad_wrench(
    nacon: wp.array[int],
    geom: wp.array[wp.vec2i],
    worldid: wp.array[int],
    pos: wp.array[wp.vec3],
    force: wp.array[wp.spatial_vector],
    is_pad: wp.array[int],
    is_plate: wp.array[int],
    body_q: wp.array[wp.transform],
    top: int,
    bot: int,
    bpw: int,
    total: wp.array2d[float],
):
    # One thread a contact; MuJoCo's force acts on the pair's second geom, the first takes it reversed. The sum
    # is what the plate does to the pads, in world axes, about the pair's centre.
    i = wp.tid()
    if i >= nacon[0]:
        return
    g = geom[i]
    if is_pad[g[0]] * is_plate[g[1]] + is_pad[g[1]] * is_plate[g[0]] == 0:
        return
    sv = force[i]
    f = wp.vec3(sv[0], sv[1], sv[2])
    if is_pad[g[0]] == 1:
        f = -f  # now the force the plate puts on the pad, whichever geom the pad was
    w = worldid[i]
    c = 0.5 * (
        wp.transform_get_translation(body_q[top + w * bpw]) + wp.transform_get_translation(body_q[bot + w * bpw])
    )
    m = wp.cross(pos[i] - c, f)
    for k in range(3):
        wp.atomic_add(total, w, k, f[k])
        wp.atomic_add(total, w, 3 + k, m[k])


@wp.kernel
def _weld_wrench(
    weld: wp.array2d[float],
    body_q: wp.array[wp.transform],
    top: int,
    bot: int,
    bpw: int,
    total: wp.array2d[float],
):
    # The weld's share: what it puts on the plate, reversed, at its anchor, about the pair's centre.
    w = wp.tid()
    f = -wp.vec3(weld[w, 0], weld[w, 1], weld[w, 2])
    a = wp.vec3(weld[w, 6], weld[w, 7], weld[w, 8])
    c = 0.5 * (
        wp.transform_get_translation(body_q[top + w * bpw]) + wp.transform_get_translation(body_q[bot + w * bpw])
    )
    m = wp.cross(a - c, f) - wp.vec3(weld[w, 3], weld[w, 4], weld[w, 5])
    for k in range(3):
        total[w, k] = total[w, k] + f[k]
        total[w, 3 + k] = total[w, 3 + k] + m[k]


@wp.kernel
def _sheet_wrench(
    nobs: wp.array[int],
    shape: wp.array2d[int],
    pressed: wp.array2d[wp.spatial_vector],
    is_pad_shape: wp.array[int],
    body_q: wp.array[wp.transform],
    top: int,
    bot: int,
    bpw: int,
    total: wp.array2d[float],
):
    # One thread a world and shape the sheet touches in its own shape (its elements', not MuJoCo's): its push on a pad,
    # about the pair's centre like the contacts' share. The press's moment is about the world's origin.
    w, k = wp.tid()
    if k >= nobs[w]:
        return
    if is_pad_shape[shape[w, k]] == 0:
        return
    sv = pressed[w, k]
    f = wp.spatial_top(sv)
    c = 0.5 * (
        wp.transform_get_translation(body_q[top + w * bpw]) + wp.transform_get_translation(body_q[bot + w * bpw])
    )
    m = wp.spatial_bottom(sv) - wp.cross(c, f)
    for i in range(3):
        wp.atomic_add(total, w, i, f[i])
        wp.atomic_add(total, w, 3 + i, m[i])


class PadDrive:
    """The two pads' drive and the force sensor behind them (their contacts with the plate, the weld, and the sheet's own
    push on them), as stages of the scene's own schedule."""

    def __init__(self, sim, where: np.ndarray, tilt_stiffness: float = 1000.0) -> None:
        import mujoco_warp as mjw

        self.mjw = mjw
        self.sim = sim
        self.nw = len(where)
        pipe, scene = sim.pipeline, sim.scene
        self.device = pipe.model.device
        top, bot = sim.handles.objects["pad_top"].body, sim.handles.objects["pad_bottom"].body
        self.top, self.bot = int(top), int(bot)
        self.plate = sim["plate"].entity
        self.bpw = int(self.plate._bpw)
        self.where = wp.array(where.astype(np.float32), dtype=float, device=self.device)
        self._place_pads(where)
        self.clock = wp.zeros(self.nw, dtype=float, device=self.device)
        self.tilt = float(tilt_stiffness)
        self.solver = scene.program.mujoco_solver
        shapes = self.solver.mjc_geom_to_newton_shape.numpy()[0]
        body_of = pipe.model.shape_body.numpy()
        pad_bodies = {self.top, self.bot}
        self.is_pad = wp.array(
            [1 if s >= 0 and int(body_of[s]) in pad_bodies else 0 for s in shapes], dtype=int, device=self.device
        )
        self.is_plate = wp.array(
            [1 if s >= 0 and int(body_of[s]) == self.plate.body else 0 for s in shapes], dtype=int, device=self.device
        )
        # MuJoCo's geoms above are one world's for all; the model's shapes, which the sheet's press names, are each
        # world's own, on its own copy of the pads
        every_pad = {b + w * self.bpw for w in range(self.nw) for b in pad_bodies}
        self.pad_shapes = np.isin(body_of, list(every_pad))
        """Per model shape: whether it is a pad's, in any world."""
        self.is_pad_shape = wp.array(self.pad_shapes.astype(np.int32), dtype=int, device=self.device)
        data = self.solver.mjw_data
        cap = int(data.contact.geom.shape[0])
        self.ids = wp.array(np.arange(cap, dtype=np.int32), dtype=int, device=self.device)
        self.cforce = wp.zeros(cap, dtype=wp.spatial_vector, device=self.device)
        self.total = wp.zeros((self.nw, 6), dtype=float, device=self.device)
        self.count = 0
        self.plate_z = float(self.plate._seat.numpy()[0, 2])
        self.plate_y = PAD_Y
        pipe.schedule.add(Stage(name="pad-drive", fn=self._drive_stage, phase="rigid_force"))
        pipe.schedule.add(Stage(name="pad-sensor", fn=self._sensor_stage, phase="post_solve"))
        pipe.invalidate_graph()

    def _place_pads(self, where: np.ndarray) -> None:
        """Stand every world's plate on its seat and its pads over its x, at rest, in both state buffers.

        The build's settling steps ran before the drive existed, so the pads have fallen from where they were put.
        """
        pipe = self.sim.pipeline
        for w in range(len(where)):
            self.plate.reset(pipe, None, world=w)
        worlds = self.sim.scene.worlds
        cstride = worlds.coords_per_world if worlds is not None else 0
        dstride = worlds.dofs_per_world if worlds is not None else 0
        rest = {"pad_top": PAD_TOP_Z, "pad_bottom": PAD_BOTTOM_Z}
        for state in (pipe.state_0, pipe.state_1):
            q, jq, jqd = state.body_q.numpy(), state.joint_q.numpy(), state.joint_qd.numpy()
            for name, z in rest.items():
                ref = self.sim.handles.objects[name]
                for w, x in enumerate(where):
                    pose = np.array([x, PAD_Y, z, 0.0, 0.0, 0.0, 1.0], np.float32)
                    q[int(ref.body) + w * self.bpw] = pose
                    jq[int(ref.coord_start) + w * cstride : int(ref.coord_start) + w * cstride + 7] = pose
                    d = self._dof_of(int(ref.body)) + w * dstride
                    jqd[d : d + 6] = 0.0
            state.body_q.assign(q)
            state.joint_q.assign(jq)
            state.joint_qd.assign(jqd)
            state.body_qd.zero_()

    def _dof_of(self, body: int) -> int:
        """Where a template body's free joint starts in the velocity vector."""
        model = self.sim.pipeline.model
        joint = int(np.flatnonzero(model.joint_child.numpy() == body)[0])
        return int(model.joint_qd_start.numpy()[joint])

    def _drive_stage(self, state, dt) -> None:
        wp.launch(
            _drive,
            dim=self.nw,
            device=self.device,
            inputs=[
                state.body_q, state.body_qd, self.sim.pipeline.model.body_mass, self.top, self.bot, self.bpw,
                self.where, self.clock, self.plate_z, self.plate_y, float(dt), GRIP_FORCE, LIFT_SPEED, CLOSE_TIME,
                DWELL_TIME, OPEN_GAP, PAD_HALF[2], self.tilt, state.body_f,
            ],
        )  # fmt: skip

    def _sensor_stage(self, state, dt) -> None:
        del dt
        data = self.solver.mjw_data
        with wp.ScopedDevice(self.device):
            self.mjw.contact_force(self.solver.mjw_model, data, self.ids, True, self.cforce)
        wp.launch(
            _pad_wrench,
            dim=len(self.ids),
            device=self.device,
            inputs=[
                data.nacon, data.contact.geom, data.contact.worldid, data.contact.pos, self.cforce, self.is_pad,
                self.is_plate, state.body_q, self.top, self.bot, self.bpw, self.total,
            ],
        )  # fmt: skip
        wp.launch(
            _weld_wrench, dim=self.nw, device=self.device,
            inputs=[self.plate.weld, state.body_q, self.top, self.bot, self.bpw, self.total],
        )  # fmt: skip
        plate = self.plate
        wp.launch(
            _sheet_wrench, dim=(self.nw, plate.obstacle_shape.shape[1]), device=self.device,
            inputs=[
                plate.fe.nobs, plate.obstacle_shape, plate.obstacle_press, self.is_pad_shape, state.body_q, self.top,
                self.bot, self.bpw, self.total,
            ],
        )  # fmt: skip

    def read(self, substeps: int) -> np.ndarray:
        """The pads' wrench from the plate over the last control step, ``(worlds, 6)``: force, then moment [N, N m]."""
        out = self.total.numpy() / substeps
        self.total.zero_()
        return out

    def elements(self) -> np.ndarray:
        """What the finite elements put on the pads in the last physics step, ``(worlds, 6)`` as :meth:`read` gives it:
        their force and torque on the plate body, which passes them on, and the sheet's press on the pads' faces."""
        from scipy.spatial.transform import Rotation

        plate = self.plate
        rd, press = plate.readings(), plate.contacts()
        q = self.sim.pipeline.state_0.body_q.numpy().reshape(self.nw, -1, 7)
        out = np.zeros((self.nw, 6))
        for w in range(self.nw):
            turn = Rotation.from_quat(q[w, plate.body, 3:])
            f = turn.apply([0.0, 0.0, rd["force"][w]])
            centre = 0.5 * (q[w, self.top, :3] + q[w, self.bot, :3])
            m = turn.apply([rd["torque_x"][w], rd["torque_y"][w], 0.0]) + np.cross(q[w, plate.body, :3] - centre, f)
            shape = press["shape"][w]
            on_pad = (shape >= 0) & self.pad_shapes[np.maximum(shape, 0)]
            fp = press["pressed"][w][on_pad].sum(axis=0)
            mp = press["pressed_moment"][w][on_pad].sum(axis=0) - np.cross(centre, fp)
            out[w] = np.r_[f + fp, m + mp]
        return out


def build(num_worlds: int = 2):
    """The scene: a bed, the plate on it, two pads at its front edge, one pair a world."""
    plate = rss.magnetic_plate(
        name="plate", at=(0.0, 0.0, BED_TOP + 0.5 * THICK), friction=1.0, fingers=("pad_top", "pad_bottom")
    )
    bed_half_y = 0.5 * SIDE - 0.5 * OVERHANG
    scene = rss.Scene(cell="void", physics=rss.MUJOCO_500HZ, name="magnetic_plate")
    scene.add(
        rss.slab(name="bed", half=(0.5 * SIDE, bed_half_y, 0.5 * BED_TOP), at=(0.0, 0.5 * OVERHANG, 0.5 * BED_TOP))
    )
    scene.add(plate)
    for name, z in (("pad_top", PAD_TOP_Z), ("pad_bottom", PAD_BOTTOM_Z)):
        scene.add(
            rss.box(
                name=name,
                half=PAD_HALF,
                at=(0.0, PAD_Y, z),
                mass=PAD_MASS,
                friction=1.0,
                contact_gap=2.0e-4,
                color=(0.2, 0.2, 0.25),
            )
        )
    return scene.build(num_worlds=num_worlds)


def main(tilt_stiffness: float = 1000.0, steps: int | None = None) -> None:
    sim = build(2)
    where = np.array([0.0, -0.5 * SIDE + PAD_HALF[0] + 0.001])  # the middle of the front edge, a corner
    drive = PadDrive(sim, where, tilt_stiffness)
    substeps = int(sim.pipeline.substeps)
    total = CLOSE_TIME + DWELL_TIME + 0.02 / LIFT_SPEED + 0.1
    steps = steps or int(total / (substeps * 2e-3))
    print(" t[s]   world  mode  lift[mm]  F_pads[N]  F_fe[N]  tau_h_pads[Nm]  tau_h_fe[Nm]")
    plate = sim["plate"].entity
    for k in range(steps):
        sim.run(1)
        pw = drive.read(substeps)
        if k % 5:
            continue
        rd = plate.readings()
        fe = drive.elements()
        q = sim.pipeline.state_0.body_q.numpy().reshape(2, -1, 7)
        for w in range(2):
            z = q[w, plate.body, 2] - drive.plate_z
            f_pads, f_fe = -pw[w, 2], -fe[w, 2]
            tau = float(np.hypot(-pw[w, 2] * LEVER - pw[w, 3], pw[w, 4]))
            tau_fe = float(np.hypot(-fe[w, 2] * LEVER - fe[w, 3], fe[w, 4]))
            print(
                f"{(k + 1) * substeps * 2e-3:5.2f}  {w:5d}  {int(rd['mode'][w]):4d}  {1e3 * z:8.2f}  {f_pads:9.2f}  {f_fe:7.2f}  {tau:14.2f}  {tau_fe:12.2f}"
            )


if __name__ == "__main__":
    main(float(sys.argv[1]) if len(sys.argv) > 1 else 1000.0)
