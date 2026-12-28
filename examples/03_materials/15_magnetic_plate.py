# SPDX-License-Identifier: Apache-2.0
"""Magnetic plate: peel a build plate off its bed

A flexible steel plate lies on a magnetic bed with its front edge 12 mm over the bed's. Two pads
(19.8 x 7.9 mm, 4 kg, driven in position, 235 N of grip each, like a servo gripper) close on the middle of
that edge in world 0 and on a corner in world 1, then lift at 2 cm/s. The clip is world 0, rendered headless.

The plate is its mesh, a sheet of 25 x 25 nodes that move freely in 3D at the steel's own mass (a Foppl-von
Karman membrane that keeps its cells' area, and Kirchhoff bending), and nothing else: no rigid body stands in for it. The
pads' two faces hold the cells they cover (the nodes at the pair's mid-plane, in the plane on bristle springs that
stick up to the faces' friction on the grip force and slide past it), the magnet pulls each cell per its gap, and the
bed and the pads hold up what they touch. What the sheet puts on the pads is read as a force sensor behind them
would: its clamp on the pair and its press on the pads' faces outside it. This script prints ``F`` (the lift force)
and ``tau`` (the moment at a sensor 161.6 mm behind the pads) against the 100 N and 5 N m the real sensor can
carry.

Every number about the plate and the magnet is a placeholder (``rss.magnetic_plate``'s docstring says
which), chosen so the middle of the edge is out of reach of the sensor and a corner is within it.
"""

from __future__ import annotations

import sys

import numpy as np
import warp as wp

import robosimstudio as rss
from robosimstudio.core.schedule import Stage
from robosimstudio_materials.magnetic_plate import PadFace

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
        if k == 1:  # the bottom pad stands turned over, so that both faces are alike in their own frames
            qr = qr * wp.quat_inverse(wp.quat(1.0, 0.0, 0.0, 0.0))
        rv = wp.vec3(qr[0], qr[1], qr[2]) * (2.0 * wp.sign(qr[3]))
        tq = wp.vec3(0.0)
        for i in range(3):
            ct = 2.0 * wp.sqrt(tilt_stiffness * inertia[i])
            tq[i] = -(tilt_stiffness * rv[i] + (ct + dt * tilt_stiffness) * om[i]) / (
                1.0 + dt * ct / inertia[i] + dt * dt * tilt_stiffness / inertia[i]
            )
        body_f[b] = body_f[b] + wp.spatial_vector(f, tq)


class PadDrive:
    """The two pads' drive and the force sensor behind them (the sheet's clamp on the pair and its press on the pads'
    faces), as a stage of the scene's own schedule."""

    def __init__(self, sim, where: np.ndarray, tilt_stiffness: float = 1000.0) -> None:
        self.sim = sim
        self.nw = len(where)
        pipe = sim.pipeline
        self.device = pipe.model.device
        self.top, self.bot = int(sim.handles.objects["pad_top"].body), int(sim.handles.objects["pad_bottom"].body)
        self.plate = sim["plate"].entity
        self.bpw = int(self.plate._bpw)
        self.where = wp.array(where.astype(np.float32), dtype=float, device=self.device)
        self._place_pads(where)
        self.clock = wp.zeros(self.nw, dtype=float, device=self.device)
        self.tilt = float(tilt_stiffness)
        body_of = pipe.model.shape_body.numpy()
        every_pad = {b + w * self.bpw for w in range(self.nw) for b in (self.top, self.bot)}
        self.pad_shapes = np.isin(body_of, list(every_pad))
        """Per model shape: whether it is a pad's, in any world."""
        self.plate_z = BED_TOP + 0.5 * THICK
        self.plate_y = PAD_Y
        pipe.schedule.add(Stage(name="pad-drive", fn=self._drive_stage, phase="rigid_force"))
        pipe.invalidate_graph()

    def _place_pads(self, where: np.ndarray) -> None:
        """Stand every world's pads over its x, at rest, in both state buffers.

        The build's settling steps ran before the drive existed, so the pads have fallen from where they were put.
        """
        pipe = self.sim.pipeline
        worlds = self.sim.scene.worlds
        cstride = worlds.coords_per_world if worlds is not None else 0
        dstride = worlds.dofs_per_world if worlds is not None else 0
        rest = {"pad_top": (PAD_TOP_Z, (0.0, 0.0, 0.0, 1.0)), "pad_bottom": (PAD_BOTTOM_Z, (1.0, 0.0, 0.0, 0.0))}
        for state in (pipe.state_0, pipe.state_1):
            q, jq, jqd = state.body_q.numpy(), state.joint_q.numpy(), state.joint_qd.numpy()
            for name, (z, quat) in rest.items():
                ref = self.sim.handles.objects[name]
                for w, x in enumerate(where):
                    pose = np.array([x, PAD_Y, z, *quat], np.float32)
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

    def wrench(self) -> np.ndarray:
        """What the sheet puts on the pads as of the last physics step, ``(worlds, 6)``: force then moment about the pair's
        centre [N, N m], the way a force sensor behind them reads it: the sheet's clamp on the pair and its press on the
        faces outside it."""
        plate = self.plate
        clamp, press = plate.clamp.numpy(), plate.contacts()
        out = np.zeros((self.nw, 6))
        for w in range(self.nw):
            f, m, centre = clamp[w, 0:3], clamp[w, 3:6], clamp[w, 6:9]
            shape = press["shape"][w]
            on_pad = (shape >= 0) & self.pad_shapes[np.maximum(shape, 0)]
            fp = press["pressed"][w][on_pad].sum(axis=0)
            mp = press["pressed_moment"][w][on_pad].sum(axis=0) - np.cross(centre, fp)
            out[w] = np.r_[f + fp, m + mp]
        return out


def build(num_worlds: int = 2):
    """The scene: a bed, the plate on it, two pads at its front edge, one pair a world."""
    plate = rss.magnetic_plate(
        name="plate",
        at=(0.0, 0.0, BED_TOP + 0.5 * THICK),
        fingers=("pad_top", "pad_bottom"),
        pad_face=PadFace(
            centre=(0.0, 0.0, -PAD_HALF[2]),
            normal=(0.0, 0.0, -1.0),
            along=(0.0, 1.0, 0.0),
            half=(PAD_HALF[1], PAD_HALF[0]),
        ),
    )
    bed_half_y = 0.5 * SIDE - 0.5 * OVERHANG
    scene = rss.Scene(cell="void", physics=rss.MUJOCO_500HZ, name="magnetic_plate")
    scene.add(
        rss.slab(name="bed", half=(0.5 * SIDE, bed_half_y, 0.5 * BED_TOP), at=(0.0, 0.5 * OVERHANG, 0.5 * BED_TOP))
    )
    scene.add(plate)
    for name, z, quat in (
        ("pad_top", PAD_TOP_Z, (0.0, 0.0, 0.0, 1.0)),
        ("pad_bottom", PAD_BOTTOM_Z, (1.0, 0.0, 0.0, 0.0)),
    ):
        scene.add(
            rss.box(
                name=name,
                half=PAD_HALF,
                at=(0.0, PAD_Y, z),
                quat=quat,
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
    print(" t[s]   world  phase  lift[mm]  F[N]  tau_h[Nm]")
    plate = sim["plate"].entity
    for k in range(steps):
        sim.run(1)
        if k % 5:
            continue
        rd = plate.readings()
        pw = drive.wrench()
        for w in range(2):
            f = -pw[w, 2]
            tau = float(np.hypot(-pw[w, 2] * LEVER - pw[w, 3], pw[w, 4]))
            print(
                f"{(k + 1) * substeps * 2e-3:5.2f}  {w:5d}  {int(rd['phase'][w]):5d}  {1e3 * rd['lift'][w]:8.2f}  {f:6.2f}  {tau:9.2f}"
            )


if __name__ == "__main__":
    main(float(sys.argv[1]) if len(sys.argv) > 1 else 1000.0)
