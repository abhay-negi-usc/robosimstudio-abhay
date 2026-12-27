# SPDX-License-Identifier: Apache-2.0
"""The plate-removal fleet: where the door opener ends, the policy takes the X1E's magnetic build plate out (v1, nominal printer).

An episode starts at the opener's hand-over (``starts_close.npz``: the arm in front of the open door, the door
:data:`DOOR_RANGE_DEG` open) and succeeds when the plate is off the magnet and carried out past the case's front plane
by the scripted routine's own clearance (:data:`OUT_X`), still held in the gripper, with no contact of the arm, the hand
or the plate on the printer and the Axia80 under the real arm's protective stop. The scene is :mod:`x1e_plate`'s, every
world its own printer, bed, plate and arm; the action, the target, the lead and IK clamps and the input layout are the
door policies' (:mod:`door_env_free`), so one backend can run both.

* **The action** is the door's seven numbers: the TCP's linear and angular velocity (shares of ``V_MAX`` and ``W_MAX``)
  and the gripper's command, 0 open to 1 closed. At 1 the drivers' target is :data:`x1e_plate.GRIP_CMD`, past where the
  casings stop on the sheet, so the drivers' effort limit (:meth:`x1e_plate.Rig.set_grip`) sets the pinch,
  :data:`x1e_plate.GRIP_FORCE`.
* **The episode** moves through :class:`Phase` (``APPROACH`` -> ``GRIPPED`` -> ``PEELED`` -> ``OUT``) and ends in one
  :class:`End`. Every ended episode reports where in ``info`` (see :meth:`PlateFleet._info`).
* **The input** is the door's ``ABS_OBS`` slot for slot (``door_env_free.ABS_OBS``); the handle's slots carry the
  plate's grip line, and one slot is appended, the bed's height estimate. The critic sees the plate's state on top.
* **The expert** (:mod:`plate_expert`) is the scripted routine as actions; ``prefix_steps`` of an episode are its, and
  the policy's after (:meth:`PlateFleet.expert_active`).
"""

from __future__ import annotations

import enum
import math
import sys
from pathlib import Path

import door_env as E
import door_env_free as F
import numpy as np
import printer_door
import torch
from door_env import CTRL_DT, DECIMATION, _rotvec, fk_frames, tcp_pose

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import cell
import x1e_plate as XP

DOOR_RANGE_DEG = (95.0, 120.0)
"""The door's angle at an episode's start [deg], uniform (the user, 2026-12-26: the opener leaves it 95 to 120 open)."""
DOOR_LIMIT_DEG = 125.0
"""The door hinge's upper limit in this scene [deg]: the twin's own stop is :data:`printer_door.OPEN_LIMIT_DEG` (100),
under the user's range."""
P0_RANGE = (11.5e3, 14.3e3)
"""The magnet's pressure at the sheet [Pa], uniform per episode: ``x1e_plate.routine_steps`` sets it as the shell's
``wpar[:, 0]``; the range is the one the routine was checked over (the user's plate's, 2026-12-21)."""
OPENER_RANGE = (0.30, math.radians(30.0), 0.05)
"""The opener's whole placement range: the disc's radius [m], the yaw [rad] and the height [m] of
``door_env_free.WIDE_FILE``'s grid, which ``starts_close.npz``'s ``world`` rows lie in."""
START_NEED = 0.15
"""A hand-over row is used if its placement lies within this share of :data:`OPENER_RANGE` (the printer here stands
at the nominal place, so the nearer the row's, the nearer the arm is to where the opener left it relative to the printer)."""
START_CLEARANCE = 0.005
"""A hand-over row is drawn again if the arm's collision shapes stand nearer than this [m] to the case or the open door
(:meth:`x1e_plate.Clearance.measure`, taken at the drawn door angle)."""
START_TRIES = F.START_TRIES
MAX_STEPS = 600
"""An episode's cap [policy steps of 0.1 s]: the scripted expert succeeds in 365 to 406 steps (32 worlds, door 95 to 120
deg), so 60 s."""
DOOR_NOISE_DEG = 2.0
"""The door angle as seen [deg, normal, fixed for the episode]: the wrist camera's reading of the glass."""
BED_RANGE = 0.02
"""The bed height's range in the design (+-2 cm, v2), the scale of the bed-height input [m]."""
BED_EST_NOISE = 0.003
"""The bed height as estimated [m, normal, fixed for the episode]: the grip line's height is read from it."""
GRIP_Y = 0.06
"""Where on the lip's front edge the hand bites, across the printer [m], right of the plate's centre line (the lip spans
``PLATE_LIP_Y``). The routine's own pinch is the centre line (0); there the first peel reads 5.2 N m on the flange's y
axis, over the 5 N m stop (over 8 worlds with the stop's limits lifted: 0 -> 5.21, 0.02 -> 4.59, 0.04 -> 4.11,
0.08 -> 3.87, 0.11 -> 3.45; at 0.115 the plate's far corner meets the hinge side). Over 42 worlds a grip and the expert
with 0.03 of action noise, the successes' peak: 0.039 -> 4.43, 0.06 -> 4.15, 0.08 -> 3.86, 0.10 -> 3.96 N m, with the plate
on the printer from 0.10 on; the noise's own stops (10-28 N m jolts) are the same at every grip."""
OUT_X = XP.DEFAULT_ROUTINE.pull_clear
"""Success: the plate's rear stands this far out past the case's front plane, along the printer's x [m]
(:attr:`x1e_plate.Routine.pull_clear`)."""
REAR_X0 = XP.x1e_cad.PLATE_TAB_REAR_X
"""The seated plate's rear edge along the printer's x [m] (the tab's)."""

PEEL_HOLD_STEPS = 3
"""... and has done so this many policy steps running (the sheet's rear flicks off the bed in the first lift and lands back)."""
PEEL_CLEAR = 0.001
"""The plate counts as peeled (off the magnet, ``PEELED``) when the sheet reports it carried and every node of it stands this
far [m] over where it lay seated: a sheet lifted at its front and hinged on its rear edge reads carried too, with the
rear still on the bed."""
DROP_STEPS = 2
"""The plate counts as dropped when it has been peeled and the sheet has not reported it carried for this many policy steps
running (0.1 s each): the re-grip lets go for a moment, and the sheet reads free then, but the plate is not peeled yet."""
PRINTER_FAIL_N = 2.0
"""A hand, arm or plate pressing on the printer's inside (case, door, toolhead, back panel) over this [N] (one control
step's mean, summed over its contacts) ends the episode: the user's rule, 2026-12-17 and 2026-12-26."""
BED_LIMIT = E.CASE_LIMIT
"""The most the hand may press on the bed, its pad, posts and guides [N]: the door env's hand-on-case limit."""
NONPLATE_POINTS = E.DOOR_POINTS
"""Points a step per 10 N of anything but the plate pressed on by the arm or the hand (the door env's cost of pressing the
open door, ``DOOR_POINTS``), past :data:`NONPLATE_FREE_N`, to :data:`NONPLATE_CAP_N`."""
NONPLATE_FREE_N = E.NONGRIP_TOUCH_N
NONPLATE_CAP_N = E.DOOR_CAP_N

APPROACH_POINTS = 10.0
GRIP_POINTS = 10.0
PEEL_POINTS = 150.0
EXTRACT_POINTS = 150.0
FINISH_POINTS = 200.0
"""The reward in points (x ``E.POINTS_TO_REWARD``), each paid as it is gained and never twice: the hand's way to the
bite point, the grip, the plate's peel (1 - the share of the seated area still near the bed), its way out, and the finish,
scaled by ``force_factor`` of the load the stretch was made under (the finish by the episode's worst)."""
NEAR_BITE = 0.01
"""The fingertips this near the bite point [m] earn the whole approach."""

TOOL_AXES = ("Fx", "Fy", "Fz", "Tx", "Ty", "Tz")
GRIP_CLOSED = 0.8
"""The 2F-85's driver angle with its fingers shut on nothing [rad]: the closure input's scale (the door env's)."""
EXTRA_OBS = 1
"""The inputs the plate adds to the door's :data:`door_env_free.ABS_OBS`: the bed height estimate."""
EXTRA_CRITIC = 11
"""What only the critic sees: the door's true angle, the attached area share, the held area, the phase, the lift, the
magnet's pressure, the plate's rear and centre in the printer's frame (4), the pinch."""


class Phase(enum.IntEnum):
    """How far the plate removal has got; it only goes up."""

    APPROACH = 0
    GRIPPED = 1
    """The plate held on the bed (the fingers' pinch on it)."""
    PEELED = 2
    """Carried: held and off the magnet."""
    OUT = 3
    """Carried out past :data:`OUT_X`: success."""


class End(enum.IntEnum):
    """How an episode ended; ``RUNNING`` while it has not."""

    RUNNING = 0
    SUCCESS = 1
    PRINTER_CONTACT = 2
    """The tool, the arm or the plate on the case, the door, the toolhead or the back panel, over :data:`PRINTER_FAIL_N`."""
    ROBOT_CONTACT = 3
    """The arm on the bed or table past ``E.ARM_LIMIT``, the hand on the bed past :data:`BED_LIMIT`, the robot on itself
    past ``E.SELF_LIMIT``."""
    PROTECTIVE_STOP = 4
    """The raw Axia80 reading with the tool's weight past 100 N or 5 N m on an axis."""
    DROPPED = 5
    """The plate free (off the bed and not held) after it was gripped."""
    TIMEOUT = 6
    PLATE_FAULT = 7
    """The plate's sheet went non-finite or past its fault limits, or the state diverged: cut off with no penalty."""


FAILURES = (End.PRINTER_CONTACT, End.ROBOT_CONTACT, End.PROTECTIVE_STOP, End.DROPPED)
"""The terminal failures (penalised, the return bootstrapped from nothing)."""

CLASS_ROWS = {name: i for i, name in enumerate(XP.PRESS_NAMES)}


def world_to_printer(points: np.ndarray) -> np.ndarray:
    """Points ``[..., 3]`` in the sim's world, in the printer's frame [m]."""
    return XP.base_to_printer(cell.work_to_base(np.asarray(points, dtype=np.float64) - [0.0, 0.0, cell.SURFACE_Z]))


def base_to_printer(points: np.ndarray) -> np.ndarray:
    """Points ``[..., 3]`` in ``base``, in the printer's frame [m]."""
    return XP.base_to_printer(points)


def printer_to_base(points: np.ndarray) -> np.ndarray:
    """Points ``[..., 3]`` in the printer's frame, in ``base`` [m]."""
    origin, yaw = printer_door.placement()
    c, s = math.cos(yaw), math.sin(yaw)
    p = np.asarray(points, dtype=np.float64)
    return origin + np.stack([c * p[..., 0] - s * p[..., 1], s * p[..., 0] + c * p[..., 1], p[..., 2]], axis=-1)


def grip_line(y: np.ndarray) -> np.ndarray:
    """Where the hand bites the lip's front edge, at ``y [n]`` across the printer and the bed's nominal height, in ``base``
    ``[n, 3]`` [m]."""
    z = XP.BED_TOP_Z + 0.5 * XP.CONTACT_THICKNESS
    return printer_to_base(np.stack([np.full(len(y), XP.plate_front_x()), y, np.full(len(y), z)], axis=1))


class ArmClearance:
    """The closest approach of the robot's collision shapes to the case's and the door's boxes, for many worlds at once on
    the device: :meth:`x1e_plate.Clearance.measure`'s arithmetic over the same points and boxes, which on the host takes
    seconds a world. The distance is a box's signed one, taken at the points."""

    def __init__(self, clearance: XP.Clearance) -> None:
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        self.dev = dev
        rig = clearance.rig
        self.bpw = rig.bpw
        self.pts = torch.as_tensor(clearance.robot_pts, dtype=torch.float32, device=dev)
        self.body = torch.as_tensor(clearance.robot_body, dtype=torch.long, device=dev)
        self.boxes = [
            (
                b,
                torch.as_tensor(c, dtype=torch.float32, device=dev),
                torch.as_tensor(h, dtype=torch.float32, device=dev),
            )
            for b, c, h in clearance.boxes
        ]

    @staticmethod
    def _rotations(q: torch.Tensor) -> torch.Tensor:
        """Rotation matrices ``[..., 3, 3]`` of quaternions ``[..., 4]`` (x, y, z, w), as :func:`x1e_plate._rot` has them."""
        x, y, z, w = q.unbind(-1)
        rows = (
            torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
            torch.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
            torch.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1),
        )
        return torch.stack(rows, -2)

    def arm_distance(self, body_q: np.ndarray, chunk: int = 4) -> np.ndarray:
        """Per world of ``body_q [k, bodies, 7]``: the robot's closest distance to the case's and the door's boxes [m]."""
        out = []
        for i in range(0, len(body_q), chunk):
            bq = torch.as_tensor(body_q[i : i + chunk], dtype=torch.float32, device=self.dev)
            R = self._rotations(bq[..., 3:7])
            pts = torch.einsum("wnij,nj->wni", R[:, self.body], self.pts) + bq[:, self.body, :3]
            best = torch.full((len(bq),), float("inf"), device=self.dev)
            for b, c, h in self.boxes:
                centre = bq[:, b, :3] + R[:, b] @ c
                d = torch.einsum("wni,wij->wnj", pts - centre[:, None], R[:, b])
                gap = d.abs() - h
                inside = (gap < 0).all(-1)
                dist = torch.where(inside, gap.max(-1).values, gap.clamp(min=0).norm(dim=-1))
                best = torch.minimum(best, dist.min(-1).values)
            out.append(best.cpu().numpy())
        return np.concatenate(out)


class PlateFleet:
    """``num_worlds`` plate-removal worlds; ``reset()`` gives the observations and ``step(actions)`` takes ``[N, 7]`` in
    ``[-1, 1]`` and returns ``(obs, critic_obs, reward, done, truncated, info)``, resetting the worlds that ended."""

    printer_to_base = staticmethod(printer_to_base)

    ACT_DIM = 7
    OBS_DIM = F.ABS_OBS + EXTRA_OBS
    CRITIC_DIM = OBS_DIM + EXTRA_CRITIC

    def __init__(
        self,
        num_worlds: int = 32,
        seed: int = 0,
        *,
        prefix_share: float = 0.0,
        max_steps: int = MAX_STEPS,
        stop_scale: float = 1.0,
        flip: bool = False,
        grip_y: float | np.ndarray | None = None,
    ) -> None:
        import newton

        self.n = n = num_worlds
        self.rng = np.random.default_rng(seed)
        self.prefix_share = float(prefix_share)
        self.max_steps = max_steps
        self.grip_y = np.broadcast_to(
            np.asarray(GRIP_Y if grip_y is None else grip_y, dtype=float), (num_worlds,)
        ).copy()
        """Where on the lip each world's hand bites, across the printer [m] (:data:`GRIP_Y`: every world's, unless given)."""
        self.stop_scale = float(stop_scale)
        """The protective stop's limits as a multiple of the real arm's (1: the real ones; more is for diagnosis only)."""
        self.sim = XP.build(n, door_deg=DOOR_RANGE_DEG[0], open_limit_deg=DOOR_LIMIT_DEG)
        self.rig = rig = XP.Rig(self.sim, n)
        rig.set_grip(XP.GRIP_FORCE)
        rig.stiffen_arm(XP.ARM_GAIN)
        self._clearance_gpu = ArmClearance(XP.Clearance(rig))
        pipe = self.sim.pipeline
        self.cpw, self.dpw = rig.cpw, rig.dpw
        self.arm, self.drivers, self.door_q = rig.arm, rig.drivers, rig.door_q
        ds = self.sim.model.joint_qd_start.numpy()
        self.arm_dof = np.array([ds[rig.joint_labels.index(j)] for j in cell.JOINTS])
        self._row0 = pipe.state_0.joint_q.numpy().reshape(n, self.cpw)[0].copy()
        """A world's joint coordinates as built (the fingers open and in step with their linkage), the rows resets start from."""
        self.cmds, self.tips, self.gaps = rig.finger_table()
        self._newton = newton
        z = F._load_starts(F.CLOSE_FILE)
        w = z["world"].astype(np.float64)
        need = np.maximum.reduce(
            [
                np.hypot(w[:, 0], w[:, 1]) / OPENER_RANGE[0],
                np.abs(w[:, 2]) / OPENER_RANGE[1],
                w[:, 3] / OPENER_RANGE[2],
            ]
        )
        self.start_rows = np.flatnonzero(need <= START_NEED + 1e-9)
        self.start_q = z["joint_q"][self.start_rows, :6].astype(np.float64)
        self.start_closure = z["closure"][self.start_rows].astype(np.float64)
        bq = pipe.state_0.body_q.numpy().reshape(n, rig.bpw, 7)
        b = bq[0, rig.body_names.index("plate")]
        self._plate_R, self._plate_t = XP._rot(b[3:7]), b[:3].copy()
        self._exists = rig.plate.shell.grid.exists
        self.attached0 = float(np.median(rig.plate.readings()["attached_area"]))
        """The sheet's area within the bed's reach when seated [m^2]: what the peel's progress is a share of."""
        self._alloc()
        self._read_plate(update_phase=False)
        self._seated_rear, self._seated_centre = float(np.median(self.rear_x)), np.median(self.plate_c, axis=0)
        self._seated_low = float(np.median(self._low))
        self.rise = np.zeros(n)
        from plate_expert import PlateExpert

        self.expert = PlateExpert(self, flip=flip)
        self._reset_worlds(np.arange(n))

    # ------------------------------------------------------------ state
    def _alloc(self) -> None:
        n = self.n
        z = lambda *s, dt=float: np.zeros((n, *s), dtype=dt)  # noqa: E731
        self.q, self.qd = z(6), z(6)
        self.q_tgt, self.q_prev_tgt = z(6), z(6)
        self.p_tgt, self.R_tgt = z(3), np.tile(np.eye(3), (n, 1, 1))
        self.drv = z()
        self.g_cmd = z()
        self.last_action = z(7)
        self.wrench = z(6)
        self.u_period, self.un_period = z(2), z(2)
        self.u_peak = z()
        self.closure = z()
        self.steps = z(dt=int)
        self.phase = z(dt=int)
        self.mode = z(dt=int)
        self.door_deg, self.p0, self.start_idx = z(), z(), z(dt=int)
        self.prefix_steps = z(dt=int)
        self.redraws = z(dt=int)
        self.start_fell_back = z(dt=bool)
        self.q_cmd = z(6)
        self.door_seen = z()
        self.bed_est = z()
        self.yaw_seen = z()
        self.grip_seen = z(3)
        self.origin_noise = z(2)
        self.phi, self.points = z(4), z()
        self.collected = z()
        self.peak_raw = z(6)
        self.peak_contact = z(6)
        self.press_peak = z(len(XP.PRESS_NAMES))
        self.nongrip_hit = z(dt=bool)
        self.lost = z(dt=int)
        self.off_run = z(dt=int)
        self.rise = z()
        self.worst = z()
        self.d0 = z()
        self.lift = z()
        self.attached_share = z()
        self.held_area = z()
        self.rear_x = z()
        self.plate_c = z(3)
        self.pinch = z()

    def expert_active(self) -> np.ndarray:
        """The worlds whose current step is the expert's (the first ``prefix_steps`` of the episode)."""
        return self.steps < self.prefix_steps

    # ------------------------------------------------------------ resets
    def _write_state(self, worlds: np.ndarray, q_arm: np.ndarray, door_deg: np.ndarray, closure: np.ndarray) -> None:
        """Put ``worlds``' arm at ``q_arm [k, 6]``, the fingers at ``closure`` of shut, the door at ``door_deg``, all at rest."""
        pipe = self.sim.pipeline
        jq = pipe.state_0.joint_q.numpy().copy()
        jqd = pipe.state_0.joint_qd.numpy().copy()
        for i, w in enumerate(worlds):
            row = self._row0.copy()
            row[self.arm] = q_arm[i]
            row[self.drivers] = closure[i] * GRIP_CLOSED
            row[self.door_q] = math.radians(door_deg[i])
            jq[w * self.cpw : (w + 1) * self.cpw] = row
            jqd[w * self.dpw : (w + 1) * self.dpw] = 0.0
        for state in (pipe.state_0, pipe.state_1):
            state.joint_q.assign(jq)
            state.joint_qd.assign(jqd)
        self._newton.eval_fk(self.sim.model, pipe.state_0.joint_q, pipe.state_0.joint_qd, pipe.state_0)
        import warp as wp

        wp.copy(pipe.state_1.body_q, pipe.state_0.body_q)
        wp.copy(pipe.state_1.body_qd, pipe.state_0.body_qd)
        mark = getattr(pipe, "mark_dirty", None)
        if callable(mark):
            mark()

    def _arm_free(self, worlds: np.ndarray) -> np.ndarray:
        """Whether each of ``worlds``' arm stands clear (:data:`START_CLEARANCE`) of the case and the open door."""
        bq = self.sim.pipeline.state_0.body_q.numpy().reshape(self.n, -1, 7)[worlds]
        return self._clearance_gpu.arm_distance(bq) >= START_CLEARANCE

    def _lay_plates(self, worlds: np.ndarray) -> None:
        """Lay ``worlds``' sheets flat on the bed at rest: ``MagneticPlate.reset``'s steps, once for all of them (its per-world
        call costs a pass over every world's nodes, so a fleet's reset would cost the square of its size)."""
        plate = self.rig.plate
        flags = np.zeros(self.n, np.int32)
        flags[worlds] = 1
        plate.shell.reset(flags)
        for arr, value in ((plate._first, 1), (plate._grip, 0.0), (plate._faults, 0)):
            host = arr.numpy()
            host[worlds] = value
            arr.assign(host)

    def _reset_worlds(self, worlds: np.ndarray) -> None:
        """Draw the ended ``worlds``' episodes (door, magnet, hand-over row, the estimates' errors) and put them there."""
        worlds = np.asarray(worlds)
        k = len(worlds)
        if not k:
            return
        door = self.rng.uniform(*DOOR_RANGE_DEG, k)
        p0 = self.rng.uniform(*P0_RANGE, k)
        todo = np.arange(k)
        rows = np.zeros(k, dtype=int)
        redraws = np.zeros(k, dtype=int)
        fell = np.zeros(k, dtype=bool)
        for _ in range(START_TRIES):
            rows[todo] = self.rng.integers(0, len(self.start_rows), len(todo))
            self._write_state(worlds[todo], self.start_q[rows[todo]], door[todo], self.start_closure[rows[todo]])
            free = self._arm_free(worlds[todo])
            if free.all():
                todo = todo[:0]
                break
            redraws[todo[~free]] += 1
            todo = todo[~free]
        if len(todo):  # the last draw stands, flagged: no row of the table fits this door
            fell[todo] = True
        self._lay_plates(worlds)
        wpar = self.rig.plate.shell.wpar.numpy().reshape(self.n, 8)
        wpar[worlds, 0] = p0
        self.rig.plate.shell.wpar.assign(wpar.ravel())
        q0 = self.start_q[rows]
        self.q[worlds], self.qd[worlds] = q0, 0.0
        self.q_tgt[worlds] = self.q_prev_tgt[worlds] = q0
        self.p_tgt[worlds], self.R_tgt[worlds] = tcp_pose(q0)
        self.closure[worlds] = self.start_closure[rows]
        self.drv[worlds] = self.start_closure[rows] * GRIP_CLOSED
        self.g_cmd[worlds] = self.drv[worlds] / XP.GRIP_CMD
        self.last_action[worlds] = 0.0
        self.q_cmd[worlds] = q0
        self.rig._targets[:] = self.sim.pipeline.control.joint_target_q.numpy()
        self.rig.hold_ramp(self.q_cmd)
        XP._write_targets(self.sim, self.rig, self.q_cmd, self.drv)
        self.door_deg[worlds], self.p0[worlds], self.start_idx[worlds] = door, p0, self.start_rows[rows]
        self.redraws[worlds], self.start_fell_back[worlds] = redraws, fell
        self.steps[worlds] = 0
        self.phase[worlds] = Phase.APPROACH
        self.mode[worlds] = 0
        self.wrench[worlds] = 0.0
        self.u_period[worlds] = self.un_period[worlds] = 0.0
        self.u_peak[worlds] = 0.0
        self.collected[worlds] = 0.0
        self.points[worlds] = 0.0
        self.phi[worlds] = 0.0
        self.peak_raw[worlds] = 0.0
        self.peak_contact[worlds] = 0.0
        self.press_peak[worlds] = 0.0
        self.nongrip_hit[worlds] = False
        self.lost[worlds] = 0
        self.off_run[worlds] = 0
        self.rise[worlds] = 0.0
        self.worst[worlds] = 0.0
        self.lift[worlds], self.held_area[worlds], self.pinch[worlds] = 0.0, 0.0, 0.0
        self.attached_share[worlds] = 1.0
        self.rear_x[worlds] = self._seated_rear
        self.plate_c[worlds] = self._seated_centre
        # what the estimates get wrong, fixed for the episode
        self.grip_seen[worlds] = self.rng.normal(0.0, F.HANDLE_NOISE, (k, 3))
        self.bed_est[worlds] = XP.BED_TOP_Z + self.rng.normal(0.0, BED_EST_NOISE, k)
        self.grip_seen[worlds, 2] = self.bed_est[worlds] - XP.BED_TOP_Z
        self.yaw_seen[worlds] = self.rng.normal(0.0, F.YAW_NOISE, k)
        self.door_seen[worlds] = door + self.rng.normal(0.0, DOOR_NOISE_DEG, k)
        self.origin_noise[worlds] = self.rng.normal(0.0, F.HANDLE_NOISE, (k, 2))
        self.expert.reset(worlds)
        script = self.expert.script_steps[worlds]
        part = self.rng.random(k) < self.prefix_share
        self.prefix_steps[worlds] = np.where(part, (self.rng.random(k) * script).astype(int), 0)
        bite = self._bite_point()[worlds]
        self.d0[worlds] = np.linalg.norm(self._tip_printer(q0, self.drv[worlds]) - bite, axis=1)

    def _bite_point(self) -> np.ndarray:
        """Where the fingertips go, the routine's bite point, in the printer's frame ``[n, 3]`` [m]."""
        return self.expert.bite_pt[None] + np.stack(
            [np.zeros(self.n), self.grip_y - self.expert.r.pinch_y, np.zeros(self.n)], axis=1
        )

    def _tip_printer(self, q: np.ndarray, drv: np.ndarray) -> np.ndarray:
        """The fingertips' midpoint at joints ``q [k, 6]`` and finger angle ``drv [k]``, in the printer's frame [m]."""
        tip_z = np.interp(drv, self.cmds, self.tips)
        F_ = fk_frames(np.asarray(q, dtype=np.float64))[-1]
        return base_to_printer(F_[:, :3, 3] + F_[:, :3, 2] * tip_z[:, None])

    def reset(self):
        self._reset_worlds(np.arange(self.n))
        return self._observe()

    # ------------------------------------------------------------ the step
    def step(self, actions: np.ndarray):
        a = np.clip(np.asarray(actions, dtype=np.float64), -1.0, 1.0)
        dt = CTRL_DT * DECIMATION
        p_meas, R_meas = tcp_pose(self.q)
        p = self.p_tgt + a[:, :3] * F.V_MAX * dt
        lead = p - p_meas
        size = np.linalg.norm(lead, axis=1, keepdims=True)
        p = np.clip(p_meas + lead * np.minimum(1.0, F.LEAD_MAX / np.maximum(size, 1e-9)), *F.WORKSPACE)
        R = F._expmap(a[:, 3:6] * F.W_MAX * dt) @ self.R_tgt
        rlead = _rotvec(R @ np.transpose(R_meas, (0, 2, 1)))
        rsize = np.linalg.norm(rlead, axis=1, keepdims=True)
        R = F._expmap(rlead * np.minimum(1.0, F.ROT_LEAD_MAX / np.maximum(rsize, 1e-9))) @ R_meas
        q_new = F.ik_pose(self.q_tgt, p, R)
        q_new = self.q_tgt + np.clip(q_new - self.q_tgt, -F.Q_STEP_MAX, F.Q_STEP_MAX)
        q_new = np.clip(q_new, -2 * np.pi, 2 * np.pi)
        self.q_prev_tgt, self.q_tgt = self.q_tgt, q_new
        self.p_tgt, self.R_tgt = tcp_pose(q_new)
        self.g_cmd = (a[:, 6] + 1.0) / 2.0
        self.drv = self.g_cmd * XP.GRIP_CMD
        n = self.n
        self._peak_contact = np.zeros((n, 6))
        self._peak_raw_step = np.zeros((n, 6))
        self._press_step = np.zeros((n, len(XP.PRESS_NAMES)))
        self._stop_first = np.full(n, -1, dtype=int)
        self._stop_axis = np.zeros(n, dtype=int)
        self._stop_value = np.zeros(n)
        self._plate_failed = np.zeros(n, dtype=bool)
        for k in range(DECIMATION):
            f = (k + 1) / DECIMATION
            self.q_cmd = self.q_prev_tgt + f * (self.q_tgt - self.q_prev_tgt)
            XP._write_targets(self.sim, self.rig, self.q_cmd, self.drv)
            self.sim.step_teleop()
            self._sense(k)
        d_a = a[:, :6] - self.last_action[:, :6]
        self.jerk = np.einsum("ij,ij->i", d_a, d_a)
        self.steps += 1
        self.last_action = a
        return self._after_step()

    def _sense(self, k: int) -> None:
        """One control step's readings: the Axia80's wrench (contact, then raw with the tool's weight), the presses, the plate."""
        rig = self.rig
        jq = self.sim.pipeline.state_0.joint_q.numpy().reshape(self.n, self.cpw).astype(np.float64)
        self.q = jq[:, self.arm]
        contact = rig.read().astype(np.float64)
        raw = contact + E.tool_offset(self.q)
        press, _ = rig.presses()
        rig.clear()
        self.wrench = contact
        self._peak_contact = np.maximum(self._peak_contact, np.abs(contact))
        self._peak_raw_step = np.maximum(self._peak_raw_step, np.abs(raw))
        self._press_step = np.maximum(self._press_step, press.astype(np.float64))
        lim = np.r_[[E.F_LIMIT] * 3, [E.TAU_LIMIT] * 3]
        over = np.abs(raw) > self.stop_scale * lim
        hit = over.any(1) & (self._stop_first < 0)
        axis = np.argmax(np.abs(raw) / lim, axis=1)
        self._stop_first = np.where(hit, k, self._stop_first)
        self._stop_axis = np.where(hit, axis, self._stop_axis)
        self._stop_value = np.where(hit, raw[np.arange(self.n), axis], self._stop_value)
        self._plate_failed |= np.asarray(rig.plate.readings()["failed"], dtype=bool)

    # ------------------------------------------------------------ the plate's state
    def _nodes_printer(self) -> np.ndarray:
        """The sheet's nodes in the printer's frame, ``(n, ny, nx, 3)`` [m]."""
        pos = self.rig.plate.shell.positions().astype(np.float64)
        world = pos @ self._plate_R.T + self._plate_t
        return world_to_printer(world)

    def _read_plate(self, *, update_phase: bool = True) -> dict:
        rd = self.rig.plate.readings()
        self.mode = np.asarray(rd["phase"]).astype(int)
        self.lift = np.asarray(rd["lift"], dtype=np.float64)
        self.held_area = np.asarray(rd["held_area"], dtype=np.float64)
        self.attached_share = np.asarray(rd["attached_area"], dtype=np.float64) / self.attached0
        self.pinch = np.asarray(rd["grip"], dtype=np.float64)
        nodes = self._nodes_printer()
        ex = self._exists[None]
        with np.errstate(invalid="ignore"):
            self.rear_x = np.where(ex, nodes[..., 0], np.inf).reshape(self.n, -1).min(1)
            self.plate_c = (np.where(ex[..., None], nodes, 0.0).reshape(self.n, -1, 3).sum(1)) / ex.sum()
            low = np.where(ex, nodes[..., 2], np.inf).reshape(self.n, -1).min(1)
        self._low = low
        self.rise = low - getattr(self, "_seated_low", 0.0)
        if update_phase:
            held = (self.mode == 1) | (self.mode == XP.CARRIED)
            self.phase = np.where(held, np.maximum(self.phase, Phase.GRIPPED), self.phase)
            off = (self.mode == XP.CARRIED) & (self.rise >= PEEL_CLEAR)
            self.off_run = np.where(off, self.off_run + 1, 0)
            self.phase = np.where(self.off_run >= PEEL_HOLD_STEPS, np.maximum(self.phase, Phase.PEELED), self.phase)
            carried = (self.mode == XP.CARRIED) | (self.phase < Phase.PEELED)
            self.lost = np.where(carried, 0, self.lost + 1)
        return rd

    # ------------------------------------------------------------ the end of a step
    def _after_step(self):
        self._read_plate()
        n = self.n
        q = self.q
        jq_ok = np.isfinite(q).all(1) & np.isfinite(self.wrench).all(1) & np.isfinite(self.rear_x)
        P = self._press_step
        self.qd = self.sim.pipeline.state_0.joint_qd.numpy().reshape(n, self.dpw)[:, self.arm_dof].astype(np.float64)
        self.closure = self.sim.pipeline.state_0.joint_q.numpy().reshape(n, self.cpw)[:, self.drivers[0]] / GRIP_CLOSED
        self.u_period = np.stack(
            [self._peak_contact[:, :3].max(1) / E.F_LIMIT, self._peak_contact[:, 3:].max(1) / E.TAU_LIMIT], 1
        )
        self.un_period = np.stack(
            [self._peak_raw_step[:, :3].max(1) / E.F_LIMIT, self._peak_raw_step[:, 3:].max(1) / E.TAU_LIMIT], 1
        )
        self.u_peak = np.maximum(self.u_peak, self.u_period.max(1))
        self.peak_raw = np.maximum(self.peak_raw, self._peak_raw_step)
        self.peak_contact = np.maximum(self.peak_contact, self._peak_contact)
        self.press_peak = np.maximum(self.press_peak, P)
        printer = np.maximum.reduce([P[:, 0], P[:, 1], P[:, 2]])
        robot = (
            (P[:, CLASS_ROWS["self"]] > E.SELF_LIMIT)
            | (np.maximum(P[:, CLASS_ROWS["robot_table"]], P[:, CLASS_ROWS["arm_bed"]]) > E.ARM_LIMIT)
            | (P[:, CLASS_ROWS["tool_bed"]] > BED_LIMIT)
        )
        stop = self._stop_first >= 0
        fault = self._plate_failed | ~jq_ok
        dropped = self.lost >= DROP_STEPS
        out_ok = (self.phase >= Phase.PEELED) & (self.mode == XP.CARRIED) & (self.rear_x >= OUT_X)
        timeout = self.steps >= self.max_steps
        end = np.full(n, End.RUNNING, dtype=int)
        for cond, reason in (
            (timeout, End.TIMEOUT),
            (out_ok, End.SUCCESS),
            (dropped, End.DROPPED),
            (robot, End.ROBOT_CONTACT),
            (printer > PRINTER_FAIL_N, End.PRINTER_CONTACT),
            (stop, End.PROTECTIVE_STOP),
            (fault, End.PLATE_FAULT),
        ):  # later rows win: a fault beats a stop beats a contact, and any failure beats a success
            end = np.where(cond, int(reason), end)
        self.phase = np.where(end == End.SUCCESS, int(Phase.OUT), self.phase)
        reward, _ = self._reward(end, P, jq_ok)
        self.collected += reward
        done = np.isin(end, [int(End.SUCCESS), *map(int, FAILURES)])
        truncated = np.isin(end, [int(End.TIMEOUT), int(End.PLATE_FAULT)])
        obs, critic = self._observe()
        info = self._info(end, done, truncated, obs, critic)
        ended = np.flatnonzero(done | truncated)
        if len(ended):
            self._reset_worlds(ended)
            obs, critic = self._observe()
        return obs, critic, reward.astype(np.float64), done, truncated, info

    def _reward(self, end: np.ndarray, P: np.ndarray, finite: np.ndarray):
        """This step's reward and points: the progress gained in each phase, scaled by how hard the step pressed on
        anything, the finish, the cost of pressing on what is not the plate, and what a failure loses."""
        n = self.n
        tip = self._tip_printer(self.q, self.drv)
        d = np.linalg.norm(tip - self._bite_point(), axis=1)
        approach = np.clip((self.d0 - d) / np.maximum(self.d0 - NEAR_BITE, 1e-6), 0.0, 1.0) * APPROACH_POINTS
        gripped = self.phase >= Phase.GRIPPED
        peel = np.where(gripped, np.clip(1.0 - self.attached_share, 0.0, 1.0), 0.0) * PEEL_POINTS
        span = OUT_X - REAR_X0
        extract = (
            np.where(self.phase >= Phase.PEELED, np.clip((self.rear_x - REAR_X0) / span, 0.0, 1.0), 0.0)
            * EXTRACT_POINTS
        )
        phi = np.stack([approach, GRIP_POINTS * gripped, peel, extract], 1)
        phi = np.maximum(phi, self.phi)
        gain = (phi - self.phi).sum(1)
        self.phi = phi
        nonplate = sum(P[:, CLASS_ROWS[c]] for c in ("tool_printer", "arm_printer", "plate_printer", "robot_table", "tool_bed", "arm_bed", "self"))  # fmt: skip
        load = np.maximum.reduce([E.F_LIMIT * self.un_period.max(1), nonplate])
        points = gain * E.force_factor(load)
        self.worst = np.maximum(self.worst, load)
        success = end == End.SUCCESS
        points = points + np.where(success, FINISH_POINTS * E.force_factor(self.worst), 0.0)
        over = np.clip(nonplate - NONPLATE_FREE_N, 0.0, NONPLATE_CAP_N - NONPLATE_FREE_N)
        points = points - NONPLATE_POINTS * over / 10.0
        first = (nonplate > E.NONGRIP_TOUCH_N) & ~self.nongrip_hit
        points = np.where(self.nongrip_hit | first, points * E.NONGRIP_FACTOR, points)
        points = points - np.where(first, (1.0 - E.NONGRIP_FACTOR) * self.points, 0.0)
        self.nongrip_hit |= first
        failed = np.isin(end, list(map(int, FAILURES)))
        points = points - np.where(failed, (1.0 - E.NONGRIP_FACTOR) * (self.points + points), 0.0)
        points = np.where(finite, points, 0.0)
        self.points += points
        del n
        return points * E.POINTS_TO_REWARD, points

    # ------------------------------------------------------------ observation
    def _observe(self) -> tuple[np.ndarray, np.ndarray]:
        n = self.n
        q = self.q
        p, R = tcp_pose(q)
        origin, yaw0 = printer_door.placement()
        w = self.wrench + self.rng.normal(0.0, 1.0, self.wrench.shape) * np.r_[[E.F_NOISE] * 3, [E.TAU_NOISE] * 3]
        grip_seen = grip_line(self.grip_y) + self.grip_seen
        yaw = yaw0 + self.yaw_seen
        c, s = np.cos(yaw), np.sin(yaw)
        door = self.door_seen
        gx, _, gh = printer_door.GLASS
        hx, hy = printer_door.HINGE
        rx, ry = printer_door.GLASS_X0 + gx / 2 - hx, (printer_door.GLASS_Y0 + printer_door.GLASS_Y1) / 2 - hy
        th = -np.radians(door)  # opening turns about -z
        gpx = hx + np.cos(th) * rx - np.sin(th) * ry
        gpy = hy + np.sin(th) * rx + np.cos(th) * ry
        o = origin[None] + np.c_[self.origin_noise, np.zeros(n)]
        glass = o + np.stack([c * gpx - s * gpy, s * gpx + c * gpy, np.full(n, printer_door.GLASS_Z0 + gh / 2)], 1)
        frames = fk_frames(q)
        points = [
            p,
            frames[6][:, :3, 3],
            frames[4][:, :3, 3],
            (frames[2][:, :3, 3] + frames[3][:, :3, 3]) / 2,
            frames[2][:, :3, 3],
        ]
        obs = np.concatenate(
            [
                q,
                self.qd,
                p,
                R[:, :, 0],
                R[:, :, 1],
                grip_seen,
                self.p_tgt,
                self.R_tgt[:, :, 0],
                self.R_tgt[:, :, 1],
                w[:, :3] / 20.0,
                w[:, 3:] / 2.0,
                self.u_period,
                self.u_peak[:, None],
                self.g_cmd[:, None],
                self.closure[:, None],
                self.last_action,
                (self.yaw_seen / F.PLACE_RANGE[2])[:, None],
                grip_seen,
                (door / E.SUCCESS_DEG)[:, None],
                glass,
                np.zeros((n, 1)),
                *points,
                ((self.bed_est - XP.BED_TOP_Z) / BED_RANGE)[:, None],
            ],
            1,
        ).astype(np.float32)
        held = self.held_area / 2.0e-3
        critic = np.concatenate(
            [
                obs,
                (self.door_deg / E.SUCCESS_DEG)[:, None],
                self.attached_share[:, None],
                held[:, None],
                (self.phase / float(Phase.OUT))[:, None],
                (self.lift / 0.05)[:, None],
                ((self.p0 - 0.5 * sum(P0_RANGE)) / (0.5 * (P0_RANGE[1] - P0_RANGE[0])))[:, None],
                (self.rear_x / 0.3)[:, None],
                self.plate_c / np.array([0.3, 0.1, 0.1]),
                (self.pinch / XP.GRIP_FORCE)[:, None],
            ],
            1,
        ).astype(np.float32)
        return obs, critic

    # ------------------------------------------------------------ what ended and where
    def _info(self, end, done, truncated, obs, critic) -> dict:
        n = self.n
        ended = done | truncated
        success = end == End.SUCCESS
        pair = np.full(n, "", dtype=object)
        axis = np.full(n, "", dtype=object)
        failed = np.isin(end, list(map(int, FAILURES)))
        hand = base_to_printer(tcp_pose(self.q)[0])
        for w in np.flatnonzero(ended & ((end == End.PRINTER_CONTACT) | (end == End.ROBOT_CONTACT))):
            names = [n_ for n_, v in zip(XP.PRESS_NAMES, self._press_step[w], strict=True) if v > NONPLATE_FREE_N]
            shapes = [f"{a}|{b}" for a, b, _, _ in self.rig.touching(int(w), top=2)]
            pair[w] = ",".join(names) + (" [" + "; ".join(shapes) + "]" if shapes else "")
        for w in np.flatnonzero(end == End.PROTECTIVE_STOP):
            axis[w] = f"{TOOL_AXES[self._stop_axis[w]]}={self._stop_value[w]:.1f}"
        for w in np.flatnonzero(end == End.DROPPED):
            pair[w] = f"plate lift {self.lift[w]:.3f} m, plate z {self.plate_c[w, 2]:.3f} m"
        lim = self.peak_raw
        within = (lim[:, :3].max(1) < E.F_LIMIT) & (lim[:, 3:].max(1) < E.TAU_LIMIT)
        info = {
            "success": success,
            "true_success": success & within & (self.press_peak[:, :7].max(1) <= E.NONGRIP_TOUCH_N),
            "failed": failed,
            "truncated": truncated,
            "end": end.copy(),
            "end_phase": self.phase.copy(),
            "end_pair": pair,
            "end_axis": axis,
            "end_hand": hand,
            "end_plate_lift": self.lift.copy(),
            "plate_fault": end == End.PLATE_FAULT,
            "points": self.points.copy(),
            "return": self.collected.copy(),
            "steps": self.steps.copy(),
            "door_deg": self.door_deg.copy(),
            "p0": self.p0.copy(),
            "prefix_steps": self.prefix_steps.copy(),
            "expert_steps": np.minimum(self.steps, self.prefix_steps),
            "start_idx": self.start_idx.copy(),
            "redraws": self.redraws.copy(),
            "start_fell_back": self.start_fell_back.copy(),
            "f_peak": self.peak_raw[:, :3].max(1),
            "t_peak": self.peak_raw[:, 3:].max(1),
            "f_peak_contact": self.peak_contact[:, :3].max(1),
            "t_peak_contact": self.peak_contact[:, 3:].max(1),
            "press_peak": self.press_peak.copy(),
            "pinch": self.pinch.copy(),
            "rear_x": self.rear_x.copy(),
            "final_obs": obs.copy(),
            "final_critic": critic.copy(),
        }
        return info
