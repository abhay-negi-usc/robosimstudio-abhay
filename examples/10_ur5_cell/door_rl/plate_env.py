# SPDX-License-Identifier: Apache-2.0
"""The plate-removal fleet: where the door opener ends, the policy takes the X1E's magnetic build plate out (nominal printer).

An episode starts at the opener's hand-over (``starts_close.npz``: the arm in front of the open door, the door
:data:`DOOR_RANGE_DEG` open) and succeeds when the plate is off the magnet and carried out past the case's front plane
by the scripted routine's own clearance (:data:`OUT_X`), still held in the gripper, with no contact of the arm, the hand
or the held plate on the printer and the Axia80 under the protective stop (``stop_scale`` times the real arm's).
A plate dropped on the bed is taken up again in the same episode; one that falls off the bed ends it. The scene is :mod:`x1e_plate`'s, every
world its own printer, bed, plate and arm; the action, the target, the lead and IK clamps and the input layout are the
door policies' (:mod:`door_env_free`), so one backend can run both.

* **The action** is the door's seven numbers: the TCP's linear and angular velocity (shares of ``V_MAX`` and ``W_MAX``)
  and the gripper's command, 0 open to 1 closed. At 1 the drivers' target is :data:`x1e_plate.GRIP_CMD`, past where the
  casings stop on the sheet, so the drivers' effort limit (:meth:`x1e_plate.Rig.set_grip`) sets the pinch,
  :data:`x1e_plate.GRIP_FORCE`.
* **The episode** moves through :class:`Phase` (``APPROACH`` -> ``GRIPPED`` -> ``PEELED`` -> ``OUT``) and ends in one
  :class:`End`. Every ended episode reports where in ``info`` (see :meth:`PlateFleet._info`).
* **The input** is the door's ``ABS_OBS`` slot for slot (``door_env_free.ABS_OBS``); the handle's slots carry the
  bite point as the plate's marker places it, and :data:`EXTRA_OBS` slots are appended: the bed's height estimate and
  the marker's pose as the wrist camera last saw it (:meth:`PlateFleet._look_marker`). The critic sees the plate's state
  on top.
* **The start** is one of :class:`Start`: the plate in its seat or out of it, the policy from the hand-over, or the expert
  (:mod:`plate_expert`, the scripted routine as actions) first, part of the way or to a drop. The expert's steps are the
  first ``prefix_steps`` (:meth:`PlateFleet.expert_active`, :meth:`PlateFleet.scripted_action`); the training leaves
  their actions out of the policy's loss.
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
MAX_STEPS = 900
"""An episode's cap [policy steps of 0.1 s]: the scripted expert succeeds in 365 to 406 steps (32 worlds, door 95 to 120
deg); a drop and a second grip take longer, so 90 s."""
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
running (0.1 s each): the re-grip lets go for a moment, and the sheet reads free then, but the plate is not peeled yet.
The episode goes on from a drop; the points gained since the grip are taken back, and :data:`DROP_POINTS` with them."""
DROP_POINTS = 20.0
FELL_DROP = 0.02
"""The plate has fallen off the bed when its lowest node stands this far [m] under where it lay seated: out of the printer
onto the table, or past the bed's front. That ends the episode (the user, 2026-12-28); the scene has neither the table nor
the chamber's floor for the sheet to land on."""
PRINTER_FAIL_N = 2.0
"""A hand, arm or plate pressing on the printer's inside (case, door, toolhead, back panel) over this [N] (one control
step's mean, summed over its contacts) ends the episode: the user's rule, 2026-12-17 and 2026-12-26. The plate's push
counts while the hand holds it: a dropped plate may lie on the posts and the guides."""
OVER_POINTS = 0.5
"""Points a step costs per unit of the raw wrench past the real arm's protective stop (its largest axis' share of the
limit, less 1), up to the training's own stop at ``stop_scale`` times it. The user, 2026-12-28: the stop at 3x the real
one to start, a cost that grows slowly past the real limit, and the limit trained down to later."""
BED_LIMIT = E.CASE_LIMIT
"""The most the hand may press on the bed, its pad, posts and guides [N]: the door env's hand-on-case limit."""
NONPLATE_POINTS = E.DOOR_POINTS
"""Points a step per 10 N of anything but the plate pressed on by the arm or the hand (the door env's cost of pressing the
open door, ``DOOR_POINTS``), past :data:`NONPLATE_FREE_N`, to :data:`NONPLATE_CAP_N`."""
NONPLATE_FREE_N = E.NONGRIP_TOUCH_N
NONPLATE_CAP_N = E.DOOR_CAP_N

APPROACH_POINTS = 10.0
GRIP_POINTS = 40.0
PEEL_POINTS = 150.0
EXTRACT_POINTS = 150.0
FINISH_POINTS = 200.0
"""The reward in points (x ``E.POINTS_TO_REWARD``), each paid as it is gained and never twice: the hand's way to the
bite point, the grip, the plate's peel (1 - the share of the seated area still near the bed), its way out, and the finish,
scaled by ``force_factor`` of the load the stretch was made under (the finish by the episode's worst)."""
NEAR_BITE = 0.01
"""The fingertips this near the bite point [m] earn the whole approach."""
TICK_POINTS = 0.02
"""What each tick costs, so waiting out the clock does not pay; a failure also pays the ticks it cut short, so ending an
episode on the printer never costs less than waiting."""

CROOKED_X = (0.0, 0.06)
CROOKED_Y = 0.008
CROOKED_YAW_DEG = 6.0
"""A crooked start's plate: out of its seat, shifted forward (+x) by up to 60 mm, across by up to 8 mm either way and
turned by up to 6 deg either way about its centre, flat on the pad, and clear of the posts and the side guides by
:data:`CROOKED_CLEAR` (drawn again until it is)."""
CROOKED_CLEAR = 0.001
DROP_WAIT = 25
"""A drop start: the expert's removal until it pulls the carried plate out, up to this many policy steps of the pull
(uniform, 0 to 10 cm of it), then the hand opens and stands still for :data:`RELEASE_STEPS`, then the policy goes on from
wherever the plate fell. Opened before the pull, just over the magnet, the hand took 22 to 32 N m on the wrist as the
plate snapped back (8 worlds, 12-28); opened in the pull, the plate lands on the bed slid forward (the drop probe)."""
RELEASE_STEPS = 15
DROP_START_CAP = 450
"""A drop start whose expert has not got the plate carried by this step hands over as it is."""
PART_LATE_SHARE = 0.5
"""The part-way starts handed over after the last bite, split evenly across the :class:`HandOver` points past
``SCRIPT``; the rest hand over before it."""
PULL_SHARE = (0.1, 0.8)
"""How much of the pull a ``PULL`` hand-over has done (uniform), short of the plate being out."""
NEAR_RANGE = (0.02, 0.05)
"""A near start: the expert's approach until the fingertips are this close to the bite point (uniform) [m], the hand
still open, then the policy grips."""

MARKER_XY = (-0.031, 0.085)
"""The plate's 10 mm ArUco marker (``printer_markers``, id 0), its middle in the printer's frame, seated [m]: on the front
lip (the user, 2026-12-28), beside the lip's cutouts (``x1e_cad.PLATE_OUTLINE``'s note); the place is the CAD's guess."""
MARKER_RANGE = (0.08, 0.45)
"""Where the wrist camera reads the marker [m, along its view]: from 8 cm, and out to 45 cm, where it spans 13 px of the
colour image, about the least ArUco decodes."""
MARKER_FACING_DEG = 65.0
"""The marker is read when the camera stands within this of its normal."""
MARKER_NOISE = (0.0015, math.radians(1.5))
"""A reading's own error: position [m] per axis and turn [rad] about each axis, normal, drawn each reading."""
MARKER_BIAS = 0.002
"""The camera's calibration error on the marker's position [m] per axis, normal, fixed for the episode."""
MARKER_AGE_S = 3.0
"""The age input's scale [s]: a reading this old or older reads 1."""

TOOL_AXES = ("Fx", "Fy", "Fz", "Tx", "Ty", "Tz")
GRIP_CLOSED = 0.8
"""The 2F-85's driver angle with its fingers shut on nothing [rad]: the closure input's scale (the door env's)."""
EXTRA_OBS = 12
"""The inputs the plate adds to the door's :data:`door_env_free.ABS_OBS`: the bed height estimate; the marker's middle,
its x axis (out of the printer, seated) and its normal as last read, in ``base`` (9); whether it was read this step; and
the reading's age over :data:`MARKER_AGE_S`."""
EXTRA_CRITIC = 21
"""What only the critic sees: the door's true angle, the attached area share, the held area, the phase, the lift, the
magnet's pressure, the plate's rear and centre in the printer's frame (4), the pinch; the marker's true pose (9) and the
plate's lowest node over where it lay seated."""


class Phase(enum.IntEnum):
    """How far the plate removal has got; it only goes up."""

    APPROACH = 0
    GRIPPED = 1
    """The plate held on the bed (the fingers' pinch on it)."""
    PEELED = 2
    """Carried: held and off the magnet."""
    OUT = 3
    """Carried out past :data:`OUT_X`: success."""


class Start(enum.IntEnum):
    """Where an episode starts."""

    SEATED = 0
    """The plate in its seat; the policy from the hand-over."""
    PART_WAY = 1
    """The plate in its seat; the expert's removal to a :class:`HandOver` point, then the policy."""
    CROOKED = 2
    """The plate out of its seat (:data:`CROOKED_X`); the policy from the hand-over."""
    DROPPED = 3
    """The expert's removal until the plate is carried, then the hand opens (:data:`DROP_WAIT`); the policy from there."""
    NEAR = 4
    """The plate in its seat; the expert's approach until the fingertips are :data:`NEAR_RANGE` from the bite point."""


class HandOver(enum.IntEnum):
    """Where a part-way start's expert hands over."""

    SCRIPT = 0
    """A step of its script before the last bite closes (uniform)."""
    BITE = 1
    """In the last bite's hold, the plate gripped."""
    LIFT = 2
    """Partway up the lift clear of the bed, the plate carried."""
    CARRIED = 3
    """Lifted clear, as the pull starts."""
    PULL = 4
    """Partway through the pull (:data:`PULL_SHARE` of it)."""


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
    FELL = 5
    """The plate fell off the bed (:data:`FELL_DROP`)."""
    TIMEOUT = 6
    PLATE_FAULT = 7
    """The plate's sheet went non-finite or past its fault limits, or the state diverged: cut off with no penalty."""


FAILURES = (End.PRINTER_CONTACT, End.ROBOT_CONTACT, End.PROTECTIVE_STOP, End.FELL)
"""The terminal failures (penalised, the return bootstrapped from nothing)."""

CLASS_ROWS = {name: i for i, name in enumerate(XP.PRESS_NAMES)}
HELD = XP.MODE_NAMES.index("held")
"""The sheet's mode while the hand holds it on the bed (``XP.CARRIED`` once it is off)."""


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


def printer_dir_to_base(d: np.ndarray) -> np.ndarray:
    """Directions ``[..., 3]`` in the printer's frame, in ``base``."""
    return printer_to_base(d) - printer_to_base(np.zeros(3))


def _in_convex(poly: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Which of ``pts [k, 2]`` lie inside the convex polygon ``poly [m, 2]`` (either winding)."""
    e = np.roll(poly, -1, axis=0) - poly
    side = e[None, :, 0] * (pts[:, None, 1] - poly[None, :, 1]) - e[None, :, 1] * (pts[:, None, 0] - poly[None, :, 0])
    return (side >= 0).all(1) | (side <= 0).all(1)


def _laid(nodes: np.ndarray, centre: np.ndarray, lay: np.ndarray) -> np.ndarray:
    """Seated ``nodes [k, 3]`` (printer's frame) turned by ``lay[2]`` about ``centre`` and shifted by ``lay[:2]``."""
    c, s = math.cos(lay[2]), math.sin(lay[2])
    d = nodes - centre
    return np.stack(
        [centre[0] + c * d[:, 0] - s * d[:, 1] + lay[0], centre[1] + s * d[:, 0] + c * d[:, 1] + lay[1], nodes[:, 2]], 1
    )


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
        crooked_share: float = 0.0,
        drop_share: float = 0.0,
        near_share: float = 0.0,
        max_steps: int = MAX_STEPS,
        stop_scale: float = 1.0,
        over_points: float = OVER_POINTS,
        over_power: float = 2.0,
        flip: bool = False,
        grip_y: float | np.ndarray | None = None,
    ) -> None:
        import newton

        self.n = n = num_worlds
        self.rng = np.random.default_rng(seed)
        self.start_shares = np.array([0.0, prefix_share, crooked_share, drop_share, near_share], dtype=float)
        """Each :class:`Start`'s share of the episodes; ``SEATED`` has what the others leave."""
        if (self.start_shares < 0).any() or self.start_shares.sum() > 1.0 + 1e-9:
            raise ValueError(f"start shares {self.start_shares[1:]} must be >= 0 and sum to at most 1")
        self.start_shares[0] = 1.0 - self.start_shares.sum()
        self.max_steps = max_steps
        self.grip_y = np.broadcast_to(
            np.asarray(GRIP_Y if grip_y is None else grip_y, dtype=float), (num_worlds,)
        ).copy()
        """Where on the lip each world's hand bites, across the printer [m] (:data:`GRIP_Y`: every world's, unless given)."""
        self.stop_scale = float(stop_scale)
        """The protective stop's limits as a multiple of the real arm's (1: the real ones)."""
        self.over_points = float(over_points)
        """:data:`OVER_POINTS`, this fleet's."""
        self.over_power = float(over_power)
        """How fast a gain's worth falls past the real arm's limit: as ``(limit / load) ** over_power`` (``door_env``'s
        ``force_factor`` has 2)."""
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
        self._seat_geometry()
        from plate_expert import PlateExpert

        self.expert = PlateExpert(self, flip=flip)
        bite = self.expert.bite_pt[None] + np.stack([np.zeros(n), self.grip_y - self.expert.r.pinch_y, np.zeros(n)], 1)
        seated = self._seated_nodes.reshape(-1, 3)
        far = np.where(self._exists.ravel(), 0.0, np.inf)
        self._bite_node = np.argmin(np.linalg.norm(seated[None] - bite[:, None], axis=2) + far, axis=1)
        """Per world, the sheet's node nearest its bite point: the bite point moves with it."""
        self._bite_off = bite - seated[self._bite_node]
        self._bite_local = np.einsum("ji,kj->ki", self._marker_R0, bite - self._marker_p0)
        """Per world, the bite point in the seated marker's axes: where the marker as read puts it."""
        self._reset_worlds(np.arange(n))

    def _seat_geometry(self) -> None:
        """What the starts and the marker are read from: the sheet's seated nodes, its frame against the printer's, the
        marker's nodes and seated pose, and the points the crooked plate must keep clear of (the posts' and guides' tops)."""
        self._seated_nodes = self._nodes_printer()[0].copy()
        o = world_to_printer(self._plate_t)
        A = np.stack([world_to_printer(self._plate_R[:, i] + self._plate_t) - o for i in range(3)], 1)
        self._sheet_to_printer = (A, o)
        """The sheet's frame in the printer's: ``p = A x + o``."""
        flat = self._seated_nodes.reshape(-1, 3)
        far = np.where(self._exists.ravel(), 0.0, np.inf)

        def node(x: float, y: float) -> int:
            return int(np.argmin(np.hypot(flat[:, 0] - x, flat[:, 1] - y) + far))

        mx, my = MARKER_XY
        self._marker_nodes = np.array([node(mx, my), node(mx - 0.01, my), node(mx, my - 0.01)])
        """The marker's node, one behind it (-x) and one beside it (-y): its pose is read from the three."""
        self._marker_p0, self._marker_R0 = (a[0] for a in self._marker_pose(self._seated_nodes[None]))
        pts = []
        for lo, hi in (b for b in (XP.x1e_cad.STOP_BOXES[k] for k in sorted(XP.x1e_cad.STOP_BOXES))):
            gx, gy = np.meshgrid(np.arange(lo[0], hi[0] + 1e-4, 5e-4), np.arange(lo[1], hi[1] + 1e-4, 5e-4))
            pts.append(np.stack([gx.ravel(), gy.ravel()], 1))
        for piece in XP.x1e_cad.GUIDE_PIECES:
            for sy in (1.0, -1.0):
                poly = np.array(piece) * [1.0, sy]
                lo, hi = poly.min(0), poly.max(0)
                gx, gy = np.meshgrid(np.arange(lo[0], hi[0] + 1e-4, 5e-4), np.arange(lo[1], hi[1] + 1e-4, 5e-4))
                g = np.stack([gx.ravel(), gy.ravel()], 1)
                pts.append(g[_in_convex(poly, g)])
        self._stops_xy = np.concatenate(pts)
        """Points over the posts' and the side guides' footprints in the printer's frame [m]."""

    def _marker_pose(self, nodes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The marker's middle and axes (columns: x out of the printer when seated, y, the normal) from ``nodes``
        ``(k, ny, nx, 3)`` in the printer's frame: ``(k, 3)``, ``(k, 3, 3)``."""
        flat = nodes.reshape(len(nodes), -1, 3)
        m, back, side = (flat[:, i] for i in self._marker_nodes)
        x = m - back
        x /= np.linalg.norm(x, axis=1, keepdims=True)
        nrm = np.cross(x, m - side)
        nrm /= np.linalg.norm(nrm, axis=1, keepdims=True)
        return m, np.stack([x, np.cross(nrm, x), nrm], 2)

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
        self.origin_noise = z(2)
        self.phi, self.paid, self.points = z(4), z(4), z()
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
        self.start_kind = z(dt=int)
        self.lay = z(3)
        """A crooked start's plate: its shift forward and across [m] and its turn [rad]."""
        self.drop_wait = z(dt=int)
        self.near_at = z()
        self.hand_over_at, self.hand_over_u = z(dt=int), z()
        self.release_left = z(dt=int)
        """A drop start's expert: policy steps of its routine left once the plate is carried, then of the open hand
        (-1 while the routine runs)."""
        self.drops = z(dt=int)
        self.attached_ref = z()
        """The attached share the episode's plate started with: the peel's progress is the share it has lost since."""
        self.marker_est = z(9)
        """The marker's middle, x axis and normal as last read, ``base``."""
        self.marker_age = z()
        self.marker_now = z(dt=bool)
        self.marker_bias = z(3)

    def expert_active(self) -> np.ndarray:
        """The worlds whose current step is the expert's (the first ``prefix_steps`` of the episode)."""
        return self.steps < self.prefix_steps

    def scripted_action(self) -> np.ndarray:
        """The expert's action for every world's next step: its routine, and in a drop start's worlds, once the routine
        has pulled the carried plate :data:`DROP_WAIT` steps, the hand opened and held still; when that is done the policy
        takes over. A near start's policy takes over once the fingertips are :attr:`near_at` from the bite point (or the
        routine has closed the hand, should it get there first); a part-way start's past the last bite at its
        :class:`HandOver` point (or once the routine gives up, or at :data:`DROP_START_CAP`)."""
        a = self.expert.action()
        near = (self.start_kind == Start.NEAR) & self.expert_active()
        d = np.linalg.norm(self._tip_printer(self.q, self.drv) - self._bite_point(), axis=1)
        close = near & ((d <= self.near_at) | (self.expert.stage >= 1))
        ex, u = self.expert, self.hand_over_u
        late = (self.start_kind == Start.PART_WAY) & self.expert_active() & (self.hand_over_at > HandOver.SCRIPT)
        at = self.hand_over_at
        reached = np.select(
            [at == HandOver.BITE, at == HandOver.LIFT, at == HandOver.CARRIED, at == HandOver.PULL],
            [
                (ex.stage >= 1) | (ex.c - ex.M >= ex.t_hold + u * (ex.K - ex.t_hold)),
                (ex.stage >= 3) | ((ex.stage == 2) & (ex.lift_h - ex.sep_lift >= u * ex.r.carry_clear)),
                ex.stage >= 3,
                (ex.stage >= 4) | ((ex.stage == 3) & (ex.pulled >= np.interp(u, (0, 1), PULL_SHARE) * ex.pull_dist)),
            ],
            False,
        )
        late_over = late & (reached | (ex.stage >= 5) | (self.steps >= DROP_START_CAP))
        drop = (self.start_kind == Start.DROPPED) & self.expert_active()
        waiting = drop & (self.release_left < 0)
        carried = waiting & (self.expert.stage >= 3)
        self.drop_wait = np.where(carried, self.drop_wait - 1, self.drop_wait)
        self.release_left = np.where(carried & (self.drop_wait < 0), RELEASE_STEPS, self.release_left)
        hand_over = waiting & ((self.expert.stage >= 5) | (self.steps >= DROP_START_CAP))
        releasing = drop & (self.release_left > 0)
        a[releasing, :6] = 0.0
        a[releasing, 6] = -1.0
        self.release_left = np.where(releasing, self.release_left - 1, self.release_left)
        done = (releasing & (self.release_left == 0)) | hand_over | close | late_over
        self.prefix_steps = np.where(done, self.steps + 1, self.prefix_steps)
        return a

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
        """Lay ``worlds``' sheets flat on the bed at rest, in their seat or where :attr:`lay` puts them:
        ``MagneticPlate.reset``'s steps, once for all of them (its per-world call costs a pass over every world's nodes, so
        a fleet's reset would cost the square of its size)."""
        plate = self.rig.plate
        flags = np.zeros(self.n, np.int32)
        flags[worlds] = 1
        plate.shell.reset(flags)
        for arr, value in ((plate._first, 1), (plate._grip, 0.0), (plate._faults, 0)):
            host = arr.numpy()
            host[worlds] = value
            arr.assign(host)
        moved = worlds[np.any(self.lay[worlds] != 0.0, axis=1)]
        if len(moved):
            import warp as wp

            sh = plate.shell
            A, o = self._sheet_to_printer
            rest = sh.rest
            u = sh.u.numpy().reshape(self.n, -1, 3)
            for w in moved:
                laid = _laid(self._seated_nodes.reshape(-1, 3), self._seated_centre, self.lay[w])
                u[w] = np.linalg.solve(A, (laid - o).T).T - rest
            wp.copy(sh.u, wp.array(u.ravel(), dtype=wp.float64, device=sh.device))

    def _draw_lay(self, k: int) -> np.ndarray:
        """``k`` crooked plates' :attr:`lay`, each clear of the posts and guides by :data:`CROOKED_CLEAR`."""
        out = np.zeros((k, 3))
        rects = np.array(XP.x1e_cad.PLATE_OUTLINE) + np.array([-1.0, 1.0, -1.0, 1.0]) * CROOKED_CLEAR
        c0 = self._seated_centre[:2]
        for i in range(k):
            for _ in range(200):
                lay = np.array(
                    [
                        self.rng.uniform(*CROOKED_X),
                        self.rng.uniform(-CROOKED_Y, CROOKED_Y),
                        math.radians(self.rng.uniform(-CROOKED_YAW_DEG, CROOKED_YAW_DEG)),
                    ]
                )
                c, s_ = math.cos(-lay[2]), math.sin(-lay[2])
                d = self._stops_xy - c0 - lay[:2]
                local = c0 + np.stack([c * d[:, 0] - s_ * d[:, 1], s_ * d[:, 0] + c * d[:, 1]], 1)
                hit = (
                    (local[:, None, 0] > rects[None, :, 0])
                    & (local[:, None, 0] < rects[None, :, 1])
                    & (local[:, None, 1] > rects[None, :, 2])
                    & (local[:, None, 1] < rects[None, :, 3])
                )
                if not hit.any():
                    out[i] = lay
                    break
            else:
                raise RuntimeError("no crooked plate clear of the posts and guides in 200 draws")
        return out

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
        kind = self.rng.choice(len(Start), size=k, p=self.start_shares)
        self.start_kind[worlds] = kind
        self.lay[worlds] = 0.0
        crooked = kind == Start.CROOKED
        if crooked.any():
            self.lay[worlds[crooked]] = self._draw_lay(int(crooked.sum()))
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
        self.paid[worlds] = 0.0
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
        self.attached_ref[worlds] = np.nan
        self.drops[worlds] = 0
        self.rear_x[worlds] = self._seated_rear
        self.plate_c[worlds] = self._seated_centre
        # what the estimates get wrong, fixed for the episode
        self.bed_est[worlds] = XP.BED_TOP_Z + self.rng.normal(0.0, BED_EST_NOISE, k)
        self.yaw_seen[worlds] = self.rng.normal(0.0, F.YAW_NOISE, k)
        self.door_seen[worlds] = door + self.rng.normal(0.0, DOOR_NOISE_DEG, k)
        self.origin_noise[worlds] = self.rng.normal(0.0, F.HANDLE_NOISE, (k, 2))
        self.expert.reset(worlds)
        before_bite = (self.expert.M[worlds] + self.expert.t_bite) // DECIMATION
        late = self.rng.random(k) < PART_LATE_SHARE
        self.hand_over_at[worlds] = np.where(late, self.rng.integers(HandOver.BITE, len(HandOver), k), HandOver.SCRIPT)
        self.hand_over_u[worlds] = self.rng.random(k)
        self.prefix_steps[worlds] = np.select(
            [
                (kind == Start.PART_WAY) & ~late,
                (kind == Start.PART_WAY) | (kind == Start.DROPPED) | (kind == Start.NEAR),
            ],
            [(self.rng.random(k) * before_bite).astype(int), 10**9],
            0,
        )
        self.near_at[worlds] = self.rng.uniform(*NEAR_RANGE, k)
        self.drop_wait[worlds] = self.rng.integers(0, DROP_WAIT + 1, k)
        self.release_left[worlds] = -1
        # the plate as the start-of-run look found it: the marker read, with the camera's own error
        self.marker_bias[worlds] = self.rng.normal(0.0, MARKER_BIAS, (k, 3))
        self._nodes = self._nodes_printer()
        self.marker_age[worlds] = 0.0
        self.marker_now[worlds] = True
        self.marker_est[worlds] = self._marker_read(worlds)
        bite = self._bite_point()[worlds]
        self.d0[worlds] = np.linalg.norm(self._tip_printer(q0, self.drv[worlds]) - bite, axis=1)

    def _bite_point(self) -> np.ndarray:
        """Where the fingertips go, the routine's bite point on the plate as it lies now, in the printer's frame
        ``[n, 3]`` [m]."""
        flat = self._nodes.reshape(self.n, -1, 3)
        return flat[np.arange(self.n), self._bite_node] + self._bite_off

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
        self._nodes = nodes
        ex = self._exists[None]
        with np.errstate(invalid="ignore"):
            self.rear_x = np.where(ex, nodes[..., 0], np.inf).reshape(self.n, -1).min(1)
            self.plate_c = (np.where(ex[..., None], nodes, 0.0).reshape(self.n, -1, 3).sum(1)) / ex.sum()
            low = np.where(ex, nodes[..., 2], np.inf).reshape(self.n, -1).min(1)
        self._low = low
        self.rise = low - getattr(self, "_seated_low", 0.0)
        fresh = np.isnan(getattr(self, "attached_ref", np.zeros(self.n)))
        if fresh.any():
            self.attached_ref = np.where(fresh, self.attached_share, self.attached_ref)
        if update_phase:
            held = (self.mode == 1) | (self.mode == XP.CARRIED)
            self.phase = np.where(held, np.maximum(self.phase, Phase.GRIPPED), self.phase)
            off = (self.mode == XP.CARRIED) & (self.rise >= PEEL_CLEAR)
            self.off_run = np.where(off, self.off_run + 1, 0)
            self.phase = np.where(self.off_run >= PEEL_HOLD_STEPS, np.maximum(self.phase, Phase.PEELED), self.phase)
            # the hand still has the plate: carried once peeled, held or carried before (nothing to lose before the grip)
            kept = np.where(self.phase >= Phase.PEELED, self.mode == XP.CARRIED, held) | (self.phase < Phase.GRIPPED)
            self.lost = np.where(kept, 0, self.lost + 1)
        return rd

    # ------------------------------------------------------------ the plate's marker
    def _marker_true(self, worlds: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """``worlds``' marker as it lies: its middle and axes in ``base``."""
        m, R = self._marker_pose(self._nodes[worlds])
        return printer_to_base(m), printer_dir_to_base(np.swapaxes(R, 1, 2)).swapaxes(1, 2)

    def _marker_read(self, worlds: np.ndarray) -> np.ndarray:
        """A reading of ``worlds``' marker, ``[k, 9]``: its middle, x axis and normal in ``base``, with the episode's
        calibration error and the reading's own (:data:`MARKER_BIAS`, :data:`MARKER_NOISE`)."""
        k = len(worlds)
        m, R = self._marker_true(worlds)
        turn = F._expmap(self.rng.normal(0.0, MARKER_NOISE[1], (k, 3)))
        R = turn @ R
        m = m + self.marker_bias[worlds] + self.rng.normal(0.0, MARKER_NOISE[0], (k, 3))
        return np.concatenate([m, R[:, :, 0], R[:, :, 2]], 1)

    def _look_marker(self) -> None:
        """This step's look for the marker with the wrist camera: read when in its image within :data:`MARKER_RANGE`,
        facing it within :data:`MARKER_FACING_DEG`, the plate not in the hand (the fingers cover the lip), and found but for
        ``door_env_free.CAM_DROP`` of looks; otherwise the last reading stands and ages."""
        n = self.n
        every = np.arange(n)
        m, R = self._marker_true(every)
        T = fk_frames(self.q)[-1] @ cell.T_FLANGE_CAM
        c = np.einsum("kji,kj->ki", T[:, :3, :3], m - T[:, :3, 3])
        z = c[:, 2]
        to_cam = T[:, :3, 3] - m
        facing = np.einsum("ki,ki->k", R[:, :, 2], to_cam) > math.cos(math.radians(MARKER_FACING_DEG)) * np.linalg.norm(
            to_cam, axis=1
        )
        held = (self.mode == HELD) | (self.mode == XP.CARRIED)
        ok = (
            (z > MARKER_RANGE[0])
            & (z < MARKER_RANGE[1])
            & (np.abs(c[:, 0]) < F.CAM_HALF_TAN[0] * z)
            & (np.abs(c[:, 1]) < F.CAM_HALF_TAN[1] * z)
            & facing
            & ~held
            & np.isfinite(m).all(1)
            & (self.rng.random(n) >= F.CAM_DROP)
        )
        if ok.any():
            self.marker_est[ok] = self._marker_read(every[ok])
        self.marker_now = ok
        self.marker_age = np.where(ok, 0.0, self.marker_age + CTRL_DT * DECIMATION)

    def _est_bite(self) -> np.ndarray:
        """The bite point where the marker as last read puts it, ``base`` ``[n, 3]``."""
        x, nrm = self.marker_est[:, 3:6], self.marker_est[:, 6:9]
        y = np.cross(nrm, x)
        b = self._bite_local
        return self.marker_est[:, :3] + x * b[:, :1] + y * b[:, 1:2] + nrm * b[:, 2:3]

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
        held = (self.mode == HELD) | (self.mode == XP.CARRIED)
        P[:, CLASS_ROWS["plate_printer"]] *= held  # a plate the hand lets go of may lie on the posts and guides
        self.press_peak = np.maximum(self.press_peak, P)
        printer = np.maximum.reduce([P[:, 0], P[:, 1], P[:, 2]])
        robot = (
            (P[:, CLASS_ROWS["self"]] > E.SELF_LIMIT)
            | (np.maximum(P[:, CLASS_ROWS["robot_table"]], P[:, CLASS_ROWS["arm_bed"]]) > E.ARM_LIMIT)
            | (P[:, CLASS_ROWS["tool_bed"]] > BED_LIMIT)
        )
        stop = self._stop_first >= 0
        fault = self._plate_failed | ~jq_ok
        dropped = (self.lost >= DROP_STEPS) & (self.phase >= Phase.PEELED)
        self.drops += dropped
        self.phase = np.where(dropped, np.where(held, int(Phase.GRIPPED), int(Phase.APPROACH)), self.phase)
        # a grip let go on the bed, before the plate came up: the grip is undone, to be made again
        slipped = (self.lost >= DROP_STEPS) & (self.phase == Phase.GRIPPED)
        self.phase = np.where(slipped, int(Phase.APPROACH), self.phase)
        self.lost = np.where(dropped | slipped, 0, self.lost)
        self.off_run = np.where(dropped, 0, self.off_run)
        fell = self.rise < -FELL_DROP
        out_ok = (self.phase >= Phase.PEELED) & (self.mode == XP.CARRIED) & (self.rear_x >= OUT_X)
        timeout = self.steps >= self.max_steps
        end = np.full(n, End.RUNNING, dtype=int)
        for cond, reason in (
            (timeout, End.TIMEOUT),
            (out_ok, End.SUCCESS),
            (fell, End.FELL),
            (robot, End.ROBOT_CONTACT),
            (printer > PRINTER_FAIL_N, End.PRINTER_CONTACT),
            (stop, End.PROTECTIVE_STOP),
            (fault, End.PLATE_FAULT),
        ):  # later rows win: a fault beats a stop beats a contact, and any failure beats a success
            end = np.where(cond, int(reason), end)
        self.phase = np.where(end == End.SUCCESS, int(Phase.OUT), self.phase)
        reward, _ = self._reward(end, P, jq_ok, dropped, slipped)
        self._look_marker()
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

    def _force_factor(self, f: np.ndarray) -> np.ndarray:
        """``door_env.force_factor`` with :attr:`over_power` past the limit."""
        below = E.F0 / (E.F0 + f)
        above = E.F0 / (E.F0 + E.F_LIMIT) * (E.F_LIMIT / np.maximum(f, 1e-9)) ** self.over_power
        return np.where(f <= E.F_LIMIT, below, above)

    def _reward(self, end: np.ndarray, P: np.ndarray, finite: np.ndarray, dropped: np.ndarray, slipped: np.ndarray):
        """This step's reward and points: the progress gained in each phase, scaled by how hard the step pressed on
        anything, what drawing the hand back and letting the plate go give back, the finish, the cost of pressing on what is
        not the plate and of the wrist past the real arm's stop, a drop's, each tick's and what a failure loses. ``P`` has the plate's push on the printer only while it is held."""
        n = self.n
        tip = self._tip_printer(self.q, self.drv)
        d = np.linalg.norm(tip - self._bite_point(), axis=1)
        approach = np.clip((self.d0 - d) / np.maximum(self.d0 - NEAR_BITE, 1e-6), 0.0, 1.0) * APPROACH_POINTS
        gripped = self.phase >= Phase.GRIPPED
        ref = np.maximum(self.attached_ref, 1e-6)
        peel = np.where(gripped, np.clip(1.0 - self.attached_share / ref, 0.0, 1.0), 0.0) * PEEL_POINTS
        span = OUT_X - REAR_X0
        extract = (
            np.where(self.phase >= Phase.PEELED, np.clip((self.rear_x - REAR_X0) / span, 0.0, 1.0), 0.0)
            * EXTRACT_POINTS
        )
        phi = np.stack([approach, GRIP_POINTS * gripped, peel, extract], 1)
        # the approach falls whenever the hand draws back, the rest when the plate is let go (a drop, or a grip let go on
        # the bed): each gives back what it was paid for the part it lost, and pays again when it is made up
        falls = np.concatenate([np.ones((self.n, 1), bool), np.repeat((dropped | slipped)[:, None], 3, 1)], 1)
        lost = np.where(falls, np.maximum(self.phi - phi, 0.0), 0.0)
        back = self.paid * np.divide(lost, self.phi, out=np.zeros_like(lost), where=self.phi > 0.0)
        base = self.phi - lost
        self.phi = np.maximum(phi, base)
        nonplate = sum(P[:, CLASS_ROWS[c]] for c in ("tool_printer", "arm_printer", "plate_printer", "robot_table", "tool_bed", "arm_bed", "self"))  # fmt: skip
        u = self.un_period.max(1)
        load = np.maximum.reduce([E.F_LIMIT * u, nonplate])
        pay = (self.phi - base) * self._force_factor(load)[:, None]
        self.paid += pay - back
        points = pay.sum(1) - back.sum(1) - DROP_POINTS * dropped
        points = points - self.over_points * np.clip(u - 1.0, 0.0, self.stop_scale - 1.0)
        self.worst = np.maximum(self.worst, load)
        success = end == End.SUCCESS
        points = points + np.where(success, FINISH_POINTS * self._force_factor(self.worst), 0.0)
        over = np.clip(nonplate - NONPLATE_FREE_N, 0.0, NONPLATE_CAP_N - NONPLATE_FREE_N)
        points = points - NONPLATE_POINTS * over / 10.0
        first = (nonplate > E.NONGRIP_TOUCH_N) & ~self.nongrip_hit
        points = np.where(self.nongrip_hit | first, points * E.NONGRIP_FACTOR, points)
        points = points - np.where(first, (1.0 - E.NONGRIP_FACTOR) * np.maximum(self.points, 0.0), 0.0)
        self.nongrip_hit |= first
        failed = np.isin(end, list(map(int, FAILURES)))
        points = points - TICK_POINTS * (1.0 + np.where(failed, np.maximum(self.max_steps - self.steps, 0), 0))
        points = points - np.where(failed, (1.0 - E.NONGRIP_FACTOR) * np.maximum(self.points + points, 0.0), 0.0)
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
        grip_seen = self._est_bite()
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
                self.marker_est,
                self.marker_now[:, None],
                np.minimum(self.marker_age / MARKER_AGE_S, 1.0)[:, None],
            ],
            1,
        ).astype(np.float32)
        held = self.held_area / 2.0e-3
        m_true, R_true = self._marker_true(np.arange(n))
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
                m_true,
                R_true[:, :, 0],
                R_true[:, :, 2],
                (self.rise / 0.05)[:, None],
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
        for w in np.flatnonzero(end == End.FELL):
            pair[w] = f"plate fell: centre {np.round(self.plate_c[w], 3).tolist()} m"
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
            "start_kind": self.start_kind.copy(),
            "lay": self.lay.copy(),
            "drops": self.drops.copy(),
            "marker_age": self.marker_age.copy(),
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
