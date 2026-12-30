# SPDX-License-Identifier: Apache-2.0
"""Opening the printer's door, as many worlds stepped at once: an environment for training.

The scene is the twin's (``examples/live/twins/printer_door``): the UR5 CB3 of the cell
as it ships, the X1E with its hinged, magnet-held door (:mod:`printer_door`), the
door's hinge friction fitted to the demo's Axia80 (0.32 N m, 1.54 N of drag along
the hand's motion against the real 1.49). It is built ``num_worlds`` times into one
model and stepped as one.

**What the policy does.** It steers the real demo (episode 8 of
``20261106-031031_demo``): at 10 Hz it moves an offset of the hand from where the
demo's joints put it -- up to 50 mm in x, y and z of the UR ``base`` and 15 degrees
about its z -- and sets how fast the demo's path is played, 0.5 to 1.5 times. The
offset becomes joint targets through the UR5's own kinematics (its DH chain, a
damped least-squares step about the demo's joints), and the arm's servos track them
at 50 Hz. The demo already brings the door to about 85 degrees, through contacts
the real arm met at a few newtons and the twin's stiff arm meets at 50 to 120: what
is left to learn is the last few degrees, and how to get there without pressing.

**What it feels.** The Axia80 twin's reading -- the contact wrench on everything past
the sensor, in the flange's axes, about the sensor's face -- every control step, on
the device, for every world (:func:`_tool_wrench`). The policy sees it (with the
real sensor's 0.7 N and 0.05 N m of noise), the largest load of the last 0.1 s, and
the largest of the episode so far.

**The reward**, as asked:

* The door at 90 degrees or more ends the episode a success, paid ``10 * (1 + (1 - u))``,
  where ``u`` is the episode's peak load as a fraction of its limit:
  ``max(max|F_axis| / 100 N, max|tau_axis| / 5 N m)``. So less force, more reward
  (10 to 20).
* Any force axis past 100 N or any torque axis past 5 N m ends it a failure and takes
  back every reward it had collected: its return is 0.
* On the way, the door's opening is paid as it happens (5 for the whole 90
  degrees), a shaping the failure takes back too. It is what gets a policy to the
  door before it has ever succeeded.
* :attr:`DoorFleet.limit_scale` multiplies the two limits for a curriculum: a policy that
  has never got past the handle has nothing to learn from a rule that zeroes every
  return, so training starts with them loose and tightens them to 1 as it succeeds.
  ``info["true_success"]`` is success under the true limits whatever the scale.

The forces are the twin's, and the twin's arm is a position servo: where the real
arm met the glass at 4 to 13 N, the replay meets it at 50 to 120. See
``examples/live/twins/printer_door/REPORT.md``.
"""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import warp as wp

HERE = Path(__file__).resolve().parent
CELL = HERE.parent
sys.path.insert(0, str(CELL))

import cell
import printer_door

import robosimstudio as rss
from robosimstudio.core.streams import reading
from robosimstudio.robots.registry import get_embodiment
from robosimstudio.scene.registry import CELLS, register_cell
from robosimstudio.specs import StaticSpec

DEMO = CELL.parent / "live" / "twins" / "printer_door" / "ref" / "ticks_ep008.npz"

CTRL_DT = 0.02
DECIMATION = 5
"""Control steps per policy step: the policy runs at 10 Hz."""

T_START, T_END = 17.0, 52.5
"""The stretch of the demo an episode plays [s]: from just before the hand first nears the printer
(contact starts at 20.7 s) to the demo's end."""

F_LIMIT, TAU_LIMIT = 100.0, 5.0
"""Any force axis past this [N], or torque axis past this [N m], fails the episode."""

SUCCESS_DEG = 90.0
OFFSET_STEP = np.array([0.004, 0.004, 0.004, math.radians(0.5)])
"""The most the offset moves in one policy step: x, y, z [m] and yaw [rad]."""
OFFSET_MAX = np.array([0.05, 0.05, 0.05, math.radians(15.0)])
PACE = (0.5, 1.5)
MAX_POLICY_STEPS = 600
"""60 s: a slow policy's cap, past the 35.5 s the demo's stretch lasts at pace 1."""
SHAPING = 5.0
SUCCESS_REWARD = 10.0
F_NOISE, TAU_NOISE = 0.7, 0.05

# ---------------------------------------------------------------- the staged reward (reward="staged")
# Points, as proposed: the hand from its start to almost touching the handle 10, touching it 10, the door
# from 0 to 90 degrees 200, and 200 more for finishing. Each stage is paid as it is gained, never twice:
# the approach, the touch and the door's angle are each best-so-far, so nothing can be farmed by hovering,
# re-touching or swinging the door to and fro. A gain is scaled by the load it was made under
# (force_factor). (Paying the door's current angle instead, a door that fell back gave back points it had
# earned at full value after earning them at a fraction: the first 7 updates' episodes came out negative.)

T_START_STAGED = 12.0
"""The staged episodes start earlier [s]: 53 cm from the handle, so the approach is the policy's to make."""
STAGE_APPROACH, STAGE_TOUCH, STAGE_OPEN, STAGE_FINISH = 10.0, 10.0, 200.0, 200.0
NEAR = 0.03
"""'Almost touching' [m]: the TCP this near the handle's axis earns the whole approach."""
F0 = 10.0
"""The force factor's knee [N]: about what the real demo's contacts read."""
TORQUE_TO_FORCE = F_LIMIT / TAU_LIMIT
"""A torque counts as this many newtons per N m, so both limits meet at the same 100."""
HARD_STOP = 5.0
ARM_LIMIT = 10.0
"""The most any part of the robot but the gripper's own hand (the arm, the wrist, the Axia80 and its mounts,
the D415 and its bracket, the gripper's adapter plate) may press on the printer [N], summed over its
contacts: past it the episode fails. (Until update 8830 of v5 the parts past the Axia80 counted as the
gripper's, and a policy finished the door with the camera's bracket.) Below it the press still counts, as a
load in newtons, against the force score. The wrist sensor cannot feel these; the twin can."""
TABLE_SHAPES = ("table", "ground_plane", "table_square")
TABLE_FREE_BODIES = ("base_link", "shoulder_link")
"""``table_press``: the shapes that are the table (and the floor under it), and the robot's bodies that stand on it and
do not count: every other robot or tool shape pressing on them is an arm press."""
SQUARE_TABLE_SHAPE = "table_square"
"""``square_table``: the label of the square top that joins the cell's strip (it is in :data:`TABLE_SHAPES`)."""
TABLE_CLEAR_M = 0.03
"""``table_clear``: the height of the tool's lowest point over the table's top [m] under which a step starts to cost."""
TABLE_CLEAR_SHAPES = ("d415", "realsense_flangemount")
"""``table_clear``: the tool's shapes whose lowest point is read, by their labels' start (the bracket is several pieces),
with the fingertips' (:data:`CASING_NAMES`, or :data:`PAD_NAMES` without ``tip_casing``): the D415 and its bracket, convex
meshes, and the casings, boxes."""
CASE_LIMIT = 100.0
"""With ``case_counts``: the most the gripper may press on the printer's case -- anything but the door, the
front frame's posts above all [N], summed over its contacts. Below it the press counts against the force
score as a load, as the wrist's does; past it the episode fails. (The clean demo's hook presses the
handle-side post at about 70 N.)"""
SING_WRIST_DEG, SING_ELBOW_DEG, SING_SHOULDER_M = 20.0, 15.0, 0.10
"""``joint_penalty``: how near a singularity starts to cost: wrist 2 within this of 0 or 180 degrees (wrist 1
and 3 in line), the elbow within this of straight or folded, the wrist's centre within this of the base's
vertical axis [m]."""
SING_POINTS = 0.3
"""``joint_penalty``: points a step at a singularity itself, falling linearly to none at its edge (summed over
the three kinds)."""
JOINT_FREE_DEG, JOINT_OVER_DEG = 180.0, 45.0
"""``joint_penalty``: every joint is free within +-180 degrees (the tool's cables take that either way);
past it a cost grows over the next 45 degrees."""
JOINT_POINTS = 0.15
"""``joint_penalty``: points a step for each joint 45 degrees or more past its free range."""
TOOL_MASS = 1.324
TOOL_COM = np.array([0.0020, -0.0026, 0.0549])
"""The tool stack's weight on the Axia80 [kg] and its centre of mass from the sensor [m, flange axes] (fitted on
episode 8; door_policy_runtime.ToolWeight)."""
Q_TARE = np.radians([0.0, -90.0, -90.0, -90.0, 90.0, 0.0])
"""ur5-VLA zeroes the sensor here, with the tool's weight in it: a raw reading carries the weight's change since."""
OVER_POINTS = 5.0
"""``over_penalty``: points a step per unit the real stop's reading is over its limit (|F|/100 N - 1 and
|tau|/5 N m - 1, each from 0), times the trainer's multiple."""
NONGRIP_TOUCH_N = 0.5
"""``nongrip_half``: a press of anything but the gripper's hand on the printer above this [N] is a touch."""
NONGRIP_FACTOR = 0.5
"""``nongrip_half``: an episode with such a touch keeps this share of its points -- all of them, before and
after: at the first touch the rest of what was earned is taken back, and every later point is scaled."""
SELF_LIMIT = 10.0
"""The most the robot may press on itself [N], summed over its contacts -- a link on another link, or the
hand on the arm (the gripper's own parts meeting, as its pads do closing on nothing, is not counted). The
fleet's UR5 collides with itself (``self_collide``), so a pose through its own links cannot be reached;
pushing into one fails the episode past this, and below it counts against the force score as the arm's
press on the printer does."""
"""The staged episode ends at this multiple of the limits (500 N, 25 N m), as a protective stop would: below
it the force factor is what keeps the load down."""
POINTS_TO_REWARD = 0.01
SPEED_OK = math.radians(45.0)
"""``speed_reward``: the fastest any arm joint may turn and keep all its points [rad/s]. Past it the points
are scaled by ``SPEED_OK / speed``: half at 90 deg/s, a quarter at the 180 the joints are limited to."""
JERK_POINTS = 0.05
"""``jerk_penalty``: points taken per policy step for each unit of the squared change in the policy's six
motion commands (each in [-1, 1]) since the step before. A wrist turned full speed one way and then the other
is 4 units; a smooth policy's step is a few hundredths. v5's update-5110 policy changed its commands by 230
units an episode (median): 11 points of its 93."""


# ``release``: the episode goes on after the door opens, until the hand has backed out of the front.
STAGE_RETREAT = 20.0
"""``release``: points for the fingertip's way out of the front, from where the door opened to :data:`RELEASE_CLEAR`
past the open door's outermost point -- best-so-far, and only after the door has opened."""
RELEASE_CLEAR = 0.10
"""``release``: how far in front of the open door's outermost point, along the printer's front normal [m], the
fingertip must be (height and sideways do not count)."""
RELEASE_TIP = 0.25
"""``release``: the fingertip along the flange's z [m]: the open 2F-85's fingertip end, with the casings."""
RELEASE_OPEN = 0.1
"""``release``: the gripper counts as open under this closure (0 open .. 0.98 shut on nothing; a fully open
2F-85 reads 0 to 0.05)."""
RELEASE_DEG, RELEASE_STOP_DEG = 85.0, 100.0
"""``release``: the door must still be at or past the first [deg] to clear; the second is its hinge's stop, where
its outermost point is taken at most."""
RELEASE_GRACE = 3.0
"""``release``: seconds after the door opens before the finish bonus starts to shrink (``release_decay``)."""
RELEASE_MAX = 15.0
"""``release``: seconds after the door opens that the hand has to clear in: past it the episode ends with no finish
(a terminal, not a truncation: nothing is bootstrapped from it)."""
RELEASE_FLOOR = 0.5
"""``release``: the finish bonus's time factor never falls under this."""
DOOR_POINTS = 0.3
DOOR_FREE_N = 2.0
"""``release``: after the door has opened, each step costs :data:`DOOR_POINTS` per 10 N the tool presses on the door
(glass, frame, handle) past this many newtons, summed over its contacts."""
GRIP_SPRING_TAU = 1.5
"""``grip_comp``: the pull [N m] of the 2F-85's finger springs (spring_link: stiffness 0.5 toward 2.62 rad, past its
range) that its drive must overcome to open, about 1.3, with a margin; the driver's own range stops it at open."""
DOOR_CAP_N = 100.0
"""``release``: the press counted no further than this [N], so a step costs at most about 3 points: a cost that can
outgrow the task teaches ending the episode instead (the hard stop's failure ends it with its points)."""
CLOSE_DOOR_POINTS = 1.0
"""``close``: :data:`DOOR_POINTS` from the step the door shuts. The closing run (c1) at 0.3 held about 41 N on the shut door
(updates 500-600) while the scripted closer pressed about 1 N; at 1.0 (from 620) about 30 N. At 3.0 (1100-1220) the press
fell but no fewer episodes cleared within the real stop: the trips became timeouts. A step costs at most about 10 points."""
PRESS_BAND_N = (5.0, 20.0)
PRESS_HOLD_STEPS = 3
PRESS_TAU = 4.0
"""``close`` with ``press_points``: the press on the shut door that pays: each step the tool presses on the door within
the paying band (``press_pay_n``, :data:`PRESS_BAND_N` by default) [N] while the real stop's torque reading stays under :data:`PRESS_TAU` [N m] pays a
:data:`PRESS_HOLD_STEPS`-th of the points, until they are all paid (0.3 s of it). The torque bound is the twist's (the trips at the
shut are the wrist's: over 70% on torque alone, c7/c8 at 3000), over what the push itself reads: the fingertip is 0.16 m in
front of the sensor, so a straight 20 N push reads 3.2 N m with the tool's weight on top (2 N m, the first c9's bound, let
only 12 N through and held 0.4% of episodes to it). A press after the shut up to ``press_free_n`` with the torque under
the same bound does not count in the finish's force factor either, paid or not: it would cost the finish about what the
press pays. A paying band that stops short of ``press_free_n`` leaves a gap between them that neither pays nor costs, so
the policy aiming for the band does not overshoot into the cost (the user's, 2026-12-16: pay up to 10 N, cost from 20)."""
SEAT_DEG = 5.0
SEAT_OK_DPS = 3.0
SEAT_POINTS = 0.5
"""``close``: each step that ends with the door within :data:`SEAT_DEG` of shut (up to and including the step it shuts) costs
:data:`SEAT_POINTS` per deg/s its closing outran :data:`SEAT_OK_DPS`. A quarter of c1's episodes went over the real stop as the
casing pressed the door 0-3 steps after the shut with the hand still moving in: 6% of seats at up to 3 deg/s (the scripted
closer's 2.7) tripped it and half of those over 9 (scratchpad c1/diag). A cost after the shut came too late to teach the
approach."""

# ``close``: the door starts open and the episode ends shut, the hand clear in front of it. The stages replace the opening's:
# approach 10 (from where the hand starts), touch 10, the door from where it started to shut 200, the way out the front 20 and
# the finish 200. The second phase reuses the release's bookkeeping (``opened``, ``retreat``, ``release_late``): it begins when
# the door is shut.
STAGE_SHUT = 200.0
"""``close``: points for the door's closing, from its angle at the start to :data:`SHUT_DEG`: best-so-far (the least angle so far)."""
SHUT_DEG = 0.75
"""``close``: the door at or under this angle is shut [deg]. Measured (``c1/measure_shut.py``): the magnet alone, with the hinge's
largest friction and damping the training draws (x1.6, x2) and its weakest pull (4.5 N), takes the door from any start up to
this to 0 within 2 s (0.45 deg within 0.5 s, 1.15 deg within 10 s: the soft friction creeps); nominally within 1 s."""
SLAM_OK_DPS = 30.0
"""``close``: the door's closing speed on reaching :data:`SHUT_DEG` [deg/s] that keeps the whole finish; past it the finish is
scaled by ``SLAM_OK_DPS / speed``."""
CLOSE_OUTER_X = printer_door.HANDLE_X + printer_door.HANDLE_R
"""``close``: the shut door's outermost point along the printer's front normal [m]: the handle's front."""
CLOSE_CLEAR = CLOSE_OUTER_X + 0.10
"""``close``: how far out along the front normal [m, from the printer's origin] the fingertip must be to be clear: 10 cm past
:data:`CLOSE_OUTER_X` (height and sideways do not count)."""
CLOSE_MAX = 15.0
"""``close``: seconds after the door first shuts that the hand has to clear in: past it the episode ends with no finish (a
terminal, not a truncation)."""


def square_table_cell(side: float) -> str:
    """Register (once) and name the cell: ``ur5_table`` with a square top, ``side`` metres a side, centred on the robot
    base's axis at the strip's height, beside the strip (so the printer's back, past a 2 m square's edge, still stands on it)."""
    name = f"ur5_table_square{side:g}"
    if name in CELLS:
        return name
    strip = CELLS.get("ur5_table")
    mid = cell.base_to_work((0.0, 0.0, 0.0))
    z = cell.SURFACE_Z / 2
    top = StaticSpec(
        name=SQUARE_TABLE_SHAPE,
        half_extents=(side / 2, side / 2, z),
        xform=(float(mid[0]), float(mid[1]), z, 0.0, 0.0, 0.0, 1.0),
        color=strip.statics[0].color,
    )
    register_cell(
        replace(
            strip,
            name=name,
            statics=(*strip.statics, top),
            provenance=f"{strip.provenance}, and a {side:g} m square top about the base",
        )
    )
    return name


def speed_factor(v: np.ndarray) -> np.ndarray:
    """How much of a gain a joint speed ``v`` [rad/s] keeps: all of it up to :data:`SPEED_OK`, then
    ``SPEED_OK / v``."""
    return np.minimum(1.0, SPEED_OK / np.maximum(np.asarray(v, dtype=np.float64), 1e-9))


"""PPO's reward is the points over 100: the value function then sees returns of a few units."""


def tool_offset(q: np.ndarray) -> np.ndarray:
    """The tool's weight in the raw sensor reading at joints ``q`` ``[k, 6]`` (flange axes), relative to the tare
    pose :data:`Q_TARE`: ``m (g(q) - g(q_tare))`` and its moment about the sensor, as ToolWeight.offset."""
    g = np.array([0.0, 0.0, -9.81])
    _, R = tcp_pose(np.asarray(q, dtype=np.float64))
    _, Rt = tcp_pose(Q_TARE[None])
    f = TOOL_MASS * (np.einsum("kji,j->ki", R, g) - Rt[0].T @ g)
    return np.concatenate([f, np.cross(TOOL_COM[None, :], f)], 1)


def force_factor(f: np.ndarray) -> np.ndarray:
    """How much of a gain a load ``f`` [N, torques counted at TORQUE_TO_FORCE] keeps: ``F0 / (F0 + f)`` up
    to the limit, and past it falling as ``1 / f**2`` from where that left off."""
    f = np.asarray(f, dtype=np.float64)
    below = F0 / (F0 + f)
    above = F0 / (F0 + F_LIMIT) * (F_LIMIT / np.maximum(f, 1e-9)) ** 2
    return np.where(f <= F_LIMIT, below, above)


# ---------------------------------------------------------------- the UR5's kinematics, batched

DH_D = np.array([0.089159, 0.0, 0.0, 0.10915, 0.09465, 0.0823])
DH_A = np.array([0.0, -0.425, -0.39225, 0.0, 0.0, 0.0])
DH_ALPHA = np.array([np.pi / 2, 0.0, 0.0, np.pi / 2, -np.pi / 2, 0.0])
TCP = 0.215
"""The TCP along the flange's z [m]: ur5-VLA's, the 2F-85's fingertips."""


def fk_frames(q: np.ndarray) -> list[np.ndarray]:
    """The frames of the DH chain, ``[N, 4, 4]`` each, base first, flange last."""
    n = q.shape[0]
    T = np.broadcast_to(np.eye(4), (n, 4, 4)).copy()
    frames = [T]
    for i in range(6):
        ct, st = np.cos(q[:, i]), np.sin(q[:, i])
        ca, sa = math.cos(DH_ALPHA[i]), math.sin(DH_ALPHA[i])
        A = np.zeros((n, 4, 4))
        A[:, 0, 0], A[:, 0, 1], A[:, 0, 2], A[:, 0, 3] = ct, -st * ca, st * sa, DH_A[i] * ct
        A[:, 1, 0], A[:, 1, 1], A[:, 1, 2], A[:, 1, 3] = st, ct * ca, -ct * sa, DH_A[i] * st
        A[:, 2, 1], A[:, 2, 2], A[:, 2, 3] = sa, ca, DH_D[i]
        A[:, 3, 3] = 1.0
        T = T @ A
        frames.append(T)
    return frames


def tcp_pose(q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """TCP position ``[N, 3]`` and rotation ``[N, 3, 3]`` in ``base``."""
    F = fk_frames(q)[-1]
    return F[:, :3, 3] + F[:, :3, 2] * TCP, F[:, :3, :3]


def tcp_jacobian(q: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The geometric Jacobian at the TCP, ``[N, 6, 6]``, and the TCP's pose."""
    frames = fk_frames(q)
    F = frames[-1]
    p = F[:, :3, 3] + F[:, :3, 2] * TCP
    J = np.zeros((q.shape[0], 6, 6))
    for i in range(6):
        z, o = frames[i][:, :3, 2], frames[i][:, :3, 3]
        J[:, :3, i] = np.cross(z, p - o)
        J[:, 3:, i] = z
    return J, p, F[:, :3, :3]


def _rotvec(R: np.ndarray) -> np.ndarray:
    """Axis-angle of rotation matrices ``[N, 3, 3]`` (small angles are what this is asked)."""
    c = np.clip((np.trace(R, axis1=1, axis2=2) - 1) / 2, -1.0, 1.0)
    th = np.arccos(c)
    v = np.stack([R[:, 2, 1] - R[:, 1, 2], R[:, 0, 2] - R[:, 2, 0], R[:, 1, 0] - R[:, 0, 1]], 1)
    s = np.where(th < 1e-6, 0.5, th / (2 * np.sin(np.maximum(th, 1e-6))))
    return v * s[:, None]


def ik_offset(q_ref: np.ndarray, offset: np.ndarray, iters: int = 2, damping: float = 0.01) -> np.ndarray:
    """Joints that put the TCP ``offset`` (x, y, z [m], yaw about base z [rad]) from where ``q_ref`` puts it."""
    p0, R0 = tcp_pose(q_ref)
    p_goal = p0 + offset[:, :3]
    cy, sy = np.cos(offset[:, 3]), np.sin(offset[:, 3])
    Rz = np.zeros((len(q_ref), 3, 3))
    Rz[:, 0, 0], Rz[:, 0, 1], Rz[:, 1, 0], Rz[:, 1, 1], Rz[:, 2, 2] = cy, -sy, sy, cy, 1.0
    R_goal = Rz @ R0
    q = q_ref.copy()
    eye = np.eye(6) * damping**2
    for _ in range(iters):
        J, p, R = tcp_jacobian(q)
        e = np.concatenate([p_goal - p, _rotvec(R_goal @ np.transpose(R, (0, 2, 1)))], 1)
        dq = np.einsum(
            "nij,nj->ni",
            np.transpose(J, (0, 2, 1)),
            np.linalg.solve(J @ np.transpose(J, (0, 2, 1)) + eye, e[..., None])[..., 0],
        )
        q = q + dq
    return q


# ---------------------------------------------------------------- the Axia80, every world at once


@wp.kernel
def _tool_wrench(
    nacon: wp.array(dtype=wp.int32),
    geom: wp.array(dtype=wp.vec2i),
    worldid: wp.array(dtype=wp.int32),
    pos: wp.array(dtype=wp.vec3),
    force: wp.array(dtype=wp.spatial_vector),
    is_tool: wp.array(dtype=wp.int32),
    is_handle: wp.array(dtype=wp.int32),
    is_arm: wp.array(dtype=wp.int32),
    is_printer: wp.array(dtype=wp.int32),
    body_q: wp.array(dtype=wp.transform),
    flange: int,
    body_stride: int,
    offset: float,
    f_out: wp.array(dtype=wp.vec3),
    t_out: wp.array(dtype=wp.vec3),
    touch: wp.array(dtype=wp.int32),
    arm_out: wp.array(dtype=wp.float32),
    is_robot: wp.array(dtype=wp.int32),
    self_out: wp.array(dtype=wp.float32),
    is_case: wp.array(dtype=wp.int32),
    case_out: wp.array(dtype=wp.float32),
    is_grip: wp.array(dtype=wp.int32),
    is_knob: wp.array(dtype=wp.int32),
    door_body: int,
    edge_y: float,
    mid_x: float,
    grip_door: wp.array(dtype=wp.int32),
    parts: wp.array2d(dtype=wp.int32),
    is_door: wp.array(dtype=wp.int32),
    door_out: wp.array(dtype=wp.float32),
    is_hand: wp.array(dtype=wp.int32),
    hand_out: wp.array(dtype=wp.float32),
    is_table: wp.array(dtype=wp.int32),
    on_table: wp.array(dtype=wp.int32),
):
    # One thread per contact. MuJoCo's force acts on the pair's second geom; the first takes it reversed.
    i = wp.tid()
    if i >= nacon[0]:
        return
    g = geom[i]
    sv = force[i]
    f = wp.vec3(sv[0], sv[1], sv[2])
    if is_arm[g[0]] * is_printer[g[1]] + is_arm[g[1]] * is_printer[g[0]] > 0:
        wp.atomic_add(arm_out, worldid[i], wp.length(f))
    elif is_tool[g[0]] * is_case[g[1]] + is_tool[g[1]] * is_case[g[0]] > 0 and is_hand[g[0]] + is_hand[g[1]] == 0:
        wp.atomic_add(case_out, worldid[i], wp.length(f))
    if on_table[g[0]] * is_table[g[1]] + on_table[g[1]] * is_table[g[0]] > 0:  # all zero unless ``table_press``
        wp.atomic_add(arm_out, worldid[i], wp.length(f))
    if is_tool[g[0]] * is_door[g[1]] + is_tool[g[1]] * is_door[g[0]] > 0:
        wp.atomic_add(door_out, worldid[i], wp.length(f))
    if is_hand[g[0]] * is_printer[g[1]] + is_hand[g[1]] * is_printer[g[0]] > 0:
        wp.atomic_add(hand_out, worldid[i], wp.length(f))
    if is_robot[g[0]] * is_robot[g[1]] > 0 and is_tool[g[0]] * is_tool[g[1]] == 0:
        wp.atomic_add(self_out, worldid[i], wp.length(f))
    a = is_tool[g[0]]
    b = is_tool[g[1]]
    if a == b:
        return
    if b == 0:
        f = -f
    w = worldid[i]
    if is_grip[g[0]] * is_handle[g[1]] + is_grip[g[1]] * is_handle[g[0]] > 0:
        touch[w] = 1
        grip_door[w] = 1
        # Which part of the door: the handle; else the glass's free edge, outer face or inner face, read off
        # where the contact is in the door's own frame (the printer's, the door shut).
        d = g[1]
        if is_handle[g[0]] > 0:
            d = g[0]
        if is_knob[d] > 0:
            parts[w, 0] = 1
        else:
            local = wp.transform_point(wp.transform_inverse(body_q[door_body + w * body_stride]), pos[i])
            if local[1] > edge_y:
                parts[w, 1] = 1
            elif local[0] > mid_x:
                parts[w, 2] = 1
            else:
                parts[w, 3] = 1
    origin = wp.transform_point(body_q[flange + w * body_stride], wp.vec3(0.0, 0.0, offset))
    wp.atomic_add(f_out, w, f)
    wp.atomic_add(t_out, w, wp.cross(pos[i] - origin, f))


@wp.kernel
def _joint_speed(
    joint_qd: wp.array(dtype=wp.float32), dofs: wp.array(dtype=wp.int32), stride: int, peak: wp.array(dtype=wp.float32)
):
    # One thread per world: the fastest of the arm's joints this substep, kept as the period's peak.
    w = wp.tid()
    m = float(0.0)
    for k in range(dofs.shape[0]):
        m = wp.max(m, wp.abs(joint_qd[w * stride + dofs[k]]))
    peak[w] = wp.max(peak[w], m)


@wp.kernel
def _door_closing(
    joint_q: wp.array(dtype=wp.float32),
    joint_qd: wp.array(dtype=wp.float32),
    coord: int,
    dof: int,
    q_stride: int,
    qd_stride: int,
    shut: float,
    crossed: wp.array(dtype=wp.int32),
    at_shut: wp.array(dtype=wp.float32),
    peak: wp.array(dtype=wp.float32),
):
    # One thread per world, every substep (``close``): the door's closing speed [rad/s] -- when it first reaches ``shut`` in
    # the period (the slam), and its largest in the period.
    w = wp.tid()
    v = -joint_qd[w * qd_stride + dof]
    if joint_q[w * q_stride + coord] <= shut and crossed[w] == 0:
        crossed[w] = 1
        at_shut[w] = v
    peak[w] = wp.max(peak[w], v)


@wp.kernel
def _push(body_f: wp.array(dtype=wp.spatial_vector), push: wp.array(dtype=wp.vec3), body: int, stride: int):
    # One thread per world: a force on the flange's body (the arm's side of the Axia80), from outside.
    w = wp.tid()
    b = body + w * stride
    body_f[b] = body_f[b] + wp.spatial_vector(push[w], wp.vec3(0.0, 0.0, 0.0))


@wp.kernel
def _kick(body_f: wp.array(dtype=wp.spatial_vector), tau: wp.array(dtype=wp.float32), body: int, stride: int):
    # One thread per world: a twist on the door about the world's z (the hinge's axis); its opening is -z.
    w = wp.tid()
    b = body + w * stride
    body_f[b] = body_f[b] + wp.spatial_vector(wp.vec3(0.0, 0.0, 0.0), wp.vec3(0.0, 0.0, tau[w]))


@wp.kernel
def _contact_track(
    grip_door: wp.array(dtype=wp.int32),
    joint_q: wp.array(dtype=wp.float32),
    door: int,
    stride: int,
    on: wp.array(dtype=wp.int32),
    off_run: wp.array(dtype=wp.int32),
    ever: wp.array(dtype=wp.int32),
    regained: wp.array(dtype=wp.int32),
):
    # One thread per world, every substep: the gripper's contact with the door, debounced over 20 ms (10 substeps);
    # a contact found again after it was lost, while the door swings (2 to 88 degrees), is counted.
    w = wp.tid()
    c = grip_door[w]
    grip_door[w] = 0
    deg = joint_q[w * stride + door] * 57.29578
    if c > 0:
        if on[w] == 0 and ever[w] > 0 and deg > 2.0 and deg < 88.0:
            regained[w] = regained[w] + 1
        on[w] = 1
        ever[w] = 1
        off_run[w] = 0
    else:
        off_run[w] = off_run[w] + 1
        if off_run[w] >= 10:
            on[w] = 0


@wp.kernel
def _accumulate(
    f_out: wp.array(dtype=wp.vec3),
    t_out: wp.array(dtype=wp.vec3),
    body_q: wp.array(dtype=wp.transform),
    flange: int,
    body_stride: int,
    last: wp.array2d(dtype=wp.float32),
    f_max: wp.array(dtype=wp.float32),
    t_max: wp.array(dtype=wp.float32),
    f_sum: wp.array(dtype=wp.float32),
    arm_out: wp.array(dtype=wp.float32),
    arm_max: wp.array(dtype=wp.float32),
    self_out: wp.array(dtype=wp.float32),
    self_max: wp.array(dtype=wp.float32),
    case_out: wp.array(dtype=wp.float32),
    case_max: wp.array(dtype=wp.float32),
    w_off: wp.array2d(dtype=wp.float32),
    fn_max: wp.array(dtype=wp.float32),
    tn_max: wp.array(dtype=wp.float32),
    mass: float,
    arm: wp.vec3,
    sensor_offset: float,
    dt: float,
    com_hist: wp.array2d(dtype=wp.float32),
    com_n: wp.array(dtype=wp.int32),
    door_out: wp.array(dtype=wp.float32),
    door_max: wp.array(dtype=wp.float32),
    hand_out: wp.array(dtype=wp.float32),
    hand_max: wp.array(dtype=wp.float32),
):
    # One thread per world: the substep's wrench into the flange's axes, and the period's peaks.
    w = wp.tid()
    bq = body_q[flange + w * body_stride]
    r = wp.transform_get_rotation(bq)
    f = wp.quat_rotate_inv(r, f_out[w])
    t = wp.quat_rotate_inv(r, t_out[w])
    if mass > 0.0:
        # The tool's inertial load: -m a of its centre of mass (a second difference of its world position over
        # the last three substeps) in the flange's axes, and its moment about the sensor (``arm`` from there).
        p = wp.transform_point(bq, arm + wp.vec3(0.0, 0.0, sensor_offset))
        if com_n[w] >= 2:
            p1 = wp.vec3(com_hist[w, 0], com_hist[w, 1], com_hist[w, 2])
            p2 = wp.vec3(com_hist[w, 3], com_hist[w, 4], com_hist[w, 5])
            f_in = wp.quat_rotate_inv(r, (p - 2.0 * p1 + p2) / (dt * dt)) * -mass
            f = f + f_in
            t = t + wp.cross(arm, f_in)
        for k in range(3):
            com_hist[w, 3 + k] = com_hist[w, k]
            com_hist[w, k] = p[k]
        com_n[w] = wp.min(com_n[w] + 1, 2)
    for k in range(3):
        last[w, k] = f[k]
        last[w, 3 + k] = t[k]
    f_max[w] = wp.max(f_max[w], wp.max(wp.abs(f[0]), wp.max(wp.abs(f[1]), wp.abs(f[2]))))
    t_max[w] = wp.max(t_max[w], wp.max(wp.abs(t[0]), wp.max(wp.abs(t[1]), wp.abs(t[2]))))
    f_sum[w] = f_sum[w] + wp.length(f)
    # What the real stop reads: the raw sensor -- this contact wrench and the tool's weight since the tare.
    fr = f + wp.vec3(w_off[w, 0], w_off[w, 1], w_off[w, 2])
    tr = t + wp.vec3(w_off[w, 3], w_off[w, 4], w_off[w, 5])
    fn_max[w] = wp.max(fn_max[w], wp.length(fr))
    tn_max[w] = wp.max(tn_max[w], wp.length(tr))
    arm_max[w] = wp.max(arm_max[w], arm_out[w])
    arm_out[w] = 0.0
    self_max[w] = wp.max(self_max[w], self_out[w])
    self_out[w] = 0.0
    case_max[w] = wp.max(case_max[w], case_out[w])
    case_out[w] = 0.0
    door_max[w] = wp.max(door_max[w], door_out[w])
    door_out[w] = 0.0
    hand_max[w] = wp.max(hand_max[w], hand_out[w])
    hand_out[w] = 0.0
    f_out[w] = wp.vec3(0.0, 0.0, 0.0)
    t_out[w] = wp.vec3(0.0, 0.0, 0.0)


# ---------------------------------------------------------------- the fleet


@dataclass
class Demo:
    """Episode 8's joints and gripper, on a 50 Hz grid from 0 to its end."""

    t: np.ndarray
    q: np.ndarray
    g: np.ndarray

    @classmethod
    def load(cls, path: Path = DEMO) -> Demo:
        z = dict(np.load(path))
        t = np.arange(0.0, float(z["t"][-1]), CTRL_DT)
        q = np.stack([np.interp(t, z["t"], z["q"][:, j]) for j in range(6)], 1)
        idx = np.minimum(np.searchsorted(z["t"], t), len(z["t"]) - 1)
        return cls(t=t, q=q, g=np.asarray(z["g_cmd"])[idx].astype(np.float64))

    def at(self, s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Joints ``[N, 6]`` and gripper ``[N]`` at demo times ``s``, linearly between the grid's."""
        x = np.clip(np.asarray(s) / CTRL_DT, 0, len(self.t) - 1.000001)
        i = x.astype(int)
        f = (x - i)[:, None]
        return self.q[i] * (1 - f) + self.q[i + 1] * f, self.g[i]


PAD_NAMES = ("left_pad1", "left_pad2", "right_pad1", "right_pad2")
"""The 2F-85's fingertip pad collision shapes, as its MJCF names them."""
CASING_NAMES = ("left_casing", "right_casing")
CASING_POS = (0.0, 0.0004, 0.02225)
CASING_HALF = (0.018, 0.0085, 0.02225)
"""``tip_casing``: the 3D-printed, soft-shelled fingertip casing as one box per pad, in the pad body's frame
[m]: x +-18 mm, y -8.1 to +8.9 mm (-y is toward the other finger), z 0 to 44.5 mm (+z is the tip). The pad's own
boxes (x +-11, y -6.6 to +1.4, z 0 to 37.5 mm) grow 7 mm at the tip, 1.5 mm inside, 7.5 mm outside, 7 mm each side."""
CASING_GRIPPER = "robotiq_2f85_menagerie_casing"
CASING_FOAM_T = 0.00075
"""``casing_foam``: the foam's thickness [m] on the casing's inside, front-tip, top and bottom faces (the user's 0.5 to 1 mm)."""
CASING_FOAM_GRIPPER = "robotiq_2f85_menagerie_casing_foam"
CASING_FOAM_SOLREF = "0.022 1"
"""``casing_foam``: the foam slabs' ``solref`` (time constant [s], damping ratio), against the rigid casing's 0.004 1. MuJoCo's
contact force is a soft constraint on the acceleration, so the stiffness it gives depends on the mass behind the contact (this
arm and hand) and on the number of contact points: calibrated by ``calibrate_foam.py`` on this arm so a flat 20 N press sinks
about 0.5 mm."""
CASING_FOAM_SOLIMP = "0.97 0.93 0.00075"
"""``casing_foam``: the foam slabs' ``solimp``: the impedance eases from 0.97 to 0.93 over the first 0.75 mm (the foam's
thickness), against the stiffening that more contact points bring, so the foam is near linear until the core takes the load."""
_CASING_LO = tuple(c - h for c, h in zip(CASING_POS, CASING_HALF, strict=True))
_CASING_HI = tuple(c + h for c, h in zip(CASING_POS, CASING_HALF, strict=True))


def _casing_pieces(t: float) -> dict[str, tuple[tuple[float, ...], tuple[float, ...], bool]]:
    """The casing's rigid core and foam slabs, ``{name suffix: (pos, half-size, is foam)}`` in the pad body's frame.

    The foam is ``t`` thick on the inside (-y, toward the other finger), the tip (+z) and the two side faces (+-x: the
    casing's top and bottom as the hand holds it); the outside (+y) and the back (z = 0, on the finger) are bare. The
    slabs and the core tile the old box exactly, so its envelope (:data:`CASING_POS`, :data:`CASING_HALF`) is unchanged.
    """
    (x0, y0, z0), (x1, y1, z1) = _CASING_LO, _CASING_HI
    boxes = {  # name suffix: (lo, hi, foam)
        "": ((x0 + t, y0 + t, z0), (x1 - t, y1, z1 - t), False),
        "_in": ((x0, y0, z0), (x1, y0 + t, z1), True),
        "_tip": ((x0, y0 + t, z1 - t), (x1, y1, z1), True),
        "_xlo": ((x0, y0 + t, z0), (x0 + t, y1, z1 - t), True),
        "_xhi": ((x1 - t, y0 + t, z0), (x1, y1, z1 - t), True),
    }
    return {
        k: (
            tuple((a + b) / 2 for a, b in zip(lo, hi, strict=True)),
            tuple((b - a) / 2 for a, b in zip(lo, hi, strict=True)),
            foam,
        )
        for k, (lo, hi, foam) in boxes.items()
    }


CASING_FOAM_NAMES = tuple(f"{side}_casing{k}" for side in ("left", "right") for k in _casing_pieces(CASING_FOAM_T))
"""``casing_foam``: every shape of the two casings (each a rigid core and four foam slabs), as their MJCF names them."""


def casing_gripper(foam: bool = False) -> str:
    """Register the 2F-85 with its pads' boxes replaced by the casing (``tip_casing``) and return its name.

    A copy of the shared MJCF, written beside this cell's assets, differing from it only in those boxes (the
    mesh directory made absolute); its spec is the stock one with this file as the asset. Idempotent. With ``foam``
    (``casing_foam``) each casing is the rigid core and four foam slabs of :func:`_casing_pieces` in one body (so the
    pieces do not collide), the slabs soft (:data:`CASING_FOAM_SOLREF`, :data:`CASING_FOAM_SOLIMP`) and, like the core,
    at priority 1, so a slab's softness is the contact's against the glass, the handle and the table (priority 0).
    """
    from robosimstudio.robots.grippers.robotiq_2f85_menagerie import ROBOTIQ_2F85_MENAGERIE
    from robosimstudio.robots.registry import GRIPPERS, register_gripper

    name = CASING_FOAM_GRIPPER if foam else CASING_GRIPPER
    if name in GRIPPERS:
        return name
    src = CELL.parent.parent / "assets" / "embodiments" / "robotiq_2f85"
    xml = (src / "2f85.xml").read_text()
    box = " ".join(f"{v:g}" for v in CASING_POS), " ".join(f"{v:g}" for v in CASING_HALF)
    default = (
        '<default class="pad_casing">\n          <geom mass="0" type="box" pos="{}" size="{}" friction="0.7"\n'
        '            solimp="0.95 0.99 0.001" solref="0.004 1" priority="1" rgba="0.2 0.2 0.2 1"/>\n'
        "        </default>\n        ".format(*box)
    )
    if foam:
        default += (
            '<default class="pad_foam">\n          <geom mass="0" type="box" friction="0.7"\n'
            f'            solimp="{CASING_FOAM_SOLIMP}" solref="{CASING_FOAM_SOLREF}" priority="1" rgba="0.85 0.8 0.55 1"/>\n'
            "        </default>\n        "
        )
    edits = [
        ('meshdir="assets"', f'meshdir="{src / "assets"}"'),
        ('<default class="pad_box1">', default + '<default class="pad_box1">'),
    ]
    for side in ("left", "right"):
        if foam:
            geoms = "\n              ".join(
                f'<geom class="{"pad_foam" if is_foam else "pad_casing"}" name="{side}_casing{k}" '
                f'pos="{" ".join(f"{v:g}" for v in pos)}" size="{" ".join(f"{v:g}" for v in half)}"/>'
                for k, (pos, half, is_foam) in _casing_pieces(CASING_FOAM_T).items()
            )
        else:
            geoms = f'<geom class="pad_casing" name="{side}_casing"/>'
        edits += [
            (f'<geom class="pad_box1" name="{side}_pad1"/>', geoms),
            (f'              <geom class="pad_box2" name="{side}_pad2"/>\n', ""),
        ]
    for old, new in edits:
        assert xml.count(old) == 1, old
        xml = xml.replace(old, new)
    out = CELL / "assets" / ("2f85_casing_foam.xml" if foam else "2f85_casing.xml")
    if not out.exists() or out.read_text() != xml:
        out.write_text(xml)
    register_gripper(replace(ROBOTIQ_2F85_MENAGERIE, name=name, asset=rss.AssetSpec(path=str(out))))
    return name


class DoorFleet:
    """``num_worlds`` printer-door worlds, a vectorised environment over them.

    ``reset()`` returns the observations; ``step(actions)`` takes ``[N, 5]`` in ``[-1, 1]`` and
    returns ``(obs, critic_obs, reward, done, truncated, info)``, resetting the worlds that ended.
    """

    ACT_DIM = 5
    OBS_DIM = 35
    UPEAK_COL = 27
    CRITIC_DIM = OBS_DIM + 4

    def __init__(
        self,
        num_worlds: int = 256,
        seed: int = 0,
        pace_fixed: float | None = None,
        reward: str = "staged",
        self_collide: bool = True,
        neutral: bool = False,
        case_counts: bool = False,
        speed_reward: bool = False,
        jerk_penalty: bool = False,
        nongrip_half: bool = False,
        joint_penalty: bool = False,
        self_half: bool = False,
        over_penalty: bool = False,
        over_half: bool = False,
        case_half: bool = False,
        tool_load: bool = False,
        tip_only: bool = False,
        tip_casing: bool = False,
        release: bool = False,
        release_decay: float = 0.0,
        grip_comp: bool = False,
        table_press: bool = False,
        table_clear: float = 0.0,
        square_table: float = 0.0,
        casing_foam: bool = False,
        upeak_cap: float = 0.0,
        close: bool = False,
        closed_deg: float = SHUT_DEG,
        confirm_sightings: int = 0,
        confirm_deg: float | None = None,
        step_points: float = 0.0,
        shut_points: float = 0.0,
        look_points: float = 0.0,
        press_free_n: float = DOOR_FREE_N,
        press_points: float = 0.0,
        press_pay_n: tuple[float, float] = PRESS_BAND_N,
    ) -> None:
        if not upeak_cap >= 0.0:
            raise ValueError(f"upeak_cap {upeak_cap} is under 0")
        self.upeak_cap = float(upeak_cap)
        """The most the ACTOR's ``u_peak`` input shows (:meth:`_cap_actor_upeak`): the actor, with no memory but that input,
        stops giving up for good once it has once tripped the stop. The critic keeps the full value. 0 is off."""
        if casing_foam and not tip_casing:
            raise ValueError("casing_foam needs tip_casing")
        if reward not in ("staged", "strict"):
            raise ValueError(f"reward is 'staged' or 'strict', not {reward!r}")
        if release and reward != "staged":
            raise ValueError("release needs the staged reward")
        if close and (release or reward != "staged"):
            raise ValueError("close needs the staged reward and no release")
        self.reward_mode = reward
        self.t_start = T_START_STAGED if reward == "staged" else T_START
        self.n = int(num_worlds)
        self.limit_scale = 1.0
        """The fail limits as a multiple of F_LIMIT and TAU_LIMIT: a training curriculum starts above 1 and
        comes down to it. Success's force bonus is always measured against the true limits."""
        self.rng = np.random.default_rng(seed)
        self.pace_fixed = pace_fixed
        self.demo = Demo.load()
        q0 = tuple(float(v) for v in self.demo.q[int(self.t_start / CTRL_DT)])
        ur5 = get_embodiment("ur5_cb3_cell")
        # The robot's links collide with each other (and the hand with the arm); the cell's spec filters every
        # pair of its own, which let v3's policies fold the hand 73 mm into the forearm. Jointed neighbours
        # stay filtered, and so do the gripper's own parts.
        self.self_collide = bool(self_collide)
        self.neutral = bool(neutral)
        """The touch is the gripper on any part of the door (glass, edge or handle), not the handle alone, and
        the approach is to the door's free edge, not the handle: no way of opening it is favoured."""
        self.case_counts = bool(case_counts)
        self.speed_reward = bool(speed_reward)
        """A step's points, and the finish bonus, are scaled by :func:`speed_factor` of the arm's fastest joint
        (that period's, and the episode's)."""
        self.jerk_penalty = bool(jerk_penalty)
        self.reward_blend = 1.0
        self.nongrip_half = bool(nongrip_half)
        self.self_half = bool(self_half)
        self.case_half = bool(case_half)
        """An episode the gripper's press on the printer's case ends (over :data:`CASE_LIMIT`) keeps half its points:
        without it the failure kept them all, and once over the real stop there was nothing left to lose."""
        self.over_penalty = bool(over_penalty)
        """A cost a step on how far the real stop's reading (the raw sensor: contact and the tool's weight, |F| and
        |tau|) is over 100 N / 5 N m, times :attr:`over_scale`."""
        self.over_scale = 1.0
        self.over_half = bool(over_half)
        """From the first step the real stop's reading (|F|, |tau| of the raw sensor) is at or over 100 N / 5 N m,
        the episode's gains keep only :attr:`over_keep` of their value (its penalties are untouched, and what it
        earned before -- the approach, the touch -- stays): opening over the limit still beats not opening."""
        self.tool_mass = TOOL_MASS if tool_load else 0.0
        """``tool_load``: the tool's inertial load joins the Axia80's reading (its weight is :meth:`_zero_real`'s)."""
        self.tip_only = bool(tip_only)
        """Only the fingertip pads (the casing's boxes with ``tip_casing``) are the gripper: the rest of the hand
        -- fingers, linkage, base -- is the hand's: its press on the printer halves the points like the arm's
        (:data:`NONGRIP_TOUCH_N`), but is no failure and no load."""
        self.tip_casing = bool(tip_casing)
        self.casing_foam = bool(casing_foam)
        """Each casing is a rigid core under :data:`CASING_FOAM_T` of soft foam on its inside, tip, top and bottom faces
        (:func:`casing_gripper`); every shape of it is the gripper, as the one box was."""
        self.release = bool(release)
        """The door at :data:`SUCCESS_DEG` no longer ends the episode: it is ``opened``, and the episode is a success
        (paid the finish) when the gripper is open, the door still at :data:`RELEASE_DEG` and the fingertip
        :data:`RELEASE_CLEAR` in front of the door (:meth:`clear_criteria`). Not clear :data:`RELEASE_MAX` after
        it opened, the episode ends with no finish. It is the episode's cap that gives way, not the release."""
        self.close = bool(close)
        """The door starts open and the episode is about shutting it: the stages are :data:`STAGE_APPROACH` (from where the hand
        starts), :data:`STAGE_TOUCH`, :data:`STAGE_SHUT` (``best_door`` is then the least angle so far), :data:`STAGE_RETREAT` (out
        the front, from where the door shut to :data:`CLOSE_CLEAR`) and the finish, paid when the door is shut (:data:`SHUT_DEG`)
        and the fingertip clear, times the slam factor (:data:`SLAM_OK_DPS`). It shares the release's second phase: ``opened`` is
        then 'the door has shut', and the tool's press on the door after it costs, a failure after it keeps half the points,
        and not clear :data:`CLOSE_MAX` after it the episode ends with no finish."""
        if not 0.0 < closed_deg < 15.0:
            raise ValueError(f"closed_deg {closed_deg} is outside (0, 15)")
        if (confirm_sightings > 0 or closed_deg != SHUT_DEG) and not close:
            raise ValueError("closed_deg and confirm_sightings need close")
        self.closed_deg = float(closed_deg)
        """``close``: the door at or under this angle [deg] is closed: the closing stage pays down to it, and the second phase (the
        way out, the press on the door, the finish) starts there. :data:`SHUT_DEG` by default."""
        self.confirm_sightings = int(confirm_sightings)
        """``close``: the finish also waits for this many camera sightings, from separate steps, each reading the door at or under
        :attr:`confirm_deg` and taken while the door was closed (the count starts again whenever the door is over
        :attr:`closed_deg`); 0 is off. Counted by the free fleet, which has the cameras (``confirm_n``)."""
        self.confirm_deg = float(closed_deg if confirm_deg is None else confirm_deg)
        """``close``: the most a sighting may read the door's angle [deg] and count towards the finish (:attr:`closed_deg` by default)."""
        self.confirm_n = np.zeros(num_worlds, dtype=int)
        """``close``: the sightings counted so far towards the finish (:attr:`confirm_sightings`)."""
        if not step_points >= 0.0:
            raise ValueError(f"step_points {step_points} is under 0")
        self.step_points = float(step_points)
        """Points taken every policy step, whatever happens: a cost on time. 0 is off."""
        if not (shut_points >= 0.0 and look_points >= 0.0):
            raise ValueError(f"shut_points {shut_points} or look_points {look_points} is under 0")
        if (shut_points > 0 or look_points > 0) and not close:
            raise ValueError("shut_points and look_points need close")
        self.shut_points = float(shut_points)
        """``close``: points, once, for the door's closing (the sim's angle at or under :attr:`closed_deg`). 0 is off."""
        self.look_points = float(look_points)
        """``close``: points, the best so far, for how squarely the wrist camera faces the handle once the door has closed, counted
        while the fingertip is out (``clear``) (:meth:`_look_aim`, the free fleet's). 0 is off."""
        self.look_best = np.zeros(num_worlds)
        """``close``: the best :meth:`_look_aim` since the door closed (:attr:`look_points`)."""
        if not (0.0 <= press_free_n < DOOR_CAP_N and press_points >= 0.0):
            raise ValueError(
                f"press_free_n {press_free_n} is outside [0, {DOOR_CAP_N}) or press_points {press_points} under 0"
            )
        if press_points > 0 and not close:
            raise ValueError("press_points needs close")
        if press_points > 0 and not 0.0 <= press_pay_n[0] < press_pay_n[1] <= press_free_n:
            raise ValueError(
                f"press_pay_n {press_pay_n} must lie in [0, press_free_n {press_free_n}] with its low end first"
            )
        self.press_pay_n = (float(press_pay_n[0]), float(press_pay_n[1]))
        """``close`` with ``press_points``: the press on the shut door that pays [N], low and high."""
        self.press_free_n = float(press_free_n)
        """After the door has opened (``close``: shut), the tool's press on it costs only past this [N]: :data:`DOOR_FREE_N`
        by default."""
        self.press_points = float(press_points)
        """``close``: points for a light press on the shut door (:data:`PRESS_BAND_N`, :data:`PRESS_HOLD_STEPS`,
        :data:`PRESS_TAU`), paid outside the force factor, at most this many an episode. 0 is off."""
        self.press_steps = np.zeros(num_worlds, dtype=int)
        """``close``: steps the press on the shut door has been light this episode (:attr:`press_points`)."""
        self.pressed = np.zeros(num_worlds, dtype=bool)
        """``close``: the light press has been held :data:`PRESS_HOLD_STEPS` steps this episode."""
        self.finish_u_peak = np.zeros(num_worlds)
        """With :attr:`press_points`: the wrist's peak load for the finish, :attr:`u_peak` but for the light presses after the
        shut."""
        self.grip_comp = bool(grip_comp)
        """The 2F-85's drive feeds its finger springs' pull forward (:data:`GRIP_SPRING_TAU`) in proportion to how open it
        is commanded, so a commanded-open gripper opens fully whatever its drawn strength, as the real one does, and a
        shut one squeezes as before; without it a weak servo stops 8-25% shut."""
        self.table_press = bool(table_press)
        """Any robot or tool shape but the base's and the shoulder's pressing on the table (:data:`TABLE_SHAPES`) is an arm
        press: it adds to the arm's press on the printer (:attr:`arm_peak`), so past :data:`NONGRIP_TOUCH_N` it halves the
        points (``nongrip_half``) and past :attr:`arm_limit` it fails the episode. Without it nothing but the wrist's hard
        stop answers the tool or the arm striking the table."""
        if not table_clear >= 0.0:
            raise ValueError(f"table_clear {table_clear} is under 0")
        self.table_clear = float(table_clear)
        """Points a step the tool's lowest point (:data:`TABLE_CLEAR_SHAPES` and the fingertips) costs at the table's top,
        falling linearly to none :data:`TABLE_CLEAR_M` over it: a warning, before the tool strikes the table, that the
        strike's failure (``table_press``) does not give. 0 is off."""
        if not square_table >= 0.0:
            raise ValueError(f"square_table {square_table} is under 0")
        self.square_table = float(square_table)
        """A square table top this many metres on a side, centred on the robot base's axis, joins the cell's 3 ft x 6 ft
        strip, its top at the strip's height (:data:`printer_door.TABLE_Z_IN_BASE`) and labelled
        :data:`SQUARE_TABLE_SHAPE`: ``table_press`` and ``table_clear`` see it wherever the arm swings. 0 is the strip alone."""
        self.release_decay = float(release_decay)
        """``release``: the finish bonus loses this share of itself per second past :data:`RELEASE_GRACE` into the
        release, to :data:`RELEASE_FLOOR`."""
        self.over_keep = 0.5
        """That share, lowered by the trainer while the openings within the real stop do not rise (``--half-adapt``)."""
        """That cost's multiple, raised by the trainer until the reading keeps under the limits (``--over-adapt``)."""
        """An episode the robot's press on itself ends (over :data:`SELF_LIMIT`) keeps half its points: without it
        a late press, past 70 degrees, cost little and saved the rest of the episode's joint penalty."""
        self.joint_penalty = bool(joint_penalty)
        """A small cost a step near the UR5's singularities and past +-180 degrees on any joint; no clamp."""
        self.sing_blend = 1.0
        """How much of that cost is in (a training ramp grows it from 0)."""
        self.sing_scale = 1.0
        """A multiple on that cost, raised by the trainer until the policy's joints answer it (``--sing-adapt``)."""
        """Any touch of the printer by anything but the gripper's hand halves the episode's points."""
        self.arm_limit = ARM_LIMIT
        """The press of anything but the gripper's hand on the printer that fails an episode [N]: ARM_LIMIT, or
        above it while a training ramp brings it down. True success is always judged at ARM_LIMIT."""
        """How much of the speed factor and the jerk penalty is in (a training ramp grows it from 0)."""
        """Each step costs :data:`JERK_POINTS` per unit of change in the motion commands (``jerk_period``)."""
        """The gripper pressing on the printer's case (anything but the door) counts against the force score
        as a load, and past :data:`CASE_LIMIT` fails the episode."""
        arm = replace(ur5.arms[0], home_q=q0)
        if self.tip_casing:
            arm = replace(arm, gripper=casing_gripper(self.casing_foam))
        robot = replace(ur5, enable_self_collisions=self.self_collide, arms=(arm,))
        scene = rss.Scene(
            cell=square_table_cell(self.square_table) if self.square_table > 0 else "ur5_table",
            physics=rss.MUJOCO_500HZ,
            name="printer_door_fleet",
        )
        scene.add(rss.robot(robot))
        scene.add(printer_door.printer())
        self.sim = scene.build(num_worlds=self.n, control_mode="joint_position")
        self.model = self.sim.model
        self.pipeline = self.sim.pipeline
        self.worlds = self.sim.scene.worlds
        if self.worlds is None:  # one world is built unreplicated, with no map: its own counts are the strides
            from types import SimpleNamespace

            m = self.model
            self.worlds = SimpleNamespace(
                num_worlds=1,
                coords_per_world=m.joint_coord_count,
                dofs_per_world=m.joint_dof_count,
                bodies_per_world=m.body_count,
                joints_per_world=m.joint_count,
                shapes_per_world=m.shape_count,
            )
        self.cpw = self.worlds.coords_per_world
        self.dpw = self.worlds.dofs_per_world
        self.bpw = self.worlds.bodies_per_world
        labels = [str(x).rsplit("/", 1)[-1] for x in list(self.model.joint_label)[: self.worlds.joints_per_world]]
        qs = self.model.joint_q_start.numpy()
        ds = self.model.joint_qd_start.numpy()
        names = ("shoulder_pan", "shoulder_lift", "elbow", "wrist_1", "wrist_2", "wrist_3")
        self.arm = np.array([qs[labels.index(n)] for n in names])
        self.arm_dof = np.array([ds[labels.index(n)] for n in names])
        self.drivers = np.array([qs[labels.index("right_driver_joint")], qs[labels.index("left_driver_joint")]])
        self.door = int(qs[labels.index("door_hinge")])
        self.door_dof = int(ds[labels.index("door_hinge")])
        self.grip_closed = 0.8
        """The 2F-85 driver's angle at command 1 [rad] (what ``apply_action`` writes for 1.0)."""

        # The Axia80: which MuJoCo geoms are past the sensor.
        sys.path.insert(0, str(CELL))
        from axia_twin import SENSOR_OFFSET, TOOL_SIDE_GEOMS

        self.sensor_offset = SENSOR_OFFSET
        body_labels = [str(b) for b in list(self.model.body_label)[: self.bpw]]
        self.flange = next(i for i, b in enumerate(body_labels) if b.endswith("wrist_3_link"))
        parent = self.model.joint_parent.numpy()[: self.worlds.joints_per_world]
        child = self.model.joint_child.numpy()[: self.worlds.joints_per_world]
        below, stack = set(), [int(c) for p, c in zip(parent, child, strict=True) if int(p) == self.flange]
        while stack:
            b = stack.pop()
            if b not in below:
                below.add(b)
                stack.extend(int(c) for p, c in zip(parent, child, strict=True) if int(p) == b)
        shape_body = self.model.shape_body.numpy()[: self.worlds.shapes_per_world]
        shape_labels = [str(s).rsplit("/", 1)[-1] for s in list(self.model.shape_label)[: self.worlds.shapes_per_world]]
        tool_shape = np.array(
            [
                int(b) in below or (int(b) == self.flange and any(n.startswith(g) for g in TOOL_SIDE_GEOMS))
                for b, n in zip(shape_body, shape_labels, strict=True)
            ]
        )
        solver = self.sim.scene.program.mujoco_solver
        self.solver = solver
        # The printer's case is welded to the world by one fixed joint (a MuJoCo mocap body, posed per world).
        self.jpw = self.worlds.joints_per_world
        self.case_joint = next(
            j for j in range(self.jpw) if int(parent[j]) == -1 and body_labels[int(child[j])].endswith("/case")
        )
        self._joint_X_p = self.model.joint_X_p.numpy().copy()
        self._case_X_nominal = self._joint_X_p[self.case_joint].copy()
        self.place = np.zeros((self.n, 4))
        """Each world's printer moved from :func:`printer_door.placement`: x, y in ``base`` [m], yaw [rad], and up [m]."""
        self.handle_pos = np.tile(printer_door.handle_centre(), (self.n, 1))
        """Each world's handle (its cylinder's middle, the door shut) in ``base`` [m]."""
        self.magnet = printer_door.MagnetPrinter.built
        self.recovered = 0
        """How many worlds :meth:`recover` has cleared."""
        self.hinge_friction = np.full(self.n, printer_door.DOOR_FRICTION)
        """Each world's hinge friction [N m] (:meth:`set_dynamics`)."""
        self.hinge_damping = np.full(self.n, printer_door.DOOR_DAMPING)
        """Each world's hinge damping [N m s/rad]."""
        self.magnet_pull = np.full(self.n, printer_door.MAGNET_FORCE)
        """Each world's magnet pull at the free edge [N]."""
        self._joint_friction = self.model.joint_friction.numpy().copy()
        self._joint_damping = self.model.joint_damping.numpy().copy()
        self._target_ke = self.model.joint_target_ke.numpy().copy()
        self._target_kd = self.model.joint_target_kd.numpy().copy()
        self.grip = np.ones(self.n)
        """Each world's gripper strength, a multiple of its servo's gains (:meth:`set_dynamics`)."""
        g2s = solver.mjc_geom_to_newton_shape.numpy()[0]
        is_tool = np.array([1 if (s >= 0 and tool_shape[s]) else 0 for s in g2s], dtype=np.int32)
        if not is_tool.any():
            raise RuntimeError("no tool-side geom found for the Axia80")
        handle_shape = np.array([n in ("handle", "handle_foot") for n in shape_labels])
        is_handle = np.array(
            [1 if (s >= 0 and s < len(handle_shape) and handle_shape[s]) else 0 for s in g2s], dtype=np.int32
        )
        if not is_handle.any():
            raise RuntimeError("no handle geom found")

        # The robot short of the sensor, and the printer (case and door), for the arm's contacts.
        def below_of(root: int) -> set[int]:
            out, todo = {root}, [root]
            while todo:
                b = todo.pop()
                for p, c in zip(parent, child, strict=True):
                    if int(p) == b and int(c) not in out:
                        out.add(int(c))
                        todo.append(int(c))
            return out

        robot_bodies = below_of(
            next(
                int(c)
                for p, c in zip(parent, child, strict=True)
                if int(p) == -1 and body_labels[int(c)].endswith("base_link")
            )
        )
        printer_bodies = below_of(
            next(
                int(c)
                for p, c in zip(parent, child, strict=True)
                if int(p) == -1 and body_labels[int(c)].endswith("/case")
            )
        )
        # The gripper is the hand itself (the bodies past the flange): what is bolted to the flange past the
        # Axia80 -- its mounts, the D415 and its bracket, the hand's adapter plate -- is the arm's here.
        grip_shape = np.array([int(b) in below for b in shape_body])
        hand_shape = np.zeros_like(grip_shape)
        if self.tip_only:
            pads = self._tip_names()
            hand_shape = grip_shape & ~np.array([n in pads for n in shape_labels])
            grip_shape = grip_shape & np.array([n in pads for n in shape_labels])
            if grip_shape.sum() != len(pads):
                raise RuntimeError(f"tip_only: {grip_shape.sum()} pad shapes found, expected {len(pads)}")
        arm_shape = np.array(
            [
                int(b) in robot_bodies and not g and not h
                for b, g, h in zip(shape_body, grip_shape, hand_shape, strict=True)
            ]
        )
        is_grip = np.array([1 if (s >= 0 and grip_shape[s]) else 0 for s in g2s], dtype=np.int32)
        is_hand = np.array([1 if (s >= 0 and hand_shape[s]) else 0 for s in g2s], dtype=np.int32)
        printer_shape = np.array([int(b) in printer_bodies for b in shape_body])
        is_arm = np.array([1 if (s >= 0 and arm_shape[s]) else 0 for s in g2s], dtype=np.int32)
        is_printer = np.array([1 if (s >= 0 and printer_shape[s]) else 0 for s in g2s], dtype=np.int32)
        is_robot = np.array([1 if (s >= 0 and int(shape_body[s]) in robot_bodies) else 0 for s in g2s], dtype=np.int32)
        self.door_body = int(child[labels.index("door_hinge")])
        door_bodies = below_of(self.door_body)  # the door, and the handle on its bearing
        is_door = np.array([1 if (s >= 0 and int(shape_body[s]) in door_bodies) else 0 for s in g2s], dtype=np.int32)
        is_case = np.array(
            [1 if (s >= 0 and printer_shape[s] and int(shape_body[s]) not in door_bodies) else 0 for s in g2s],
            dtype=np.int32,
        )
        self.handle_spin = int(qs[labels.index("handle_spin")]) if "handle_spin" in labels else None
        """The handle's bearing's coordinate (and dof), or None for a printer without one."""
        self.handle_spin_dof = int(ds[labels.index("handle_spin")]) if "handle_spin" in labels else None
        if not is_door.any() or not is_case.any():
            raise RuntimeError("no door or no case geom found")
        if self.neutral:
            is_handle = is_door  # the touch: the gripper on any part of the door
        if not self.case_counts:
            is_case = np.zeros_like(is_case)
        is_table, on_table = np.zeros_like(is_robot), np.zeros_like(is_robot)
        if self.table_press:
            all_labels = [str(x).rsplit("/", 1)[-1] for x in list(self.model.shape_label)]
            free = {i for i, b in enumerate(body_labels) if b.endswith(TABLE_FREE_BODIES)}
            if len(free) != len(TABLE_FREE_BODIES):
                raise RuntimeError(f"table_press: {len(free)} of the robot's base and shoulder bodies found")
            is_table = np.array([1 if (s >= 0 and all_labels[s] in TABLE_SHAPES) else 0 for s in g2s], dtype=np.int32)
            on_table = np.array(
                [
                    1 if (s >= 0 and r and int(shape_body[s]) not in free) else 0
                    for s, r in zip(g2s, is_robot, strict=True)
                ],
                dtype=np.int32,
            )
            if not is_table.any():
                raise RuntimeError("table_press: no table geom found")
        if self.table_clear > 0:
            self._table_clear_geometry(shape_labels, shape_body, self._tip_names())
        self.driver_dofs = np.array([ds[labels.index("right_driver_joint")], ds[labels.index("left_driver_joint")]])
        # Each world's shapes, for friction drawn per world: the gripper's (everything past the sensor), the
        # handle's and the glass's. Shapes are laid out world by world; the rows of world w start at its first.
        shape_world = self.model.shape_world.numpy()
        if self.n == 1 and not (shape_world == 0).any():  # one world is built unreplicated: no world tags
            first = np.array([0])
        else:
            first = np.array([np.flatnonzero(shape_world == w)[0] for w in range(self.n)])
            assert all((shape_world[f : f + len(shape_body)] == w).all() for w, f in enumerate(first)), (
                "shapes not laid out by world"
            )
        self._shape_first = first
        self._mu = self.model.shape_material_mu.numpy().copy()
        self._mu0 = self._mu[first[0] : first[0] + len(shape_body)].copy()
        self._grip_shapes = np.flatnonzero(tool_shape)
        self._handle_shapes = np.flatnonzero(
            [n in ("handle", "handle_foot") or n in ("handle_visual", "handle_foot_visual") for n in shape_labels]
        )
        self._glass_shapes = np.flatnonzero([n in ("glass", "glass_visual") for n in shape_labels])
        self.contact_mu = np.ones((self.n, 3))
        """Each world's friction on the gripper, the handle and the glass, as multiples of their own."""
        self._grip_ke0 = self._target_ke[self.driver_dofs].copy()
        self._grip_kd0 = self._target_kd[self.driver_dofs].copy()
        if not is_arm.any() or not is_printer.any():
            raise RuntimeError("no arm or no printer geom found")
        import mujoco_warp as mjw

        self._mjw = mjw
        dev = self.model.device
        self.device = dev
        data = solver.mjw_data
        cap = int(data.contact.geom.shape[0])
        self._is_tool = wp.array(is_tool, dtype=wp.int32, device=dev)
        self._is_handle = wp.array(is_handle, dtype=wp.int32, device=dev)
        self._touch = wp.zeros(self.n, dtype=wp.int32, device=dev)
        self._ids = wp.array(np.arange(cap, dtype=np.int32), dtype=wp.int32, device=dev)
        self._cforce = wp.zeros(cap, dtype=wp.spatial_vector, device=dev)
        self._f_w = wp.zeros(self.n, dtype=wp.vec3, device=dev)
        self._t_w = wp.zeros(self.n, dtype=wp.vec3, device=dev)
        self._last = wp.zeros((self.n, 6), dtype=wp.float32, device=dev)
        self._f_max = wp.zeros(self.n, dtype=wp.float32, device=dev)
        self._t_max = wp.zeros(self.n, dtype=wp.float32, device=dev)
        self._f_sum = wp.zeros(self.n, dtype=wp.float32, device=dev)
        self._w_off = wp.zeros((self.n, 6), dtype=wp.float32, device=dev)
        self._com_hist = wp.zeros((self.n, 6), dtype=wp.float32, device=dev)
        self._com_n = wp.zeros(self.n, dtype=wp.int32, device=dev)
        self._fn_max = wp.zeros(self.n, dtype=wp.float32, device=dev)
        self._tn_max = wp.zeros(self.n, dtype=wp.float32, device=dev)
        self._is_arm = wp.array(is_arm, dtype=wp.int32, device=dev)
        self._is_printer = wp.array(is_printer, dtype=wp.int32, device=dev)
        self._arm_w = wp.zeros(self.n, dtype=wp.float32, device=dev)
        self._arm_max = wp.zeros(self.n, dtype=wp.float32, device=dev)
        self._is_robot = wp.array(is_robot, dtype=wp.int32, device=dev)
        self._is_grip = wp.array(is_grip, dtype=wp.int32, device=dev)
        self._is_case = wp.array(is_case, dtype=wp.int32, device=dev)
        self._is_door = wp.array(is_door, dtype=wp.int32, device=dev)
        self._is_hand = wp.array(is_hand, dtype=wp.int32, device=dev)
        self._door_w = wp.zeros(self.n, dtype=wp.float32, device=dev)
        self._door_max = wp.zeros(self.n, dtype=wp.float32, device=dev)
        self._hand_w = wp.zeros(self.n, dtype=wp.float32, device=dev)
        self._hand_max = wp.zeros(self.n, dtype=wp.float32, device=dev)
        self._slam_crossed = wp.zeros(self.n, dtype=wp.int32, device=dev)
        self._slam_speed = wp.zeros(self.n, dtype=wp.float32, device=dev)
        self._door_close_peak = wp.zeros(self.n, dtype=wp.float32, device=dev)
        self._is_table = wp.array(is_table, dtype=wp.int32, device=dev)
        self._on_table = wp.array(on_table, dtype=wp.int32, device=dev)
        # How the gripper meets the door: which part, how often contact is lost and found again.
        knob_shape = np.array([n in ("handle",) for n in shape_labels])
        is_knob = np.array([1 if (s >= 0 and knob_shape[s]) else 0 for s in g2s], dtype=np.int32)
        if not is_knob.any():
            raise RuntimeError("no handle cylinder geom found")
        self._is_knob = wp.array(is_knob, dtype=wp.int32, device=dev)
        self._edge_y = float(printer_door.GLASS_Y1 - 0.015)
        self._mid_x = float(printer_door.GLASS_X0 + printer_door.GLASS[0] / 2)
        self._grip_door = wp.zeros(self.n, dtype=wp.int32, device=dev)
        self._parts = wp.zeros((self.n, 4), dtype=wp.int32, device=dev)
        self._ct_on = wp.zeros(self.n, dtype=wp.int32, device=dev)
        self._ct_off = wp.zeros(self.n, dtype=wp.int32, device=dev)
        self._ct_ever = wp.zeros(self.n, dtype=wp.int32, device=dev)
        self._regained = wp.zeros(self.n, dtype=wp.int32, device=dev)
        self._case_w = wp.zeros(self.n, dtype=wp.float32, device=dev)
        self._case_max = wp.zeros(self.n, dtype=wp.float32, device=dev)
        self._self_w = wp.zeros(self.n, dtype=wp.float32, device=dev)
        self._self_max = wp.zeros(self.n, dtype=wp.float32, device=dev)
        # The Axia80 and the arm's contacts are read after every substep's solve (500 Hz), on the device:
        # a tug that frees the magnet lasts a few milliseconds, and a 50 Hz read misses it.
        from robosimstudio.core.schedule import Stage

        self.substeps = int(self.pipeline.substeps)
        self.pipeline.schedule.add(Stage(name="axia80-probe", fn=self._probe, phase="post_solve"))
        self._arm_dofs = wp.array(self.arm_dof.astype(np.int32), dtype=wp.int32, device=dev)
        self._qd_max = wp.zeros(self.n, dtype=wp.float32, device=dev)
        self._push_f = wp.zeros(self.n, dtype=wp.vec3, device=dev)
        """Each world's push on the hand [N, world axes]; zero unless a fleet pushes (``actuation``)."""
        self.pipeline.schedule.add(Stage(name="hand-push", fn=self._push_stage, phase="rigid_force"))
        self._kick_t = wp.zeros(self.n, dtype=wp.float32, device=dev)
        """Each world's twist on the door this control step [N m about world z]; zero unless a fleet kicks it."""
        self.pipeline.schedule.add(Stage(name="door-kick", fn=self._kick_stage, phase="rigid_force"))
        self.pipeline.invalidate_graph()

        # Every world's start: the demo's joints at T_START, the gripper where the demo has it, settled.
        self._targets = self.pipeline.control.joint_target_q.numpy().copy()
        q_ref, g_ref = self.demo.at(np.full(self.n, self.t_start))
        self._write_arm_targets(q_ref, g_ref)
        with reading():
            jq = self.pipeline.state_0.joint_q.numpy().copy()
        for w in range(self.n):
            jq[w * self.cpw + self.arm] = q_ref[w]
        self._write_state(jq, np.zeros(self.model.joint_dof_count, dtype=np.float32))
        for _ in range(50):
            self.sim.step_teleop()
        with reading():
            jq = self.pipeline.state_0.joint_q.numpy()
        self._start_row = jq[: self.cpw].copy()
        self._start_row[self.door] = 0.0

        n = self.n
        self.t_ref = np.full(n, self.t_start)
        self.touched = np.zeros(n, dtype=bool)
        self.approach = np.zeros(n)
        self.best_door = np.zeros(n)
        self.phi = np.zeros(n)
        self.points = np.zeros(n)
        p0, _ = tcp_pose(self.demo.at(np.array([self.t_start]))[0])
        self.d0 = max(float(np.linalg.norm(p0[0] - printer_door.handle_centre())), NEAR + 0.05)
        self.offset = np.zeros((n, 4))
        self.dq_prev = np.zeros((n, 6))
        self.dq_next = np.zeros((n, 6))
        self.last_action = np.zeros((n, self.ACT_DIM))
        self.steps = np.zeros(n, dtype=int)
        self.u_peak = np.zeros(n)
        self.peak_f = np.zeros(n)
        """The episode's largest force axis [N] and torque axis [N m]."""
        self.peak_t = np.zeros(n)
        self.arm_peak = np.zeros(n)
        """The episode's largest press of the arm (short of the sensor) on the printer [N]."""
        self.arm_period = np.zeros(n)
        self.self_peak = np.zeros(n)
        """The episode's largest press of the robot on itself [N] (:data:`SELF_LIMIT`)."""
        self.self_period = np.zeros(n)
        self.case_peak = np.zeros(n)
        self.hand_peak = np.zeros(n)
        """The episode's largest press of the hand's own parts (``tip_only``) on the printer [N]."""
        self.hand_period = np.zeros(n)
        self.door_period = np.zeros(n)
        """This step's largest press of the tool on the door [N]."""
        self.opened = np.zeros(n, dtype=bool)
        self.t_open = np.zeros(n, dtype=int)
        self.s_open = np.zeros(n)
        """``release``: whether the door has opened this episode, at which step, and where the fingertip was along
        the printer's front normal [m] then."""
        self.retreat = np.zeros(n)
        """The best share of the way out so far (0 to 1)."""
        self.clear = np.zeros(n, dtype=bool)
        """This step's clear criteria (:meth:`clear_criteria`), opened or not."""
        self.d_start = np.full(n, self.d0)
        """``close``: each episode's approach reference [m]: the TCP's distance to the door's free edge where the hand starts."""
        self.door0 = np.zeros(n)
        """``close``: each episode's door angle at the start [deg]."""
        self.slam_dps = np.full(n, np.nan)
        """``close``: the door's closing speed when it first reached :data:`SHUT_DEG` [deg/s] (NaN until it has)."""
        self.slam_peak_dps = np.zeros(n)
        """``close``: the door's largest closing speed in the policy step it first shut [deg/s]."""
        self.reopened = np.zeros(n, dtype=bool)
        """``close``: the door has been over :data:`SHUT_DEG` again since it first shut."""
        self.shut_dps = np.zeros((n, 2))
        """``close``: this policy step's door closing speed on reaching :data:`SHUT_DEG`, and its largest [deg/s]."""
        self.release_late = np.zeros(n, dtype=bool)
        self.release_s = np.full(n, np.nan)
        """Seconds from the door's opening to the clear step (NaN if it did not)."""
        self.door_push_peak = np.zeros(n)
        self.door_push_sum = np.zeros(n)
        """After the door has opened: the largest press of the tool on it [N], and the points it cost."""
        self.qd_period = np.zeros(n)
        """The arm's fastest joint this policy step [rad/s] (read every substep)."""
        self.qd_peak = np.zeros(n)
        """... and this episode."""
        self.jerk_period = np.zeros(n)
        """The squared change in the motion commands this step (set by a fleet that has them)."""
        self.jerk_sum = np.zeros(n)
        self.nongrip_hit = np.zeros(n, dtype=bool)
        self.sing_sum = np.zeros(n)
        self.over_sum = np.zeros(n)
        self.over_hit = np.zeros(n, dtype=bool)
        """This episode's :data:`OVER_POINTS` cost before its multiple."""
        self.tool_low = np.full(n, np.inf)
        """``table_clear``: the tool's lowest point over the table's top at the end of this step [m]."""
        self.tool_low_min = np.full(n, np.inf)
        self.table_clear_sum = np.zeros(n)
        self.table_clear_steps = np.zeros(n, dtype=int)
        """``table_clear``: this episode's lowest :attr:`tool_low`, the points the cost took and the steps it took any."""
        self.real_f_peak = np.zeros(n)
        self.real_t_peak = np.zeros(n)
        """This episode's largest |F| [N] and |tau| [N m] of the raw sensor, as ur5-VLA's stop reads it."""
        self.un_period = np.zeros((n, 2))
        """The episode's singularity and joint-range cost at full weight [points]."""
        self.wrist_sing_min = np.full(n, 90.0)
        """The episode's closest approach of wrist 2 to a singularity [deg]."""
        self.joint_over_max = np.zeros(n)
        """The episode's furthest any joint went past +-180 degrees [deg]."""
        self.contact_losses = np.zeros(n)
        """Times this episode the gripper's contact with the door was lost and found again while it swung."""
        self.parts = np.zeros((n, 4), dtype=bool)
        """Which parts of the door the gripper has touched this episode: handle, free edge, outer face, inner face."""
        self.deg_shut = np.zeros(n)
        self.deg_moved = np.zeros(n)
        """Degrees of door gained this episode with the gripper more than half shut, and in all."""
        """Whether this episode has touched the printer with anything but the gripper's hand."""
        """The episode's largest press of the gripper on the printer's case [N] (``case_counts``)."""
        self.case_period = np.zeros(n)
        self.f_sum = np.zeros(n)
        self.door_deg = np.zeros(n)
        self.door_prev = np.zeros(n)
        self.collected = np.zeros(n)
        self.wrench = np.zeros((n, 6))
        self.u_period = np.zeros((n, 2))

    # ------------------------------------------------------------ the printer's place
    def place_rot(self, worlds: np.ndarray) -> np.ndarray:
        """``[k, 3, 3]``: each world's printer turned from the nominal, about ``base`` z."""
        a = self.place[worlds, 2]
        c, s = np.cos(a), np.sin(a)
        R = np.zeros((len(a), 3, 3))
        R[:, 0, 0], R[:, 0, 1], R[:, 1, 0], R[:, 1, 1], R[:, 2, 2] = c, -s, s, c, 1.0
        return R

    def place_origin(self, worlds: np.ndarray) -> np.ndarray:
        """``[k, 3]``: each world's printer frame's origin in ``base`` [m]."""
        return printer_door.placement()[0] + self.place[worlds][:, [0, 1, 3]]

    def place_map(self, points: np.ndarray, worlds: np.ndarray) -> np.ndarray:
        """Points ``[k, 3]`` placed against the nominal printer, moved with each world's printer [m]."""
        origin, _ = printer_door.placement()
        return self.place_origin(worlds) + np.einsum("kij,kj->ki", self.place_rot(worlds), np.asarray(points) - origin)

    def place_printer(self, worlds: np.ndarray, place: np.ndarray) -> None:
        """Stand each world's printer ``place [k, 4]`` (x, y [m], yaw [rad] in ``base``, and up [m]) from the nominal.

        The case's fixed joint is rewritten and the solver told: MuJoCo poses the case (a mocap body) per
        world from it, and the door hangs from the case. Write the worlds' state after (its forward
        kinematics reads the joint).
        """
        import newton

        worlds = np.asarray(worlds, dtype=int)
        place = np.asarray(place, dtype=float).reshape(len(worlds), 4)
        if not len(worlds):
            return
        self.place[worlds] = place
        nom = self._case_X_nominal
        qx, qy, qz, qw = nom[3:]
        for w, (dx, dy, da, dz) in zip(worlds, place, strict=True):
            j = int(w) * self.jpw + self.case_joint
            sz, cz = np.sin(da / 2), np.cos(da / 2)  # (0, 0, sz, cz) * nominal
            self._joint_X_p[j] = (
                nom[0] + dx,
                nom[1] + dy,
                nom[2] + dz,
                cz * qx - sz * qy,
                cz * qy + sz * qx,
                cz * qz + sz * qw,
                cz * qw - sz * qz,
            )
        self.model.joint_X_p.assign(self._joint_X_p)
        self.solver.notify_model_changed(int(newton.ModelFlags.JOINT_PROPERTIES))
        self.handle_pos[worlds] = self.place_map(np.tile(printer_door.handle_centre(), (len(worlds), 1)), worlds)

    def set_contact_friction(self, worlds: np.ndarray, scales: np.ndarray) -> None:
        """Give each world in ``worlds`` its own sliding friction on the gripper, the handle and the glass,
        ``scales [k, 3]`` times each shape's own. MuJoCo takes the larger of a contact's two, so a slippery
        pad on the handle needs both low."""
        import newton

        worlds = np.asarray(worlds, dtype=int)
        if not len(worlds):
            return
        scales = np.asarray(scales, dtype=float).reshape(len(worlds), 3)
        self.contact_mu[worlds] = scales
        for j, shapes in enumerate((self._grip_shapes, self._handle_shapes, self._glass_shapes)):
            rows = self._shape_first[worlds][:, None] + shapes[None, :]
            self._mu[rows] = scales[:, j : j + 1] * self._mu0[shapes][None, :]
        self.model.shape_material_mu.assign(self._mu.astype(np.float32))
        self.solver.notify_model_changed(int(newton.ModelFlags.SHAPE_PROPERTIES))

    def _tip_names(self) -> tuple[str, ...]:
        """The fingertips' shapes: the pads', the casings' boxes, or every piece of the foam casings."""
        if not self.tip_casing:
            return PAD_NAMES
        return CASING_FOAM_NAMES if self.casing_foam else CASING_NAMES

    def _table_clear_geometry(self, shape_labels: list[str], shape_body: np.ndarray, tips: tuple[str, ...]) -> None:
        """``table_clear``: the tool's shapes' points in their bodies' frames (a box's corners, a convex mesh's vertices),
        and the table's top [m, world z]. The foam casing's pieces tile its old box, whose corners are theirs: the lowest
        corner is the envelope's."""
        import newton

        typ, scale = self.model.shape_type.numpy(), self.model.shape_scale.numpy().astype(np.float64)
        X = self.model.shape_transform.numpy().astype(np.float64)
        signs = np.array([[i, j, k] for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)], dtype=np.float64)

        def corners(s: int) -> np.ndarray:  # a box's corners or a mesh's vertices, in its body's frame
            if int(typ[s]) == int(newton.GeoType.BOX):
                local = signs * scale[s]
            elif int(typ[s]) == int(newton.GeoType.MESH):
                local = np.asarray(self.model.shape_source[s].vertices, dtype=np.float64) * scale[s]
            else:
                raise RuntimeError(
                    f"table_clear: shape {shape_labels[s] if s < len(shape_labels) else s} is not a box or a mesh"
                )
            x, y, z, w = X[s, 3:]
            R = np.array(
                [
                    [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                    [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                    [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
                ]
            )
            return local @ R.T + X[s, :3]

        def wanted(lab: str) -> bool:
            return lab in tips or lab.startswith(TABLE_CLEAR_SHAPES)

        found = [s for s, lab in enumerate(shape_labels) if wanted(lab)]
        missing = [n for n in (*TABLE_CLEAR_SHAPES, *tips) if not any(shape_labels[s].startswith(n) for s in found)]
        if missing:
            raise RuntimeError(f"table_clear: no shape for {missing} (found {sorted(shape_labels[s] for s in found)})")
        points = [corners(s) for s in found]
        self._low_body = np.concatenate(
            [np.full(len(p), int(shape_body[s])) for s, p in zip(found, points, strict=True)]
        )
        self._low_local = np.concatenate(points)
        all_labels = [str(x).rsplit("/", 1)[-1] for x in list(self.model.shape_label)]
        table = all_labels.index(TABLE_SHAPES[0])
        if int(self.model.shape_body.numpy()[table]) >= 0:
            raise RuntimeError("table_clear: the table is not static")
        self._table_top = float(corners(table)[:, 2].max())

    def _read_tool_low(self) -> np.ndarray:
        """``table_clear``: each world's tool's lowest point over the table's top now [m] (its shapes' points)."""
        with reading():
            bq = self.pipeline.state_0.body_q.numpy().reshape(self.n, self.bpw, 7).astype(np.float64)
        b = bq[:, self._low_body]  # [n, k, 7]: position, quaternion (x, y, z, w)
        x, y, z, w = b[..., 3], b[..., 4], b[..., 5], b[..., 6]
        L = self._low_local
        lz = (
            b[..., 2]
            + 2 * (x * z - y * w) * L[:, 0]
            + 2 * (y * z + x * w) * L[:, 1]
            + (1 - 2 * (x * x + y * y)) * L[:, 2]
        )
        return lz.min(1) - self._table_top

    def _zero_door_closing(self) -> None:
        """``close``: the period's door closing speeds start again."""
        if self.close:
            self._slam_crossed.zero_()
            self._slam_speed.zero_()
            self._door_close_peak.zero_()

    def _zero_real(self) -> None:
        """The real stop's peaks start again, and the tool's weight is taken at this step's joints."""
        self._fn_max.zero_()
        self._tn_max.zero_()
        self._w_off.assign(tool_offset(self.joint_q[:, self.arm]).astype(np.float32))

    def _reset_tracking(self, worlds: np.ndarray) -> None:
        """A new episode's record of how the gripper meets the door, and of its joints."""
        self.sing_sum[worlds] = 0.0
        self.over_sum[worlds] = 0.0
        self.tool_low_min[worlds] = np.inf
        self.table_clear_sum[worlds] = 0.0
        self.table_clear_steps[worlds] = 0
        self.over_hit[worlds] = False
        self.real_f_peak[worlds] = 0.0
        self.real_t_peak[worlds] = 0.0
        self.wrist_sing_min[worlds] = 90.0
        self.joint_over_max[worlds] = 0.0
        self.contact_losses[worlds] = 0.0
        self.parts[worlds] = False
        self.deg_shut[worlds] = 0.0
        self.deg_moved[worlds] = 0.0
        self.hand_peak[worlds] = 0.0
        self.opened[worlds] = False
        self.t_open[worlds] = 0
        self.s_open[worlds] = 0.0
        self.retreat[worlds] = 0.0
        self.release_late[worlds] = False
        self.release_s[worlds] = np.nan
        self.door_push_peak[worlds] = 0.0
        self.door_push_sum[worlds] = 0.0
        self.confirm_n[worlds] = 0
        self.look_best[worlds] = 0.0
        self.press_steps[worlds] = 0
        self.pressed[worlds] = False
        self.finish_u_peak[worlds] = 0.0
        for arr in (self._ct_on, self._ct_off, self._ct_ever, self._com_n):
            a = arr.numpy()
            a[worlds] = 0
            arr.assign(a)

    def recover(self, worlds: np.ndarray) -> None:
        """Clear MuJoCo's own state for worlds that blew up: a NaN stays in its warm start and solver rows
        otherwise, and every later step of the world is NaN. The printer's pose is put back after."""
        import newton

        worlds = np.asarray(worlds, dtype=int)
        if not len(worlds):
            return
        mask = np.zeros(self.n, dtype=bool)
        mask[worlds] = True
        with wp.ScopedDevice(self.device):
            self._mjw.reset_data(
                self.solver.mjw_model, self.solver.mjw_data, wp.array(mask, dtype=wp.bool, device=self.device)
            )
        self.solver.notify_model_changed(int(newton.ModelFlags.JOINT_PROPERTIES))
        self.recovered += len(worlds)

    def set_dynamics(
        self,
        worlds: np.ndarray,
        friction: np.ndarray,
        damping: np.ndarray,
        pull: np.ndarray,
        grip: np.ndarray | None = None,
    ) -> None:
        """Give each world in ``worlds`` its own hinge friction [N m], damping [N m s/rad] and magnet pull [N].

        The hinge's are the model's per-dof rows, which the solver publishes to each world's MuJoCo
        ``dof_frictionloss`` and ``dof_damping``; the magnet's is its kernel's per-world array.
        """
        import newton

        worlds = np.asarray(worlds, dtype=int)
        if not len(worlds):
            return
        self.hinge_friction[worlds], self.hinge_damping[worlds], self.magnet_pull[worlds] = friction, damping, pull
        rows = worlds * self.dpw + self.door_dof
        self._joint_friction[rows] = friction
        self._joint_damping[rows] = damping
        self.model.joint_friction.assign(self._joint_friction)
        self.model.joint_damping.assign(self._joint_damping)
        if grip is not None:  # the 2F-85's drive: a weaker servo squeezes less and lets go sooner
            self.grip[worlds] = grip
            rows = (worlds * self.dpw)[:, None] + self.driver_dofs[None, :]
            self._target_ke[rows] = np.asarray(grip)[:, None] * self._grip_ke0[None, :]
            self._target_kd[rows] = np.asarray(grip)[:, None] * self._grip_kd0[None, :]
            self.model.joint_target_ke.assign(self._target_ke)
            self.model.joint_target_kd.assign(self._target_kd)
        self.solver.notify_model_changed(int(newton.ModelFlags.JOINT_DOF_FORCE_PROPERTIES))
        if self.magnet is None:
            raise RuntimeError("no door magnet was built")
        self.magnet.pull.assign(self.magnet_pull.astype(np.float32))

    # ------------------------------------------------------------ device writes
    record: list | None = None
    """Set to a list to have every world's joint targets appended every control step: ``(t_ref [N],
    q [N, 6], g [N])``."""

    def _write_arm_targets(self, q: np.ndarray, g: np.ndarray, worlds: np.ndarray | None = None) -> None:
        if self.record is not None and worlds is None:
            self.record.append((self.t_ref.copy(), np.array(q, dtype=np.float32), np.array(g, dtype=np.float32)))
        worlds = np.arange(self.n) if worlds is None else worlds
        base = (worlds * self.cpw)[:, None]
        self._targets[(base + self.arm[None, :]).ravel()] = q.ravel()
        drv = np.clip(g, 0.0, 1.0) * self.grip_closed
        if self.grip_comp:  # opening, the servo aims past open by what the finger springs pull it back; shut, as before
            drv = drv - (1.0 - np.clip(g, 0.0, 1.0)) * GRIP_SPRING_TAU / (self._grip_ke0.mean() * self.grip[worlds])
        drv = np.repeat(drv, 2)
        self._targets[(base + self.drivers[None, :]).ravel()] = drv
        self.pipeline.control.joint_target_q.assign(self._targets)

    def _write_state(self, joint_q: np.ndarray, joint_qd: np.ndarray) -> None:
        import newton

        s0, s1 = self.pipeline.state_0, self.pipeline.state_1
        for s in (s0, s1):
            s.joint_q.assign(joint_q)
            s.joint_qd.assign(joint_qd)
        newton.eval_fk(self.model, s0.joint_q, s0.joint_qd, s0)
        wp.copy(s1.body_q, s0.body_q)
        wp.copy(s1.body_qd, s0.body_qd)
        mark = getattr(self.pipeline, "mark_dirty", None)
        if callable(mark):
            mark()

    def _reset_worlds(self, worlds: np.ndarray) -> None:
        if not len(worlds):
            return
        with reading():
            jq = self.pipeline.state_0.joint_q.numpy().copy()
            jqd = self.pipeline.state_0.joint_qd.numpy().copy()
        for w in worlds:
            jq[w * self.cpw : (w + 1) * self.cpw] = self._start_row
            jqd[w * self.dpw : (w + 1) * self.dpw] = 0.0
            jq[w * self.cpw + self.arm] += self.rng.normal(0.0, 0.002, 6)
        self._write_state(jq, jqd)
        self.t_ref[worlds] = self.t_start
        self.touched[worlds] = False
        self.approach[worlds] = 0.0
        self.best_door[worlds] = 0.0
        self.phi[worlds] = 0.0
        self.points[worlds] = 0.0
        self.offset[worlds] = 0.0
        self.dq_prev[worlds] = 0.0
        self.dq_next[worlds] = 0.0
        self.last_action[worlds] = 0.0
        self.steps[worlds] = 0
        self.u_peak[worlds] = 0.0
        self.arm_peak[worlds] = 0.0
        self.self_peak[worlds] = 0.0
        self.case_peak[worlds] = 0.0
        self.qd_peak[worlds] = 0.0
        self.jerk_sum[worlds] = 0.0
        self.nongrip_hit[worlds] = False
        self._reset_tracking(worlds)
        self.peak_f[worlds] = 0.0
        self.peak_t[worlds] = 0.0
        self.f_sum[worlds] = 0.0
        self.door_deg[worlds] = 0.0
        self.door_prev[worlds] = 0.0
        self.collected[worlds] = 0.0
        self.wrench[worlds] = 0.0
        self.u_period[worlds] = 0.0
        q_ref, g_ref = self.demo.at(self.t_ref[worlds])
        self._write_arm_targets(q_ref, g_ref, worlds)

    # ------------------------------------------------------------ the step
    def _control_step(self, frac: float, pace: np.ndarray) -> None:
        self.t_ref = np.minimum(self.t_ref + pace * CTRL_DT, T_END)
        q_ref, g_ref = self.demo.at(self.t_ref)
        dq = self.dq_prev + frac * (self.dq_next - self.dq_prev)
        self._write_arm_targets(q_ref + dq, g_ref)
        self.sim.step_teleop()
        self._sense()

    def _sense(self) -> None:
        """Nothing: the ``axia80-probe`` stage reads the contacts after every substep (:meth:`_probe`)."""

    def _kick_stage(self, state, dt) -> None:
        del dt
        wp.launch(_kick, dim=self.n, device=self.device, inputs=[state.body_f, self._kick_t, self.door_body, self.bpw])

    def _push_stage(self, state, dt) -> None:
        del dt
        wp.launch(_push, dim=self.n, device=self.device, inputs=[state.body_f, self._push_f, self.flange, self.bpw])

    def _probe(self, state, dt) -> None:
        """A substep's contacts into the Axia80's reading, the arm's press on the printer, and the period's
        peaks, on the device (a ``post_solve`` stage: captured with the substeps)."""
        data = self.solver.mjw_data
        with wp.ScopedDevice(self.device):
            self._mjw.contact_force(self.solver.mjw_model, data, self._ids, True, self._cforce)
        body_q = state.body_q
        wp.launch(
            _tool_wrench,
            dim=len(self._ids),
            device=self.device,
            inputs=[
                data.nacon,
                data.contact.geom,
                data.contact.worldid,
                data.contact.pos,
                self._cforce,
                self._is_tool,
                self._is_handle,
                self._is_arm,
                self._is_printer,
                body_q,
                self.flange,
                self.bpw,
                self.sensor_offset,
                self._f_w,
                self._t_w,
                self._touch,
                self._arm_w,
                self._is_robot,
                self._self_w,
                self._is_case,
                self._case_w,
                self._is_grip,
                self._is_knob,
                self.door_body,
                self._edge_y,
                self._mid_x,
                self._grip_door,
                self._parts,
                self._is_door,
                self._door_w,
                self._is_hand,
                self._hand_w,
                self._is_table,
                self._on_table,
            ],
        )
        wp.launch(
            _contact_track,
            dim=self.n,
            device=self.device,
            inputs=[
                self._grip_door,
                state.joint_q,
                self.door,
                self.cpw,
                self._ct_on,
                self._ct_off,
                self._ct_ever,
                self._regained,
            ],
        )
        wp.launch(
            _joint_speed,
            dim=self.n,
            device=self.device,
            inputs=[state.joint_qd, self._arm_dofs, self.dpw, self._qd_max],
        )
        if self.close:
            wp.launch(
                _door_closing,
                dim=self.n,
                device=self.device,
                inputs=[
                    state.joint_q,
                    state.joint_qd,
                    self.door,
                    self.door_dof,
                    self.cpw,
                    self.dpw,
                    math.radians(self.closed_deg),
                    self._slam_crossed,
                    self._slam_speed,
                    self._door_close_peak,
                ],
            )
        wp.launch(
            _accumulate,
            dim=self.n,
            device=self.device,
            inputs=[
                self._f_w,
                self._t_w,
                body_q,
                self.flange,
                self.bpw,
                self._last,
                self._f_max,
                self._t_max,
                self._f_sum,
                self._arm_w,
                self._arm_max,
                self._self_w,
                self._self_max,
                self._case_w,
                self._case_max,
                self._w_off,
                self._fn_max,
                self._tn_max,
                self.tool_mass,
                wp.vec3(*TOOL_COM),
                self.sensor_offset,
                dt,
                self._com_hist,
                self._com_n,
                self._door_w,
                self._door_max,
                self._hand_w,
                self._hand_max,
            ],
        )

    def step(self, actions: np.ndarray):
        a = np.clip(np.asarray(actions, dtype=np.float64), -1.0, 1.0)
        self.offset = np.clip(self.offset + a[:, :4] * OFFSET_STEP, -OFFSET_MAX, OFFSET_MAX)
        if self.pace_fixed is not None:
            pace = np.full(self.n, float(self.pace_fixed))
        else:
            pace = PACE[0] + (a[:, 4] + 1.0) / 2.0 * (PACE[1] - PACE[0])
        t_mid = np.minimum(self.t_ref + pace * CTRL_DT * DECIMATION, T_END)
        q_mid, _ = self.demo.at(t_mid)
        self.dq_prev = self.dq_next
        self.dq_next = ik_offset(q_mid, self.offset) - q_mid
        self._f_max.zero_()
        self._t_max.zero_()
        self._f_sum.zero_()
        self._arm_max.zero_()
        self._self_max.zero_()
        self._case_max.zero_()
        self._door_max.zero_()
        self._hand_max.zero_()
        self._zero_real()
        self._qd_max.zero_()
        self._zero_door_closing()
        self._regained.zero_()
        self._parts.zero_()
        self._touch.zero_()
        for k in range(DECIMATION):
            self._control_step((k + 1) / DECIMATION, pace)
        self.steps += 1
        self.last_action = a
        return self._after_step()

    def _read(self) -> None:
        with reading():
            self.joint_q = self.pipeline.state_0.joint_q.numpy().reshape(self.n, self.cpw).astype(np.float64)
            self.joint_qd = self.pipeline.state_0.joint_qd.numpy().reshape(self.n, self.dpw).astype(np.float64)
            self.wrench = self._last.numpy().astype(np.float64)
            fm, tm, fs = self._f_max.numpy(), self._t_max.numpy(), self._f_sum.numpy()
            self.arm_period = self._arm_max.numpy().astype(np.float64)
            self.self_period = self._self_max.numpy().astype(np.float64)
            self.case_period = self._case_max.numpy().astype(np.float64)
            self.door_period = self._door_max.numpy().astype(np.float64)
            self.hand_period = self._hand_max.numpy().astype(np.float64)
            self.qd_period = self._qd_max.numpy().astype(np.float64)
            if self.close:
                self.shut_dps = np.degrees(
                    np.stack([self._slam_speed.numpy(), self._door_close_peak.numpy()], 1)
                ).astype(np.float64)
            self.contact_losses += self._regained.numpy()
            self.parts |= self._parts.numpy().astype(bool)
            self.touched |= self._touch.numpy().astype(bool)
        self.u_period = np.stack([fm / F_LIMIT, tm / TAU_LIMIT], 1)
        self.u_peak = np.maximum(self.u_peak, self.u_period.max(1))
        fn, tn = self._fn_max.numpy().astype(np.float64), self._tn_max.numpy().astype(np.float64)
        self.un_period = np.stack([fn / F_LIMIT, tn / TAU_LIMIT], 1)
        self.real_f_peak = np.maximum(self.real_f_peak, fn)
        self.real_t_peak = np.maximum(self.real_t_peak, tn)
        self.peak_f = np.maximum(self.peak_f, fm)
        self.peak_t = np.maximum(self.peak_t, tm)
        self.arm_peak = np.maximum(self.arm_peak, self.arm_period)
        self.self_peak = np.maximum(self.self_peak, self.self_period)
        self.case_peak = np.maximum(self.case_peak, self.case_period)
        self.hand_peak = np.maximum(self.hand_peak, self.hand_period)
        self.qd_peak = np.maximum(self.qd_peak, self.qd_period)
        self.jerk_sum += self.jerk_period
        self.f_sum += fs
        self.door_prev = self.door_deg
        self.door_deg = np.degrees(self.joint_q[:, self.door])
        gained = np.maximum(self.door_deg - self.door_prev, 0.0)
        shut = self.joint_q[:, self.drivers[0]] / self.grip_closed > 0.5
        self.deg_moved += gained
        self.deg_shut += np.where(shut, gained, 0.0)
        if self.table_clear > 0:
            self.tool_low = self._read_tool_low()
            self.tool_low_min = np.minimum(self.tool_low_min, self.tool_low)

    def door_to_base(self, local: np.ndarray, door_rad: np.ndarray, worlds: np.ndarray) -> np.ndarray:
        """Points ``[k, 3]`` on the door (printer frame, door shut), the door at ``door_rad``, in ``base`` [m]."""
        hx, hy = printer_door.HINGE
        c, s = np.cos(-door_rad), np.sin(-door_rad)  # opening turns about -z
        rx, ry = local[:, 0] - hx, local[:, 1] - hy
        pl = np.stack([hx + c * rx - s * ry, hy + s * rx + c * ry, local[:, 2]], 1)
        origin, yaw = printer_door.placement()
        cy, sy = math.cos(yaw), math.sin(yaw)
        nominal = origin + np.stack([cy * pl[:, 0] - sy * pl[:, 1], sy * pl[:, 0] + cy * pl[:, 1], pl[:, 2]], 1)
        return self.place_map(nominal, worlds)

    def approach_distance(self, p: np.ndarray, worlds: np.ndarray) -> np.ndarray:
        """The TCP's distance [m] to what the approach is measured to: the door's free edge (``neutral``),
        its whole height at the door's angle now, or the handle."""
        if not self.neutral:
            return np.linalg.norm(p - self.handle_pos[worlds], axis=1)
        k = len(worlds)
        x = printer_door.GLASS_X0 + printer_door.GLASS[0]
        y = printer_door.GLASS_Y1
        z0, z1 = printer_door.GLASS_Z0, printer_door.GLASS_Z0 + printer_door.GLASS[2]
        rad = np.radians(self.door_deg[worlds])
        a = self.door_to_base(np.tile([x, y, z0], (k, 1)), rad, worlds)
        b = self.door_to_base(np.tile([x, y, z1], (k, 1)), rad, worlds)
        ab = b - a
        t = np.clip(np.einsum("ki,ki->k", p - a, ab) / np.einsum("ki,ki->k", ab, ab), 0.0, 1.0)
        return np.linalg.norm(p - (a + t[:, None] * ab), axis=1)

    def front_s(self, q: np.ndarray, worlds: np.ndarray) -> np.ndarray:
        """The fingertip's coordinate [m] along each world's printer's front normal (out of its front face, toward the
        robot), from its origin, in the world's placed printer frame: ``q [k, 6]`` joints, :data:`RELEASE_TIP` out."""
        F = fk_frames(q)[-1]
        tip = F[:, :3, 3] + F[:, :3, 2] * RELEASE_TIP
        _, yaw = printer_door.placement()
        a = yaw + self.place[worlds, 2]
        d = tip - self.place_origin(worlds)
        return np.cos(a) * d[:, 0] + np.sin(a) * d[:, 1]

    def clear_criteria(
        self, q: np.ndarray, closure: np.ndarray, door_deg: np.ndarray, worlds: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """``release``: whether the gripper is open, the door still at :data:`RELEASE_DEG` or more, and the fingertip
        :data:`RELEASE_CLEAR` in front of the open door's outermost point along the front normal (height and sideways do
        not count); and the fingertip's coordinate and that threshold [m]. The door's outermost point is the hinge's
        plus its span from the hinge times sin of its angle, clipped to its stop."""
        s = self.front_s(q, worlds)
        reach = printer_door.HINGE[0] + printer_door.DOOR_SPAN * np.sin(
            np.radians(np.clip(door_deg, 0.0, RELEASE_STOP_DEG))
        )
        s_clear = reach + RELEASE_CLEAR
        return (closure < RELEASE_OPEN) & (door_deg >= RELEASE_DEG) & (s >= s_clear), s, s_clear

    def _look_aim(self) -> np.ndarray:
        """``look_points``: how squarely the wrist camera faces the handle, 0 to 1. The free fleet has the camera."""
        raise NotImplementedError("look_points needs the free fleet's wrist camera")

    def _close_phase(self, failed: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """``close``: the second phase's state for this step -- the door shut (at or under :data:`SHUT_DEG`) starts it, and it ends
        at the clear step (shut, the fingertip :data:`CLOSE_CLEAR` out along the front normal), or when it runs out of time
        (:data:`CLOSE_MAX`). Returns which worlds cleared and the seconds since the door first shut."""
        shut = self.door_deg <= self.closed_deg
        s = self.front_s(self.joint_q[:, self.arm], np.arange(self.n))
        self.clear = shut & (s >= CLOSE_CLEAR)
        new = shut & ~failed & ~self.opened
        self.t_open = np.where(new, self.steps, self.t_open)
        self.s_open = np.where(new, s, self.s_open)
        self.slam_dps = np.where(new, self.shut_dps[:, 0], self.slam_dps)
        self.slam_peak_dps = np.where(new, self.shut_dps[:, 1], self.slam_peak_dps)
        self.reopened |= self.opened & ~shut
        self.opened |= new
        frac = np.where(
            s >= CLOSE_CLEAR, 1.0, np.clip((s - self.s_open) / np.maximum(CLOSE_CLEAR - self.s_open, 1e-6), 0.0, 1.0)
        )
        self.retreat = np.where(self.opened, np.maximum(self.retreat, frac), 0.0)
        t_rel = (self.steps - self.t_open) * CTRL_DT * DECIMATION
        cleared = self.opened & self.clear & ~failed
        if self.confirm_sightings > 0:
            cleared &= self.confirm_n >= self.confirm_sightings
        self.release_s = np.where(cleared, t_rel, np.nan)
        self.release_late = self.opened & ~cleared & ~failed & (t_rel >= CLOSE_MAX)
        return cleared, t_rel

    def _staged(self, finite: np.ndarray):
        """The staged reward's points this step, and which worlds failed and succeeded."""
        p, _ = tcp_pose(self.joint_q[:, self.arm])
        failed = (
            (self.u_peak >= HARD_STOP)
            | (self.arm_peak > self.arm_limit)
            | (self.self_peak > SELF_LIMIT)
            | (self.case_peak > CASE_LIMIT)
            | ~finite
        )
        was_open = self.opened.copy()
        t_rel = np.zeros(self.n)
        released = None
        if self.release:
            # The door's opening starts the release; it ends at the clear step, or when it runs out of time.
            q = self.joint_q[:, self.arm]
            closure = self.joint_q[:, self.drivers[0]] / self.grip_closed
            self.clear, s, s_clear = self.clear_criteria(q, closure, self.door_deg, np.arange(self.n))
            new = (self.door_deg >= SUCCESS_DEG) & ~failed & ~self.opened
            self.t_open = np.where(new, self.steps, self.t_open)
            self.s_open = np.where(new, s, self.s_open)
            self.opened |= new
            frac = np.clip((s - self.s_open) / np.maximum(s_clear - self.s_open, 1e-6), 0.0, 1.0)
            self.retreat = np.where(self.opened, np.maximum(self.retreat, frac), 0.0)
            t_rel = (self.steps - self.t_open) * CTRL_DT * DECIMATION
            released = self.opened & self.clear & ~failed
            self.release_s = np.where(released, t_rel, np.nan)
            self.release_late = self.opened & ~released & ~failed & (t_rel >= RELEASE_MAX)
        if self.close:
            released, t_rel = self._close_phase(failed)
        d = self.approach_distance(p, np.arange(self.n))
        d0 = self.d_start if self.close else self.d0
        gained = np.clip((d0 - d) / (d0 - NEAR), 0.0, 1.0) * STAGE_APPROACH
        self.approach = np.where(self.touched, STAGE_APPROACH, np.maximum(self.approach, gained))
        if self.close:  # the least angle so far; the door's closing is what is paid
            seat_dps = np.clip(self.best_door - self.door_deg, 0.0, None) / (CTRL_DT * DECIMATION)
            self.best_door = np.minimum(self.best_door, self.door_deg)
            shut_by = np.clip((self.door0 - self.best_door) / np.maximum(self.door0 - self.closed_deg, 1e-6), 0.0, 1.0)
            phi = self.approach + STAGE_TOUCH * self.touched + STAGE_SHUT * shut_by
        else:
            self.best_door = np.maximum(self.best_door, self.door_deg)
            phi = (
                self.approach
                + STAGE_TOUCH * self.touched
                + STAGE_OPEN * np.clip(self.best_door / SUCCESS_DEG, 0.0, 1.0)
            )
        if self.release or self.close:
            phi = phi + STAGE_RETREAT * self.retreat
        if self.shut_points > 0:
            phi = phi + self.shut_points * self.opened
        if self.look_points > 0:
            self.look_best = np.where(self.opened, np.maximum(self.look_best, self._look_aim() * self.clear), 0.0)
            phi = phi + self.look_points * self.look_best
        gain = np.maximum(phi - self.phi, 0.0)
        self.phi = np.maximum(phi, self.phi)
        # This period's peak load, torque counted in newtons, the arm's press on the printer and on itself.
        load = np.maximum.reduce([F_LIMIT * self.u_period.max(1), self.arm_period, self.self_period, self.case_period])
        rb = self.reward_blend
        speed_now = 1.0 - rb * (1.0 - speed_factor(self.qd_period)) if self.speed_reward else 1.0
        points = gain * force_factor(load) * speed_now
        success = released if (self.release or self.close) else (self.door_deg >= SUCCESS_DEG) & ~failed
        # the light press on the shut door, this step (paid below); with press_points it does not cost the finish
        light_on = (
            self.close
            & self.opened
            & (self.door_period <= self.press_free_n)
            & (self.un_period[:, 1] * TAU_LIMIT < PRESS_TAU)
        )
        light = light_on & (self.door_period >= self.press_pay_n[0]) & (self.door_period <= self.press_pay_n[1])
        self.finish_u_peak = np.maximum(self.finish_u_peak, np.where(light_on, 0.0, self.u_period.max(1)))
        u_finish = self.finish_u_peak if self.press_points > 0 else self.u_peak
        worst = np.maximum.reduce([F_LIMIT * u_finish, self.arm_peak, self.self_peak, self.case_peak])
        speed_all = 1.0 - rb * (1.0 - speed_factor(self.qd_peak)) if self.speed_reward else 1.0
        late = np.maximum(1.0 - self.release_decay * np.maximum(t_rel - RELEASE_GRACE, 0.0), RELEASE_FLOOR)
        finish = STAGE_FINISH * force_factor(worst) * speed_all * late
        if self.close:  # a door that arrives shut at speed keeps a share of the finish
            finish = finish * np.minimum(1.0, SLAM_OK_DPS / np.maximum(np.nan_to_num(self.slam_dps), 1e-9))
        points = points + np.where(success, finish, 0.0)
        if self.jerk_penalty:
            points = points - rb * JERK_POINTS * self.jerk_period
        if self.step_points > 0:
            points = points - self.step_points
        if self.release or self.close:  # after the door has opened (shut), what the tool presses on it
            per_10n = CLOSE_DOOR_POINTS if self.close else DOOR_POINTS
            charged = self.opened if self.close else was_open  # closing: the shut step's own press counts too
            free = self.press_free_n
            pen = np.where(charged, per_10n * np.clip(self.door_period - free, 0.0, DOOR_CAP_N - free) / 10.0, 0.0)
            points = points - pen
            self.door_push_sum += pen
            self.door_push_peak = np.maximum(self.door_push_peak, np.where(charged, self.door_period, 0.0))
        if self.close:  # a light press on the shut door: a share of the points a step, until they are paid
            pay = light & (self.press_steps < PRESS_HOLD_STEPS)
            self.press_steps = self.press_steps + light
            self.pressed = self.press_steps >= PRESS_HOLD_STEPS
            if self.press_points > 0:
                points = points + (self.press_points / PRESS_HOLD_STEPS) * pay
        if self.close:  # the last degrees before the shut, taken at speed
            seat = ~was_open & (self.door_deg <= SEAT_DEG)
            points = points - np.where(seat, SEAT_POINTS * np.clip(seat_dps - SEAT_OK_DPS, 0.0, None), 0.0)
        if self.joint_penalty:
            # Near a singularity, or past +-180 degrees: a small cost a step, whatever the door does.
            q = self.joint_q[:, self.arm]
            qd = np.degrees(q)

            def near(deg):  # to 0 or 180
                return np.minimum(np.abs(deg) % 180.0, 180.0 - np.abs(deg) % 180.0)

            w_wrist, w_elbow = near(qd[:, 4]), near(qd[:, 2])
            wc = fk_frames(q)[4][:, :3, 3]
            w_sh = np.hypot(wc[:, 0], wc[:, 1])
            sing = (
                np.clip(1.0 - w_wrist / SING_WRIST_DEG, 0.0, 1.0)
                + np.clip(1.0 - w_elbow / SING_ELBOW_DEG, 0.0, 1.0)
                + np.clip(1.0 - w_sh / SING_SHOULDER_M, 0.0, 1.0)
            )
            over = np.maximum(np.abs(qd) - JOINT_FREE_DEG, 0.0)
            cost = SING_POINTS * sing + JOINT_POINTS * np.clip(over / JOINT_OVER_DEG, 0.0, 1.0).sum(1)
            points = points - self.sing_blend * self.sing_scale * cost
            self.sing_sum += cost
            self.wrist_sing_min = np.minimum(self.wrist_sing_min, w_wrist)
            self.joint_over_max = np.maximum(self.joint_over_max, over.max(1))
        if self.nongrip_half:
            first = (np.maximum(self.arm_peak, self.hand_peak) > NONGRIP_TOUCH_N) & ~self.nongrip_hit
            points = np.where(self.nongrip_hit | first, points * NONGRIP_FACTOR, points)
            points = points - np.where(first, (1.0 - NONGRIP_FACTOR) * self.points, 0.0)
            self.nongrip_hit |= first
        if self.over_penalty:
            over = np.maximum(self.un_period - 1.0, 0.0).sum(1)
            points = points - self.over_scale * OVER_POINTS * over
            self.over_sum += OVER_POINTS * over
        if self.over_half:
            self.over_hit |= (self.un_period >= 1.0).any(1)
            points = np.where(self.over_hit & (points > 0.0), points * self.over_keep, points)
        if self.table_clear > 0:
            cost = self.table_clear * np.clip((TABLE_CLEAR_M - self.tool_low) / TABLE_CLEAR_M, 0.0, 1.0)
            points = points - cost
            self.table_clear_sum += np.where(finite, cost, 0.0)
            self.table_clear_steps += (cost > 0.0) & finite
        if self.case_half:
            braced = self.case_peak > CASE_LIMIT  # this step's failure: the episode ends here
            points = points - np.where(braced, (1.0 - NONGRIP_FACTOR) * (self.points + points), 0.0)
        if self.self_half:
            pressed = self.self_peak > SELF_LIMIT  # this step's failure: the episode ends here
            points = points - np.where(pressed, (1.0 - NONGRIP_FACTOR) * (self.points + points), 0.0)
        if self.release or self.close:
            # A failure once the door has opened (shut) keeps half the episode's points, so ending it early never pays
            # (the case and self presses have halved already).
            halved = ((self.case_peak > CASE_LIMIT) & self.case_half) | ((self.self_peak > SELF_LIMIT) & self.self_half)
            late_fail = failed & self.opened & ~halved
            points = points - np.where(late_fail, (1.0 - NONGRIP_FACTOR) * (self.points + points), 0.0)
        points = np.where(finite, points, 0.0)
        self.points += points
        return points * POINTS_TO_REWARD, failed, success

    def _after_step(self):
        self._read()
        finite = np.isfinite(self.joint_q).all(1) & np.isfinite(self.wrench).all(1)
        if self.reward_mode == "staged":
            return self._finish_step(*self._staged(finite), finite)
        failed = (
            (self.u_peak >= self.limit_scale)
            | (self.arm_peak > ARM_LIMIT * self.limit_scale)
            | (self.self_peak > SELF_LIMIT * self.limit_scale)
            | ~finite
        )
        success = (self.door_deg >= SUCCESS_DEG) & ~failed
        reward = SHAPING * (self.door_deg - self.door_prev) / SUCCESS_DEG
        reward = np.where(finite, reward, 0.0)
        # The bonus is always against the true limits: 0 at or past them, 1 at no load.
        reward = reward + np.where(success, SUCCESS_REWARD * (1.0 + np.clip(1.0 - self.u_peak, 0.0, 1.0)), 0.0)
        self.collected += reward
        reward = np.where(failed, -(self.collected - reward), reward)  # the return of a failure is 0
        return self._finish_step(reward, failed, success, finite)

    def _finish_step(self, reward, failed, success, finite):
        if self.reward_mode == "staged":
            self.collected += reward
        timeout = (self.steps >= MAX_POLICY_STEPS) | self._hold_done()
        if self.release or self.close:
            timeout = (
                timeout & ~self.opened
            )  # once opened (shut), the second phase's own cap ends the episode, not this one
        done = failed | success | self.release_late
        truncated = timeout & ~done
        obs, critic = self._observe()
        info = {
            "success": success,
            "true_success": success
            & (self.u_peak < 1.0)
            & (self.arm_peak <= ARM_LIMIT)
            & (self.self_peak <= SELF_LIMIT)
            & (self.case_peak <= CASE_LIMIT),
            "failed": failed,
            "peak_arm_n": self.arm_peak.copy(),
            "peak_self_n": self.self_peak.copy(),
            "peak_case_n": self.case_peak.copy(),
            "peak_joint_dps": np.degrees(self.qd_peak),
            "nongrip_touch": np.maximum(self.arm_peak, self.hand_peak) > NONGRIP_TOUCH_N,
            "hand_touch": self.hand_peak > NONGRIP_TOUCH_N,
            "peak_hand_n": self.hand_peak.copy(),
            "opened": self.opened.copy(),
            "released": success & self.release,
            "release_s": self.release_s.copy(),
            "closed": self.opened & self.close,
            "cleared": success & self.close,
            "reopened": self.reopened.copy(),
            "slam_dps": self.slam_dps.copy(),
            "slam_peak_dps": self.slam_peak_dps.copy(),
            "close_start": getattr(self, "start_kind", np.zeros(self.n, dtype=int)) == 4,
            "after_start": getattr(self, "start_kind", np.zeros(self.n, dtype=int)) == 5,
            "release_timeout": self.release_late.copy(),
            "confirm_n": self.confirm_n.copy(),
            "look_best": self.look_best.copy(),
            "pressed": self.pressed.copy(),
            "door_push_n": self.door_push_peak.copy(),
            "door_push_points": self.door_push_sum.copy(),
            "release_start": getattr(self, "start_kind", np.zeros(self.n, dtype=int)) == 3,
            "kicks": getattr(self, "kicks", np.zeros(self.n, dtype=int)).copy(),
            "contact_losses": self.contact_losses.copy(),
            "parts": self.parts.copy(),
            "sing_points": self.sing_sum.copy(),
            "wrist_sing_min_deg": self.wrist_sing_min.copy(),
            **{
                f"cam_{name}_share": getattr(self, f"seen_{name}" if name != "any" else "looks", np.zeros(self.n))
                / np.maximum(self.steps, 1)
                for name in ("wrist", "base", "any")
            },
            "joint_over_deg": self.joint_over_max.copy(),
            "real_f_peak": self.real_f_peak.copy(),
            "real_t_peak": self.real_t_peak.copy(),
            "real_over": (self.real_f_peak >= F_LIMIT) | (self.real_t_peak >= TAU_LIMIT),
            "real_true_success": success
            & (self.real_f_peak < F_LIMIT)
            & (self.real_t_peak < TAU_LIMIT)
            & (self.arm_peak <= ARM_LIMIT)
            & (self.self_peak <= SELF_LIMIT)
            & (self.case_peak <= CASE_LIMIT),
            "over_points": self.over_sum.copy(),
            "over_hit": self.over_hit.copy(),
            "shut_share": np.where(self.deg_moved > 10.0, self.deg_shut / np.maximum(self.deg_moved, 1e-9), np.nan),
            "jerk_points": JERK_POINTS * self.jerk_sum,
            "points": self.points.copy(),
            "touched": self.touched.copy(),
            "diverged": ~finite,
            "truncated": truncated,
            "door_deg": self.door_deg.copy(),
            "u_peak": self.u_peak.copy(),
            "steps": self.steps.copy(),
            "peak_force_n": self.peak_f.copy(),
            "peak_torque_nm": self.peak_t.copy(),
            "best_door_deg": getattr(self, "best_door", self.door_deg).copy(),
            "f_mean": self.f_sum / np.maximum(self.steps * DECIMATION * self.substeps, 1),
            "final_obs": obs.copy(),
            "final_critic": critic.copy(),
            **(
                {
                    "table_clear_points": self.table_clear_sum.copy(),
                    "table_clear_steps": self.table_clear_steps.copy(),
                    "tool_low_min": self.tool_low_min.copy(),
                }
                if self.table_clear > 0
                else {}
            ),
        }
        info.update(self._episode_info())
        ended = np.flatnonzero(done | truncated)
        if len(ended):
            self._reset_worlds(ended)
            self._read_reset(ended)
            obs, critic = self._observe()
        return obs, critic, reward, done, truncated, info

    def _episode_info(self) -> dict:
        """Extra per-episode entries for ``info`` (read before the ended worlds reset); none here."""
        return {}

    def _hold_done(self) -> np.ndarray:
        """At the demo's end the world gets 2 s more to finish before it times out."""
        if not hasattr(self, "_at_end"):
            self._at_end = np.zeros(self.n, dtype=int)
        self._at_end = np.where(self.t_ref >= T_END, self._at_end + 1, 0)
        return self._at_end >= int(2.0 / (CTRL_DT * DECIMATION))

    def _read_reset(self, worlds: np.ndarray) -> None:
        with reading():
            jq = self.pipeline.state_0.joint_q.numpy().reshape(self.n, self.cpw).astype(np.float64)
        self.joint_q[worlds] = jq[worlds]
        self.joint_qd[worlds] = 0.0
        self.wrench[worlds] = 0.0
        if hasattr(self, "_at_end"):
            self._at_end[worlds] = 0

    def reset(self):
        self._reset_worlds(np.arange(self.n))
        self.sim.step_teleop()
        self._read()
        self.u_peak[:] = 0.0
        self.peak_f[:] = 0.0
        self.peak_t[:] = 0.0
        self.f_sum[:] = 0.0
        self.door_prev[:] = 0.0
        return self._observe()

    def _observe(self) -> tuple[np.ndarray, np.ndarray]:
        q = self.joint_q[:, self.arm]
        q_ref, g_ref = self.demo.at(self.t_ref)
        p, _ = tcp_pose(q)
        handle = self.handle_pos
        w = self.wrench + self.rng.normal(0.0, 1.0, self.wrench.shape) * np.r_[[F_NOISE] * 3, [TAU_NOISE] * 3]
        obs = np.concatenate(
            [
                q,
                (q - q_ref) * 10.0,
                (p - handle) * 5.0,
                self.offset / OFFSET_MAX,
                w[:, :3] / 20.0,
                w[:, 3:] / 2.0,
                self.u_period,
                self.u_peak[:, None],
                ((self.t_ref - self.t_start) / (T_END - self.t_start))[:, None],
                g_ref[:, None],
                self.last_action,
            ],
            1,
        ).astype(np.float32)
        door_rate = self.joint_qd[:, self.door_dof] if self.joint_qd.shape[1] > self.door_dof else np.zeros(self.n)
        critic = np.concatenate(
            [
                obs,
                (self.door_deg / SUCCESS_DEG)[:, None],
                door_rate[:, None],
                (self.collected / 10.0)[:, None],
                self.touched[:, None],
            ],
            1,
        ).astype(np.float32)
        return self._cap_actor_upeak(obs), critic

    def _cap_actor_upeak(self, obs: np.ndarray) -> np.ndarray:
        """``obs`` with the ``u_peak`` column at most :attr:`upeak_cap`; call it after the critic's input is built from ``obs``."""
        if self.upeak_cap > 0:
            col = self.UPEAK_COL
            if not np.array_equal(obs[:, col], self.u_peak.astype(np.float32)):
                raise RuntimeError(f"observation column {col} is not u_peak")
            np.minimum(obs[:, col], np.float32(self.upeak_cap), out=obs[:, col])
        return obs
