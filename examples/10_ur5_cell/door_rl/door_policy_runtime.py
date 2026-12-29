# SPDX-License-Identifier: Apache-2.0
"""The printer-door policies, sim-free: a checkpoint, its 69 or 75 inputs, its action chain, its end, for the real cell.

numpy and torch only: nothing here imports the simulator, so a robot-side backend (ur5-VLA) imports this
file as it is. It is cut out of the training code -- ``door_env.py`` (the UR5's kinematics),
``door_env_free.py`` (the observation and the action chain), ``train_door.py`` (the network),
``printer_door.py`` (the printer's geometry) -- and ``test_runtime_parity.py`` holds it to them on
simulated rollouts. ``DEPLOY.md`` says what each input is and where it comes from on the cell.

Frames: the UR base (metres, radians) for everything; the flange is DH frame 6 (``tool0``); the TCP is
0.215 m along its z. The wrench is the contact wrench on the tool, in the flange's axes, its moment about
the Axia80's tool-side face (53.4 mm along the flange's z).

The pipeline is :class:`Runner`, one per policy; ``door_backend.py`` (the ur5-VLA policy backend) wraps it with the
cell's I/O (images to rays, observations to :class:`Sensors`, ``PolicyDone``, the clearance guard). The classes below it
(:class:`Policy`, :class:`Observer`, :class:`Chain`, :class:`ToolWeight`, :class:`PrinterPose`) are its building blocks::

    runner = Runner(ckpt_path, config_dict, PrinterPose.from_measured(x, y, yaw), ToolWeight(q_tare))
    runner.reset(q, closure)                                                        # at each episode's start
    v = runner.look(ray_origin, ray_direction, t_capture, camera_z_axis, "wrist")   # per camera blob; v.accepted
    out = runner.step(Sensors(q, closure, ft, ft_min, ft_max, t))                    # every 0.1 s
    if out.why: stop (the policy's own end, a reason string)  else: send out.q_targets, out.gripper

ur5-VLA supplies the numbers and applies the hard safety limits; this module owns what the policy expects, when its
episode is over and whether a sighting is believable. ``DEPLOY.md`` has the config and the finish rules.

The printer anywhere around the base: the policy was trained with the printer near one azimuth, and the UR5,
gravity, the tool and the wrist camera are unchanged by a turn about the base's z, so a printer at another
azimuth is the nominal one with the whole world turned. Give both the same :class:`AzimuthFrame`::

    frame = AzimuthFrame.from_printer(printer)  # theta = the printer origin's azimuth less the nominal one
    obs, chain = Observer(printer, frame), Chain(frame=frame)

The observer then gives the policy the inputs of the nominal world (vectors turned by -theta, the pan joint and
the printer's turn less theta), and the chain turns the policy's hand velocity by +theta and holds the target in
the nominal world's workspace. ``theta = 0`` (the default) is the identity.
"""

from __future__ import annotations

import collections
import copy
import hashlib
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np

# ---------------------------------------------------------------- the training's constants (door_env*.py)

DH_D = np.array([0.089159, 0.0, 0.0, 0.10915, 0.09465, 0.0823])
DH_A = np.array([0.0, -0.425, -0.39225, 0.0, 0.0, 0.0])
DH_ALPHA = np.array([np.pi / 2, 0.0, 0.0, np.pi / 2, -np.pi / 2, 0.0])
TCP = 0.215
"""The TCP along the flange's z [m]: the 2F-85's fingertips."""
F_LIMIT, TAU_LIMIT = 100.0, 5.0
"""The Axia80's limits [N], [N m], per axis: the load peaks are fractions of them."""
SUCCESS_DEG = 90.0
RELEASE_CLEAR, RELEASE_TIP, RELEASE_OPEN = 0.10, 0.25, 0.1
RELEASE_DEG, RELEASE_STOP_DEG = 85.0, 100.0
RELEASE_MAX = 15.0
"""Seconds after the door first opens that the hand has to clear in (``door_env.RELEASE_MAX``)."""


POLICY_DT = 0.1
V_MAX = 0.25
W_MAX = math.radians(60.0)
LEAD_MAX = 0.03
ROT_LEAD_MAX = math.radians(10.0)
WORKSPACE = (np.array([-0.2, -0.75, -0.005]), np.array([1.0, 0.5, 0.9]))
RING_RADIUS = (0.2, 1.05)
"""The annulus ``door_env_free.RING_RADIUS`` holds a new checkpoint's TCP target to; a checkpoint's own (its settings') wins."""
RING_YAW = math.radians(30.0)
"""A ring-trained checkpoint's printer turned up to this much more about itself [rad] (``door_env_free.RING_YAW``)."""
"""A checkpoint trained with the printer anywhere around the base (``ring_scale`` or ``start_spread`` above 0) had its TCP target
held to this annulus [m] about the base's axis, and to :data:`WORKSPACE`'s z, in place of the box (``door_env_free``)."""
Q_STEP_MAX = 0.25
MAX_STEPS = 550
EPISODE_S = MAX_STEPS * POLICY_DT
"""The opener's episode: 55 s with the door not yet open (``door_env_free.MAX_STEPS``); an opened door has
:data:`RELEASE_MAX` instead."""
PLACE_YAW_RANGE = math.radians(6.0)
"""The printer's turn is told divided by this (the training's PLACE_RANGE[2])."""
AGE_MAX = 3.0
PROX_REACH = 0.25
OBS_DIM, ACT_DIM = 69, 7
ABS_OBS_DIM = 75
"""The closers' inputs (``--abs-obs``, ``door_env_free.ABS_OBS``): the 69's sensed values as absolute quantities in base, with the
joint speeds, the hand's and the target's poses, the door glass's middle and five points on the arm (:meth:`Observer.build`)."""

# The real cell's limits on what is streamed (the training's arm model held joints to 180 deg/s and
# 15 rad/s^2; ur5-VLA refuses more than 0.02 rad per 8 ms tick, 143 deg/s, sampled at the actual tick time:
# 120 deg/s is 0.0168 rad a tick and survives ticks up to 9.5 ms). The policy's joints peak at 57-87 deg/s.
JOINT_V_MAX = math.radians(120.0)
JOINT_A_MAX = 15.0
REANCHOR_RAD = 0.3
"""A target this far from the measured joints on any joint is started again from them: after a hold the arm
has stopped where it was, and a chunk starting at the old target would jump it. (Moving, the real arm
trails its target by about 0.1 s: up to about 0.24 rad at 140 deg/s.) Better still, start it again on the
backend's own word that the arm was held (``Chain.reset``)."""

# ---------------------------------------------------------------- the printer (printer_door.py)

NOMINAL_ORIGIN = np.array([0.9179, -0.1958, -0.0173])
"""``printer_door.placement()``: the printer frame's origin in base [m] (x out of its front, z up)."""
NOMINAL_YAW = math.radians(171.43)
HINGE = (-0.0050, -0.1555)
"""The hinge axis, x and y in the printer frame [m] (vertical; the door opens about -z)."""
GLASS_BOX = ((-0.0037, -0.1585, 0.0425), (-0.0005, 0.1595, 0.3975))
"""The door's glass shut in the printer frame [m] (the CAD's, 2026-12-22)."""
GLASS = tuple(float(b - a) for a, b in zip(*GLASS_BOX, strict=True))
GLASS_Z0 = GLASS_BOX[0][2]
GLASS_X0 = GLASS_BOX[0][0]
GLASS_Y0, GLASS_Y1 = GLASS_BOX[0][1], GLASS_BOX[1][1]
DOOR_SPAN = GLASS_Y1 - HINGE[1]
"""From the hinge pin to the glass's free edge [m]."""
CASE = (0.389, 0.389, 0.461)
AMS = (0.2794, 0.3683, 0.224)
HANDLE_X, HANDLE_Y, HANDLE_R = 0.0425, 0.1407, 0.016
HANDLE_H, HANDLE_Z0, HANDLE_FOOT_Z0 = 0.0345, 0.2445, 0.225
"""The handle's axis, radius, height, bottom and its foot's bottom, the door shut [m] (``printer_door``)."""
HANDLE_LOCAL = np.array([HANDLE_X, HANDLE_Y, HANDLE_Z0 + HANDLE_H / 2])
"""The handle's centre in the printer frame, the door shut [m]: 0.300 m from the hinge, 0.262 m up."""
SHUT_DEG = 0.75
"""The closers' shut door [deg] (``door_env.SHUT_DEG``): at or under it the simulator counts the door shut."""
CLOSE_CLEAR = HANDLE_X + HANDLE_R + 0.10
"""How far out along the printer's front normal [m, from its origin] the closer's fingertip ends: 10 cm past the shut handle's
front (``door_env.CLOSE_CLEAR``)."""
CLOSE_EPISODE_S = 400 * POLICY_DT
"""The closer's episode: 40 s (``door_env_free.CLOSE_MAX_STEPS``)."""
CAM_RANGE = {"wrist": (0.20, 1.20), "base": (0.30, 2.50)}
"""The depth [m] along each camera's optical axis the training saw the handle in (``door_env_free.CAM_RANGE``,
``BASE_CAM_RANGE``)."""

# ---------------------------------------------------------------- the wrist camera (cell.py)

T_FLANGE_CAM = np.array([
    [0.999977312, 0.003631745, -0.005673227, -7.4628e-05],
    [-0.002156272, 0.970476614, 0.241185597, -0.06956143],
    [0.006381658, -0.241167892, 0.970462427, 0.087525257],
    [0.0, 0.0, 0.0, 1.0],
])  # fmt: skip
"""The D415's colour imager in the flange frame (OpenCV axes): ur5-VLA's wrist_handeye.yaml. Read the
real file at run time; this copy is for the watchdog's camera point."""

# ---------------------------------------------------------------- kinematics (door_env.py, door_env_free.py)


def fk_frames(q: np.ndarray) -> list[np.ndarray]:
    """The DH chain's frames for joints ``q [N, 6]``, ``[N, 4, 4]`` each, base first, flange last."""
    q = np.atleast_2d(np.asarray(q, dtype=np.float64))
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
    """TCP position ``[N, 3]`` and rotation ``[N, 3, 3]`` in base."""
    F = fk_frames(q)[-1]
    return F[:, :3, 3] + F[:, :3, 2] * TCP, F[:, :3, :3]


def tcp_jacobian(q: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    frames = fk_frames(q)
    F = frames[-1]
    p = F[:, :3, 3] + F[:, :3, 2] * TCP
    J = np.zeros((F.shape[0], 6, 6))
    for i in range(6):
        z, o = frames[i][:, :3, 2], frames[i][:, :3, 3]
        J[:, :3, i] = np.cross(z, p - o)
        J[:, 3:, i] = z
    return J, p, F[:, :3, :3]


def rotvec(R: np.ndarray) -> np.ndarray:
    c = np.clip((np.trace(R, axis1=1, axis2=2) - 1) / 2, -1.0, 1.0)
    th = np.arccos(c)
    v = np.stack([R[:, 2, 1] - R[:, 1, 2], R[:, 0, 2] - R[:, 2, 0], R[:, 1, 0] - R[:, 0, 1]], 1)
    s = np.where(th < 1e-6, 0.5, th / (2 * np.sin(np.maximum(th, 1e-6))))
    return v * s[:, None]


def expmap(w: np.ndarray) -> np.ndarray:
    th = np.linalg.norm(w, axis=1)
    k = w / np.maximum(th, 1e-12)[:, None]
    K = np.zeros((len(w), 3, 3))
    K[:, 0, 1], K[:, 0, 2], K[:, 1, 0] = -k[:, 2], k[:, 1], k[:, 2]
    K[:, 1, 2], K[:, 2, 0], K[:, 2, 1] = -k[:, 0], -k[:, 1], k[:, 0]
    s, c = np.sin(th)[:, None, None], np.cos(th)[:, None, None]
    return np.eye(3)[None] + s * K + (1 - c) * (K @ K)


def ik_pose(q: np.ndarray, p_goal: np.ndarray, R_goal: np.ndarray, iters: int = 3, damping: float = 0.02) -> np.ndarray:
    """Joints near ``q`` that put the TCP at ``p_goal``, ``R_goal`` (damped least squares)."""
    q = np.array(q, dtype=np.float64)
    eye = np.eye(6) * damping**2
    for _ in range(iters):
        J, p, R = tcp_jacobian(q)
        e = np.concatenate([p_goal - p, rotvec(R_goal @ np.transpose(R, (0, 2, 1)))], 1)
        JT = np.transpose(J, (0, 2, 1))
        q = q + np.einsum("nij,nj->ni", JT, np.linalg.solve(J @ JT + eye, e[..., None])[..., 0])
    return q


def box_near(p: np.ndarray, lo, hi) -> tuple[np.ndarray, np.ndarray]:
    """From points ``[..., 3]`` to the nearest point of a box's surface: the vector and the signed distance."""
    lo, hi = np.asarray(lo, dtype=float), np.asarray(hi, dtype=float)
    v = np.clip(p, lo, hi) - p
    d = np.linalg.norm(v, axis=-1)
    to_lo, to_hi = p - lo, hi - p
    m = np.minimum(to_lo, to_hi)
    ax = np.argmin(m, -1)[..., None]
    depth = np.take_along_axis(m, ax, -1)[..., 0]
    sign = np.where(np.take_along_axis(to_lo, ax, -1)[..., 0] < np.take_along_axis(to_hi, ax, -1)[..., 0], -1.0, 1.0)
    v_in = np.zeros_like(p)
    np.put_along_axis(v_in, ax, (sign * depth)[..., None], -1)
    inside = d < 1e-9
    return np.where(inside[..., None], v_in, v), np.where(inside, -depth, d)


# ---------------------------------------------------------------- the printer as measured


class PrinterPose:
    """The printer frame in base: its origin [m] and its turn [rad], measured once (touch-off, AprilTag)."""

    def __init__(self, origin: np.ndarray, yaw: float) -> None:
        self.origin = np.asarray(origin, dtype=np.float64)
        self.yaw = float(yaw)
        self.c, self.s = math.cos(self.yaw), math.sin(self.yaw)

    @classmethod
    def from_measured(cls, x: float, y: float, yaw: float, z: float = NOMINAL_ORIGIN[2]) -> PrinterPose:
        """``x, y`` [m] and ``yaw`` [rad] of the printer frame in base (z: the table under it)."""
        return cls(np.array([x, y, z]), yaw)

    @classmethod
    def nominal(cls) -> PrinterPose:
        return cls(NOMINAL_ORIGIN.copy(), NOMINAL_YAW)

    def to_base(self, local: np.ndarray) -> np.ndarray:
        local = np.asarray(local, dtype=np.float64)
        return self.origin + np.stack(
            [
                self.c * local[..., 0] - self.s * local[..., 1],
                self.s * local[..., 0] + self.c * local[..., 1],
                local[..., 2],
            ],
            -1,
        )

    def to_local(self, p: np.ndarray) -> np.ndarray:
        d = np.asarray(p, dtype=np.float64) - self.origin
        return np.stack(
            [self.c * d[..., 0] + self.s * d[..., 1], -self.s * d[..., 0] + self.c * d[..., 1], d[..., 2]], -1
        )

    @property
    def handle_seen(self) -> np.ndarray:
        """The handle's centre with the door shut, in base: the policy's row 15-17."""
        return self.to_base(HANDLE_LOCAL)

    @property
    def yaw_seen(self) -> float:
        """The printer's turn from nominal [rad]: row 39 is this over 6 degrees."""
        return float(np.angle(np.exp(1j * (self.yaw - NOMINAL_YAW))))

    def door_deg(self, handle_base: np.ndarray) -> float:
        """The door's angle [deg] that puts the handle's centre where it was seen (about this printer's hinge)."""
        x, y, _ = self.to_local(handle_base)
        hx, hy = HINGE
        a_live = math.atan2(y - hy, x - hx)
        a_shut = math.atan2(HANDLE_LOCAL[1] - hy, HANDLE_LOCAL[0] - hx)
        return float(np.degrees(np.angle(np.exp(1j * (a_shut - a_live)))))

    def shut_offset(self, origin: np.ndarray, direction: np.ndarray) -> float | None:
        """How far [m] a camera ray passes, in the horizontal plane, from where this pose puts the SHUT handle: the ray is
        cut at the handle's height and the hit is measured to the handle's centre, door shut. It sees an error along the
        line of sight as well as across it (the circle test, :meth:`handle_on_ray`, mostly sees only the error across the
        door's arc). None if the ray does not reach that height in front of the camera."""
        o = np.asarray(origin, dtype=np.float64)
        d = np.asarray(direction, dtype=np.float64)
        shut = self.handle_seen
        if abs(d[2]) < 1e-6:
            return None
        t = (shut[2] - o[2]) / d[2]
        if t <= 0:
            return None
        return float(np.linalg.norm((o + t * d)[:2] - shut[:2]))

    def handle_on_ray(self, origin: np.ndarray, direction: np.ndarray) -> tuple[np.ndarray, float] | None:
        """Where a camera ray (base) meets the circle the handle's centre travels: its point in base and how
        far off the circle the ray passes [m] (reject a detection over 0.01-0.02). None if it misses the
        plane. The circle: about the hinge, at the handle's height, door angles 0 to 120 degrees."""
        o, d = self.to_local(origin), np.asarray(direction, dtype=np.float64)
        d = np.stack([self.c * d[0] + self.s * d[1], -self.s * d[0] + self.c * d[1], d[2]])
        if abs(d[2]) < 1e-6:
            return None
        t = (HANDLE_LOCAL[2] - o[2]) / d[2]
        if t <= 0:
            return None
        hit = o + t * d  # on the handle's plane
        hx, hy = HINGE
        r = math.hypot(HANDLE_LOCAL[0] - hx, HANDLE_LOCAL[1] - hy)
        ang = math.atan2(hit[1] - hy, hit[0] - hx)
        on = np.array([hx + r * math.cos(ang), hy + r * math.sin(ang), HANDLE_LOCAL[2]])
        return self.to_base(on), float(np.linalg.norm(hit[:2] - on[:2]))


# ---------------------------------------------------------------- the printer's azimuth about the base (v9)

NOMINAL_AZIMUTH = math.atan2(*PrinterPose.nominal().handle_seen[1::-1])
"""The azimuth of the nominal printer's handle (shut) about the base's z [rad]: ``atan2(y, x)``."""
OBS_VECTORS = (6, 9, 12, 15, 18, 40, 45, 49, 53, 57, 61, 65)
"""The first column of each base-frame 3-vector among the 69 inputs: the TCP less the handle (6), the flange's x and
y axes (9, 12), the handle (15), the target's lead (18), the TCP less the live handle (40) and the six nearest-surface
vectors (45, 49, ..., 65; each is followed by its distance, which does not turn)."""
OBS_PAN, OBS_YAW = 0, 39
ABS_VECTORS = (12, 15, 18, 21, 24, 27, 30, 52, 56, 60, 63, 66, 69, 72)
"""The base-frame 3-vectors among the 75 inputs: the TCP (12), the flange's x and y axes (15, 18), the handle as told (21), the
target and its x and y axes (24, 27, 30), the live handle (52), the door glass's middle (56) and the five arm points (60-74)."""
ABS_PAN, ABS_YAW = 0, 51
"""The shoulder pan and the printer's turn among the 75. The joint speeds (6-11), the wrench, loads, gripper and last action (33-50),
the door angle (55) and the camera's age (59) are the same in every frame."""
"""The shoulder pan joint (``theta`` is taken from it, wrapped to (-pi, pi]) and the printer's turn over :data:`PLACE_YAW_RANGE`. The
wrench (21-26), the loads (27-29), the gripper (30-31), the last action (32-38: the policy's own, in its frame), the
door angle and the camera's age (43-44) and the distances (48, 52, ...) are the same in every frame."""


def rot_z(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def wrap(a: float) -> float:
    return float(np.angle(np.exp(1j * a)))


def azimuth_of(handle: np.ndarray) -> float:
    """The printer's azimuth about the base from a measured handle centre (shut) [rad]: the handle's
    ``atan2(y, x)`` less the nominal handle's, in (-pi, pi]. (A door ajar moves the handle by about 20 degrees
    of azimuth at 0.9 m: take it with the door shut, or from the door's own angle.)"""
    h = np.asarray(handle, dtype=np.float64)
    return wrap(math.atan2(h[1], h[0]) - NOMINAL_AZIMUTH)


class AzimuthFrame:
    """The whole world turned about the base's z by ``theta`` [rad], as the policy sees it: the policy's world has
    the printer at the nominal azimuth. ``obs`` takes the 69 inputs built from the real (turned) world to the
    policy's; ``action`` takes the policy's action to the real world's; ``clamp`` holds a base-frame TCP target
    to the policy's workspace (:data:`WORKSPACE`'s box, turned with the world). ``theta = 0`` changes nothing."""

    def __init__(self, theta: float = 0.0) -> None:
        self.theta = float(theta)

    @classmethod
    def from_printer(cls, printer: PrinterPose) -> AzimuthFrame:
        """The turn that puts the printer's origin on the nominal origin's ray from the base: the training's own placement
        (``ring_scale``: along that ray, turned about itself; the room's turn about the base is this frame's)."""
        o, nom = printer.origin, NOMINAL_ORIGIN
        return cls(wrap(math.atan2(o[1], o[0]) - math.atan2(nom[1], nom[0])))

    @property
    def identity(self) -> bool:
        return self.theta == 0.0

    def obs(self, o: np.ndarray) -> np.ndarray:
        """The 69 or the 75 inputs, turned into the policy's world."""
        o = np.array(o, dtype=np.float64)
        vectors, pan, yaw = (
            (ABS_VECTORS, ABS_PAN, ABS_YAW) if len(o) == ABS_OBS_DIM else (OBS_VECTORS, OBS_PAN, OBS_YAW)
        )
        if self.identity:
            return o
        Rt = rot_z(-self.theta)
        for i in vectors:
            o[i : i + 3] = Rt @ o[i : i + 3]
        o[pan] = wrap(o[pan] - self.theta)  # the pan is a turn: 2 pi apart is the same pose
        o[yaw] = wrap(o[yaw] * PLACE_YAW_RANGE - self.theta) / PLACE_YAW_RANGE
        return o

    def action(self, a: np.ndarray) -> np.ndarray:
        a = np.array(a, dtype=np.float64)
        if not self.identity:
            R = rot_z(self.theta)
            a[:3], a[3:6] = R @ a[:3], R @ a[3:6]
        return a

    def clamp(self, p: np.ndarray) -> np.ndarray:
        """``p [N, 3]`` held to :data:`WORKSPACE` of the policy's world."""
        if self.identity:
            return np.clip(p, *WORKSPACE)
        R = rot_z(self.theta)
        return np.clip(p @ R, *WORKSPACE) @ R.T  # (R^T p) in the policy's world, and back


PLACE_XY = 0.04
"""The training's printer offset in x and y [m], each way (``door_env_free.PLACE_RANGE``)."""
RING_RADIAL = (-0.25, 0.05)
"""A ring checkpoint's extra offset along the ray from the base to the nominal origin [m] (``door_env_free.RING_RADIAL``)."""


WIDE_FILE = Path(__file__).resolve().parent / "place_wide.npz"
"""The wide range's placements and which the arm can open the door at, the printer on the table (``ppo_door_wide_v1``'s): a
checkpoint whose settings name no ``WIDE_FILE`` trained on it. Later ones name theirs (``make_wide_place.py``;
``door_env_free.WIDE_FILE``, which adds the printer's height)."""


class WideRange:
    """The printer placements a wide checkpoint trained over (``--wide-place``): the reachable cells of :data:`WIDE_FILE` whose
    origin offset from :data:`NOMINAL_ORIGIN` (base x, y) is within ``scale`` of the file's disc and whose turn from
    :data:`NOMINAL_YAW` is within ``scale`` of its yaw range (``door_env_free.FreeDoorFleet._wide_draw``, which also fills each
    cell), and reachable at the printer's height over the table on the file's grid (a file without heights: on the table). The
    policy sees it in the world turned by :class:`AzimuthFrame`."""

    def __init__(self, scale: float, sha256: str | None = None, path: Path = WIDE_FILE) -> None:
        raw = path.read_bytes()
        if sha256 is not None and hashlib.sha256(raw).hexdigest() != sha256:
            raise ValueError(f"{path.name} is not the reach set the checkpoint trained on (its sha256 differs)")
        z = np.load(path)
        self.scale = float(scale)
        up = "dz" in z.files
        self.axes = (z["dx"], z["dy"], z["dyaw"], z["dz"] if up else np.zeros(1))
        self.reach = z["reach"] if up else z["reach"][..., None]
        self.disc_m = float(z["dx"][-1]) * self.scale
        self.yaw_max = float(z["dyaw"][-1]) * self.scale

    def outside(self, printer: PrinterPose) -> dict[str, tuple[float, float]]:
        """:func:`untrained_placement`'s answer for this range: ``distance_m`` (the origin's from the nominal), ``yaw_deg``
        (the turn's), ``reach`` (the placement's cell is not one the arm reaches: value 0, limit 1). A height off the file's grid
        is judged at the grid's nearest (:func:`untrained_placement` refuses one outside :data:`HEIGHT_RANGE`)."""
        d = printer.origin[:2] - NOMINAL_ORIGIN[:2]
        up = float(printer.origin[2] - NOMINAL_ORIGIN[2])
        out: dict[str, tuple[float, float]] = {}
        dist, yaw = float(np.hypot(*d)), printer.yaw_seen
        if dist > self.disc_m + 1e-9:
            out["distance_m"] = (dist, self.disc_m)
        if abs(yaw) > self.yaw_max + 1e-9:
            out["yaw_deg"] = (math.degrees(yaw), math.degrees(math.copysign(self.yaw_max, yaw)))
        cell = tuple(int(np.abs(ax - v).argmin()) for ax, v in zip(self.axes, (d[0], d[1], yaw, up), strict=True))
        if not out and not self.reach[cell]:
            out["reach"] = (0.0, 1.0)
        return out

    def __repr__(self) -> str:
        up = self.axes[3]
        return (
            f"WideRange(disc {self.disc_m:.2f} m, yaw +-{math.degrees(self.yaw_max):.1f} deg, "
            f"up {1000 * up[0]:.0f}-{1000 * up[-1]:.0f} mm, reach filter)"
        )


HEIGHT_RANGE = (-0.010, 0.060)
"""The printer's height over the table a run takes, for every checkpoint [m] (its origin's z less :data:`NOMINAL_ORIGIN`'s):
the 0-50 mm the opener and closer trained over and 10 mm each way for the markers' height error (the user's, 12-26). Inside
it a wide checkpoint judges a height off its reach set's grid at the grid's nearest."""


def untrained_placement(printer: PrinterPose, ring: bool | WideRange) -> dict[str, tuple[float, float]]:
    """Where ``printer`` is outside what a checkpoint was trained for: each exceeded quantity -> (its value, its limit); empty when
    inside. A narrow checkpoint saw the printer within :data:`PLACE_XY` of :data:`NOMINAL_ORIGIN` in base x and y and
    :data:`PLACE_YAW_RANGE` of :data:`NOMINAL_YAW`. A ring one (``ring``) saw it anywhere about the base's axis: in the world turned
    by :class:`AzimuthFrame` (which puts the origin on the nominal origin's ray, so only the offset along the ray is free) its
    distance from the base within :data:`RING_RADIAL` of the nominal one, give or take :data:`PLACE_XY`, and its turn about itself
    within :data:`PLACE_YAW_RANGE` + :data:`RING_YAW`. The arm reached every placement in training: inside is reachable. A wide
    one (``ring`` a :class:`WideRange`, as :attr:`Policy.ring` is) saw it where :meth:`WideRange.outside` allows. Any of them
    refuses a height outside :data:`HEIGHT_RANGE` (``height_m``)."""
    eps = 1e-9
    out: dict[str, tuple[float, float]] = ring.outside(printer) if isinstance(ring, WideRange) else {}

    def check(name: str, value: float, lo: float, hi: float) -> None:
        if not lo - eps <= value <= hi + eps:
            out[name] = (float(value), float(hi if value > hi else lo))

    check("height_m", float(printer.origin[2] - NOMINAL_ORIGIN[2]), *HEIGHT_RANGE)
    if isinstance(ring, WideRange):
        return out
    frame = AzimuthFrame.from_printer(printer)
    if ring:
        radial = float(np.hypot(*printer.origin[:2]) - np.hypot(*NOMINAL_ORIGIN[:2]))
        check("radial_m", radial, RING_RADIAL[0] - PLACE_XY, RING_RADIAL[1] + PLACE_XY)
        yaw = math.degrees(wrap(printer.yaw_seen - frame.theta))
        yaw_max = math.degrees(PLACE_YAW_RANGE + RING_YAW)
        check("yaw_deg", yaw, -yaw_max, yaw_max)
    else:
        d = printer.origin[:2] - NOMINAL_ORIGIN[:2]
        check("x_m", float(d[0]), -PLACE_XY, PLACE_XY)
        check("y_m", float(d[1]), -PLACE_XY, PLACE_XY)
        yaw_max = math.degrees(PLACE_YAW_RANGE)
        check("yaw_deg", math.degrees(printer.yaw_seen), -yaw_max, yaw_max)
    return out


# ---------------------------------------------------------------- the network (train_door.py)


U_PEAK_COL = 29
"""The input that is ``u_peak`` (door_env_free's ``UPEAK_COL``)."""
U_PEAK_COL_ABS = 41
"""``u_peak`` among the 75."""


class Policy:
    """The actor and its input normaliser from a training checkpoint; ``act`` gives the mean action."""

    def __init__(self, path: str, device: str = "cpu") -> None:
        import torch
        from torch import nn

        ck = torch.load(path, map_location=device, weights_only=False)
        sd = ck["model"]
        obs_dim = sd["actor.0.weight"].shape[1]
        if obs_dim not in (OBS_DIM, ABS_OBS_DIM):
            raise ValueError(
                f"{path}: the actor takes {obs_dim} inputs, this runtime builds {OBS_DIM} or {ABS_OBS_DIM}"
            )
        layers, d = [], obs_dim
        for h in (256, 256, 128):
            layers += [nn.Linear(d, h), nn.ELU()]
            d = h
        layers.append(nn.Linear(d, ACT_DIM))
        self.actor = nn.Sequential(*layers).to(device).eval()
        self.actor.load_state_dict({k[len("actor.") :]: v for k, v in sd.items() if k.startswith("actor.")})
        self.mean = sd["obs_norm.mean"].to(device)
        self.var = sd["obs_norm.var"].to(device)
        self.iter = int(ck.get("iter", -1))
        self.settings = ck.get("settings", {})
        args = self.settings.get("args", {})
        self.abs_obs = obs_dim == ABS_OBS_DIM
        """The 75 absolute inputs (``--abs-obs``): :class:`Observer` builds them with ``abs_obs``."""
        if self.abs_obs != bool(args.get("abs_obs")):
            raise ValueError(f"{path}: {obs_dim} inputs but settings abs_obs={args.get('abs_obs')}")
        self.close = bool(args.get("close"))
        """A closer: it starts at an open door and ends with the door shut and the hand out (:class:`Finish` ``closed``)."""
        self.ring: bool | WideRange = (
            WideRange(
                float(ck["wide_place"]),
                self.settings.get("WIDE_FILE_SHA256"),
                WIDE_FILE.with_name(self.settings.get("WIDE_FILE", WIDE_FILE.name)),
            )
            if float(ck.get("wide_place", 0.0)) > 0
            else float(ck.get("ring_scale", 0.0)) > 0 or float(ck.get("start_spread", 0.0)) > 0
        )
        """Truthy when the checkpoint's targets were held to :attr:`ring_radius`'s annulus (its ring, start spread or wide range
        at that update), and what it trained the printer's placement over, for :func:`untrained_placement`: False (narrow),
        True (the ring), a :class:`WideRange` (``--wide-place``)."""
        self.ring_radius = tuple(self.settings.get("RING_RADIUS", RING_RADIUS))
        """The annulus its targets were held to [m] (``door_env_free.RING_RADIUS`` when it trained; 1.0 m outside before the
        wide range)."""
        self.upeak_cap = float(self.settings.get("args", {}).get("upeak_cap", 0.0))
        """The most the actor's ``u_peak`` input showed in training (``--upeak-cap``; 0: no cap). :meth:`act` applies it, so
        an :class:`Observer` always reports the full peak."""
        self.device = device
        self._torch = torch

    def act(self, obs: np.ndarray) -> np.ndarray:
        """The 7-vector for one observation ``[69]`` (``[75]`` with :attr:`abs_obs`): hand velocity (6) and gripper, in [-1, 1]."""
        torch = self._torch
        obs = np.asarray(obs, dtype=np.float32)
        if self.upeak_cap > 0:  # the actor trained on min(u_peak, cap): past the stop it never learned it had tripped
            obs = obs.copy()
            col = U_PEAK_COL_ABS if self.abs_obs else U_PEAK_COL
            obs[col] = min(obs[col], self.upeak_cap)
        with torch.no_grad():
            x = torch.as_tensor(obs[None], device=self.device)
            x = torch.clamp((x - self.mean) / torch.sqrt(self.var + 1e-8), -10.0, 10.0)
            a = self.actor(x)[0].cpu().numpy().astype(np.float64)
        return np.clip(a, -1.0, 1.0)


# ---------------------------------------------------------------- the 69 or 75 inputs (door_env_free.py)


class Observer:
    """Builds the policy's 69 inputs, or with ``abs_obs`` its 75, keeping what they remember across steps (the load's peak,
    the last action, the last sight of the handle)."""

    def __init__(self, printer: PrinterPose, frame: AzimuthFrame | None = None, abs_obs: bool = False) -> None:
        self.printer = printer
        self.frame = frame if frame is not None else AzimuthFrame()
        self.abs_obs = abs_obs
        self.reset(np.zeros(6), 0.0)

    def reset(self, q: np.ndarray, closure: float) -> None:
        """A new episode: nothing seen yet, no load yet, no action yet."""
        self.u_peak = 0.0
        self.last_action = np.zeros(ACT_DIM)
        self.g_cmd = 1.0 if closure > 0.5 else 0.0
        self.handle_live = self.printer.handle_seen.copy()
        self.t_capture: float | None = None
        self._first = True

    def add_detection(self, handle_base: np.ndarray, t_capture: float) -> None:
        """The camera found the handle's centre at ``handle_base`` [m, base] in an image taken at ``t_capture`` [s]."""
        if self.t_capture is None or t_capture >= self.t_capture:
            self.handle_live = np.asarray(handle_base, dtype=np.float64).copy()
            self.t_capture = float(t_capture)

    def note_action(self, a: np.ndarray) -> None:
        """The policy's own action (its frame's, as ``Policy.act`` gave it)."""
        a = np.clip(np.asarray(a, dtype=np.float64), -1.0, 1.0)
        self.last_action = a.copy()
        self.g_cmd = (a[6] + 1.0) / 2.0

    def build(
        self,
        q: np.ndarray,
        closure: float,
        wrench: np.ndarray,
        f_peak: float,
        tau_peak: float,
        p_tgt: np.ndarray,
        t_now: float,
        qd: np.ndarray | None = None,
        R_tgt: np.ndarray | None = None,
    ) -> np.ndarray:
        """The 69 inputs, or the 75 with ``abs_obs``, in the policy's frame (``self.frame``: the identity unless the printer's
        azimuth is given).

        ``q`` measured joints [rad]; ``closure`` the gripper, 0 open .. 0.98 shut on nothing; ``wrench`` the
        latest compensated contact wrench (force [N], torque [N m]; flange axes, on the tool); ``f_peak``,
        ``tau_peak`` the largest absolute force and torque component among all compensated samples since the
        last step [N], [N m]; ``p_tgt`` the chain's TCP target [m, base]; ``t_now`` [s] on the camera's clock.
        The 75 also take ``qd`` the measured joint speeds [rad/s, on the policy's clock] and ``R_tgt`` the chain's TCP target
        orientation (base).
        """
        q = np.asarray(q, dtype=np.float64)
        p, R = tcp_pose(q[None])
        p, R = p[0], R[0]
        w = np.asarray(wrench, dtype=np.float64)
        u_period = np.array([f_peak / F_LIMIT, tau_peak / TAU_LIMIT])
        if not self._first:  # the training's first input of an episode shows its load but a running peak of 0
            self.u_peak = max(self.u_peak, float(u_period.max()))
        self._first = False
        age = AGE_MAX if self.t_capture is None else max(0.0, t_now - self.t_capture)
        pr = self.printer
        obs = np.concatenate(
            [
                q,
                (p - pr.handle_seen) * 5.0,
                R[:, 0],
                R[:, 1],
                pr.handle_seen,
                (np.asarray(p_tgt, dtype=np.float64) - p) / LEAD_MAX,
                w[:3] / 20.0,
                w[3:] / 2.0,
                u_period,
                [self.u_peak],
                [self.g_cmd],
                [closure],
                self.last_action,
                [pr.yaw_seen / PLACE_YAW_RANGE],
                self._aware(q, p, age),
            ]
        )
        if obs.shape != (OBS_DIM,):
            raise RuntimeError(f"built {obs.shape} inputs, not ({OBS_DIM},)")
        if self.abs_obs:
            if qd is None or R_tgt is None:
                raise ValueError("the 75 inputs need the joint speeds qd and the target orientation R_tgt")
            obs = self._absolute(
                obs, q, np.asarray(qd, dtype=np.float64), p, R, np.asarray(p_tgt, dtype=np.float64), R_tgt
            )
        return self.frame.obs(obs)

    def _absolute(
        self,
        x: np.ndarray,
        q: np.ndarray,
        qd: np.ndarray,
        p: np.ndarray,
        R: np.ndarray,
        p_tgt: np.ndarray,
        R_tgt: np.ndarray,
    ) -> np.ndarray:
        """The 75 from the 69 ``x`` (built in the real world, not yet turned) and the state (``door_env_free._abs_obs``)."""
        pr = self.printer
        door = x[43] * SUCCESS_DEG
        gx, _, gh = GLASS
        hx, hy = HINGE
        rx, ry = GLASS_X0 + gx / 2 - hx, (GLASS_Y0 + GLASS_Y1) / 2 - hy
        th = -math.radians(door)  # opening turns about -z
        glass = pr.to_base(
            np.array(
                [
                    hx + math.cos(th) * rx - math.sin(th) * ry,
                    hy + math.sin(th) * rx + math.cos(th) * ry,
                    GLASS_Z0 + gh / 2,
                ]
            )
        )
        frames = fk_frames(q[None])
        points = [
            p,
            frames[6][0, :3, 3],
            frames[4][0, :3, 3],
            (frames[2][0, :3, 3] + frames[3][0, :3, 3]) / 2,
            frames[2][0, :3, 3],
        ]
        out = np.concatenate(
            [
                x[0:6],  # the joints
                qd,
                p,
                R[:, 0],
                R[:, 1],
                pr.handle_seen,
                p_tgt,
                R_tgt[:, 0],
                R_tgt[:, 1],
                x[21:39],  # the wrench, its peaks, the running peak, the gripper's command and closure, the last action
                x[39:40],  # the printer's turn
                self.handle_live,
                x[43:44],  # the door's angle seen
                glass,
                x[44:45],  # the sighting's age
                *points,
            ]
        )
        if out.shape != (ABS_OBS_DIM,):
            raise RuntimeError(f"built {out.shape} inputs, not ({ABS_OBS_DIM},)")
        return out

    def door_deg(self) -> float:
        """The door's angle [deg] as the last sighting of the handle puts it: row 43 of the inputs, times 90."""
        return self.printer.door_deg(self.handle_live)

    def _aware(self, q: np.ndarray, p_tcp: np.ndarray, age: float) -> np.ndarray:
        pr = self.printer
        door = pr.door_deg(self.handle_live)
        frames = fk_frames(q[None])
        pts = np.stack(
            [
                p_tcp,
                frames[6][0, :3, 3],
                frames[4][0, :3, 3],
                (frames[2][0, :3, 3] + frames[3][0, :3, 3]) / 2,
                frames[2][0, :3, 3],
            ],
            0,
        )  # [5, 3]
        local = pr.to_local(pts)
        dep, wid, hgt = CASE
        v1, s1 = box_near(local, (-dep, -wid / 2, 0.0), (0.0, wid / 2, hgt))
        v2, s2 = box_near(
            local, (-(dep + AMS[0]) / 2, -AMS[1] / 2, hgt), (-(dep - AMS[0]) / 2, AMS[1] / 2, hgt + AMS[2])
        )
        pick = (s2 < s1)[:, None]
        v, sd = np.where(pick, v2, v1), np.minimum(s1, s2)
        hx, hy = HINGE
        th = math.radians(door)
        ct, st = math.cos(th), math.sin(th)
        rx, ry = local[0, 0] - hx, local[0, 1] - hy
        in_door = np.array([hx + ct * rx - st * ry, hy + st * rx + ct * ry, local[0, 2]])
        vd, sdd = box_near(in_door, *GLASS_BOX)
        vd = np.array([ct * vd[0] + st * vd[1], -st * vd[0] + ct * vd[1], vd[2]])
        v = np.concatenate([v, vd[None]], 0)
        sd = np.concatenate([sd, [sdd]])
        v = np.stack([pr.c * v[:, 0] - pr.s * v[:, 1], pr.s * v[:, 0] + pr.c * v[:, 1], v[:, 2]], -1)
        size = np.linalg.norm(v, axis=-1, keepdims=True)
        v = v * np.minimum(1.0, PROX_REACH / np.maximum(size, 1e-9)) / PROX_REACH
        sd = np.clip(sd, -0.05, PROX_REACH) / PROX_REACH
        return np.concatenate(
            [
                (p_tcp - self.handle_live) * 5.0,
                [door / SUCCESS_DEG],
                [min(age, AGE_MAX) / AGE_MAX],
                np.concatenate([v, sd[:, None]], -1).reshape(-1),
            ]
        )


# ---------------------------------------------------------------- the action chain (door_env_free.py step)


class Chain:
    """Turns each action into the next joint target, as the training's step did; ``chunk`` gives them as
    ur5-VLA's action chunk. ``real_limits`` holds the streamed motion to the cell's joint limits. ``frame``: the
    actions are the policy's (its frame's); the chain turns them into the real world's and clamps there."""

    def __init__(
        self,
        real_limits: bool = True,
        reanchor_rad: float = REANCHOR_RAD,
        frame: AzimuthFrame | None = None,
        ring: bool = False,
        ring_radius: tuple[float, float] = RING_RADIUS,
    ) -> None:
        self.frame = frame if frame is not None else AzimuthFrame()
        self.ring = ring
        """Hold the target to the annulus ``ring_radius`` [m] about the base's axis (the same in every frame), not the box."""
        self.ring_radius = (float(ring_radius[0]), float(ring_radius[1]))
        self.real_limits = real_limits
        self.reanchor_rad = reanchor_rad
        self.reset(np.zeros(6))

    def reset(self, q: np.ndarray) -> None:
        self._anchor(q)
        self.reanchored = 0

    def _anchor(self, q: np.ndarray) -> None:
        q = np.asarray(q, dtype=np.float64)
        self.q_tgt = q.copy()
        self.q_prev = q.copy()
        p, R = tcp_pose(q[None])
        self.p_tgt, self.R_tgt = p[0], R[0]
        self.v_prev = np.zeros(6)

    def step(self, q_meas: np.ndarray, a: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
        """One policy step: ``(q_from, q_to, g)``: the joints go from ``q_from`` to ``q_to`` over the next 0.1 s."""
        q_meas = np.asarray(q_meas, dtype=np.float64)
        if np.abs(self.q_tgt - q_meas).max() > self.reanchor_rad:  # held or stopped meanwhile: start from where it is
            self._anchor(q_meas)
            self.reanchored += 1
        a = self.frame.action(np.clip(np.asarray(a, dtype=np.float64), -1.0, 1.0))  # the policy's box, then turned
        dt = POLICY_DT
        p_meas, R_meas = tcp_pose(q_meas[None])
        p = self.p_tgt[None] + a[None, :3] * V_MAX * dt
        lead = p - p_meas
        size = np.linalg.norm(lead, axis=1, keepdims=True)
        p = self._clamp(p_meas + lead * np.minimum(1.0, LEAD_MAX / np.maximum(size, 1e-9)))
        R = expmap(a[None, 3:6] * W_MAX * dt) @ self.R_tgt[None]
        rlead = rotvec(R @ np.transpose(R_meas, (0, 2, 1)))
        rsize = np.linalg.norm(rlead, axis=1, keepdims=True)
        R = expmap(rlead * np.minimum(1.0, ROT_LEAD_MAX / np.maximum(rsize, 1e-9))) @ R_meas
        q_new = ik_pose(self.q_tgt[None], p, R)[0]
        q_new = self.q_tgt + np.clip(q_new - self.q_tgt, -Q_STEP_MAX, Q_STEP_MAX)
        q_new = np.clip(q_new, -2 * np.pi, 2 * np.pi)
        if self.real_limits:  # the cell's joint speed and acceleration, over this step
            v = (q_new - self.q_tgt) / dt
            v = np.clip(v, self.v_prev - JOINT_A_MAX * dt, self.v_prev + JOINT_A_MAX * dt)
            v = np.clip(v, -JOINT_V_MAX, JOINT_V_MAX)
            q_new = self.q_tgt + v * dt
            self.v_prev = v
        self.q_prev, self.q_tgt = self.q_tgt, q_new
        p_t, R_t = tcp_pose(q_new[None])
        self.p_tgt, self.R_tgt = p_t[0], R_t[0]
        return self.q_prev.copy(), self.q_tgt.copy(), float((a[6] + 1.0) / 2.0)  # the gripper does not turn

    def _clamp(self, p: np.ndarray) -> np.ndarray:
        """``p [N, 3]`` held to the workspace the checkpoint trained in."""
        if not self.ring:
            return self.frame.clamp(p)
        r = np.linalg.norm(p[:, :2], axis=1)
        u = np.where((r > 1e-9)[:, None], p[:, :2] / np.maximum(r, 1e-9)[:, None], np.array([1.0, 0.0]))
        return np.concatenate(
            [u * np.clip(r, *self.ring_radius)[:, None], np.clip(p[:, 2:], WORKSPACE[0][2], WORKSPACE[1][2])], 1
        )

    def chunk(self, q_meas: np.ndarray, a: np.ndarray, horizon: int = 4) -> tuple[np.ndarray, np.ndarray]:
        """ur5-VLA's chunk for this step, ``POLICY_DT`` apart from the observation's time: step 0 the target the
        arm was heading to now, step 1 the new one, the rest held there (used only if the next chunk is late)."""
        q_from, q_to, g = self.step(q_meas, a)
        q = np.stack([q_from, q_to] + [q_to] * (horizon - 2))
        return q, np.full(horizon, g)


# ---------------------------------------------------------------- the real cell's helpers


class ToolWeight:
    """The tool stack's weight, taken off the Axia80: fitted on episode 8 (1.324 kg, its centre of mass
    (2.0, -2.6, 54.9) mm from the sensor's torque origin in the flange's axes; leaves 0.86 N and 0.046 N m
    median). ``q_tare``: the joints the sensor was zeroed at (its zero then holds that pose's weight)."""

    def __init__(self, q_tare: np.ndarray, mass: float = 1.324, com=(0.0020, -0.0026, 0.0549)) -> None:
        self.mass, self.com = float(mass), np.asarray(com, dtype=np.float64)
        self.g_tare = self._g(np.asarray(q_tare, dtype=np.float64))

    @staticmethod
    def _g(q: np.ndarray) -> np.ndarray:
        _, R = tcp_pose(q[None])
        return R[0].T @ np.array([0.0, 0.0, -9.81])  # gravity in the flange's axes

    def offset(self, q: np.ndarray) -> np.ndarray:
        """The weight's wrench in the reading at ``q`` (relative to the tare), ``[6]``."""
        f = self.mass * (self._g(np.asarray(q, dtype=np.float64)) - self.g_tare)
        return np.concatenate([f, np.cross(self.com, f)])

    def compensate(self, q: np.ndarray, ft_raw: np.ndarray) -> np.ndarray:
        """The contact wrench from a raw reading ``[6]`` at joints ``q``."""
        return np.asarray(ft_raw, dtype=np.float64) - self.offset(q)

    def peaks(self, q: np.ndarray, ft_min: np.ndarray, ft_max: np.ndarray) -> tuple[float, float]:
        """``(f_peak, tau_peak)``: the largest absolute compensated component over a window of raw samples
        given by their per-axis minima and maxima ``[6]`` (the weight's offset barely moves in 0.1 s)."""
        off = self.offset(q)
        hi = np.maximum(np.asarray(ft_max) - off, off - np.asarray(ft_min))
        return float(hi[:3].max()), float(hi[3:].max())


def watchdog_clearance(q: np.ndarray, printer: PrinterPose, door_deg) -> float:
    """The smallest distance [m] from anything but the gripper's hand -- the flange, the D415, the wrist, the
    middle of the forearm, the elbow -- to the printer's case, its AMS and the door's glass at ``door_deg``
    (a number, or an array of door angles: the least over all of them, the arm's geometry computed once).
    Stop when it falls under about 0.02."""
    frames = fk_frames(np.asarray(q, dtype=np.float64)[None])
    cam = (frames[6][0] @ T_FLANGE_CAM)[:3, 3]
    pts = np.stack(
        [
            frames[6][0, :3, 3],
            cam,
            frames[4][0, :3, 3],
            (frames[2][0, :3, 3] + frames[3][0, :3, 3]) / 2,
            frames[2][0, :3, 3],
        ],
        0,
    )
    local = printer.to_local(pts)  # [5, 3]
    dep, wid, hgt = CASE
    _, s1 = box_near(local, (-dep, -wid / 2, 0.0), (0.0, wid / 2, hgt))
    _, s2 = box_near(local, (-(dep + AMS[0]) / 2, -AMS[1] / 2, hgt), (-(dep - AMS[0]) / 2, AMS[1] / 2, hgt + AMS[2]))
    hx, hy = HINGE
    th = np.radians(np.atleast_1d(np.asarray(door_deg, dtype=np.float64)))[:, None]  # [m, 1]
    ct, st = np.cos(th), np.sin(th)
    rx, ry = local[None, :, 0] - hx, local[None, :, 1] - hy
    shape = (th.shape[0], local.shape[0])
    in_door = np.stack([hx + ct * rx - st * ry, hy + st * rx + ct * ry, np.broadcast_to(local[None, :, 2], shape)], -1)
    _, s3 = box_near(in_door, *GLASS_BOX)
    return float(min(np.min(np.minimum(s1, s2)), np.min(s3)))


def tip_front(q: np.ndarray, printer: PrinterPose) -> float:
    """The fingertip (:data:`RELEASE_TIP` along the flange's z) along the printer's front normal [m, from its origin]: the
    simulator's ``front_s``."""
    F = fk_frames(np.asarray(q, dtype=np.float64)[None])[6][0]
    return float(printer.to_local(F[:3, 3] + F[:3, 2] * RELEASE_TIP)[0])


def push_out(q: np.ndarray, wrench: np.ndarray, printer: PrinterPose) -> float:
    """The contact force on the tool [N] (``wrench`` compensated, flange axes) along the printer's front normal: what a door
    pushed shut pushes back with."""
    R = fk_frames(np.asarray(q, dtype=np.float64)[None])[6][0, :3, :3]
    f = R @ np.asarray(wrench, dtype=np.float64)[:3]
    return float(f[0] * printer.c + f[1] * printer.s)


def released(q: np.ndarray, closure: float, printer: PrinterPose, door_deg: float) -> bool:
    """Whether the hand has backed out of an open door: the simulator's clear criteria (``door_env.clear_criteria``),
    for the step it ends a ``--release`` episode. The gripper is open (``closure`` under :data:`RELEASE_OPEN`), the door
    still at :data:`RELEASE_DEG` or more, and the fingertip (:data:`RELEASE_TIP` along the flange's z) at least
    :data:`RELEASE_CLEAR` in front of the door's outermost point along the printer's front normal -- the printer
    frame's +x -- whatever its height or sideways place. The simulator also needs the door to have reached
    :data:`SUCCESS_DEG` once: stop the policy at the first step this holds after that."""
    F = fk_frames(np.asarray(q, dtype=np.float64)[None])[6][0]
    tip = F[:3, 3] + F[:3, 2] * RELEASE_TIP
    s = float(printer.to_local(tip)[0])
    reach = HINGE[0] + DOOR_SPAN * math.sin(math.radians(min(max(door_deg, 0.0), RELEASE_STOP_DEG)))
    return bool(closure < RELEASE_OPEN and door_deg >= RELEASE_DEG and s >= reach + RELEASE_CLEAR)


# ---------------------------------------------------------------- where the door may be (the clearance guard's)

DOOR_STOP_DEG = 106.0
"""The door's travel [deg]: its hard stop is at about 100 (95 measured on the real printer; the twin's at 100), and the twin's
soft stop gives up to 5 more to a hand pressing it."""
DOOR_CELLS = np.arange(0.0, DOOR_STOP_DEG + 1e-9, 0.5)
"""The door angles [deg] the clearance guard follows, 0.5 deg apart (the glass's free edge moves 2.5 mm a cell)."""
SIGHT_ERR_DEG = 3.0
"""How far off [deg] a camera sighting's door angle may be: its ray is accepted up to 1-2 cm off the handle's circle, which
is 0.300 m from the hinge."""
HAND_INSET, HAND_MARGIN = 0.002, 0.01
"""The tool's solid boxes are shrunk by ``HAND_INSET`` and its envelope's grown by ``HAND_MARGIN`` [m]: what the door
certainly cannot pass through, and what may touch it, with room for the casings' foam and the arm's and the printer
pose's errors."""
STEP_MOVE = 0.01
"""The most the tool moves [m] between two updates of where the door may be, along a path: under the casing's core and the
glass together (12 + 8 mm), so the tool cannot skip past the door between them."""
POSE_ERR_DEG = 5.0
"""The printer pose's error as a door angle [deg]: the span is worked out on the printer where it is believed to be, so the
guard holds the door possible this far either side of it (5 mm at the handle, 0.14 m out from the hinge, is 2 deg, and the
pose's turn adds its own)."""


def _boxes(*corners) -> np.ndarray:
    """Boxes ``[n, 2, 3]``: each its low and its high corner."""
    return np.array(corners, dtype=np.float64).reshape(-1, 2, 3)


TOOL_SOLID = _boxes(
    # the coupler, the Axia80, its mount: inside their 39-41 mm radius
    ((-0.026, -0.026, 0.002), (0.026, 0.026, 0.070)),
    ((-0.0047, -0.0800, 0.0759), (0.0747, -0.0634, 0.0890)),  # the D415's body: its rounded ends and edges 1.4 mm out
    ((-0.022, -0.026, 0.100), (0.022, 0.026, 0.126)),  # the 2F-85's housing: inside its round foot
    ((-0.020, -0.008, 0.130), (0.020, 0.008, 0.156)),  # and inside the plate above it
)
"""What of the tool the door certainly cannot pass through, in the flange frame [m], without the fingers (``ur5_cb3_axia_d415.xml``,
the D415's CAD and the menagerie 2F-85's meshes, measured inside)."""
TOOL_ENVELOPE = _boxes(
    ((-0.041, -0.041, 0.0), (0.041, 0.041, 0.0724)),  # the coupler, the Axia80, its mount
    ((-0.0380, -0.0375, 0.0693), (0.0388, 0.0381, 0.0810)),  # the D415's bracket: its disc on the flange,
    ((0.0173, -0.0375, 0.0693), (0.0660, -0.0124, 0.0835)),  # the arm out from it,
    ((-0.0170, -0.0628, 0.0693), (0.0845, -0.0365, 0.0891)),  # and the cradle the D415 is screwed to
    ((-0.0148, -0.0851, 0.0708), (0.0848, -0.0583, 0.0951)),  # the D415
    ((-0.0424, -0.0375, 0.0774), (0.0424, 0.0375, 0.1824)),  # the 2F-85's mount and housing
)
"""The tool's bounds in the flange frame [m], without the fingers: what of it may touch the door (grown by ``HAND_MARGIN``). The
D415's bracket is three boxes round its CAD's parts (``tool_meshes.py`` splits it the same way): its one box round the whole
was 224 cm3 against their 138, and stood up to 55 mm past it on the side away from the camera. The 2F-85's housing is the
last."""
FINGERS = np.array([
    [0.0322, -0.0570, -0.0407, 0.2053, 0.2490, -0.0731, -0.0072, 0.1380, 0.2498],
    [0.1000, -0.0545, -0.0382, 0.2071, 0.2509, -0.0706, -0.0072, 0.1397, 0.2516],
    [0.2000, -0.0506, -0.0342, 0.2096, 0.2534, -0.0683, -0.0072, 0.1398, 0.2542],
    [0.3000, -0.0466, -0.0300, 0.2117, 0.2556, -0.0682, -0.0072, 0.1398, 0.2564],
    [0.4000, -0.0424, -0.0256, 0.2136, 0.2575, -0.0678, -0.0072, 0.1398, 0.2583],
    [0.5000, -0.0380, -0.0211, 0.2151, 0.2591, -0.0672, -0.0072, 0.1398, 0.2598],
    [0.6000, -0.0336, -0.0165, 0.2162, 0.2603, -0.0664, -0.0072, 0.1398, 0.2610],
    [0.7000, -0.0290, -0.0118, 0.2170, 0.2611, -0.0655, -0.0072, 0.1398, 0.2619],
    [0.8000, -0.0244, -0.0070, 0.2174, 0.2616, -0.0643, -0.0063, 0.1398, 0.2623],
    [0.9000, -0.0197, -0.0022, 0.2175, 0.2617, -0.0630, -0.0015, 0.1398, 0.2625],
    [0.9604, -0.0172, -0.0003, 0.2175, 0.2615, -0.0621, 0.0004, 0.1398, 0.2622],
])  # fmt: skip
"""The right finger in the flange frame [m] by closure (column 0): its casing's rigid core (x low, x high, z low, z high; y
within +-:data:`CORE_Y`) and the bounds of all its links and its casing (likewise; y within +-:data:`FINGER_Y`). The left
finger is its mirror in x. ``test_hand_table.py`` poses the MuJoCo hand at each closure and holds this table to it."""
CORE_Y, FINGER_Y = 0.0173, 0.0195

_GLASS_FRONT = GLASS_X0 + GLASS[0]
_BAR_X, _BAR_Y = HANDLE_X, HANDLE_Y
_BAR_IN = HANDLE_R / math.sqrt(2.0)
_DOOR_GLASS = GLASS_BOX
_DOOR_FOOT = ((_GLASS_FRONT, _BAR_Y - HANDLE_R, HANDLE_FOOT_Z0), (_BAR_X + HANDLE_R, _BAR_Y + HANDLE_R, HANDLE_Z0))
DOOR_SOLID = _boxes(
    _DOOR_GLASS,
    _DOOR_FOOT,
    ((_BAR_X - _BAR_IN, _BAR_Y - _BAR_IN, HANDLE_Z0), (_BAR_X + _BAR_IN, _BAR_Y + _BAR_IN, HANDLE_Z0 + HANDLE_H)),
)
"""The door, shut, in the printer frame [m]: its glass, the handle's foot and the square inside the handle's bar."""
DOOR_ENVELOPE = _boxes(
    _DOOR_GLASS,
    _DOOR_FOOT,
    ((_BAR_X - HANDLE_R, _BAR_Y - HANDLE_R, HANDLE_Z0), (_BAR_X + HANDLE_R, _BAR_Y + HANDLE_R, HANDLE_Z0 + HANDLE_H)),
)
"""The door's bounds, shut: the glass, the foot and the square round the bar."""
_DOOR_BOUND_C = (DOOR_ENVELOPE[:, 0].min(0) + DOOR_ENVELOPE[:, 1].max(0)) / 2
_DOOR_BOUND_H = (DOOR_ENVELOPE[:, 1].max(0) - DOOR_ENVELOPE[:, 0].min(0)) / 2
DOOR_REACH = float(np.hypot(DOOR_ENVELOPE[:, :, 0] - HINGE[0], DOOR_ENVELOPE[:, :, 1] - HINGE[1]).max())
"""The farthest any of the door is from the hinge's axis [m]: the handle foot's far corner."""
_GLASS_DX = GLASS_BOX[1][0] - HINGE[0]
_PIN_STUB = math.hypot(_GLASS_DX, HINGE[1] - GLASS_Y0)
"""The glass's front face is ``_GLASS_DX`` in front of the pin's axis, and its hinge-side strip reaches ``_PIN_STUB`` [m]
behind the pin along the front (the corner), so within that of the pin the door is at every angle."""


def hand_boxes(lo: np.ndarray, hi: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """The tool's boxes in the flange frame, ``[S, n, 2, 3]``, with the gripper anywhere in each closure range ``lo [S]`` ..
    ``hi [S]``: those the door certainly cannot pass through and whether each is there (the casings' cores are not when the
    range is wider than they are), those that may touch it, and the gap between the casings where the handle is held (``[S, 2,
    3]``; empty when the gripper may be fully open)."""
    lo, hi = np.minimum(lo, hi), np.maximum(lo, hi)
    n_s = len(lo)
    cs = lo[:, None] + np.linspace(0.0, 1.0, 6)[None] * (hi - lo)[:, None]
    f = np.stack([np.interp(cs, FINGERS[:, 0], FINGERS[:, i]) for i in range(1, 9)], -1)  # [S, 6, 8]
    # the casing's core at every closure of the range, and the finger at any
    x0, x1, z0, z1 = f[..., 0].max(1), f[..., 1].min(1), f[..., 2].max(1), f[..., 3].min(1)
    e0, e1, ez0, ez1 = f[..., 4].min(1), f[..., 5].max(1), f[..., 6].min(1), f[..., 7].max(1)
    cy, fy = np.full(n_s, CORE_Y), np.full(n_s, FINGER_Y)

    def pair(a, b, y, za, zb):  # the right finger's box and its mirror, the left's [S, 2, 2, 3]
        right = np.stack([np.stack([a, -y, za], -1), np.stack([b, y, zb], -1)], 1)
        left = np.stack([np.stack([-b, -y, za], -1), np.stack([-a, y, zb], -1)], 1)
        return np.stack([right, left], 1)

    inset = np.array([HAND_INSET, -HAND_INSET])[None, None, :, None]
    solid = np.concatenate([np.broadcast_to(TOOL_SOLID, (n_s, *TOOL_SOLID.shape)), pair(x0, x1, cy, z0, z1) + inset], 1)
    there = np.ones(solid.shape[:2], dtype=bool)
    there[:, len(TOOL_SOLID) :] = ((x1 - x0 > 2 * HAND_INSET) & (z1 - z0 > 2 * HAND_INSET))[:, None]
    grow = np.array([-HAND_MARGIN, HAND_MARGIN])[None, None, :, None]
    envelope = np.concatenate(
        [np.broadcast_to(TOOL_ENVELOPE, (n_s, *TOOL_ENVELOPE.shape)), pair(e0, e1, fy, ez0, ez1)], 1
    )
    inner = f[..., 1].min(1)  # the right casing's inner face, the farthest out it may be
    gap = np.stack([np.stack([inner, -cy, f[..., 2].min(1)], -1), np.stack([-inner, cy, f[..., 3].max(1)], -1)], 1)
    gap = gap + grow[:, 0]
    gap[hi < RELEASE_OPEN] = np.array([[1.0, 1.0, 1.0], [-1.0, -1.0, -1.0]])  # may be fully open: holds nothing
    return solid, there, envelope + grow, gap


_TOOL_BOUNDS = hand_boxes(np.zeros(1), np.ones(1))[2][0]
_TOOL_FAR = np.where(
    np.array(np.meshgrid([0, 1], [0, 1], [0, 1])).reshape(3, -1).T[None] == 0,
    _TOOL_BOUNDS[:, None, 0],
    _TOOL_BOUNDS[:, None, 1],
).reshape(-1, 3)
"""The corners of the tool's bounds with the gripper anywhere, in the flange frame [m]: a rigid move of the flange moves no
point of the tool farther than the farthest of these."""

_I1, _I2 = [1, 2, 0], [2, 0, 1]


def _overlap(t: np.ndarray, a: np.ndarray, M: np.ndarray, h: np.ndarray) -> np.ndarray:
    """Whether a box along the axes (half sizes ``a [..., 3]``) and a turned box (its axes the columns of ``M [..., 3, 3]``,
    half sizes ``h [..., 3]``, its centre ``t [..., 3]`` from the first's) overlap: the separating-axis test, broadcast."""
    A = np.abs(M) + 1e-9
    out = np.all(np.abs(t) <= a + (A * h[..., None, :]).sum(-1), -1)  # the first box's faces
    out &= np.all(np.abs((t[..., :, None] * M).sum(-2)) <= (a[..., :, None] * A).sum(-2) + h, -1)  # the second's
    tl = t[..., _I2, None] * M[..., _I1, :] - t[..., _I1, None] * M[..., _I2, :]  # the edges' crosses, [..., i, j]
    ra = a[..., _I1, None] * A[..., _I2, :] + a[..., _I2, None] * A[..., _I1, :]
    rb = h[..., None, _I1] * A[..., :, _I2] + h[..., None, _I2] * A[..., :, _I1]
    return out & np.all(np.abs(tl) <= ra + rb, (-1, -2))


class Contact(NamedTuple):
    """The tool against the door at every cell of :data:`DOOR_CELLS`: where the door would overlap the tool's solid, where
    it may touch the tool, and where the handle's bar would be between the fingers (empty when they may be fully open)."""

    solid: np.ndarray
    touch: np.ndarray
    grip: np.ndarray


class DoorSweep:
    """The door at every cell of :data:`DOOR_CELLS`, about this printer's hinge (computed once), set against the tool."""

    def __init__(self, printer: PrinterPose) -> None:
        self.printer = printer
        th = np.radians(DOOR_CELLS)
        c, s = np.cos(th), np.sin(th)
        R = np.zeros((len(th), 3, 3))  # the door's axes in the printer frame: the shut door turned about -z
        R[:, 0, 0], R[:, 1, 0], R[:, 0, 1], R[:, 1, 1], R[:, 2, 2] = c, -s, s, c, 1.0
        self.R = R
        hinge = np.array([HINGE[0], HINGE[1], 0.0])

        def turned(p):  # points of the shut door [..., 3] -> [K, ..., 3]
            return hinge + np.einsum("kij,...j->k...i", R, np.asarray(p) - hinge)

        self.hinge = hinge
        bar = np.array([[_BAR_X, _BAR_Y, HANDLE_Z0 + f * HANDLE_H] for f in (0.0, 0.5, 1.0)])
        self.bar = turned(bar)  # [K, 3, 3]

    def _windows(self, centres: np.ndarray, radius: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """For balls (centres ``[..., 3]`` in the printer frame, radii broadcast to them), the first and last cell at which any
        of the door may reach into each (the last under the first: none)."""
        k = len(DOOR_CELLS)
        rx, ry, z = centres[..., 0] - HINGE[0], centres[..., 1] - HINGE[1], centres[..., 2]
        rho = np.hypot(rx, ry)
        near = rho - radius
        half = np.degrees(np.arcsin(np.clip(radius / np.maximum(rho, 1e-9), 0.0, 1.0)))
        beta = np.degrees(np.arctan2(ry, rx))
        # a point of the door at psi in the shut door's frame about the hinge (the glass's psi 85-90 deg beyond 0.05 m out;
        # the handle's 77-90; the glass's strip behind the pin is within _PIN_STUB, taken as every angle) is at
        # psi - door in the printer's: the door at psi - beta reaches it
        slack = _GLASS_DX + 0.0005
        psi_lo = np.minimum(75.0, np.degrees(np.arccos(np.clip(slack / np.maximum(near, slack), 0.0, 1.0))))
        a, b = psi_lo - beta - half, 90.0 - beta + half
        shift = 360.0 * np.floor(((a + b) / 2 + 180.0) / 360.0)
        a, b = a - shift, b - shift
        i0 = np.clip(np.floor(a / 0.5), 0, k).astype(np.int64)
        i1 = np.clip(np.ceil(b / 0.5), -1, k - 1).astype(np.int64)
        every = (near < _PIN_STUB + 0.001) | (b - a > 180.0)
        i0, i1 = np.where(every, 0, i0), np.where(every, k - 1, i1)
        out = (near > DOOR_REACH) | (z + radius < GLASS_Z0) | (z - radius > GLASS_BOX[1][2])
        return i0, np.where(out, -1, i1)

    def _hits(
        self, boxes: np.ndarray, there: np.ndarray, door: np.ndarray, Rf: np.ndarray, pf: np.ndarray
    ) -> np.ndarray:
        """``[S, K]``: the cells at which any of the door's ``door`` boxes (the shut door's, printer frame) overlap any of each
        pose's ``boxes [S, n, 2, 3]`` (flange frame) that is ``there [S, n]``, the flange at ``Rf [S, 3, 3]``, ``pf [S, 3]``
        (printer frame)."""
        n_s, n_b, k = boxes.shape[0], boxes.shape[1], len(DOOR_CELLS)
        hit = np.zeros((n_s, k), dtype=bool)
        centres = pf[:, None] + np.einsum("sij,sbj->sbi", Rf, boxes.mean(2))
        halves = (boxes[:, :, 1] - boxes[:, :, 0]) / 2
        i0, i1 = self._windows(centres, np.linalg.norm(halves, axis=-1))
        counts = np.where(there, np.maximum(0, i1 - i0 + 1), 0).ravel()
        total = int(counts.sum())
        if not total:
            return hit
        sb = np.repeat(np.arange(n_s * n_b), counts)
        ki = np.repeat(i0.ravel(), counts) + np.arange(total) - np.repeat(np.cumsum(counts) - counts, counts)
        si, bi = sb // n_b, sb % n_b
        Rk = self.R[ki]  # each pair's door axes: its box goes into the shut door's frame
        c = np.einsum("pji,pj->pi", Rk, centres[si, bi] - self.hinge) + self.hinge
        M = np.einsum("pji,pjk->pik", Rk, Rf[si])
        h = halves[si, bi]
        near = _overlap(c - _DOOR_BOUND_C, _DOOR_BOUND_H, M, h)  # the door's bounds first
        if not near.any():
            return hit
        c, M, h, si, ki = c[near], M[near], h[near], si[near], ki[near]
        ov = _overlap(c[:, None] - door.mean(1), (door[:, 1] - door[:, 0]) / 2, M[:, None], h[:, None]).any(1)
        hit[si[ov], ki[ov]] = True
        return hit

    def contacts(self, qs: np.ndarray, lo, hi) -> list[Contact]:
        """The tool at each of joints ``qs [S, 6]`` against the door, the gripper anywhere in each closure range ``lo`` .. ``hi``
        (``[S]``, or one for all)."""
        qs = np.atleast_2d(np.asarray(qs, dtype=np.float64))
        n_s = len(qs)
        F = fk_frames(qs)[6]
        p = self.printer
        Rz = np.array([[p.c, p.s, 0.0], [-p.s, p.c, 0.0], [0.0, 0.0, 1.0]])  # base -> printer
        Rf, pf = Rz @ F[:, :3, :3], p.to_local(F[:, :3, 3])
        solid_boxes, there, envelope_boxes, gap = hand_boxes(
            np.broadcast_to(np.asarray(lo, dtype=np.float64), (n_s,)),
            np.broadcast_to(np.asarray(hi, dtype=np.float64), (n_s,)),
        )
        solid = self._hits(solid_boxes, there, DOOR_SOLID, Rf, pf)
        touch = self._hits(envelope_boxes, np.ones(envelope_boxes.shape[:2], dtype=bool), DOOR_ENVELOPE, Rf, pf) | solid
        local = np.einsum("kpi,sij->skpj", self.bar, Rf) - np.einsum("si,sij->sj", pf, Rf)[:, None, None]
        grip = np.all((local >= gap[:, None, None, 0]) & (local <= gap[:, None, None, 1]), -1).any(-1)
        return [Contact(a, b, g) for a, b, g in zip(solid, touch, grip, strict=True)]


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """The runs of True in ``mask``: (first, last) cell of each."""
    d = np.diff(np.concatenate([[0], mask.astype(np.int8), [0]]))
    return list(zip(np.flatnonzero(d == 1).tolist(), (np.flatnonzero(d == -1) - 1).tolist(), strict=True))


@dataclass(frozen=True)
class DoorSpan:
    """Where the door may be, for the clearance guard: the cells of :data:`DOOR_CELLS` it may be at (``may``), and the tool's
    :class:`Contact` when it was last moved (which side of the tool the door is on). The door has friction and moves only when
    the arm moves it: the tool pushes it out of its way -- it cannot pass through the tool -- or the fingers drag it by the
    handle's bar held between them. A camera sighting narrows it."""

    may: np.ndarray
    last: Contact

    @classmethod
    def start(cls, may: np.ndarray, contact: Contact) -> DoorSpan:
        """The door anywhere in ``may``, the tool making ``contact``. Where the tool's solid parts overlap it (a hand already
        pressing the door, its shapes a little off), the first move pushes it out."""
        return cls(np.asarray(may, dtype=bool), contact)

    def seen(self, lo: float, hi: float) -> DoorSpan:
        """A sighting: the door is within [lo, hi] deg. Where it contradicts what the span holds, the span takes both."""
        band = (DOOR_CELLS >= lo) & (DOOR_CELLS <= hi)
        both = self.may & band
        return DoorSpan(both if both.any() else self.may | band, self.last)

    def moved(self, c: Contact) -> DoorSpan:
        """The tool has moved (at most :data:`STEP_MOVE`) to where it makes contact ``c``. Within the tool's bounds the
        door may be anywhere between its solid parts and the bounds' edges; a solid part that has come over it pushed it
        out the side it was on (both, when that is not known), against the next part or the bounds' edge, or pressed it
        shut or fully open at the ends of its travel."""
        n = len(self.may)
        may = self.may.copy()
        held = may & self.last.grip
        if held.any() and c.grip.any():  # the fingers may hold the handle: the door goes with them, or slips on the way
            idx = np.flatnonzero(held | c.grip)
            may[idx[0] : idx[-1] + 1] = True
        out = may & ~c.solid
        free = c.touch & ~c.solid
        stretch = np.zeros(n, dtype=int)  # each free cell of the bounds: its stretch, 1, 2, ..., between solid parts
        for i, (a, b) in enumerate(_runs(free)):
            stretch[a : b + 1] = i + 1
        before = _runs(self.last.solid)

        def land(j: int) -> None:  # the door may be anywhere in the free stretch at cell j (just there, out of bounds)
            if stretch[j]:
                out[stretch == stretch[j]] = True
            else:
                out[j] = True

        for a, b in _runs(c.solid):
            hit = np.flatnonzero(may[a : b + 1]) + a
            if not len(hit):
                continue
            # this part a step ago: the parts it overlaps, else those beside it
            near = [p for p in before if p[0] <= b and p[1] >= a] or [
                p for p in before if p[0] <= b + 4 and p[1] >= a - 4
            ]
            lo, hi = (min(p[0] for p in near), max(p[1] for p in near)) if near else (-1, n)
            # a door pressed shut (or fully open) by the part stays so: the part cannot push it the other way
            up = any(j > 0 and (hi < j or lo <= j <= hi) for j in hit)
            down = any(j < n - 1 and (lo > j or lo <= j <= hi) for j in hit)
            if down:
                if a == 0:
                    out[0] = True  # pressed shut
                else:
                    land(a - 1)
            if up:
                if b == n - 1:
                    out[n - 1] = True  # fully open
                else:
                    land(b + 1)
        out |= np.isin(
            stretch, stretch[may & free]
        )  # within the bounds: anywhere between their edges and the solid parts
        for e0, e1 in _runs(c.touch):  # bounds with no solid part: the door may have been pushed anywhere along them
            if not c.solid[e0 : e1 + 1].any() and may[e0 : e1 + 1].any():
                out[e0 : e1 + 1] = True
        return DoorSpan(out, c)

    def along(self, sweep: DoorSweep, path: np.ndarray, closure) -> tuple[DoorSpan, np.ndarray]:
        """Moved along the arm's path (joints ``[n, 6]``, straight in joint space from each to the next), in steps of at most
        :data:`STEP_MOVE` of the tool, the gripper going from each ``closure [n]`` to the next. Returns the span at the path's
        end and every cell the door may be at somewhere along it."""
        path = np.atleast_2d(np.asarray(path, dtype=np.float64))
        closure = np.broadcast_to(np.asarray(closure, dtype=np.float64), (len(path),))
        F = fk_frames(path)[6]
        far = F[:, None, :3, 3] + np.einsum("nij,pj->npi", F[:, :3, :3], _TOOL_FAR)
        qs, cs = [path[:1]], [closure[:1]]
        for i in range(len(path) - 1):
            move = float(np.linalg.norm(far[i + 1] - far[i], axis=-1).max()) + 0.045 * abs(closure[i + 1] - closure[i])
            steps = math.ceil(move / STEP_MOVE)
            if steps:
                f = np.linspace(0.0, 1.0, steps + 1)[1:]
                qs.append(path[i] + f[:, None] * (path[i + 1] - path[i]))
                cs.append(closure[i] + f * (closure[i + 1] - closure[i]))
        qs, cs = np.concatenate(qs), np.concatenate(cs)
        before = np.r_[cs[:1], cs[:-1]]  # each step: the closures it passes through
        span, ever = self, self.may.copy()
        for c in sweep.contacts(qs, np.minimum(cs, before), np.maximum(cs, before)):
            span = span.moved(c)
            ever |= span.may
            time.sleep(0)  # let the exec thread's guard have the GIL between steps
        return span, ever

    def hull(self) -> tuple[float, float] | None:
        """The least and the most the door may be open [deg] (None: nowhere, which the guard treats as everywhere)."""
        idx = np.flatnonzero(self.may)
        return None if not len(idx) else (float(DOOR_CELLS[idx[0]]), float(DOOR_CELLS[idx[-1]]))

    def ranges(self) -> list[list[float]]:
        """Where the door may be, as [from, to] deg ranges."""
        return [[float(DOOR_CELLS[a]), float(DOOR_CELLS[b])] for a, b in _runs(self.may)]


# ---------------------------------------------------------------- the policy's own rules: config, finish, sightings


@dataclass(frozen=True)
class RuntimeConfig:
    """Our side's rules for one policy: the keys of ur5-VLA's policy yaml that the pipeline reads. Every key has a
    default. ``DEPLOY.md`` has the table with each key's source."""

    max_off_circle_m: float = 0.03
    """A sighting whose ray passes further than this from the handle's circle is rejected. 30 mm: on 4 real 21900
    runs (wrist camera) the accepted sightings sat a median 2 mm, p95 10.6 mm off, the real handle was rejected at 18-21 mm
    by the old 15 mm, and false blobs sat over 100 mm."""
    jump_rate_deg_s: float = 100.0
    """The door's top rate for the jump gate [deg/s]: the training's door moves under 50 deg/s 99.9% of the time, its
    brief kicks to about 95."""
    jump_slack_deg: float = 10.0
    """Added to the jump gate's allowance: the estimate's noise (the training's 5-10 mm of handle noise is 1-2 deg)."""
    sighting_door_range_deg: tuple[float, float] = (-10.0, 130.0)
    """A sighting that puts the door outside this is rejected (the circle's 0 to 120 deg, with margin for the pose)."""
    range_m: dict[str, tuple[float, float]] = field(default_factory=lambda: dict(CAM_RANGE))
    """Per camera name, the depth along its optical axis a sighting must lie in (the training's wrist 0.20-1.20 m, base
    0.30-2.50 m)."""
    release_late_s: float = 3.0
    """``release`` policies: seconds after the door first reaches 90 deg that the hand has to clear in, or the episode
    ends as ``release_late``. A BACKSTOP for a ``released`` that never fires (a stale or biased estimate), far under the
    training's 15 s (:data:`RELEASE_MAX`): after the true clear the hand comes back inside the clear line 1.5 s at the
    earliest and grips again at about 4 s. Over 1269 simulated 26400 episodes on the camera feed (seeds 9101, 9102) the
    estimate's first 90 deg to the true clear took median 1.7 s, p99 2.3 s; 3 s ends 4 of them (0.3%) early, the slow tail
    at 3.7, 8.5, 11.0 and 20.3 s, and an early end only stops the arm. ``DEPLOY.md`` section 8."""
    timeout_s: float | None = None
    """The episode's length if it does not finish, counted from the first real policy step (after the start check). None: the
    training's, 55 s for an opener whose door never opens (``door_env_free.MAX_STEPS``), 40 s for a closer (``CLOSE_MAX_STEPS``)."""
    confirm_sightings: int = 2
    """The door angle every finish rule uses is the LOWEST of this many latest accepted sightings, from distinct camera
    frames; until that many exist nothing but ``timeout`` finishes. 2: the user's rule ("two observations should be
    sufficient"); 1 is the old rule (the latest sighting). The policy's inputs always use the latest sighting."""
    start_check: bool = True
    """False: no start check (the policy acts from the first observation, as before)."""
    running_check: bool = False
    """True: the running check (``running_off_circle_max_m``). Off by default: on real run 220954 (pose measured by touch) the
    wrist camera put the handle 22-24 mm off the circle in every frame for a second (9-10 s); fed at 0.1 s the window median
    reached 23 mm and ended the run, fed at ur5-VLA's 0.2 s it stayed at 10 mm, and the run with the wrong (nominal) pose sat
    at 24 mm. Its verdict depends on the frame rate and does not separate a good pose from a wrong one."""
    start_offset_max_m: float = 0.025
    """The start check: the median, over the first ``start_sightings`` frames, of how far the shut handle is seen from where
    the configured printer pose puts it (:meth:`PrinterPose.shut_offset`, horizontal) must not exceed this, or the episode ends
    ``printer_pose_off`` before any motion. 25 mm: the four real 21900 runs sat at 10-18 mm (a steady 14 mm of it the camera's
    and the handle's own, the same on both poses), the run with the nominal pose at 34 mm, and from the simulator the 26400
    opens the door in 97-100% of episodes and stays within the force limits in 85-95% up to an error of 2 cm across the sight, and
    falls from there (``DEPLOY.md`` section 15)."""
    start_sightings: int = 3
    """How many camera frames the start check waits for (it holds the arm still meanwhile)."""
    start_timeout_s: float = 1.5
    """Host seconds the start check waits at most; with fewer than ``start_sightings`` frames it judges those it has, and with
    none it ends ``handle_not_seen``."""
    running_off_circle_max_m: float = 0.020
    """The running check: the median off-circle distance of the last ``running_window`` accepted sightings must not exceed this
    (else ``printer_pose_off``). The accepted sightings are within ``max_off_circle_m`` of the circle by construction. On the four
    real 21900 runs the window median reached at most 16.1 mm (the hand at the door, the arm moving; the accepted sightings' median
    over a run 2 mm, p95 10.6), on the nominal-pose run it sat at 24 mm throughout. A backstop for a printer that moves mid-run: the
    start check is what catches a wrong pose. Read only with ``running_check`` (off by default)."""
    running_window: int = 10
    """Accepted sightings the running median is over."""
    close_press_n: float = 5.0
    """Closers: the push back on the hand [N], along the printer's front normal, that is a press on the shut door when the
    fingertip is also within ``close_press_s_m`` of the printer's front and still. On 1024 simulated episodes of
    ppo_door_c9_press 4000 (hand-over and fresh starts, the training's printer estimate; scratchpad c11/rules2.py), with
    ``close_still_m`` 2 mm and one step: the press latched in 39% of the episodes the simulator cleared and in 0.4% that never
    shut; with the camera too, 59% and 0.8%. The rest end ``clear_unconfirmed``: the policy presses the shut door in about a
    third of its episodes."""
    close_press_steps: int = 1
    """Closers: consecutive steps of that press that latch 'the door is shut'."""
    close_press_s_m: float = 0.09
    """Closers: the furthest out [m, from the printer's origin along its front normal] the fingertip may be for a press to count
    (the shut door's handle front is 0.066 m out, the glass 0.016 m)."""
    close_still_m: float = 0.002
    """Closers: the most the fingertip may move along the front normal in a step [m] for a press to count: a door still swinging
    gives way."""
    close_seen_deg: float = 3.0
    """Closers: the camera's alternative to a press: the HIGHEST of the last ``confirm_sightings`` accepted sightings at or under
    this [deg] latches 'the door is shut'."""
    close_near_s_m: float = 0.12
    """Closers: a hand that has been this close to the printer's front [m, fingertip along its normal] and is then clear
    without a latched shut ends ``clear_unconfirmed``: the policy's own end, the door's state unknown."""
    close_late_s: float = 15.0
    """Closers: seconds after the shut is latched that the hand has to clear in (the training's ``CLOSE_MAX``), else
    ``close_late``."""

    def __post_init__(self) -> None:
        if not (self.max_off_circle_m > 0 and self.jump_rate_deg_s > 0 and self.jump_slack_deg >= 0):
            raise ValueError("max_off_circle_m and jump_rate_deg_s must be > 0, jump_slack_deg >= 0")
        if not self.sighting_door_range_deg[0] < self.sighting_door_range_deg[1]:
            raise ValueError("sighting_door_range_deg must be [low, high]")
        if not (self.release_late_s > 0 and (self.timeout_s is None or self.timeout_s > 0) and self.close_late_s > 0):
            raise ValueError("release_late_s, close_late_s and timeout_s must be > 0")
        if not (self.close_press_n > 0 and self.close_press_steps >= 1 and self.close_still_m > 0):
            raise ValueError("close_press_n and close_still_m must be > 0, close_press_steps >= 1")
        if self.confirm_sightings < 1 or self.start_sightings < 1 or self.running_window < 1:
            raise ValueError("confirm_sightings, start_sightings and running_window must be >= 1")
        if not (self.start_offset_max_m > 0 and self.start_timeout_s > 0 and self.running_off_circle_max_m > 0):
            raise ValueError("start_offset_max_m, start_timeout_s and running_off_circle_max_m must be > 0")
        for name, (near, far) in self.range_m.items():
            if not 0 <= near < far:
                raise ValueError(f"range_m[{name!r}] must be [near, far] in metres")

    @classmethod
    def keys(cls) -> set[str]:
        return set(cls.__dataclass_fields__)

    @classmethod
    def from_dict(cls, d: dict[str, Any] | None) -> RuntimeConfig:
        d = dict(d or {})
        unknown = set(d) - cls.keys()
        if unknown:
            raise ValueError(f"unknown keys {sorted(unknown)}; known: {sorted(cls.keys())}")
        if "sighting_door_range_deg" in d:
            d["sighting_door_range_deg"] = tuple(float(v) for v in d["sighting_door_range_deg"])
        if "range_m" in d:
            d["range_m"] = {**CAM_RANGE, **{k: tuple(float(x) for x in v) for k, v in d["range_m"].items()}}
        return cls(**d)


class Sensors(NamedTuple):
    """What ur5-VLA measures for one policy step. ``q`` joints [rad]; ``closure`` the gripper, 0 open .. 0.98 shut on
    nothing; ``ft`` the latest raw Axia80 reading ``[6]``; ``ft_min``, ``ft_max`` its per-axis extremes over the samples since
    the last step ``[6]``; ``t`` [s] the policy's clock (the one ``look``'s ``t_capture`` is on); ``qd`` the measured joint speeds
    [rad/s, host clock], read with ``q`` (the 75 inputs need them; :class:`Runner` puts them on the policy's clock)."""

    q: np.ndarray
    closure: float
    ft: np.ndarray
    ft_min: np.ndarray
    ft_max: np.ndarray
    t: float
    qd: np.ndarray | None = None


@dataclass(frozen=True)
class Verdict:
    """One sighting's fate. ``reason`` is None when accepted, else ``no_hit`` (the ray misses the handle's plane),
    ``out_of_range`` (depth along the optical axis outside ``range_m``), ``off_circle``, ``out_of_door_range``,
    ``stale`` (older than the last accepted one) or ``too_fast`` (the door moved further than ``jump_rate_deg_s`` x the time
    since the last accepted sighting, plus the slack, allows)."""

    accepted: bool
    reason: str | None = None
    off_circle_m: float | None = None
    depth_m: float | None = None
    door_deg: float | None = None
    jump_deg: float | None = None
    allowed_deg: float | None = None
    point: np.ndarray | None = None

    def as_dict(self) -> dict[str, Any]:
        return {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in self.__dict__.items()}


@dataclass
class Step:
    """One :meth:`Runner.step`. ``why`` is None while the episode goes on; then ``q_targets`` ``[horizon, 6]`` and
    ``gripper`` ``[horizon]`` are the chunk. On a reason they are None: hold, send nothing more."""

    why: str | None
    q_targets: np.ndarray | None = None
    gripper: np.ndarray | None = None
    x: np.ndarray | None = None
    a: np.ndarray | None = None
    reanchored: int = 0
    checks: dict[str, Any] = field(default_factory=dict)
    hold: bool = False
    """The start check is still collecting sightings: no policy step was taken, no targets. The caller holds the arm still
    (targets at its measured joints, gripper unchanged)."""


class StartVerdict(NamedTuple):
    """The start check's state: ``waiting`` (more frames wanted), else ``reason`` (None: the pose passes, ``printer_pose_off``
    or ``handle_not_seen``); ``offset_m`` the median offset of the ``n`` frames judged (None: none)."""

    waiting: bool
    reason: str | None
    offset_m: float | None
    n: int


class PoseCheck:
    """Whether the printer pose in the config is where the printer is, from the wrist camera. Two checks, one state:

    * the START check: before the policy acts, the arm held still, the first ``start_sightings`` frames each give the smallest
      :meth:`PrinterPose.shut_offset` over its blobs; their median against ``start_offset_max_m``;
    * the RUNNING check: the median off-circle distance of the last ``running_window`` accepted sightings against
      ``running_off_circle_max_m``.
    """

    def __init__(self, cfg: RuntimeConfig) -> None:
        self.cfg = cfg
        self.reset()

    def reset(self) -> None:
        self.frames: list[tuple[float, float]] = []
        """(capture time, offset [m]) of the start check's frames, at most ``start_sightings``."""
        self.window: collections.deque[float] = collections.deque(maxlen=self.cfg.running_window)
        self.done: StartVerdict | None = None

    def note_frame(self, t_capture: float, offset_m: float) -> None:
        """A blob's offset in the frame captured at ``t_capture``: a frame's value is the smallest over its blobs."""
        if self.done is not None:
            return
        if self.frames and t_capture == self.frames[-1][0]:
            self.frames[-1] = (self.frames[-1][0], min(self.frames[-1][1], float(offset_m)))
        elif len(self.frames) < self.cfg.start_sightings and (not self.frames or t_capture > self.frames[-1][0]):
            self.frames.append((float(t_capture), float(offset_m)))

    def start(self, elapsed_s: float) -> StartVerdict:
        """The verdict after ``elapsed_s`` host seconds in the check; once it is not ``waiting`` it stays."""
        if self.done is not None:
            return self.done
        n = len(self.frames)
        if n < self.cfg.start_sightings and elapsed_s < self.cfg.start_timeout_s - 1e-9:
            return StartVerdict(True, None, None, n)
        if n == 0:
            self.done = StartVerdict(False, "handle_not_seen", None, 0)
        else:
            med = float(np.median([o for _, o in self.frames]))
            self.done = StartVerdict(False, "printer_pose_off" if med > self.cfg.start_offset_max_m else None, med, n)
        return self.done

    def note_accepted(self, off_circle_m: float) -> None:
        self.window.append(float(off_circle_m))

    def running(self) -> tuple[str | None, float | None]:
        """``("printer_pose_off", median)`` once the window is full and its median is over the limit; else ``(None, median)``."""
        if not self.window:
            return None, None
        med = float(np.median(self.window))
        full = len(self.window) >= self.cfg.running_window
        return ("printer_pose_off" if full and med > self.cfg.running_off_circle_max_m else None), med


class Finish:
    """When the policy's episode is over, by its own goal: ``check`` each step, ``None`` while it goes on, else why.

    The door angle is the confirmed one (the lowest of the last ``confirm_sightings`` accepted sightings; none until there are that many).

    * ``opened`` (no release; 15900, 21900): ``"opened"`` the first step the door reaches :data:`SUCCESS_DEG`, then
      ``"timeout"`` at the config's ``timeout_s``;
    * ``released`` (``args.release``; 26400): ``"released"`` (:func:`released` on the estimate), ``"release_late"`` the config's
      ``release_late_s`` after the door first reached 90 deg, ``"timeout"``.
    * ``closed`` (``args.close``): no door sensor, so the shut is latched from what the cell measures: a press on the shut door
      (``close_press_*``: the push back on the hand along the front normal, the fingertip at the printer's front and still), or
      the camera (the highest of the last ``confirm_sightings`` sightings at or under ``close_seen_deg``). Then ``"closed"`` the
      first step the fingertip is :data:`CLOSE_CLEAR` out (the simulator's clear), ``"close_late"`` ``close_late_s`` after the
      latch, ``"timeout"``. :attr:`how` says which evidence latched it. A hand clear with nothing latched, after it was at the
      door (``close_near_s_m``), ends ``"clear_unconfirmed"``: past its training's end the policy has no goal, and the door may
      be shut or ajar.
    """

    KINDS = ("opened", "released", "closed")

    def __init__(self, kind: str, cfg: RuntimeConfig, printer: PrinterPose) -> None:
        if kind not in self.KINDS:
            raise ValueError(f"finish kind {kind!r}: one of {self.KINDS}")
        self.kind, self.cfg, self.printer = kind, cfg, printer
        self.reset()

    @classmethod
    def for_settings(cls, settings: dict, cfg: RuntimeConfig, printer: PrinterPose) -> Finish:
        args = settings.get("args", {})
        if args.get("close"):
            return cls("closed", cfg, printer)
        return cls("released" if args.get("release") else "opened", cfg, printer)

    @property
    def timeout_s(self) -> float:
        if self.cfg.timeout_s is not None:
            return self.cfg.timeout_s
        return CLOSE_EPISODE_S if self.kind == "closed" else EPISODE_S

    def reset(self) -> None:
        self.t_start: float | None = None
        self.t_event: float | None = None
        """When the door first opened (an opener) or was first known shut (a closer): latched."""
        self.how: str | None = None
        """A closer: what latched the shut, ``"press"`` or ``"camera"``."""
        self._press_run = 0
        self._s_prev: float | None = None
        self._near = False

    def check(
        self,
        q: np.ndarray,
        closure: float,
        t: float,
        door_deg: float | None,
        push_n: float | None = None,
        door_high: float | None = None,
    ) -> str | None:
        """``door_deg``: the door angle the openers' rules use (the lowest of the last ``confirm_sightings`` accepted sightings),
        None until that many exist: then only ``timeout`` can end the episode. ``t_start`` is the first call's ``t``. A closer
        also takes ``push_n``, the compensated push back on the hand along the printer's front normal [N], and ``door_high``,
        the highest of the last ``confirm_sightings`` sightings (None until that many)."""
        if self.kind == "closed":
            return self._check_closed(q, float(t), push_n, door_high)
        if door_deg is None:
            door_deg = -math.inf
        if self.t_start is None:
            self.t_start = float(t)
        eps = 1e-6
        if self.t_event is None and door_deg >= SUCCESS_DEG:
            self.t_event = float(t)
        if self.kind == "opened":
            if self.t_event is not None:
                return "opened"
            return "timeout" if t - self.t_start >= self.timeout_s - eps else None
        if self.t_event is None:
            return "timeout" if t - self.t_start >= self.timeout_s - eps else None
        if released(q, closure, self.printer, door_deg):
            return "released"
        return "release_late" if t - self.t_event >= self.cfg.release_late_s - eps else None

    def _check_closed(self, q: np.ndarray, t: float, push_n: float | None, door_high: float | None) -> str | None:
        cfg, eps = self.cfg, 1e-6
        if self.t_start is None:
            self.t_start = t
        s = tip_front(q, self.printer)
        still = self._s_prev is not None and abs(s - self._s_prev) <= cfg.close_still_m
        self._s_prev = s
        self._near |= s <= cfg.close_near_s_m
        pressing = push_n is not None and push_n >= cfg.close_press_n and s <= cfg.close_press_s_m and still
        self._press_run = self._press_run + 1 if pressing else 0
        if self.t_event is None:
            if self._press_run >= cfg.close_press_steps:
                self.t_event, self.how = t, "press"
            elif door_high is not None and door_high <= cfg.close_seen_deg:
                self.t_event, self.how = t, "camera"
        if self.t_event is not None:
            if s >= CLOSE_CLEAR:
                return "closed"
            if t - self.t_event >= cfg.close_late_s - eps:
                return "close_late"
        elif self._near and s >= CLOSE_CLEAR:
            return "clear_unconfirmed"
        return "timeout" if t - self.t_start >= self.timeout_s - eps else None


class Runner:
    """One door policy's whole inference pipeline: the checkpoint, the printer as measured, the tool's weight, our rules.

    ``checkpoint``: the training checkpoint (it picks the finish rule from its ``settings``); ``config``: a
    :class:`RuntimeConfig` (or its dict); ``printer`` and ``tool``: the numbers ur5-VLA measures (the printer frame, the
    tare pose with the tool's weight). The parts stay reachable (``policy``, ``obs``, ``chain``, ``finish``) for tests and logs.

    Per episode: :meth:`reset`. Per step, in this order: :meth:`look` for each blob of each new camera frame (largest first,
    stop at the first accepted), then :meth:`step` (its finish check is on this step's looks)."""

    def __init__(
        self,
        checkpoint: str,
        config: dict[str, Any] | RuntimeConfig | None,
        printer: PrinterPose,
        tool: ToolWeight,
        device: str = "cpu",
        frame: AzimuthFrame | None = None,
        time_scale: float = 1.0,
    ) -> None:
        self.cfg = config if isinstance(config, RuntimeConfig) else RuntimeConfig.from_dict(config)
        self.policy = Policy(checkpoint, device=device)
        self.printer, self.tool = printer, tool
        self.time_scale = float(time_scale)
        """Host seconds per policy-clock second: the start check's timeout is in host seconds."""
        self.pose = PoseCheck(self.cfg)
        self.obs = Observer(printer, frame, abs_obs=self.policy.abs_obs)
        self.chain = Chain(frame=frame, ring=self.policy.ring, ring_radius=self.policy.ring_radius)
        self.finish = Finish.for_settings(self.policy.settings, self.cfg, printer)
        self.reset(np.zeros(6), 0.0)

    def reset(self, q: np.ndarray, closure: float, t: float = 0.0) -> None:
        """A new episode from joints ``q`` and gripper ``closure``, at ``t`` on the policy's clock (the shut door is
        known as of ``t``)."""
        self.obs.reset(q, closure)
        self.chain.reset(q)
        self.finish.reset()
        self.pose.reset()
        self._t0 = float(t)
        # The start check judges the configured pose against the SHUT handle: a closer starts at an open door. Run it in the
        # same session's opener episode first.
        self._checking = self.cfg.start_check and not self.policy.close
        self._held = False
        self._acc: list[tuple[float, float]] = []
        """The last accepted sightings' (capture time, door angle), distinct frames, at most ``confirm_sightings``."""
        # The jump gate's first reference: an opener's door starts shut; a closer's is wherever it is, so its first sighting sets it.
        self._ref: tuple[float, float] | None = None if self.policy.close else (0.0, float(t))
        self._t_accepted: float | None = None
        self._last: Verdict | None = None
        self._counts: dict[str, int] = {}
        self._undo = self.snapshot()

    # ---- sightings

    def look(
        self,
        origin: np.ndarray,
        direction: np.ndarray,
        t_capture: float,
        optical_axis: np.ndarray,
        camera: str = "wrist",
        fuse: bool = True,
    ) -> Verdict:
        """One camera blob's ray (base frame; the camera's centre, the blob's direction, the image's time on the policy's
        clock, the camera's optical axis, which camera). Accepted and ``fuse``, it is the policy's newest sighting of the
        handle; a camera that is only logged (``fuse`` False) gets its verdict and changes nothing."""
        if camera not in self.cfg.range_m:
            raise ValueError(f"unknown camera {camera!r}; range_m has {sorted(self.cfg.range_m)}")
        origin = np.asarray(origin, dtype=np.float64)
        hit = self.printer.handle_on_ray(origin, direction)
        if hit is None:
            return self._note(Verdict(False, "no_hit"), fuse)
        point, off = hit
        axis = np.asarray(optical_axis, dtype=np.float64)
        depth = float((point - origin) @ axis / np.linalg.norm(axis))
        deg = self.printer.door_deg(point)
        v = {"off_circle_m": off, "depth_m": depth, "door_deg": deg, "point": point}
        near, far = self.cfg.range_m[camera]
        lo, hi = self.cfg.sighting_door_range_deg
        if not near < depth < far:
            return self._note(Verdict(False, "out_of_range", **v), fuse)
        if off > self.cfg.max_off_circle_m:
            return self._note(Verdict(False, "off_circle", **v), fuse)
        if not lo <= deg <= hi:
            return self._note(Verdict(False, "out_of_door_range", **v), fuse)
        if self.obs.t_capture is not None and t_capture < self.obs.t_capture:
            return self._note(Verdict(False, "stale", **v), fuse)
        if self._ref is not None:
            ref_deg, ref_t = self._ref
            allowed = self.cfg.jump_rate_deg_s * max(0.0, t_capture - ref_t) + self.cfg.jump_slack_deg
            jump = abs(deg - ref_deg)
            if jump > allowed:
                return self._note(Verdict(False, "too_fast", jump_deg=jump, allowed_deg=allowed, **v), fuse)
        if fuse:
            self.obs.add_detection(point, t_capture)
            self._ref, self._t_accepted = (deg, float(t_capture)), float(t_capture)
            if (
                not self._acc or t_capture > self._acc[-1][0]
            ):  # a second blob of the same frame is not a second sighting
                self._acc = [*self._acc, (float(t_capture), deg)][-self.cfg.confirm_sightings :]
            self.pose.note_accepted(off)
        return self._note(Verdict(True, **v), fuse)

    @property
    def checking(self) -> bool:
        """The start check is under way: feed it each frame's :meth:`probe` through :meth:`note_frame`, and hold the arm."""
        return self._checking

    def probe(
        self, origin: np.ndarray, direction: np.ndarray, optical_axis: np.ndarray, camera: str = "wrist"
    ) -> float | None:
        """One camera blob's offset [m] from where the configured pose puts the shut handle (:meth:`PrinterPose.shut_offset`), or
        None if the blob is not a candidate (outside the camera's depth range, no hit). Changes nothing."""
        origin = np.asarray(origin, dtype=np.float64)
        off = self.printer.shut_offset(origin, direction)
        if off is None:
            return None
        t = (self.printer.handle_seen[2] - origin[2]) / direction[2]
        axis = np.asarray(optical_axis, dtype=np.float64)
        depth = float(t * (np.asarray(direction) @ axis) / np.linalg.norm(axis))
        near, far = self.cfg.range_m[camera]
        return off if near < depth < far else None

    def note_frame(self, t_capture: float, offset_m: float) -> None:
        """A camera frame's smallest :meth:`probe` over its blobs, for the start check."""
        if self._checking:
            self.pose.note_frame(t_capture, offset_m)

    def door_confirmed(self) -> float | None:
        """The door's angle [deg] the finish rules use: the lowest of the last ``confirm_sightings`` accepted sightings (distinct
        frames), None until there are that many."""
        if len(self._acc) < self.cfg.confirm_sightings:
            return None
        return min(d for _, d in self._acc)

    def door_high(self) -> float | None:
        """The HIGHEST of the last ``confirm_sightings`` accepted sightings [deg] (a closer's camera evidence of the shut), None
        until there are that many."""
        if len(self._acc) < self.cfg.confirm_sightings:
            return None
        return max(d for _, d in self._acc)

    def _note(self, v: Verdict, fuse: bool = True) -> Verdict:
        if fuse:
            self._last = v
            key = "accepted" if v.accepted else v.reason
            self._counts[key] = self._counts.get(key, 0) + 1
        return v

    def door_estimate(self) -> tuple[float, float | None]:
        """The door's angle [deg] as the last accepted sighting puts it, and that sighting's time (None: none yet, the
        estimate is the shut door)."""
        return self.obs.door_deg(), self._t_accepted

    # ---- the step

    def step(self, s: Sensors, horizon: int = 4, held: bool = False) -> Step:
        """One policy step on sensors ``s``. ``held``: the arm was held since the last step (the chain starts again from
        ``s.q``). Feed this observation's sightings with :meth:`look` before it: the finish is checked on them, first. On a
        reason there are no targets and no action: stop and hold."""
        if held:
            self.chain.reset(s.q)
        checks = self._checks(s)
        if self._checking:  # the policy has not acted yet: the arm is held until the pose is judged
            v = self.pose.start((s.t - self._t0) * self.time_scale)
            checks["pose"] = {"phase": "start", "offset_m": v.offset_m, "frames": v.n, "waiting": v.waiting}
            if v.waiting:
                self._held = True
                return Step(None, hold=True, checks=checks)
            self._checking = False
            if v.reason:
                return Step(v.reason, checks=checks)
            if self._held:  # the arm was held: the policy's first step starts from the observation after the check
                self.chain.reset(s.q)
                self._undo = self.snapshot()
        wrench = self.tool.compensate(s.q, s.ft)
        why = self.finish.check(
            s.q, s.closure, s.t, self.door_confirmed(), push_out(s.q, wrench, self.printer), self.door_high()
        )
        if not why and self.cfg.running_check:
            why, med = self.pose.running()
            checks["pose"] = {
                "phase": "running",
                "median_off_circle_m": med,
                "start_offset_m": None if self.pose.done is None else self.pose.done.offset_m,
            }
        if why:
            return Step(why, checks=checks)
        f_peak, tau_peak = self.tool.peaks(s.q, s.ft_min, s.ft_max)
        qd = None if s.qd is None else np.asarray(s.qd, dtype=np.float64) * self.time_scale  # the training's speeds
        if self.policy.abs_obs and qd is None:
            raise ValueError("this policy's inputs include the joint speeds: Sensors.qd is None")
        x = self.obs.build(
            s.q, s.closure, wrench, f_peak, tau_peak, self.chain.p_tgt, s.t, qd=qd, R_tgt=self.chain.R_tgt
        )
        self._undo = self.snapshot()
        a = self.policy.act(x)
        self.obs.note_action(a)
        q_targets, gripper = self.chain.chunk(s.q, a, horizon)
        return Step(None, q_targets, gripper, x, a, self.chain.reanchored, checks)

    def _checks(self, s: Sensors) -> dict[str, Any]:
        """What reality says against what the policy expects, for the caller's log."""
        deg, t_acc = self.door_estimate()
        age = None if self.obs.t_capture is None else s.t - self.obs.t_capture
        return {
            "sighting_age_s": age,
            "last_look": None if self._last is None else self._last.as_dict(),
            "looks": dict(self._counts),
            "door_deg": deg,
            "door_confirmed_deg": self.door_confirmed(),
            "door_t_accepted": t_acc,
            "t_open_s": self.finish.t_event,
            "shut_by": self.finish.how,
        }

    def snapshot(self) -> tuple[np.ndarray, float, Chain]:
        """The state a step changes on the assumption its chunk runs: the last action, the gripper command and the chain."""
        return self.obs.last_action.copy(), self.obs.g_cmd, copy.deepcopy(self.chain)

    def restore(self, snap: tuple[np.ndarray, float, Chain] | None = None) -> None:
        """The arm never ran the last chunk (ur5-VLA refused it): put back ``snap``, or the state before the last
        :meth:`step`. The finish latch stays: it describes the world, not the command."""
        self.obs.last_action, self.obs.g_cmd, self.chain = snap if snap is not None else self._undo
