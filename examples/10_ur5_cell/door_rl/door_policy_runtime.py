# SPDX-License-Identifier: Apache-2.0
"""The printer-door policy, sim-free: its checkpoint, its 69 (or 70) inputs, its action chain, its end, for the real cell.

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

    frame = AzimuthFrame.from_handle(handle_xyz_measured)  # theta = the handle's azimuth less the nominal one
    obs, chain = Observer(printer, frame), Chain(frame=frame)

The observer then gives the policy the inputs of the nominal world (vectors turned by -theta, the pan joint and
the printer's turn less theta), and the chain turns the policy's hand velocity by +theta and holds the target in
the nominal world's workspace. ``theta = 0`` (the default) is the identity.
"""

from __future__ import annotations

import collections
import copy
import math
from dataclasses import dataclass, field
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
HINGE = (0.008, -0.16)
"""The hinge axis, x and y in the printer frame [m] (vertical; the door opens about -z)."""
GLASS = (0.008, 0.32, 0.355)
GLASS_Z0 = 0.033
GLASS_PROUD = 0.008
CASE = (0.389, 0.389, 0.462)
AMS = (0.2794, 0.3683, 0.224)
HANDLE_LOCAL = np.array([0.052, 0.142, 0.254])
"""The handle's centre in the printer frame, the door shut [m]: 0.305 m from the hinge, 0.254 m up."""
HANDLE_R, HANDLE_STANDOFF = 0.014, 0.036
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
    def from_handle(cls, handle: np.ndarray) -> AzimuthFrame:
        return cls(azimuth_of(handle))

    @property
    def identity(self) -> bool:
        return self.theta == 0.0

    def obs(self, o: np.ndarray) -> np.ndarray:
        o = np.array(o, dtype=np.float64)
        if self.identity:
            return o
        Rt = rot_z(-self.theta)
        for i in OBS_VECTORS:
            o[i : i + 3] = Rt @ o[i : i + 3]
        o[OBS_PAN] = wrap(o[OBS_PAN] - self.theta)  # the pan is a turn: 2 pi apart is the same pose
        o[OBS_YAW] = wrap(o[OBS_YAW] * PLACE_YAW_RANGE - self.theta) / PLACE_YAW_RANGE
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


# ---------------------------------------------------------------- the network (train_door.py)


U_PEAK_COL = 29
"""The input that is ``u_peak`` (door_env_free's ``UPEAK_COL``)."""


class Policy:
    """The actor and its input normaliser from a training checkpoint; ``act`` gives the mean action."""

    def __init__(self, path: str, device: str = "cpu") -> None:
        import torch
        from torch import nn

        ck = torch.load(path, map_location=device, weights_only=False)
        sd = ck["model"]
        obs_dim = sd["actor.0.weight"].shape[1]
        if obs_dim not in (OBS_DIM, OBS_DIM + 1):
            raise ValueError(
                f"{path}: the actor takes {obs_dim} inputs, this runtime builds {OBS_DIM} or {OBS_DIM + 1}"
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
        self.shut_input = obs_dim == OBS_DIM + 1
        """The closer's 70th input: the door-shut switch, 1 or 0. :meth:`act` takes 70 numbers then."""
        if self.shut_input != bool(self.settings.get("args", {}).get("shut_input")):
            raise ValueError(
                f"{path}: {obs_dim} inputs but settings shut_input={self.settings.get('args', {}).get('shut_input')}"
            )
        self.upeak_cap = float(self.settings.get("args", {}).get("upeak_cap", 0.0))
        """The most the actor's ``u_peak`` input showed in training (``--upeak-cap``; 0: no cap). :meth:`act` applies it, so
        an :class:`Observer` always reports the full peak."""
        self.device = device
        self._torch = torch

    def act(self, obs: np.ndarray) -> np.ndarray:
        """The 7-vector for one observation ``[69]`` (``[70]`` with :attr:`shut_input`): hand velocity (6) and gripper, in [-1, 1]."""
        torch = self._torch
        obs = np.asarray(obs, dtype=np.float32)
        if self.upeak_cap > 0:  # the actor trained on min(u_peak, cap): past the stop it never learned it had tripped
            obs = obs.copy()
            obs[U_PEAK_COL] = min(obs[U_PEAK_COL], self.upeak_cap)
        with torch.no_grad():
            x = torch.as_tensor(obs[None], device=self.device)
            x = torch.clamp((x - self.mean) / torch.sqrt(self.var + 1e-8), -10.0, 10.0)
            a = self.actor(x)[0].cpu().numpy().astype(np.float64)
        return np.clip(a, -1.0, 1.0)


# ---------------------------------------------------------------- the 69 inputs (door_env_free.py)


class Observer:
    """Builds the policy's 69 inputs, keeping what they remember across steps (the load's peak, the
    last action, the last sight of the handle)."""

    def __init__(self, printer: PrinterPose, frame: AzimuthFrame | None = None) -> None:
        self.printer = printer
        self.frame = frame if frame is not None else AzimuthFrame()
        self.reset(np.zeros(6), 0.0)

    def reset(self, q: np.ndarray, closure: float) -> None:
        """A new episode: nothing seen yet, no load yet, no action yet."""
        self.u_peak = 0.0
        self.last_action = np.zeros(ACT_DIM)
        self.g_cmd = 1.0 if closure > 0.5 else 0.0
        self.handle_live = self.printer.handle_seen.copy()
        self.t_capture: float | None = None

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
    ) -> np.ndarray:
        """The 69 inputs, in the policy's frame (``self.frame``: the identity unless the printer's azimuth is given).

        ``q`` measured joints [rad]; ``closure`` the gripper, 0 open .. 0.98 shut on nothing; ``wrench`` the
        latest compensated contact wrench (force [N], torque [N m]; flange axes, on the tool); ``f_peak``,
        ``tau_peak`` the largest absolute force and torque component among all compensated samples since the
        last step [N], [N m]; ``p_tgt`` the chain's TCP target [m, base]; ``t_now`` [s] on the camera's clock.
        """
        q = np.asarray(q, dtype=np.float64)
        p, R = tcp_pose(q[None])
        p, R = p[0], R[0]
        w = np.asarray(wrench, dtype=np.float64)
        u_period = np.array([f_peak / F_LIMIT, tau_peak / TAU_LIMIT])
        self.u_peak = max(self.u_peak, float(u_period.max()))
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
        return self.frame.obs(obs)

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
        gx, gw, gh = GLASS
        vd, sdd = box_near(in_door, (GLASS_PROUD, -gw / 2, GLASS_Z0), (GLASS_PROUD + gx, gw / 2, GLASS_Z0 + gh))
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
        self, real_limits: bool = True, reanchor_rad: float = REANCHOR_RAD, frame: AzimuthFrame | None = None
    ) -> None:
        self.frame = frame if frame is not None else AzimuthFrame()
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
        p = self.frame.clamp(p_meas + lead * np.minimum(1.0, LEAD_MAX / np.maximum(size, 1e-9)))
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
    gx, gw, gh = GLASS
    _, s3 = box_near(in_door, (GLASS_PROUD, -gw / 2, GLASS_Z0), (GLASS_PROUD + gx, gw / 2, GLASS_Z0 + gh))
    return float(min(np.min(np.minimum(s1, s2)), np.min(s3)))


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
    reach = HINGE[0] + GLASS[1] * math.sin(math.radians(min(max(door_deg, 0.0), RELEASE_STOP_DEG)))
    return bool(closure < RELEASE_OPEN and door_deg >= RELEASE_DEG and s >= reach + RELEASE_CLEAR)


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
    timeout_s: float = EPISODE_S
    """The episode's length if the door never opens: the training's 55 s (``door_env_free.MAX_STEPS``), counted from the
    first real policy step (after the start check)."""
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

    def __post_init__(self) -> None:
        if not (self.max_off_circle_m > 0 and self.jump_rate_deg_s > 0 and self.jump_slack_deg >= 0):
            raise ValueError("max_off_circle_m and jump_rate_deg_s must be > 0, jump_slack_deg >= 0")
        if not self.sighting_door_range_deg[0] < self.sighting_door_range_deg[1]:
            raise ValueError("sighting_door_range_deg must be [low, high]")
        if not (self.release_late_s > 0 and self.timeout_s > 0):
            raise ValueError("release_late_s and timeout_s must be > 0")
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
    the last step ``[6]``; ``t`` [s] the policy's clock (the one ``look``'s ``t_capture`` is on)."""

    q: np.ndarray
    closure: float
    ft: np.ndarray
    ft_min: np.ndarray
    ft_max: np.ndarray
    t: float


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
    """

    KINDS = ("opened", "released")

    def __init__(self, kind: str, cfg: RuntimeConfig, printer: PrinterPose) -> None:
        if kind not in self.KINDS:
            raise ValueError(f"finish kind {kind!r}: one of {self.KINDS}")
        self.kind, self.cfg, self.printer = kind, cfg, printer
        self.reset()

    @classmethod
    def for_settings(cls, settings: dict, cfg: RuntimeConfig, printer: PrinterPose) -> Finish:
        args = settings.get("args", {})
        if args.get("close") or args.get("shut_input"):
            raise ValueError(
                "a closer checkpoint (args.close / shut_input, 70 inputs) needs a door-shut switch that does not "
                "exist yet: this runtime runs the openers only"
            )
        return cls("released" if args.get("release") else "opened", cfg, printer)

    def reset(self) -> None:
        self.t_start: float | None = None
        self.t_event: float | None = None
        """When the door first opened: latched."""

    def check(self, q: np.ndarray, closure: float, t: float, door_deg: float | None) -> str | None:
        """``door_deg``: the door angle the rules use (the lowest of the last ``confirm_sightings`` accepted sightings), None
        until that many exist: then only ``timeout`` can end the episode. ``t_start`` is the first call's ``t``."""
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
            return "timeout" if t - self.t_start >= self.cfg.timeout_s - eps else None
        if self.t_event is None:
            return "timeout" if t - self.t_start >= self.cfg.timeout_s - eps else None
        if released(q, closure, self.printer, door_deg):
            return "released"
        return "release_late" if t - self.t_event >= self.cfg.release_late_s - eps else None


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
        self.obs, self.chain = Observer(printer, frame), Chain(frame=frame)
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
        self._checking = self.cfg.start_check
        self._held = False
        self._acc: list[tuple[float, float]] = []
        """The last accepted sightings' (capture time, door angle), distinct frames, at most ``confirm_sightings``."""
        self._ref: tuple[float, float] = (0.0, float(t))  # the door starts shut: the jump gate's first reference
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
        why = self.finish.check(s.q, s.closure, s.t, self.door_confirmed())
        if not why and self.cfg.running_check:
            why, med = self.pose.running()
            checks["pose"] = {
                "phase": "running",
                "median_off_circle_m": med,
                "start_offset_m": None if self.pose.done is None else self.pose.done.offset_m,
            }
        if why:
            return Step(why, checks=checks)
        wrench = self.tool.compensate(s.q, s.ft)
        f_peak, tau_peak = self.tool.peaks(s.q, s.ft_min, s.ft_max)
        x = self.obs.build(s.q, s.closure, wrench, f_peak, tau_peak, self.chain.p_tgt, s.t)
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
        }

    def snapshot(self) -> tuple[np.ndarray, float, Chain]:
        """The state a step changes on the assumption its chunk runs: the last action, the gripper command and the chain."""
        return self.obs.last_action.copy(), self.obs.g_cmd, copy.deepcopy(self.chain)

    def restore(self, snap: tuple[np.ndarray, float, Chain] | None = None) -> None:
        """The arm never ran the last chunk (ur5-VLA refused it): put back ``snap``, or the state before the last
        :meth:`step`. The finish latch stays: it describes the world, not the command."""
        self.obs.last_action, self.obs.g_cmd, self.chain = snap if snap is not None else self._undo
