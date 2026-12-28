# SPDX-License-Identifier: Apache-2.0
"""Shared pieces of the ``DoorBackend`` tests: the backend built from a simulated printer, an Observation from simulator state,
the sim's free environment for a checkpoint, and rays that put a sighting on the backend's seam (``DoorBackend.sight``)."""

from __future__ import annotations

import math
import os
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

UR5VLA_SRC = os.environ.get("UR5VLA_SRC", str(Path(__file__).resolve().parents[4] / "ur5-VLA" / "src"))
if UR5VLA_SRC not in sys.path:
    sys.path.insert(0, UR5VLA_SRC)

import door_backend as B
import door_policy_runtime as RT
from ur5vla.policy.base import BackendContext
from ur5vla.types import CameraIntrinsics, Observation

T0 = 1000.0
"""The host clock's origin in the tests."""
WRIST_INTR = {
    "fx": 607.3008422851562,
    "fy": 607.1533203125,
    "cx": 324.5817565917969,
    "cy": 233.70828247070312,
    "width": 640,
    "height": 480,
}
TARE_Q = np.radians([0, -90, -90, -90, 90, 0])


try:
    from ur5vla.types import CameraPose
except ImportError:  # a ur5-VLA tree from before CameraPose; set UR5VLA_SRC to one that has it

    @dataclass(frozen=True)
    class CameraPose:
        """Stand-in for ur5-VLA's ``ur5vla.types.CameraPose`` (the same fields)."""

        T_flange_cam: np.ndarray | None = None
        T_base_cam: np.ndarray | None = None
        calibrated: bool = True
        source: str = ""

        @property
        def on_arm(self) -> bool:
            return self.T_flange_cam is not None


def context(extra_cameras: dict | None = None) -> BackendContext:
    """What ur5-VLA will put in BackendContext: ``intrinsics``, ``camera_poses``, ``ft_tare_q``, ``tool_mass_kg``, ``tool_com_m``
    (the last four set here by hand)."""
    ctx = BackendContext(cfg=None, intrinsics={"wrist": CameraIntrinsics(**WRIST_INTR)})
    ctx.camera_poses = {"wrist": CameraPose(T_flange_cam=RT.T_FLANGE_CAM, source="test"), **(extra_cameras or {})}
    ctx.ft_tare_q, ctx.tool_mass_kg, ctx.tool_com_m = TARE_Q, 1.324, np.array([0.0020, -0.0026, 0.0549])
    return ctx


def tasks(ckpt: str) -> dict:
    """One task, ``test``, running ``ckpt``: :func:`observation` prompts the backend's task."""
    return {"test": {"checkpoint": ckpt}}


def make_backend(ckpt: str, printer: RT.PrinterPose, free_chain: bool = False, **params) -> B.DoorBackend:
    """A connected backend for a printer at ``printer`` (the yaml's measured pose). ``free_chain``: the training's chain (no
    joint speed limits, no re-anchor), for the parity test."""
    p = {
        "tasks": tasks(ckpt),
        "cameras": {"wrist": {}, **params.pop("cameras", {})},
        "printer": {
            "x": float(printer.origin[0]),
            "y": float(printer.origin[1]),
            "z": float(printer.origin[2]),
            "yaw_deg": math.degrees(printer.yaw),
        },
        "clearance_m": None,
        **params,
    }
    be = B.DoorBackend(**p)
    be.attach(context())
    be.connect()
    policy_frame(be)
    if free_chain:
        be.runner.chain.real_limits, be.runner.chain.reanchor_rad = False, float("inf")
    return be


def policy_frame(be: B.DoorBackend) -> None:
    """No turn about the base: a simulated world is the policy's own frame already, and a log from before the turn has none."""
    be.runner.obs.frame = be.runner.chain.frame = RT.AzimuthFrame()


def reading(closure: float, cfg: B.DoorConfig) -> float:
    """The Robotiq reading that maps to ``closure``."""
    return cfg.gripper_open_reading + closure / 0.98 * (cfg.gripper_shut_reading - cfg.gripper_open_reading)


def observation(
    be: B.DoorBackend, q, closure, t, wrench=None, f_peak=0.0, tau_peak=0.0, held=False, qd=None
) -> Observation:
    """An Observation whose compensated wrench is ``wrench`` and whose window peaks are ``f_peak``, ``tau_peak``; ``qd`` the joint
    speeds [rad/s] (zero if not given)."""
    off = be.runner.tool.offset(np.asarray(q, dtype=float))
    ft = off + (np.zeros(6) if wrench is None else np.asarray(wrench, dtype=float))
    hi = ft.copy()
    hi[0] = max(hi[0], off[0] + f_peak)
    hi[3] = max(hi[3], off[3] + tau_peak)
    return Observation(
        images={},
        q=np.asarray(q, dtype=float),
        gripper=reading(closure, be.cfg),
        wrench=None,
        prompt=be.task,
        t=t,
        ft=ft,
        ft_min=np.minimum(ft, off),
        ft_max=hi,
        held=held,
        qd=np.zeros(6) if qd is None else np.asarray(qd, dtype=float),
    )


def ray_to(be: B.DoorBackend, point_xy, height: float | None = None, dist: float = 0.5, lean=(1.0, 0.3, 1.0)):
    """A camera ray (origin, unit direction, optical axis) whose hit on the handle's plane is above ``point_xy`` of the base:
    from ``dist`` along ``lean`` (unit-normalised, pointing up and out of the printer), so depth is ``dist``."""
    pr = be.runner.printer
    z = float(pr.handle_seen[2]) if height is None else height
    lean = np.asarray(lean, dtype=float)
    lean = lean / np.linalg.norm(lean)
    hit = np.array([point_xy[0], point_xy[1], z])
    origin = hit + dist * lean
    return origin, -lean, -lean


def handle_point(printer: RT.PrinterPose, door_deg: float) -> np.ndarray:
    """The handle's centre in base with the door at ``door_deg`` about the printer's hinge."""
    hx, hy = RT.HINGE
    a = math.atan2(RT.HANDLE_LOCAL[1] - hy, RT.HANDLE_LOCAL[0] - hx) - math.radians(door_deg)
    r = math.hypot(RT.HANDLE_LOCAL[0] - hx, RT.HANDLE_LOCAL[1] - hy)
    return printer.to_base(np.array([hx + r * math.cos(a), hy + r * math.sin(a), RT.HANDLE_LOCAL[2]]))


def free_env(ck: dict, n: int, seed: int, release: bool | None = None, **over):
    """The training's free environment for a checkpoint's own settings, on the GPU."""
    import door_env_free as F

    a_ = ck["settings"]["args"]
    kw = dict(  # noqa: C408
        num_worlds=n,
        seed=seed,
        demo_start_share=0.0,
        place_scale=1.0,
        place_obs=True,
        rand=bool(a_.get("rand")),
        aware=bool(a_.get("aware")),
        contact_rand=bool(a_.get("contact_rand")),
        actuation=bool(a_.get("actuation")),
        speed_reward=bool(a_.get("speed_reward")),
        jerk_penalty=bool(a_.get("jerk_penalty")),
        nongrip_half=bool(a_.get("nongrip_half")),
        self_half=bool(a_.get("self_half")),
        over_penalty=bool(a_.get("over_penalty")),
        over_half=bool(a_.get("over_half")),
        case_half=bool(a_.get("case_half")),
        tool_load=bool(a_.get("tool_load")),
        tip_only=bool(a_.get("tip_only")),
        tip_casing=bool(a_.get("tip_casing")),
        release=bool(a_.get("release")) if release is None else release,
        release_decay=float(a_.get("release_decay", 0.0)),
        grip_comp=bool(a_.get("grip_comp")),
        release_start_share=0.0,
        door_kicks=bool(a_.get("door_kicks")),
        joint_penalty=bool(a_.get("joint_penalty")),
        base_cam=bool(a_.get("base_cam")),
        casing_starts=bool(a_.get("casing_starts")),
        table_press=bool(a_.get("table_press")),
        table_clear=float(ck.get("table_clear", 0.0)),
        square_table=float(ck.get("square_table", a_.get("square_table", 0.0))),
        casing_foam=bool(a_.get("casing_foam")),
        upeak_cap=float(a_.get("upeak_cap", 0.0)),
        ring_radius=tuple(ck["settings"].get("RING_RADIUS", F.RING_RADIUS)),
    )
    kw.update(over)
    return F.FreeDoorFleet(**kw)


def printer_known(seen: np.ndarray, yaw: float) -> RT.PrinterPose:
    """The printer as the training's inputs knew it (from the handle seen and the turn seen)."""
    import door_env_free as F

    _, yaw0 = F.printer_door.placement()
    pr = RT.PrinterPose(np.zeros(3), yaw0 + yaw)
    pr.origin = seen - pr.to_base(RT.HANDLE_LOCAL)
    return pr


def printer_true(place: np.ndarray) -> RT.PrinterPose:
    import door_env_free as F

    origin0, yaw0 = F.printer_door.placement()
    return RT.PrinterPose(origin0 + np.asarray(place)[[0, 1, 3]], yaw0 + place[2])
