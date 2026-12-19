# SPDX-License-Identifier: Apache-2.0
"""The real cell behind the graph runtime: the UR5, the 2F-85, the Axia80 and the wrist D415.

:class:`RealFacade` is :class:`twin.MoveJFacade` with the hardware put where
the twin was:

* **Motion.** Each joint target the graph's IK produces becomes one UR
  ``moveJ``, checked first by ur5-VLA's ``SafetyLayer`` (the joint box the cube
  skill was proven in, and the workspace box swept along the path). While it
  runs, the Axia80 is read at 100 Hz and the arm is stopped (``stopJ``) on more
  than ``contact_n`` -- 25 N against the 11 to 13 N a normal scripted pick peaks
  at in the recorded runs -- or on any robot stop. The twin then mirrors the
  joints the arm measured.
* **Gripper.** Open and close go to the Robotiq over Modbus, and wait for it to
  stop. ``robot.get_gripper`` reads the hand, not the twin: the twin's object is
  parked out of reach, so only the real jaws can say they hold something. A
  close the Robotiq ends without contact reads as fully shut.
* **Seeing.** ``robot.get_observation``'s wrist block is the D415's latest frame
  taken after the arm came to rest, posed by the measured joints through UR's DH
  and the hand-eye solve -- not by the twin.

Everything device-side is ur5-VLA's own code (``RTDEArm``, ``RobotiqGripper``,
``AxiaFTSensor``, ``RealSenseCamera``, ``HandEye``, ``SafetyLayer``), imported
from its checkout, so this drives the cell through the plumbing that collected
its datasets.

``dry_run`` connects the gripper read-only and only prints the graph's motions:
every one is safety-checked and printed, the twin carries it out, and the
camera is the real one at the real arm's pose. The arm is receive-only too,
unless ``look`` asks for its control so :meth:`Hardware.go_look` can first
take it to the look pose.
"""

from __future__ import annotations

import dataclasses
import json
import logging
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import cell
import numpy as np
from twin import MoveJFacade

log = logging.getLogger("ur5_cell.real")

CONTACT_N = 25.0
"""Stop a motion when the tared Axia80 reads more than this [N]. See the module docstring."""

SETTLE_S = 0.25
"""After a motion, a frame is used only if captured this long after the arm stopped [s]."""

GRIP_TIMEOUT_S = 3.0
"""Longest a 2F-85 open or close may take before it is called stuck [s]. A full stroke is 0.6 s at speed 1."""


def import_ur5vla(root: Path):
    """Put ur5-VLA's ``src`` on the path and return its modules this file uses."""
    src = Path(root).expanduser().resolve() / "src"
    if not (src / "ur5vla").is_dir():
        raise FileNotFoundError(f"no ur5-VLA checkout at {root} (expected {src / 'ur5vla'})")
    sys.path.insert(0, str(src))
    from ur5vla import config
    from ur5vla.cameras import build_camera
    from ur5vla.control.safety import SafetyLayer, describe
    from ur5vla.perception.handeye import HandEye
    from ur5vla.robot.arm import RTDEArm
    from ur5vla.robot.axia80 import AxiaFTSensor
    from ur5vla.robot.kinematics import fk
    from ur5vla.robot.robotiq import RobotiqGripper

    return {
        "config": config,
        "build_camera": build_camera,
        "SafetyLayer": SafetyLayer,
        "describe": describe,
        "HandEye": HandEye,
        "RTDEArm": RTDEArm,
        "AxiaFTSensor": AxiaFTSensor,
        "fk": fk,
        "RobotiqGripper": RobotiqGripper,
    }


class Recorder:
    """What a real run did, for debugging it afterwards: ``--record`` in ``run_real.py``.

    Under ``root``:

    * ``events.jsonl`` -- one line per thing done or seen, in order, each with
      ``t`` (seconds since the recorder opened) and ``kind``;
    * ``frames/NNN_<tag>.png`` and ``.npz`` -- the wrist D415's colour, and its
      depth [m], camera pose (4x4, world), joints [rad] and flange (work frame)
      beside it: every frame the graph looked at (``observe``), and one just
      before and just after every gripper motion (``grip_before``,
      ``grip_after``), where the camera sees the fingers over what they close on;
    * ``moves/NNN.npz`` -- every ``moveJ``: target and measured joints, and the
      joints and the Axia80 wrench sampled through it (``t``, ``q``, ``wrench``).

    The gripper's readings through each motion are in the events
    (``grip_poll``): position, motion, object detected, current, fault.
    """

    def __init__(self, root: Path):
        self.root = Path(root)
        (self.root / "frames").mkdir(parents=True, exist_ok=True)
        (self.root / "moves").mkdir(parents=True, exist_ok=True)
        self.t0 = time.monotonic()
        self.frames = 0
        self.moves = 0
        self._log = open(self.root / "events.jsonl", "a")  # open for the run; close() closes it

    def event(self, kind: str, **fields) -> None:
        line = {"t": round(time.monotonic() - self.t0, 4), "kind": kind}
        line.update({k: _plain(v) for k, v in fields.items()})
        self._log.write(json.dumps(line) + "\n")
        self._log.flush()

    def frame(self, tag: str, frame, *, q, T_world_cam, flange_work) -> str:
        from PIL import Image

        name = f"{self.frames:03d}_{tag}"
        self.frames += 1
        Image.fromarray(np.asarray(frame.rgb)).save(self.root / "frames" / f"{name}.png")
        np.savez_compressed(
            self.root / "frames" / f"{name}.npz",
            rgb=np.asarray(frame.rgb),
            depth=np.asarray(frame.depth, dtype=np.float32),
            T_world_cam=np.asarray(T_world_cam),
            q=np.asarray(q),
            flange_work=np.asarray(flange_work),
        )
        self.event("frame", tag=tag, file=f"frames/{name}", q_deg=np.degrees(q), flange_work=flange_work)
        return name

    def move(self, q_to, q_at, samples) -> None:
        name = f"{self.moves:03d}"
        self.moves += 1
        t = np.array([s[0] - self.t0 for s in samples]) if samples else np.zeros(0)
        q = np.array([s[1] for s in samples]) if samples else np.zeros((0, 6))
        w = np.array([s[2] if s[2] is not None else [np.nan] * 6 for s in samples]) if samples else np.zeros((0, 6))
        np.savez_compressed(self.root / "moves" / f"{name}.npz", q_to=q_to, q_at=q_at, t=t, q=q, wrench=w)
        peak = float(np.nanmax(np.linalg.norm(w[:, :3], axis=1))) if len(w) and np.isfinite(w).any() else None
        self.event(
            "move", file=f"moves/{name}", q_to_deg=np.degrees(q_to), q_at_deg=np.degrees(q_at), peak_force_n=peak
        )

    def close(self) -> None:
        self._log.close()


def _plain(v):
    """A value as JSON can hold it."""
    if isinstance(v, np.ndarray):
        return np.round(v.astype(float), 5).tolist()
    if isinstance(v, (np.floating, np.integer)):
        return v.item()
    if isinstance(v, (list, tuple)):
        return [_plain(x) for x in v]
    if dataclasses.is_dataclass(v):
        return {k: _plain(x) for k, x in dataclasses.asdict(v).items()}
    return v


@dataclass
class Hardware:
    """The cell's devices, opened from ur5-VLA's own config.

    Args:
        root: The ur5-VLA checkout.
        config: Its config file, relative to ``root``. ``engineered.yaml`` carries
            the joint and workspace boxes the cube skill runs inside.
        dry_run: Read-only gripper, and the graph's motions only printed.
        use_ft: Open the Axia80. Without it there is no contact stop, so a run
            that moves the arm requires it unless this is False on purpose.
        look: Connect the arm's control even on a dry run, so :meth:`go_look`
            can take it to the look pose. Without it a dry run's arm is
            receive-only: nothing can move it.
    """

    root: Path
    config: str = "configs/engineered.yaml"
    dry_run: bool = True
    use_ft: bool = True
    look: bool = False
    recorder: Recorder | None = None
    tcp_floor: float | None = 0.001
    """Refuse a target whose tool centre (ur5-VLA's ``safety.tcp_offset_m``, xyz in
    the flange frame) is below this base-frame height [m], or ``None`` for no floor. The
    controller's own safety plane sits at base z = 0 here: a cable grasp whose
    tool centre was planned at +0.1 mm was protective-stopped 0.9 mm short of it."""

    def open(self) -> Hardware:
        m = self.m = import_ur5vla(self.root)
        cfg = self.cfg = m["config"].load(str(Path(self.root) / self.config))
        self.fk = m["fk"]
        self.describe = m["describe"]
        self.safety = m["SafetyLayer"](cfg.safety, cfg.robot.period_s)

        handeye = m["HandEye"].load(Path(self.root) / "configs/calibration/wrist_handeye.yaml")
        self.T_flange_cam = np.asarray(handeye.T_flange_cam, dtype=np.float64)
        moved = float(np.linalg.norm(self.T_flange_cam[:3, 3] - cell.T_FLANGE_CAM[:3, 3]))
        if moved > 0.002:
            log.warning(
                "the hand-eye solve has moved %.1f mm from cell.T_FLANGE_CAM: the twin's camera is stale", 1000 * moved
            )

        self.arm = m["RTDEArm"](cfg.robot)
        self.arm.connect(receive_only=self.dry_run and not self.look)
        self.gripper = m["RobotiqGripper"](cfg.gripper)
        try:
            self.gripper.connect(read_only=self.dry_run)
        except RuntimeError as exc:
            if not self.dry_run:
                raise
            # A dry run never commands the hand, so it can go on without one; say so.
            log.warning("no gripper (%s); the dry run goes on without it", exc)
            self.gripper = None
        if not self.dry_run:
            self.gripper.activate()
        self.ft = None
        if self.use_ft:
            self.ft = m["AxiaFTSensor"](cfg.ft_sensor)
            self.ft.connect()
            if not self.dry_run:
                # The sensor's own bias, so the contact stop reads the load from here on.
                # Not on a dry run: the bias lives in the sensor, which ur5-VLA tares for itself.
                self.ft.tare(0.5)
        self.camera = m["build_camera"]("wrist", dict(cfg.cameras["wrist"]))
        self.camera.start()
        deadline = time.monotonic() + 10.0
        while self.camera.latest() is None:
            if time.monotonic() > deadline:
                raise RuntimeError("the wrist D415 delivered no frame in 10 s")
            time.sleep(0.05)
        return self

    def close(self) -> None:
        for name in ("camera", "ft", "gripper", "arm"):
            device = getattr(self, name, None)
            if device is None:
                continue
            try:
                (device.stop if name == "camera" else device.close)()
            except Exception as exc:
                log.warning("closing the %s: %s", name, exc)

    # ------------------------------------------------------------ readings
    def q(self) -> np.ndarray:
        return np.asarray(self.arm.read_state().q, dtype=np.float64)

    def force(self) -> float | None:
        """The tared Axia80's force magnitude [N], or None without one."""
        if self.ft is None:
            return None
        w = self.ft.wrench()
        return None if w is None else float(np.linalg.norm(np.asarray(w)[:3]))

    def frame_after(self, t: float, timeout_s: float = 2.0):
        """The wrist camera's first frame captured after monotonic time ``t``."""
        deadline = time.monotonic() + timeout_s
        while True:
            frame = self.camera.latest()
            if frame is not None and frame.t_capture > t and frame.depth is not None:
                return frame
            if time.monotonic() > deadline:
                raise RuntimeError("the wrist D415 delivered no fresh depth frame")
            time.sleep(0.01)

    # ------------------------------------------------------------ motion
    def check(self, q_to: np.ndarray) -> None:
        """Raise unless a ``moveJ`` from here to ``q_to`` stays inside every box."""
        state = self.arm.read_state()
        if self.ft is not None:
            # The sensor's wrench, as ur5-VLA's loop merges it: else the force limits read the
            # CB3's joint-current estimate.
            state = dataclasses.replace(state, ft=self.ft.wrench(), ft_range=self.ft.rated_range())
        # A receive-only arm runs no control script: check the robot itself.
        condition = self.safety.robot_condition if self.dry_run and not self.look else self.safety.check_state
        violation = condition(state) or self.safety.check_command(q_to, q_to)
        violation = violation or self.safety.check_path(state.q, q_to)
        if violation is not None:
            raise RuntimeError(f"refused: {self.describe(violation)}")
        if self.tcp_floor is not None:
            T = self.fk(np.asarray(q_to, dtype=np.float64))
            offset = np.asarray(self.cfg.safety.tcp_offset_m, dtype=np.float64)  # xyz in the flange frame
            tcp_z = float((T[:3, :3] @ offset + T[:3, 3])[2])
            if tcp_z < self.tcp_floor:
                raise RuntimeError(
                    f"refused: the tool centre would go to base z {tcp_z * 1000:+.1f} mm, under the "
                    f"{self.tcp_floor * 1000:+.1f} mm floor kept above the robot's safety plane (base z 0); "
                    "raise --above-table, or lower the plane on the pendant and --tcp-floor-mm with it"
                )

    def move_j(self, q_to: np.ndarray, speed_deg_s: float, accel_deg_s2: float, contact_n: float) -> np.ndarray:
        """One guarded ``moveJ``; returns the measured joints at rest."""
        rtde = self.arm._c  # ur_rtde's control interface: the async moveJ and stopJ live there
        if not rtde.moveJ([float(v) for v in q_to], math.radians(speed_deg_s), math.radians(accel_deg_s2), True):
            raise RuntimeError("moveJ refused (robot stopped, or the target is outside its limits)")
        samples = []
        try:
            while rtde.getAsyncOperationProgress() >= 0:
                state = self.arm.read_state()
                if state.protective_stop or state.emergency_stop:
                    raise RuntimeError(f"the robot stopped (safety mode {state.safety_mode})")
                wrench = None if self.ft is None else self.ft.wrench()
                if self.recorder is not None:
                    samples.append((time.monotonic(), np.asarray(state.q, dtype=float), wrench))
                force = None if wrench is None else float(np.linalg.norm(np.asarray(wrench)[:3]))
                if force is not None and force > contact_n:
                    raise RuntimeError(f"contact: {force:.1f} N on the Axia80, over {contact_n:.0f} N")
                time.sleep(0.01)
        except BaseException as exc:
            rtde.stopJ(math.radians(2 * accel_deg_s2))
            if self.recorder is not None:
                self.recorder.event("move_stopped", reason=str(exc))
                self.recorder.move(np.asarray(q_to), self.q(), samples)
            raise
        q_at = self.q()
        if self.recorder is not None:
            self.recorder.move(np.asarray(q_to), q_at, samples)
        return q_at

    def go_look(self, speed_deg_s: float, accel_deg_s2: float, contact_n: float, confirm=None) -> bool:
        """Take the arm to ``cell.HOME_Q`` (ur5-VLA's ``cube_look``) unless it is within 0.5 degrees.

        One ``moveJ``, checked and guarded as the graph's are, and asked first
        when ``confirm`` is given. Returns whether the arm moved.
        """
        goal = np.asarray(cell.HOME_Q, dtype=np.float64)
        far = float(np.degrees(np.max(np.abs(goal - self.q()))))
        if far < 0.5:
            print("arm already at cube_look")
            return False
        if self.dry_run and not self.look:
            raise RuntimeError("the arm is receive-only; open Hardware with look=True to move it to cube_look")
        self.check(goal)
        what = f"moveJ {far:.1f} deg (largest joint) to cube_look"
        if confirm is not None and not confirm(what):
            raise RuntimeError(f"operator refused: {what}")
        print(what)
        self.move_j(goal, speed_deg_s, accel_deg_s2, contact_n)
        return True

    def grip(self, closed: float) -> tuple[float, str]:
        """Command the 2F-85 (0 open .. 1 closed) and wait for it to stop.

        Returns the closed reading and how it stopped: ``"at target"``, or
        ``"contact while closing"`` when the fingers stopped on something first
        (the Robotiq's own object detection, gOBJ).
        """
        self.gripper.command(closed)
        if self.recorder is not None:
            self.recorder.event("grip_command", closed=closed)
        start = time.monotonic()
        time.sleep(0.1)
        while time.monotonic() - start < GRIP_TIMEOUT_S:
            reading = self.gripper.reading()
            if self.recorder is not None:
                self.recorder.event("grip_poll", reading=reading, force_n=self.force())
            if reading.fault:
                raise RuntimeError(f"gripper fault: {reading.fault}")
            if reading.motion in ("at target", "contact while closing", "contact while opening", "idle"):
                return float(reading.position), str(reading.motion)
            time.sleep(0.02)
        raise RuntimeError("the gripper did not stop within its timeout")


class RealFacade(MoveJFacade):
    """The graph's env surface over the real cell, with the twin following the arm.

    Args:
        env, bus: As :class:`~robosimstudio_policy_agent.facade.GapEnvFacade`.
        hw: The open :class:`Hardware`.
        speed_deg_s, accel_deg_s2: The real ``moveJ``'s joint speed and acceleration.
        contact_n: The Axia80 contact stop [N].
        confirm: Called with a description before every real motion; return False to refuse it.
    """

    def __init__(
        self, env, bus, *, hw: Hardware, speed_deg_s=20.0, accel_deg_s2=40.0, contact_n=CONTACT_N, confirm=None
    ):
        super().__init__(env, bus)
        self.hw = hw
        self.real_speed = float(speed_deg_s)
        self.real_accel = float(accel_deg_s2)
        self.contact_n = float(contact_n)
        self.confirm = confirm
        self.closed_on_air = False
        self.rested_at = time.monotonic()
        base = np.eye(4)
        base[:3, 3] = -cell.WORK_IN_BASE + [0.0, 0.0, cell.SURFACE_Z]
        self.T_world_base = base

    # ------------------------------------------------------------ motion
    def move_to_joints_blocking(self, target, *, tolerance: float = 0.01, max_steps: int = 120, arm_id: int = 0):
        goal = np.asarray(target, dtype=np.float64).reshape(-1)[:6]
        self.hw.check(goal)
        here = self.hw.q()
        where = cell.base_to_work(self.hw.fk(goal)[:3, 3])
        what = (f"moveJ {np.degrees(np.max(np.abs(goal - here))):.1f} deg (largest joint) to flange at "
                f"work ({where[0]:+.3f}, {where[1]:+.3f}, {where[2]:+.3f}) m")  # fmt: skip
        if self.hw.dry_run:
            print(f"[dry run] would {what}")
            return super().move_to_joints_blocking(goal, tolerance=tolerance, max_steps=max_steps, arm_id=arm_id)
        if self.confirm is not None and not self.confirm(what):
            raise RuntimeError(f"operator refused: {what}")
        print(what)
        measured = self.hw.move_j(goal, self.real_speed, self.real_accel, self.contact_n)
        self.rested_at = time.monotonic()
        # The twin follows the arm, to the joints it measured rather than the ones it was sent.
        super().move_to_joints_blocking(measured, tolerance=0.002, max_steps=max_steps, arm_id=arm_id)
        return bool(np.max(np.abs(measured - goal)) < max(tolerance, 0.005))

    # ------------------------------------------------------------ gripper
    def _set_gripper(self, fraction: float, arm_id: int = 0) -> None:
        super()._set_gripper(fraction, arm_id)  # the twin's jaws, which robot.* reads the command back from
        if not self.hw.dry_run:
            self._record_frame("grip_before")
            closed, how = self.hw.grip(1.0 - float(fraction))
            self._record_frame("grip_after")
            # Shut to its target on nothing: say so outright. A 16 mm plug housing
            # stops the jaws only ~0.07 of the stroke short of where air does.
            self.closed_on_air = fraction < 0.5 and how == "at target"
            print(f"gripper -> {1.0 - fraction:.2f} closed; stopped at {closed:.3f} ({how})")

    def set_grip(self, fraction: float, *, ramp_steps: int = 1, settle_steps: int = 0, arm_id: int = 0) -> None:
        """One motion, not a ramp: the Robotiq ramps for itself, and each step would wait on the serial line."""
        self._set_gripper(fraction, arm_id)
        for _ in range(int(settle_steps)):
            self.bus.call(self._step_once)

    # ------------------------------------------------------------ readings
    def _proprioception(self, obs=None):
        out = super()._proprioception(obs)
        if not self.hw.dry_run:
            # The real jaws, as GaP's open fraction: only they know whether a cube is between them.
            joints = np.asarray(out["robot_joint_pos_0"], dtype=np.float64).copy()
            # Read as fully shut when the Robotiq reported no contact, so a grip
            # check's threshold cannot mistake air for a thin part.
            joints[-1] = 0.0 if self.closed_on_air else 1.0 - float(self.hw.gripper.position())
            out["robot_joint_pos_0"] = joints
        return out

    def _record_frame(self, tag: str, frame=None, q=None) -> None:
        """Save a wrist frame, posed, if the run records."""
        rec = self.hw.recorder
        if rec is None:
            return
        frame = frame if frame is not None else self.hw.frame_after(time.monotonic() - 0.05)
        q = q if q is not None else self.hw.q()
        T_flange = self.hw.fk(q)
        rec.frame(
            tag,
            frame,
            q=q,
            T_world_cam=self.T_world_base @ T_flange @ self.hw.T_flange_cam,
            flange_work=cell.base_to_work(T_flange[:3, 3]),
        )

    def _observation(self, *, refresh_cameras: bool = False, obs=None, body_q=None):
        out = super()._observation(refresh_cameras=refresh_cameras, obs=obs, body_q=body_q)
        if "wrist" not in out or not refresh_cameras:
            # Only the graph's own look (``get_observation``) asks for cameras; the
            # per-step snapshot does not, and fetching a real frame there waited on
            # the camera every control step (and recorded 1077 frames in one run).
            return out
        frame = self.hw.frame_after(self.rested_at + SETTLE_S)
        q = self.hw.q()
        self._record_frame("observe", frame, q)
        intr = self.hw.camera.intrinsics()
        from robosimstudio.core.math import quat_xyzw_to_wxyz, xform_from_matrix

        pose = xform_from_matrix(self.T_world_base @ self.hw.fk(q) @ self.hw.T_flange_cam)
        out["wrist"] = {
            "images": {"rgb": frame.rgb, "depth": frame.depth},
            "depth_data": frame.depth,
            "intrinsics": np.array([[intr.fx, 0.0, intr.cx], [0.0, intr.fy, intr.cy], [0.0, 0.0, 1.0]]),
            "pose": np.concatenate([pose[:3], quat_xyzw_to_wxyz(pose[3:7])]),
        }
        return out
