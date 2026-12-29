# SPDX-License-Identifier: Apache-2.0
"""The printer-door policy as a ur5-VLA policy backend: ``backend: /abs/path/to/door_backend.py:DoorBackend``.

ur5-VLA is the hardware layer and the generic safety layer. This class is everything about the door: it finds the handle in
the raw images, estimates the door, compensates the tool's weight, builds the inputs, runs the checkpoint and the action
chain, decides when the episode is over (``PolicyDone(reason)``), undoes a refused chunk, and hands ur5-VLA the printer
clearance check through :meth:`guards`. The pure pipeline is ``door_policy_runtime.Runner``; this file is its I/O.

The only ur5-VLA imports are the interface it documents (policy.base, types, control.safety, config). ``DEPLOY.md`` has the
config table and what ur5-VLA supplies in ``BackendContext``.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import logging
import math
import sys
import time
from dataclasses import MISSING, astuple, dataclass, field, fields
from pathlib import Path
from typing import Any

import numpy as np
from ur5vla.config import ConfigError
from ur5vla.control.safety import Violation
from ur5vla.policy.base import BackendContext, PolicyBackend, PolicyDone
from ur5vla.types import ActionChunk, CameraIntrinsics, Frame, Observation, PolicyInfo

log = logging.getLogger(__name__)

Q_AT_MAX_S = 0.2
"""The arm's pose at a frame's capture is back-dated from the observation's by at most this long."""


def _load_runtime():
    """Import the sibling ``door_policy_runtime.py`` by path (it is not on any sys.path)."""
    path = Path(__file__).with_name("door_policy_runtime.py").resolve()
    mod = sys.modules.get("door_policy_runtime")
    if mod is not None and Path(mod.__file__).resolve() == path:
        return mod
    spec = importlib.util.spec_from_file_location("door_policy_runtime", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["door_policy_runtime"] = mod
    spec.loader.exec_module(mod)
    return mod


RT = _load_runtime()


def _load_markers():
    """Import ``printer_markers.py`` (one folder up: the ArUco locator) by path; it is not on any sys.path."""
    path = Path(__file__).resolve().parents[1] / "printer_markers.py"
    mod = sys.modules.get("printer_markers")
    if mod is not None and Path(mod.__file__).resolve() == path:
        return mod
    spec = importlib.util.spec_from_file_location("printer_markers", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["printer_markers"] = mod
    spec.loader.exec_module(mod)
    return mod


PM = _load_markers()


def runtime_door():
    """The door the runtime's constants model, as a ``printer_markers.Door``; it must be one of the two the locator can
    place a printer for (the CAD's, or the hand-measured one), so a changed door cannot quietly mix frames."""
    door = PM.Door(
        RT.HINGE,
        RT.GLASS_X0 + RT.GLASS[0],
        (RT.GLASS_Y0, RT.GLASS_Y1),
        (RT.GLASS_Z0, RT.GLASS_BOX[1][2]),
        (RT.HANDLE_X, RT.HANDLE_Y),
        RT.HANDLE_R,
        (RT.HANDLE_Z0, RT.HANDLE_Z0 + RT.HANDLE_H),
    )
    flat = lambda d: np.hstack([np.ravel(v) for v in astuple(d)])  # noqa: E731
    if not any(np.allclose(flat(door), flat(known), atol=1e-6) for known in (PM.DOOR, PM.HAND_DOOR)):
        raise ConfigError(
            f"door_policy_runtime's door ({door}) is neither printer_markers.DOOR nor HAND_DOOR: "
            "give printer_markers a Door for it before the markers can place the printer"
        )
    return door


class DoorDone(PolicyDone):
    """``PolicyDone`` whose text is the reason alone (``printer_pose_off``, ``opened``, ...) and whose ``detail`` is what was
    measured (the offsets, the door angles), for the log."""

    def __init__(self, reason: str, detail: dict[str, Any] | None = None) -> None:
        super().__init__(reason)
        self.reason, self.detail = reason, detail or {}


def _take(cls, raw: dict[str, Any] | None, where: str):
    """``cls(**raw)`` with an unknown or a missing key an error, not a silent default or a TypeError."""
    if raw is not None and not isinstance(raw, dict):
        raise ConfigError(f"{where}: a mapping of keys, not {raw!r}")
    raw = dict(raw or {})
    known = {f.name for f in fields(cls)}
    if unknown := set(raw) - known:
        raise ConfigError(f"{where}: unknown keys {sorted(unknown)}; known: {sorted(known)}")
    required = {f.name for f in fields(cls) if f.default is MISSING and f.default_factory is MISSING}
    if missing := required - set(raw):
        raise ConfigError(f"{where}: missing {sorted(missing)}")
    return cls(**raw)


@dataclass
class DetectorConfig:
    """The cyan handle in a colour image: HSV thresholds and the blob it must make."""

    hue_deg: tuple[float, float] = (185.0, 212.0)
    """Hue window on the 0..360 circle (tuned on the 2026-11-06 demo: the handle's saturated pixels at 194-202)."""
    sat_min: float = 0.35
    val_min: float = 0.20
    min_pixels: int = 40
    """A blob smaller than this is not a candidate."""
    max_blobs: int = 4
    """The largest this many blobs of a frame are cast, largest first, until one is accepted."""
    edge_margin_px: int = 2
    """A blob within this many pixels of the image's edge is cut off, so its centroid is not the handle's: rejected."""

    def __post_init__(self) -> None:
        self.hue_deg = tuple(float(v) for v in self.hue_deg)
        if len(self.hue_deg) != 2 or not 0 <= self.hue_deg[0] < self.hue_deg[1] <= 360:
            raise ConfigError("detector.hue_deg must be [low, high] within 0..360")
        if self.max_blobs < 1:
            raise ConfigError("detector.max_blobs must be >= 1")


@dataclass
class CameraConfig:
    """One camera the handle is looked for in (``cameras.<name>``; the name is ur5-VLA's logical camera name)."""

    detector: dict[str, Any] = field(default_factory=dict)
    fuse: bool = True
    """False: the camera is detected and judged, and logged, but never tells the policy. Fusing also needs the camera's pose to
    be ``calibrated`` (ur5-VLA's ``CameraPose``): both must allow it."""


PRINTER_FINDERS = ("auto-markers", "auto-obj")
"""The ``printer`` values that find the printer at the start of each run: from its ArUco markers, or by recognising the printer
itself (``auto-obj``: not built yet, a ConfigError)."""


@dataclass
class TaskConfig:
    """One entry of ``tasks``: what a model needs beyond the keys every model shares."""

    checkpoint: str
    """The training checkpoint (.pt) this task runs. Required."""


@dataclass
class DoorConfig:
    """The keys of the policy yaml that this class reads, besides the pipeline's own (``RuntimeConfig``). Every key but ``tasks``
    is shared by every model; an episode runs the task its prompt names."""

    tasks: dict[str, dict[str, Any]]
    """Task name (the prompt that runs it, e.g. ``door_open``) -> :class:`TaskConfig`. At least one."""
    printer: dict[str, float] | str
    """The printer frame in base, measured once per session: ``x``, ``y`` [m], ``yaw_deg`` of its +x (out of its front),
    and optionally ``z`` [m] (the table under it). Or one of :data:`PRINTER_FINDERS`: ``auto-markers``, the backend finds it
    from the ArUco markers in the wrist camera's frames before the first policy step (``printer_markers``); ``auto-obj``, by
    object recognition (not built yet). Required."""
    cameras: dict[str, dict[str, Any]]
    """Name -> :class:`CameraConfig`. At least one."""
    printer_markers: str | None = None
    """``printer: auto-markers`` only: the ``printer_markers.py register`` file (each marker's corners in the printer's frame)."""
    detect_frames: int = 5
    """``printer: auto-*``: wrist frames, each a new one, taken with the arm still, that the printer is found in."""
    detect_timeout_s: float = 5.0
    """``printer: auto-*``: the refusal when that many still frames have not come within this long [s]."""
    detect_still_rad_s: float = 0.02
    """``printer: auto-*``: a frame counts only while every joint moves slower than this [rad/s]."""
    gripper_open_reading: float = 0.012
    """The Robotiq's reading fully open and fully shut on nothing (episodes 8 and 9), mapped to the policy's 0 .. 0.98."""
    gripper_shut_reading: float = 0.906
    clearance_m: float | None = 0.02
    """The guard: nothing but the gripper's hand within this many metres of the printer's case, AMS or door glass. null: off."""
    guard_rate_deg_s: float = 50.0
    """How fast the door may move [deg/s] while a camera frame travels: an accepted sighting holds the guard's door within its
    angle +- (``SIGHT_ERR_DEG`` + this x the frame's age). Between sightings the door moves only as the arm moves it
    (:class:`door_policy_runtime.DoorSpan`). The hand at 0.25 m/s moves the handle under 50 deg/s."""
    horizon: int = 4
    """Chunk steps, 0.1 s apart: from-target, new target, then held."""
    time_scale: float = 1.0
    """Slow motion for bring-up: 2 = each 0.1 s policy step takes 0.2 s. The policy's clock runs that much slower."""
    torch_threads: int = 1
    device: str = "cpu"

    @property
    def auto(self) -> bool:
        """The printer is found at the start of each run (``auto-markers``, the one finder built), not typed in."""
        return isinstance(self.printer, str)

    def __post_init__(self) -> None:
        if self.auto:
            if self.printer == "auto-obj":
                raise ConfigError(
                    "printer: auto-obj (finding the printer by object recognition) is not built yet; use auto-markers or a typed-in pose"
                )
            if self.printer not in PRINTER_FINDERS:
                raise ConfigError(
                    f"printer must be x, y, yaw_deg (and z), or one of {list(PRINTER_FINDERS)}; got {self.printer!r}"
                )
            if not self.printer_markers:
                raise ConfigError(
                    "printer: auto-markers needs printer_markers: the registration file of printer_markers.py"
                )
            if self.detect_frames < 1 or self.detect_timeout_s <= 0 or self.detect_still_rad_s <= 0:
                raise ConfigError("detect_frames must be >= 1, detect_timeout_s and detect_still_rad_s > 0")
        else:
            if not isinstance(self.printer, dict):
                raise ConfigError(
                    f"printer must be x, y, yaw_deg (and z), or one of {list(PRINTER_FINDERS)}; got {self.printer!r}"
                )
            missing = {"x", "y", "yaw_deg"} - set(self.printer)
            if missing or set(self.printer) - {"x", "y", "yaw_deg", "z"}:
                raise ConfigError(f"printer needs x, y [m] and yaw_deg (and optionally z); got {sorted(self.printer)}")
            if self.printer_markers is not None:
                raise ConfigError("printer_markers is for printer: auto-markers; a typed-in printer does not read it")
        if not isinstance(self.tasks, dict) or not self.tasks:
            raise ConfigError("tasks: give at least one, e.g. door_open: {checkpoint: ...}")
        if not isinstance(self.cameras, dict) or not self.cameras:
            raise ConfigError("cameras: give at least one camera to look for the handle in")
        if not self.gripper_shut_reading > self.gripper_open_reading:
            raise ConfigError("gripper_shut_reading must be above gripper_open_reading")
        if self.horizon < 3:
            raise ConfigError("horizon must be >= 3: the chunk must outlast the next request")
        if not 1.0 <= self.time_scale <= 10.0:
            raise ConfigError(f"time_scale must be within 1 .. 10; got {self.time_scale}")
        if self.clearance_m is not None and self.clearance_m <= 0:
            raise ConfigError("clearance_m must be > 0, or null to turn the guard off")
        if self.guard_rate_deg_s <= 0:
            raise ConfigError("guard_rate_deg_s must be > 0")


def find_blobs(rgb: np.ndarray, cfg: DetectorConfig) -> list[tuple[float, float, int, bool]]:
    """The cyan blobs in an RGB image of at least cfg.min_pixels, largest first, at most cfg.max_blobs: each (u, v) its
    centroid in pixels, its size, and whether it touches the image's edge (within cfg.edge_margin_px)."""
    import cv2

    hsv = cv2.cvtColor(np.ascontiguousarray(rgb), cv2.COLOR_RGB2HSV)  # H 0..179 (deg / 2)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    lo, hi = cfg.hue_deg[0] / 2.0, cfg.hue_deg[1] / 2.0
    mask = ((h >= lo) & (h <= hi) & (s >= cfg.sat_min * 255) & (v >= cfg.val_min * 255)).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    _, _, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
    order = 1 + np.argsort(-stats[1:, cv2.CC_STAT_AREA], kind="stable")
    out, m = [], cfg.edge_margin_px
    for i in order[: cfg.max_blobs]:
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area < cfg.min_pixels:
            break
        x, y, w, hh = (
            int(stats[i, k]) for k in (cv2.CC_STAT_LEFT, cv2.CC_STAT_TOP, cv2.CC_STAT_WIDTH, cv2.CC_STAT_HEIGHT)
        )
        edge = x <= m or y <= m or x + w >= mask.shape[1] - m or y + hh >= mask.shape[0] - m
        out.append((float(centroids[i][0]), float(centroids[i][1]), area, bool(edge)))
    return out


def ray_from(T: np.ndarray, intr: CameraIntrinsics, u: float, v: float) -> tuple[np.ndarray, np.ndarray]:
    """The ray through pixel (u, v) of a camera at T_base_cam, in base: its origin and unit direction."""
    d = np.array([(u - intr.cx) / intr.fx, (v - intr.cy) / intr.fy, 1.0])
    return T[:3, 3].copy(), T[:3, :3] @ (d / np.linalg.norm(d))


def q_at(obs: Observation, t: float) -> np.ndarray:
    """The joints at time ``t`` (a frame's capture), back-dated from the observation's by their velocity."""
    if obs.qd is None:
        return obs.q
    return obs.q - obs.qd * float(np.clip(obs.t - t, 0.0, Q_AT_MAX_S))


@dataclass
class Eye:
    """A camera the handle is looked for in, as connected."""

    name: str
    cfg: CameraConfig
    detector: DetectorConfig
    intr: CameraIntrinsics | None = None
    frame: str = "flange"  # "flange": T is T_flange_cam; "base": T is T_base_cam
    T: np.ndarray | None = None
    calibrated: bool = True
    source: str = ""
    last_seq: int | None = None

    @property
    def fuse(self) -> bool:
        """Whether this camera's sightings may change the door state: the yaml allows it and the pose is a calibration."""
        return self.cfg.fuse and self.calibrated

    def pose(self, q: np.ndarray) -> np.ndarray:
        """T_base_cam for the arm at joints ``q``."""
        return RT.fk_frames(np.asarray(q, dtype=float)[None])[-1][0] @ self.T if self.frame == "flange" else self.T


@dataclass
class _Scan:
    """The wrist frames collected for one detection: per camera, each new frame's markers (id -> pixel corners) and the joints."""

    t0: float
    seq: dict[str, int] = field(default_factory=dict)
    seen: dict[str, list[dict[int, np.ndarray]]] = field(default_factory=dict)
    q: dict[str, list[np.ndarray]] = field(default_factory=dict)


class DoorBackend(PolicyBackend):
    needs_prompt = True
    """The prompt names the episode's task (a key of ``tasks``)."""

    def __init__(self, **params):
        rt_keys = RT.RuntimeConfig.keys()
        own = {k: v for k, v in params.items() if k not in rt_keys}
        try:
            runtime_cfg = RT.RuntimeConfig.from_dict({k: v for k, v in params.items() if k in rt_keys})
        except ValueError as exc:
            raise ConfigError(f"policy: {exc}") from exc
        self.cfg: DoorConfig = _take(DoorConfig, own, "policy (door)")
        self.tasks: dict[str, TaskConfig] = {
            name: _take(TaskConfig, raw, f"policy.tasks.{name}") for name, raw in self.cfg.tasks.items()
        }
        self.rcfg = runtime_cfg
        self.eyes: dict[str, Eye] = {}
        for name, raw in self.cfg.cameras.items():
            cc = _take(CameraConfig, raw, f"policy.cameras.{name}")
            self.eyes[name] = Eye(name, cc, _take(DetectorConfig, cc.detector, f"policy.cameras.{name}.detector"))
            if name not in self.rcfg.range_m:
                raise ConfigError(f"policy.cameras.{name}: no depth range; give range_m: {{{name}: [near, far]}}")
        self.ctx: BackendContext | None = None
        self.runner = None
        self.task: str | None = None
        """The task the runner is built for."""
        self._pick = True
        """The next observation's prompt picks the task: the episode's first."""
        self.ckpt: Path | None = None
        self.tool: RT.ToolWeight | None = None
        self.markers: dict | None = None
        """``printer: auto-markers``: the registration file's contents."""
        self.placed: dict[str, Any] = {}
        """Where the printer is taken to be (x, y, z, yaw_deg, and where that came from), for every log."""
        self.door = None
        self._reg_sha = None
        self._announce = False
        self.known = True
        """The clearance guard may check: the printer is where the yaml says, or markers have placed it this episode."""
        self.detected: dict[str, Any] | None = None
        """``printer: auto-*``: this episode's detection record, once the printer has been found."""
        self._scan: _Scan | None = None
        self.now = time.monotonic  # the guard's clock (the frames' and observations' clock)
        # (door angle [deg], host time of the sighting it is from), for the logs.
        self._door: tuple[float, float] = (0.0, -math.inf)
        # Where the door may be (the infer thread's), the joints and closure it was moved to, and what the guard (the exec
        # thread) reads: the door angles [deg] it may be at while the arm runs the chunk. Always replaced whole, never edited.
        self.sweep: RT.DoorSweep | None = None
        self._span: RT.DoorSpan | None = None
        self._span_at: tuple[np.ndarray, float] | None = None
        self._guard: np.ndarray = RT.DOOR_CELLS
        self._fresh = True
        self.steps = 0
        self.held_steps = 0
        """Chunks that held the arm still for the start check (not policy steps)."""

    # ---- PolicyBackend ----

    def attach(self, ctx: BackendContext) -> None:
        self.ctx = ctx
        for eye in self.eyes.values():
            eye.intr = (ctx.intrinsics or {}).get(eye.name)

    def connect(self) -> PolicyInfo:
        c, ctx = self.cfg, self.ctx
        if ctx is None:
            raise RuntimeError("DoorBackend.connect() before attach()")
        for eye in self.eyes.values():
            if eye.intr is None:
                raise ConfigError(f"camera {eye.name!r}: BackendContext.intrinsics has none for it")
            self._load_pose(eye, (ctx.camera_poses or {}).get(eye.name))
        tare_q, mass, com = self._tool(ctx)
        for name, task in self.tasks.items():
            if not Path(task.checkpoint).expanduser().is_file():
                raise ConfigError(f"policy.tasks.{name}.checkpoint: no file {task.checkpoint}")
        try:
            import torch
        except ImportError as exc:
            raise RuntimeError("the door checkpoint is a torch file: run from a venv with torch") from exc
        torch.set_num_threads(c.torch_threads)
        self.tool = RT.ToolWeight(tare_q, mass, com)
        if c.auto:
            self._read_registration()
            printer = RT.PrinterPose.nominal()  # stands in until the first observations place it
        else:
            p = c.printer
            printer = RT.PrinterPose.from_measured(
                float(p["x"]), float(p["y"]), math.radians(p["yaw_deg"]), **({"z": float(p["z"])} if "z" in p else {})
            )
        models = {}
        for name in self.tasks:  # each task's checkpoint is loaded once here, so a bad one fails before any episode
            frame = self._use(name, printer)
            models[name] = {
                "checkpoint": str(self.ckpt),
                "checkpoint_sha256": _sha256(self.ckpt),
                "checkpoint_iter": self.runner.policy.iter,
                "finish": self.runner.finish.kind,
            }
            if not c.auto and (outside := RT.untrained_placement(printer, self.runner.policy.ring)):
                log.warning("the typed-in printer is outside what %s trained for (value, limit): %s", name, outside)
        self.known = not c.auto
        yaw_off = math.degrees(RT.wrap(printer.yaw_seen - frame.theta))
        if c.time_scale != 1.0:
            log.warning(
                "door policy in SLOW MOTION: x%.2f (each 0.1 s step takes %.2f s)",
                c.time_scale,
                RT.POLICY_DT * c.time_scale,
            )
        for eye in self.eyes.values():
            log.info(
                "door policy: handle camera %r (%s%s)",
                eye.name,
                "on the arm" if eye.frame == "flange" else "fixed",
                "" if eye.fuse else "; LOGGED ONLY, not given to the policy",
            )
        rt_file = Path(RT.__file__)
        return PolicyInfo(
            backend="door",
            chunk_len=c.horizon,
            action_dt=RT.POLICY_DT * c.time_scale,
            cameras=list(self.eyes),
            metadata={
                "tasks": models,
                "runtime_sha256": _sha256(rt_file),
                "backend_sha256": _sha256(Path(__file__)),
                **(
                    {
                        "printer": c.printer,
                        "printer_markers": c.printer_markers,
                        "printer_markers_sha256": self._reg_sha,
                    }
                    if c.auto
                    else {
                        "printer": dict(c.printer),
                        "handle_seen": printer.handle_seen.tolist(),
                        "yaw_seen_deg": yaw_off,
                        "azimuth_deg": math.degrees(frame.theta),
                    }
                ),
                "cameras": {
                    n: {
                        "frame": e.frame,
                        "T": e.T.tolist(),
                        "calibrated": e.calibrated,
                        "fuse": e.fuse,
                        "source": e.source,
                        "detector": vars(e.detector),
                    }
                    for n, e in self.eyes.items()
                },
                "tool": {"mass_kg": mass, "com_m": list(com), "tare_q_deg": np.degrees(tare_q).tolist()},
                "runtime_config": {k: getattr(self.rcfg, k) for k in RT.RuntimeConfig.keys()},
                "clearance_m": c.clearance_m,
                "guard_rate_deg_s": c.guard_rate_deg_s,
                "time_scale": c.time_scale,
            },
        )

    def _read_registration(self) -> None:
        """``printer: auto-markers``: load the marker registration, and check the runtime's door, an arm camera and the frames' size."""
        path = Path(self.cfg.printer_markers).expanduser()
        if not path.is_file():
            raise ConfigError(f"policy.printer_markers: no file {path}")
        try:
            import cv2.aruco  # noqa: F401
            import scipy.optimize  # noqa: F401
        except ImportError as exc:
            raise ConfigError(
                f"printer: auto-markers locates the printer with scipy and OpenCV's aruco: {exc}"
            ) from exc
        try:
            self.markers = json.loads(path.read_text())
            frames = [i for i, m in self.markers["markers"].items() if m["role"] == "frame"]
            dictionary = self.markers["dictionary"]
        except (ValueError, KeyError, TypeError) as exc:
            raise ConfigError(f"policy.printer_markers {path}: not a printer_markers registration ({exc!r})") from exc
        if not frames or dictionary != PM.DICTIONARY:
            raise ConfigError(f"policy.printer_markers {path}: needs a frame marker of {PM.DICTIONARY}")
        self._reg_sha = _sha256(path)
        self.door = runtime_door()
        if not any(e.frame == "flange" and e.calibrated for e in self.eyes.values()):
            raise ConfigError(
                "printer: auto-markers reads the markers from a calibrated camera on the arm; none is among policy.cameras"
            )

    def _use(self, task: str, printer: RT.PrinterPose) -> RT.AzimuthFrame:
        """Build the runner for ``task``'s checkpoint and a printer at ``printer``."""
        self.task, self.ckpt = task, Path(self.tasks[task].checkpoint).expanduser()
        return self._build(printer)

    def select(self, prompt: str) -> None:
        """Run the task ``prompt`` names from this episode on; refuse (:class:`DoorDone`, before any motion) a name not in
        ``tasks``. The runner is rebuilt only for a different task, at the printer it stands at."""
        name = prompt.strip()
        if name not in self.tasks:
            raise DoorDone("unknown_task", {"prompt": prompt, "tasks": list(self.tasks)})
        if name != self.task:
            self._use(name, self.runner.printer)
            log.info("door policy: task %s (%s)", name, self.ckpt.name)

    def _build(self, printer: RT.PrinterPose) -> RT.AzimuthFrame:
        """The runner, the turn about the base and the door sweep for a printer at ``printer``."""
        c = self.cfg
        frame = RT.AzimuthFrame.from_printer(printer)
        try:
            self.runner = RT.Runner(
                str(self.ckpt), self.rcfg, printer, self.tool, device=c.device, frame=frame, time_scale=c.time_scale
            )
        except ValueError as exc:
            raise ConfigError(f"policy.checkpoint {self.ckpt}: {exc}") from exc
        self.sweep = RT.DoorSweep(printer)
        self.placed = _placed(printer, "yaml" if not c.auto else "markers")
        return frame

    def _load_pose(self, eye: Eye, pose: Any) -> None:
        """Take the camera's ``CameraPose`` from ur5-VLA: ``T_flange_cam`` (on the arm) or ``T_base_cam``, ``calibrated``, ``source``."""
        if pose is None:
            raise ConfigError(
                f"camera {eye.name!r} has no pose in BackendContext.camera_poses (no calibration in ur5-VLA's run config)"
            )
        eye.frame = "flange" if pose.T_flange_cam is not None else "base"
        eye.T = np.asarray(pose.T_flange_cam if pose.T_flange_cam is not None else pose.T_base_cam, dtype=float)
        eye.calibrated, eye.source = bool(pose.calibrated), str(pose.source)
        if eye.T.shape != (4, 4):
            raise ConfigError(f"camera {eye.name!r}: the pose must be 4x4, got {eye.T.shape}")
        if eye.frame == "flange" and not np.allclose(eye.T, RT.T_FLANGE_CAM, atol=1e-3):
            log.warning(
                "the hand-eye calibration of %r differs from the one the policy trained with "
                "(door_policy_runtime.T_FLANGE_CAM): the handle rays use the calibration, the clearance guard the runtime's copy",
                eye.name,
            )
        if eye.cfg.fuse and not eye.calibrated:
            log.warning(
                "camera %r's pose is an estimate, not a calibration (%s): it is logged only", eye.name, eye.source
            )

    @staticmethod
    def _tool(ctx: BackendContext) -> tuple[np.ndarray, float, np.ndarray]:
        """The F/T inputs from ur5-VLA, never defaulted: the tare pose, the tool's mass, and its centre of mass from the sensor's
        torque origin in the flange's axes (what ``ToolWeight(com=...)`` takes)."""
        fields = {"ft_tare_q": ctx.ft_tare_q, "tool_mass_kg": ctx.tool_mass_kg, "tool_com_m": ctx.tool_com_m}
        missing = [k for k, v in fields.items() if v is None]
        if missing:
            raise ConfigError(
                f"the door policy reads the contact wrench and needs BackendContext.{', '.join(missing)} "
                "(no F/T sensor, no tare pose, or a null tool mass in ur5-VLA's run config)"
            )
        return (
            np.asarray(fields["ft_tare_q"], float),
            float(fields["tool_mass_kg"]),
            np.asarray(fields["tool_com_m"], float),
        )

    def guards(self) -> list:
        return [] if self.cfg.clearance_m is None else [self.clearance_guard]

    def clearance(self, q: np.ndarray, cells: np.ndarray) -> float:
        """The least clearance of the arm to the printer with the door at any of the angles ``cells`` [deg]."""
        return float(RT.watchdog_clearance(q, self.runner.printer, cells))

    def clearance_guard(self, q: np.ndarray) -> Violation | None:
        """No point of the arm but the gripper's hand within clearance_m of the printer, with the door at any angle it may be
        at while the arm runs its chunk (:class:`door_policy_runtime.DoorSpan`)."""
        if not self.known:  # the printer is not placed yet: the arm only holds still
            return None
        cells = self._guard  # the infer thread replaces it whole
        d = self.clearance(q, cells)
        if d < self.cfg.clearance_m:
            deg, t_known = self._door
            return Violation(
                "clearance",
                {
                    "clearance_m": d,
                    "limit_m": self.cfg.clearance_m,
                    "door_deg": deg,
                    "door_band_deg": [float(cells[0]), float(cells[-1])],
                    "door_may_deg": _ranges(cells),
                    "door_age_s": round(self.now() - t_known, 3),
                    "point": "arm (flange, D415, wrist, forearm or elbow)",
                    "obstacle": "printer's case, AMS or door glass",
                    "source": "the door policy (policy.clearance_m)",
                },
            )
        return None

    def _follow(self, q: np.ndarray, closure: float) -> None:
        """Move where the door may be along the arm's path since the last observation."""
        q0, c0 = self._span_at
        self._span, _ = self._span.along(self.sweep, np.stack([q0, np.asarray(q, dtype=float)]), [c0, closure])
        self._span_at = (np.asarray(q, dtype=float).copy(), closure)

    def _plan(self, q: np.ndarray, closure: float, targets: np.ndarray | None = None, grip=()) -> None:
        """The guard's door angles: wherever the door may be as the arm goes from ``q`` through ``targets``, the gripper held
        at ``closure`` or going to its commands ``grip`` on the way to the first, widened by the printer pose's error."""
        path = np.asarray(q, dtype=float)[None] if targets is None else np.vstack([q, targets])
        _, ever = self._span.along(self.sweep, path, closure)
        grip = np.array([self.closure(g) for g in grip])  # a command is where the reading goes
        if len(grip) and np.abs(grip - closure).max() > 0.01:
            ever |= self._span.along(self.sweep, path, np.r_[closure, grip])[1]
        grow = round(RT.POSE_ERR_DEG / (RT.DOOR_CELLS[1] - RT.DOOR_CELLS[0]))
        ever = np.convolve(ever, np.ones(2 * grow + 1), "same") > 0
        self._guard = RT.DOOR_CELLS[ever] if ever.any() else RT.DOOR_CELLS  # nowhere is a contradiction: anywhere

    def reset(self) -> None:
        self._fresh = True  # the runner is reset at the first observation: it needs q
        self._pick = True
        if self.cfg.auto:
            self.known, self.detected, self._scan = False, None, None
        self._guard = RT.DOOR_CELLS
        self.steps = 0
        self.held_steps = 0
        for eye in self.eyes.values():
            eye.last_seq = None

    def close(self) -> None:
        pass

    def closure(self, reading: float) -> float:
        """The gripper as the policy reads it: 0 open .. 0.98 shut on nothing."""
        c = self.cfg
        return float(
            np.clip(
                0.98 * (reading - c.gripper_open_reading) / (c.gripper_shut_reading - c.gripper_open_reading), 0.0, 1.0
            )
        )

    def clock(self, t: float) -> float:
        """The policy's clock at host time ``t``: slower than the host's by time_scale."""
        return t / self.cfg.time_scale

    def begin(self, obs: Observation) -> None:
        """A new episode from this first observation (infer calls it; a test that feeds :meth:`sight` first calls it itself)."""
        closure = self.closure(obs.gripper)
        self.runner.reset(obs.q, closure, self.clock(obs.t))
        # An opener starts with the door shut (the operator's check); a closer's door may be anywhere until it is seen.
        deg = self.runner.door_estimate()[0]
        self._door = (deg, -math.inf if self.runner.policy.close else obs.t)
        q = np.asarray(obs.q, dtype=float).copy()
        may = (
            np.ones(len(RT.DOOR_CELLS), dtype=bool)
            if self.runner.policy.close
            else np.abs(RT.DOOR_CELLS - deg) <= RT.SIGHT_ERR_DEG
        )
        self._span = RT.DoorSpan.start(may, self.sweep.contacts(q[None], closure, closure)[0])
        self._span_at = (q, closure)
        self._plan(q, closure)
        self._fresh = False

    def infer(self, obs: Observation) -> ActionChunk:
        c = self.cfg
        if obs.ft is None:
            raise RuntimeError("no F/T reading in the observation: the door policy needs the Axia80")
        if self._pick:
            self.select(obs.prompt)
            self._pick = False
        if c.auto and self.detected is None:
            held = self._find_printer(obs)
            if held is not None:
                return held
        run = self.runner  # after both: each may build a new one
        closure = self.closure(obs.gripper)
        if self._fresh:
            self.begin(obs)
        else:
            self._follow(obs.q, closure)
        looks = self._look(obs)
        lo = obs.ft if obs.ft_min is None else obs.ft_min
        hi = obs.ft if obs.ft_max is None else obs.ft_max
        step = run.step(RT.Sensors(obs.q, closure, obs.ft, lo, hi, self.clock(obs.t), obs.qd), c.horizon, obs.held)
        deg = run.door_estimate()[0]
        if step.why:
            pose = step.checks.get("pose", {})
            if step.why in ("printer_pose_off", "handle_not_seen"):
                log.warning(
                    "door policy ends %s (%s check, %d steps taken): %s", step.why, pose.get("phase"), self.steps, pose
                )
            raise DoorDone(step.why, self._stamp({**step.checks, "looks": looks, "printer": self.placed}))
        if (
            step.hold
        ):  # the start check: the arm rests at the start, so its own joints are the targets; the gripper as it is
            self.held_steps += 1
            self._plan(obs.q, closure)
            info = {"hold": True, "held_steps": self.held_steps, "looks": looks, "checks": step.checks, "door_deg": deg}
            return self._hold(obs, info)
        self.steps += 1
        self._plan(obs.q, closure, step.q_targets, step.gripper)
        cells = self._guard
        info = {
            "x": step.x,
            "a": step.a,
            "closure": closure,
            "door_deg": deg,
            "door_age_s": obs.t - self._door[1],
            "door_band_deg": [float(cells[0]), float(cells[-1])],
            "door_may_deg": _ranges(cells),
            "handle_live": run.obs.handle_live,
            "looks": looks,
            "checks": step.checks,
            "held": obs.held,
            "reanchored": step.reanchored,
            "step": self.steps,
            "printer": self.placed,
        }
        return ActionChunk(step.q_targets, step.gripper, RT.POLICY_DT * c.time_scale, self.now(), self._stamp(info))

    def _stamp(self, info: dict[str, Any]) -> dict[str, Any]:
        """The first chunk after a detection carries the whole detection record, for the run's log."""
        info = {**info, "task": self.task}
        if self._announce:
            self._announce = False
            return {**info, "printer_detected": self.detected}
        return info

    def _hold(self, obs: Observation, info: dict[str, Any]) -> ActionChunk:
        """A chunk that keeps the arm and the gripper where they are."""
        c = self.cfg
        info = self._stamp(info)
        return ActionChunk(
            np.tile(obs.q, (c.horizon, 1)),
            np.full(c.horizon, obs.gripper),
            RT.POLICY_DT * c.time_scale,
            self.now(),
            info,
        )

    # ---- the printer, from the markers

    def _find_printer(self, obs: Observation) -> ActionChunk | None:
        """``printer: auto-markers``, until the printer is placed: collect still wrist frames while holding the arm (a hold chunk each
        call); then locate the printer from their markers, refuse (:class:`DoorDone`) if it cannot be placed or is not where the
        policy can run, and otherwise build the runner for it (None: go on to the first policy step on this observation)."""
        c = self.cfg
        arm = [e for e in self.eyes.values() if e.frame == "flange" and e.calibrated]
        scan = self._scan = self._scan or _Scan(obs.t, seen={e.name: [] for e in arm}, q={e.name: [] for e in arm})
        still = obs.qd is None or float(np.abs(obs.qd).max()) <= c.detect_still_rad_s
        for eye in arm:
            frame = obs.images.get(eye.name)
            if frame is None or frame.seq == scan.seq.get(eye.name):
                continue
            scan.seq[eye.name] = frame.seq
            if not still:
                continue
            if frame.rgb.shape[:2] != (eye.intr.height, eye.intr.width):
                raise DoorDone(
                    "printer_not_found",
                    {
                        "error": f"camera {eye.name!r}: a {frame.rgb.shape[1]}x{frame.rgb.shape[0]} frame, intrinsics for {eye.intr.width}x{eye.intr.height}"
                    },
                )
            scan.seen[eye.name].append(PM.detect(frame.rgb)[0])
            scan.q[eye.name].append(q_at(obs, frame.t_capture))
        have = {n: len(v) for n, v in scan.seen.items()}
        if min(have.values()) < c.detect_frames:
            if obs.t - scan.t0 > c.detect_timeout_s:
                raise DoorDone(
                    "printer_not_found",
                    {
                        "error": f"{c.detect_frames} still frames did not come in {c.detect_timeout_s:.1f} s",
                        "frames": have,
                    },
                )
            return self._hold(obs, {"hold": True, "printer_frames": have})
        views = []
        for eye in arm:
            seen = scan.seen[eye.name]
            corners = {i: np.median([f[i] for f in seen if i in f], axis=0) for i in set().union(*seen)}
            q = np.median(scan.q[eye.name], axis=0)
            K = np.array([[eye.intr.fx, 0.0, eye.intr.cx], [0.0, eye.intr.fy, eye.intr.cy], [0.0, 0.0, 1.0]])
            views.append(PM.View(eye.pose(q), K, np.array(eye.intr.coeffs, float), corners, eye.name, eye.name))
        self._scan = None
        self._place(views, have)
        return None

    def _place(self, views: list, frames: dict[str, int]) -> None:
        """Locate the printer in ``views``, check it, and build the runner for it; raise :class:`DoorDone` instead if not."""
        c = self.cfg
        seen = sorted({i for v in views for i in v.corners})
        try:
            got = PM.locate(views, self.markers)
        except ValueError as exc:
            raise DoorDone("printer_not_found", {"error": str(exc), "markers_seen": seen, "frames": frames}) from exc
        cad = got.printer
        measured = {"x": cad.x, "y": cad.y, "z": cad.z, "yaw_deg": math.degrees(cad.yaw) % 360.0}
        fit = {"fit_px": got.fit_px, "tilt_deg": got.tilt_deg, "z_mm": got.z_mm, "markers_used": got.used}
        if got.problems:
            raise DoorDone("printer_markers_off", {"problems": got.problems, **fit, "cad_pose": measured})
        pose = cad.in_door_frame(self.door)  # the frame the runtime's door model is in
        printer = RT.PrinterPose.from_measured(pose.x, pose.y, pose.yaw, z=pose.z)
        outside = RT.untrained_placement(printer, self.runner.policy.ring)
        if outside:
            raise DoorDone(
                "printer_out_of_range",
                {
                    "outside": {k: {"value": v, "limit": lim} for k, (v, lim) in outside.items()},
                    "ring": self.runner.policy.ring,
                    "printer": _placed(printer, "markers"),
                    **fit,
                },
            )
        frame = self._build(printer)
        self.known, self._announce = True, True
        self.detected = {
            **fit,
            "printer": self.placed,
            "cad_pose": measured,
            "door_model": "cad" if self.door == PM.DOOR else "hand",
            "yaw_seen_deg": math.degrees(RT.wrap(printer.yaw_seen - frame.theta)),
            "azimuth_deg": math.degrees(frame.theta),
            "door_deg": {k: (None if d is None else float(d[0])) for k, d in got.door.items()},
            "frames": frames,
            "markers_seen": seen,
            "registration": c.printer_markers,
            "registration_sha256": self._reg_sha,
        }
        log.info("door policy: printer found from markers %s: %s (fit %.2f px)", got.used, self.placed, got.fit_px)

    def chunk_refused(self) -> None:
        """The arm never runs the last step: put back the last action, the gripper command and the chain."""
        self.runner.restore()

    # ---- the handle, from the cameras ----

    def sight(self, camera: str, origin: np.ndarray, direction: np.ndarray, t_capture: float, optical_axis: np.ndarray):
        """One camera blob's ray (base frame; ``t_capture`` host time) judged and, if accepted by a fusing camera, taken as the
        policy's newest sighting of the handle. The seam below the detector. Returns the runner's ``Verdict``."""
        eye = self.eyes[camera]
        v = self.runner.look(origin, direction, self.clock(t_capture), optical_axis, camera, fuse=eye.fuse)
        if eye.fuse and self.runner.checking:  # the start check: every blob's offset from the configured shut handle
            off = self.runner.probe(origin, direction, optical_axis, camera)
            if off is not None:
                self.runner.note_frame(self.clock(t_capture), off)
        if v.accepted and eye.fuse:
            deg = self.runner.door_estimate()[0]
            self._door = (deg, max(self._door[1], t_capture))
            if self._span is not None:
                # the door is within the sighting's angle, give or take what it moved since the capture
                err = RT.SIGHT_ERR_DEG + self.cfg.guard_rate_deg_s * max(0.0, self.now() - t_capture)
                self._span = self._span.seen(deg - err, deg + err)
        return v

    def _look(self, obs: Observation) -> dict[str, dict[str, Any]]:
        """Look for the handle in each camera's newest frame (each frame once). Returns what each camera found."""
        looks = {}
        for eye in self.eyes.values():
            frame = obs.images.get(eye.name)
            if frame is None or frame.seq == eye.last_seq:
                continue
            eye.last_seq = frame.seq
            looks[eye.name] = self._look_in(eye, frame, obs)
        return looks

    def _look_in(self, eye: Eye, frame: Frame, obs: Observation) -> dict[str, Any]:
        """The largest blob of the frame the checks accept; else the one nearest the circle, and why it was rejected."""
        blobs = find_blobs(frame.rgb, eye.detector)
        out: dict[str, Any] = {
            "seq": frame.seq,
            "t_capture": frame.t_capture,
            "found": bool(blobs),
            "candidates": len(blobs),
        }
        if not blobs:
            return out
        T = eye.pose(q_at(obs, frame.t_capture))
        tries = []
        for u, v, px, edge in blobs:
            r = {"u": u, "v": v, "pixels": px, "edge": edge, "accepted": False, "reason": "edge"}
            if not edge:
                origin, direction = ray_from(T, eye.intr, u, v)
                verdict = self.sight(eye.name, origin, direction, frame.t_capture, T[:3, 2])
                r.update(verdict.as_dict(), fused=bool(verdict.accepted and eye.fuse))
            tries.append(r)
            if r["accepted"]:
                break
        best = next((t for t in tries if t["accepted"]), None) or min(
            tries, key=lambda t: t.get("off_circle_m") or math.inf
        )
        return {**out, **best}


def _placed(printer: RT.PrinterPose, source: str) -> dict[str, Any]:
    """The printer as the runtime takes it, for the logs: x, y, z [m], yaw [deg] and where it came from."""
    return {
        "x": float(printer.origin[0]),
        "y": float(printer.origin[1]),
        "z": float(printer.origin[2]),
        "yaw_deg": math.degrees(printer.yaw) % 360.0,
        "source": source,
    }


def _ranges(cells: np.ndarray) -> list[list[float]]:
    """Door angles [deg] on :data:`door_policy_runtime.DOOR_CELLS` as [from, to] ranges."""
    mask = np.isin(RT.DOOR_CELLS, cells)
    return [[float(RT.DOOR_CELLS[a]), float(RT.DOOR_CELLS[b])] for a, b in RT._runs(mask)]


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()
