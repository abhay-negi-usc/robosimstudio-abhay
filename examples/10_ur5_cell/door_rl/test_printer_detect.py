# SPDX-License-Identifier: Apache-2.0
"""``DoorBackend`` with ``printer: auto-markers``: the printer found from ArUco markers in the wrist camera's frames, before the first policy step.

    uv run python examples/10_ur5_cell/door_rl/test_printer_detect.py <ring checkpoint> <narrow checkpoint> <views folder> <registration.json> [waypoint]

``<views folder>`` is a ``capture-views`` folder (``wp_NNN/waypoint.json`` with frames and joints, ``meta.json`` with the intrinsics
and hand-eye) taken at the printer's registered place, ``<registration.json>`` the ``printer_markers.py register`` file, ``waypoint``
(default ``wp_002``) a view that sees the frame marker and both door markers. Offline: files only, no camera and no robot.

1. The real wrist frames give the registered pose, and the arm is held until they have come.
2. Refused before any policy motion: no marker in view, frames while the arm moves, a marker moved on the printer, a printer
   outside the trained range (the real one is outside a narrow checkpoint's), a printer more than 60 mm up. An open door and a
   printer 15 mm off its registered height are not refused: every model but the opener starts with the door open, and the
   height is measured.
3. A typed-in printer works unchanged; a door the runtime models that the locator has no frame for is a ConfigError.
4. ``untrained_placement``: the narrow, the ring and the wide ranges, edge by edge; a wide checkpoint is known by its settings.
5. One config runs every model: ``tasks`` names each one's checkpoint, and the episode's prompt picks the task.
"""

from __future__ import annotations

import dataclasses
import json
import math
import sys
import tempfile
from pathlib import Path

import backend_testlib as L
import door_backend as B
import door_policy_runtime as RT
import numpy as np
from PIL import Image
from ur5vla.policy.base import BackendContext
from ur5vla.types import CameraIntrinsics, Frame

PM = B.PM
RESULT: list[bool] = []


def check(name: str, cond: bool, detail: str = "") -> None:
    RESULT.append(bool(cond))
    print(f"  {'ok  ' if cond else 'FAIL'} {name}  {detail}")


class Capture:
    """One waypoint of a ``capture-views`` folder: its frames (RGB), joints and the hand-eye."""

    def __init__(self, views: Path, waypoint: str) -> None:
        meta = json.loads((views / "meta.json").read_text())
        self.T_flange_cam = np.array(meta["hand_eye"]["T_flange_cam"], float)
        self.intrinsics = {k: meta["intrinsics"][k] for k in ("fx", "fy", "cx", "cy", "width", "height")}
        wp = json.loads((views / waypoint / "waypoint.json").read_text())
        self.frames = [
            (np.asarray(Image.open(views / waypoint / f["rgb"]).convert("RGB")), np.array(f["q_rad"]), f["seq"])
            for f in wp["frames"]
        ]


def context(cap: Capture) -> BackendContext:
    ctx = L.context()
    ctx.intrinsics = {"wrist": CameraIntrinsics(**cap.intrinsics)}
    ctx.camera_poses = {"wrist": L.CameraPose(T_flange_cam=cap.T_flange_cam, source="test")}
    return ctx


def auto_backend(ckpt: str, reg: Path, cap: Capture, **params) -> B.DoorBackend:
    be = B.DoorBackend(
        tasks=L.tasks(ckpt),
        cameras={"wrist": {}},
        printer="auto-markers",
        printer_markers=str(reg),
        clearance_m=0.02,
        **params,
    )
    be.attach(context(cap))
    be.connect()
    be.reset()
    return be


def observe(be: B.DoorBackend, rgb: np.ndarray | None, q: np.ndarray, seq: int, t: float, qd=None):
    """An observation holding one wrist frame (``rgb``), taken at ``t``."""
    obs = L.observation(be, q, 0.0, t, qd=qd)
    img = {} if rgb is None else {"wrist": Frame(rgb, None, t, seq)}
    return dataclasses.replace(obs, images=img)


def run_frames(be, cap: Capture, frames=None, qd=None, t0: float = L.T0):
    """Feed the frames one observation each (0.1 s apart); the chunks returned, or the DoorDone that ended it."""
    out = []
    for k, (rgb, q, seq) in enumerate(frames if frames is not None else cap.frames):
        try:
            out.append(be.infer(observe(be, rgb, q, seq, t0 + 0.1 * k, qd)))
        except B.DoorDone as done:
            return out, done
    return out, None


def edited(reg: Path, change) -> Path:
    """A copy of the registration with ``change(dict)`` applied."""
    d = json.loads(reg.read_text())
    change(d)
    path = Path(tempfile.mkdtemp()) / "printer_markers.json"
    path.write_text(json.dumps(d))
    return path


def refused(be, cap: Capture, **kw):
    chunks, done = run_frames(be, cap, **kw)
    return done, chunks


def record(chunks, done):
    """The detection record the run's log gets: in the first chunk after the detection, or the end's detail if it ended there."""
    infos = [c.info for c in chunks] + ([done.detail] if done else [])
    return next((i["printer_detected"] for i in infos if "printer_detected" in i), None)


def real_frames(ring_ckpt: str, reg: Path, cap: Capture) -> None:
    print("the real wrist frames:")
    be = auto_backend(ring_ckpt, reg, cap)
    check(
        "nothing is known before the markers are read, the clearance guard stands off",
        not be.known and be.guards()[0](cap.frames[0][1]) is None,
    )
    chunks, done = run_frames(be, cap)
    n = be.cfg.detect_frames
    holds = [c for c in chunks if c.info.get("printer_frames")]
    check("the arm is held until the frames have come", len(holds) == n - 1 and all(c.info["hold"] for c in holds), f"{len(holds)} hold chunks of {n} frames")  # fmt: skip
    check("each hold chunk keeps the joints it was observed at", all(np.allclose(c.q_targets, cap.frames[i][1]) for i, c in enumerate(holds)))  # fmt: skip
    check("   the 5th observation went on to the policy (the start check ends it: no handle in this view)", done is None or done.reason == "handle_not_seen", str(done and done.reason))  # fmt: skip
    reg_d = json.loads(reg.read_text())
    want = PM.Pose(*reg_d["printer"]).in_door_frame(be.door)
    got = be.placed
    dxy = 1000 * math.hypot(got["x"] - want.x, got["y"] - want.y)
    dyaw = abs((got["yaw_deg"] - math.degrees(want.yaw) + 180) % 360 - 180)
    check("the registered pose", be.known and dxy < 3.0 and dyaw < 1.0 and abs(got["z"] - want.z) < 0.005,
          f"x {got['x']:.4f} y {got['y']:.4f} yaw {got['yaw_deg']:.2f} deg; {dxy:.2f} mm, {dyaw:.2f} deg off the registration")  # fmt: skip
    d = be.detected
    check("its fit is within the locator's bounds", d["fit_px"] < PM.MAX_FIT_PX and d["tilt_deg"] < PM.MAX_TILT_DEG, f"fit {d['fit_px']:.2f} px, tilt {d['tilt_deg']:.2f} deg, {d['z_mm']:+.1f} mm; markers {d['markers_used']}")  # fmt: skip
    check("the log gets the detection (JSON-safe)", record(chunks, done) == d and json.dumps(d) and json.dumps([c.info for c in chunks]))  # fmt: skip
    check("the runner is built for the found printer", np.allclose(be.runner.printer.origin[:2], [got["x"], got["y"]]))
    be.reset()
    check("a new episode finds the printer again", not be.known and be.detected is None)

    auto = auto_backend(ring_ckpt, reg, cap, start_check=False)
    chunks, done = run_frames(auto, cap)
    found = auto.runner.printer
    typed = B.DoorBackend(
        tasks=L.tasks(ring_ckpt),
        cameras={"wrist": {}},
        printer={"x": found.origin[0], "y": found.origin[1], "z": found.origin[2], "yaw_deg": math.degrees(found.yaw)},
        clearance_m=0.02,
        start_check=False,
    )
    typed.attach(context(cap))
    typed.connect()
    typed.reset()
    k = auto.cfg.detect_frames - 1  # the frame that completes the detection goes on to the first policy step
    rgb, q, seq = cap.frames[k]
    first = typed.infer(observe(typed, rgb, q, seq, L.T0 + 0.1 * k))
    check(
        "the step on the frame that finds the printer is the found printer's (the same as typing that pose in)",
        len(chunks) > k
        and not chunks[k].info.get("hold")
        and np.allclose(chunks[k].q_targets, first.q_targets, atol=1e-9),
        f"{len(chunks)} chunks" + ("" if done is None else f", then {done.reason}"),
    )


def refusals(ring_ckpt: str, narrow_ckpt: str, reg: Path, cap: Capture) -> None:
    print("refusals, before any policy motion:")
    blank = np.zeros_like(cap.frames[0][0])
    still = [(blank, cap.frames[0][1], 100 + i) for i in range(5)]
    done, chunks = refused(auto_backend(ring_ckpt, reg, cap), cap, frames=still)
    check("no marker in view", done and done.reason == "printer_not_found" and all(c.info.get("hold") for c in chunks), str(done and done.detail)[:90])  # fmt: skip
    moving = np.full(6, 0.2)
    done, _ = refused(auto_backend(ring_ckpt, reg, cap, detect_timeout_s=0.3), cap, qd=moving, frames=cap.frames * 2)
    check("frames taken while the arm moves are not used", done and done.reason == "printer_not_found" and "did not come" in done.detail["error"], str(done and done.detail))  # fmt: skip

    def move_frame_marker(d):
        for m in d["markers"].values():
            if m["role"] == "frame":
                m["corners"] = np.add(m["corners"], [0.0, 0.015, 0.0]).tolist()

    done, chunks = refused(auto_backend(ring_ckpt, edited(reg, move_frame_marker), cap), cap)
    check("a frame marker moved 15 mm on the printer", done and done.reason == "printer_markers_off" and len(done.detail["problems"]) >= 1, str(done and done.detail["problems"]))  # fmt: skip
    check("   and no chunk but holds came before it", all(c.info.get("hold") for c in chunks))

    def lower_registration(d):  # the registered printer sits 15 mm lower than the markers say it stands
        d["printer"][2] -= 0.015

    plain = record(*reversed(refused(auto_backend(ring_ckpt, reg, cap), cap)))
    done, chunks = refused(auto_backend(ring_ckpt, edited(reg, lower_registration), cap), cap)
    got = record(chunks, done)
    check("a printer 15 mm over its registered height is not refused", got is not None and not (done and done.reason.startswith("printer_")), str(done and done.reason))  # fmt: skip
    rise = got and plain and got["z_mm"] - plain["z_mm"]
    check("   and the record has it 15 mm higher", got is not None and abs(rise - 15.0) < 0.1, str(rise))

    def raise_printer(d):  # every marker 70 mm lower on the printer: the same frames see the printer 70 mm higher
        for m in d["markers"].values():
            m["corners"] = np.add(m["corners"], [0.0, 0.0, -0.070]).tolist()

    done, chunks = refused(auto_backend(ring_ckpt, edited(reg, raise_printer), cap), cap)
    check("a printer 70 mm up is refused for its height", done and done.reason == "printer_out_of_range" and "height_m" in done.detail["outside"], str(done and done.detail.get("outside")))  # fmt: skip
    check("   and no chunk but holds came before it", all(c.info.get("hold") for c in chunks))

    def slide(dx, dy):
        def change(
            d,
        ):  # every marker's registered place slid in the printer's frame: the printer is found that far the other way
            for m in d["markers"].values():
                m["corners"] = np.add(m["corners"], [dx, dy, 0.0]).tolist()

        return change

    done, _ = refused(auto_backend(narrow_ckpt, reg, cap), cap)
    check("the real printer is outside a narrow checkpoint's range", done and done.reason == "printer_out_of_range", str(done and done.detail["outside"]))  # fmt: skip
    check(
        "   and the detail has the printer and the fit",
        done.detail["printer"]["source"] == "markers" and "fit_px" in done.detail,
    )
    done, chunks = refused(auto_backend(ring_ckpt, edited(reg, slide(0.0, 0.10)), cap), cap)
    check(
        "a ring checkpoint takes a printer 10 cm to the side (the azimuth turn absorbs it)",
        record(chunks, done) is not None,
    )
    done, chunks = refused(auto_backend(ring_ckpt, edited(reg, slide(-0.40, 0.0)), cap), cap)
    check("a ring or wide checkpoint refuses a printer 0.38 m nearer the base's far side", done and done.reason == "printer_out_of_range" and {"radial_m", "distance_m"} & set(done.detail["outside"]), str(done and done.detail["outside"]))  # fmt: skip
    check("   with no chunk but holds before it", all(c.info.get("hold") for c in chunks))
    done, chunks = refused(auto_backend(ring_ckpt, reg, cap), cap)
    check("the ring checkpoint takes the real printer", record(chunks, done) is not None)

    def open_door(deg):
        def change(d):  # the door markers registered turned -deg about the hinge: the shut door in view reads deg open
            for m in d["markers"].values():
                if m["role"] == "door":
                    m["corners"] = (
                        B._load_markers().opened(np.array(m["corners"]), d["hinge"], math.radians(-deg)).tolist()
                    )

        return change

    done, chunks = refused(auto_backend(ring_ckpt, edited(reg, open_door(40.0)), cap), cap)
    got = record(chunks, done)
    door = [d for d in (got or {}).get("door_deg", {}).values() if d is not None]
    check("a door 40 deg open does not stop the run", got is not None and not (done and done.reason.startswith("printer_")), str(done and done.reason))  # fmt: skip
    check(
        "   and the record reads it 40 deg open, to 1.5 deg (the frame marker alone places the printer then)",
        bool(door) and all(abs(d - 40.0) < 1.5 for d in door),
        str(door),
    )


def config(ring_ckpt: str, reg: Path, cap: Capture) -> None:
    print("config and the typed-in pose:")
    base = {"tasks": L.tasks(ring_ckpt), "cameras": {"wrist": {}}}
    for name, (extra, says) in {
        "auto-markers needs printer_markers": ({"printer": "auto-markers"}, "needs printer_markers"),
        "auto-obj": ({"printer": "auto-obj", "printer_markers": str(reg)}, "not built yet"),
        "the old auto": ({"printer": "auto"}, "auto-markers"),
        "a typed pose does not read printer_markers": ({"printer": {"x": 0.9, "y": -0.2, "yaw_deg": 171.0}, "printer_markers": str(reg)}, "typed-in"),
        "an unknown printer string": ({"printer": "yes"}, "auto-obj"),
    }.items():  # fmt: skip
        try:
            B.DoorBackend(**base, **extra)
            check(f"{name} is a ConfigError saying {says!r}", False)
        except B.ConfigError as exc:
            check(f"{name} is a ConfigError saying {says!r}", says in str(exc), str(exc)[:70])
    be = L.make_backend(ring_ckpt, RT.PrinterPose.nominal())
    obs = L.observation(be, np.radians([-19.49, -42.49, -91.12, -72.28, 93.36, -3.33]), 0.0, L.T0)
    try:
        be.infer(obs)
    except B.DoorDone:  # the start check, with no handle in the frame: not a detection
        pass
    check("a typed-in printer is known at once and never detected", be.known and be.detected is None and be.placed["source"] == "yaml")  # fmt: skip
    check("   its metadata is unchanged", be.cfg.printer["x"] == RT.NOMINAL_ORIGIN[0])
    saved = RT.HANDLE_X
    try:
        RT.HANDLE_X = saved + 0.01
        B.runtime_door()
        check("a door the locator has no frame for is refused", False)
    except B.ConfigError as exc:
        check("a door the locator has no frame for is refused", True, str(exc)[:60])
    finally:
        RT.HANDLE_X = saved
    check("the runtime's door is the CAD door", B.runtime_door() == PM.DOOR)
    bad = edited(reg, lambda d: d.update(markers={}))
    try:
        auto_backend(ring_ckpt, bad, cap)
        check("a registration without a frame marker is refused", False)
    except B.ConfigError:
        check("a registration without a frame marker is refused", True)


def tasks(ring_ckpt: str, narrow_ckpt: str) -> None:
    print("one config, a task per model, the prompt picks it:")
    typed = {"printer": {"x": 0.9179, "y": -0.1958, "yaw_deg": 171.43}, "cameras": {"wrist": {}}, "clearance_m": None}
    for name, raw in {
        "no tasks": {},
        "tasks as a list": {"tasks": ["door_open"]},
        "an empty task list": {"tasks": {}},
        "a task that is only a path": {"tasks": {"door_open": ring_ckpt}},
        "a shared key in a task": {"tasks": {"door_open": {"checkpoint": ring_ckpt, "time_scale": 2.0}}},
        "the old top-level checkpoint": {"checkpoint": ring_ckpt},
    }.items():
        try:
            B.DoorBackend(**typed, **raw)
            check(name + " is a ConfigError", False)
        except B.ConfigError as exc:
            check(name + " is a ConfigError", True, str(exc)[:70])
    be = B.DoorBackend(
        **typed, tasks={"door_open": {"checkpoint": ring_ckpt}, "door_close": {"checkpoint": "/nonexistent.pt"}}
    )
    be.attach(L.context())
    try:
        be.connect()
        check("a missing checkpoint fails at connect, naming its task", False)
    except B.ConfigError as exc:
        check("a missing checkpoint fails at connect, naming its task", "tasks.door_close" in str(exc), str(exc)[:70])

    files = {"door_open": ring_ckpt, "other": narrow_ckpt}
    be = B.DoorBackend(**typed, tasks={k: {"checkpoint": v} for k, v in files.items()})
    be.attach(L.context())
    info = be.connect()
    check(
        "connect loads and records every task's checkpoint",
        {k: v["checkpoint"] for k, v in info.metadata["tasks"].items()} == {k: str(Path(v)) for k, v in files.items()}
        and all(len(v["checkpoint_sha256"]) == 64 for v in info.metadata["tasks"].values()),
    )
    q = np.radians([-19.49, -42.49, -91.12, -72.28, 93.36, -3.33])

    def episode(prompt: str):
        be.reset()
        obs = dataclasses.replace(L.observation(be, q, 0.0, L.T0), prompt=prompt)
        try:
            return be.infer(obs), None
        except B.DoorDone as done:
            return None, done

    for name in ("other", "door_open", "door_open", "other"):
        chunk, done = episode(name)
        task_info = (chunk.info if chunk else done.detail).get("task")
        check(
            f"   prompt {name!r}: its checkpoint runs, and every record names it",
            be.task == name and be.ckpt == Path(files[name]) and be.runner.policy.iter == info.metadata["tasks"][name]["checkpoint_iter"] and task_info == name,
            f"{be.ckpt.name}, info task {task_info}",
        )  # fmt: skip
    for prompt in ("door_shut", "", " door_open "):
        chunk, done = episode(prompt)
        ok = (chunk is None and done.reason == "unknown_task" and done.detail["tasks"] == list(files)) if prompt.strip() not in files else be.task == "door_open"  # fmt: skip
        check(
            f"   prompt {prompt!r}: "
            + ("refused before any chunk" if prompt.strip() not in files else "the name, spaces stripped"),
            ok,
            "" if done is None else done.reason,
        )


def ranges() -> None:
    print("untrained_placement:")

    def at(dx=0.0, dy=0.0, dyaw=0.0, dz=0.0):
        return RT.PrinterPose(np.add(RT.NOMINAL_ORIGIN, [dx, dy, dz]), RT.NOMINAL_YAW + math.radians(dyaw))

    u = RT.untrained_placement
    check("nominal is inside both", not u(at(), False) and not u(at(), True))
    check("narrow: +-4 cm and +-6 deg in", not u(at(0.04, -0.04, 6.0), False))
    check("narrow: 4.1 cm out in x", set(u(at(0.041), False)) == {"x_m"})
    check("narrow: 6.1 deg out", set(u(at(dyaw=-6.1), False)) == {"yaw_deg"})
    check(
        "narrow: the real printer (y -4.4 cm, 8.9 deg) is out",
        {"y_m", "yaw_deg"} <= set(u(at(-0.0105, -0.0444, 8.85), False)),
    )
    ray = RT.NOMINAL_ORIGIN[:2] / np.linalg.norm(RT.NOMINAL_ORIGIN[:2])
    check("ring: 30 deg more turn in", not u(at(dyaw=36.0), True) and set(u(at(dyaw=36.2), True)) == {"yaw_deg"})
    check("ring: 0.25 m nearer along the ray in", not u(at(*(-0.25 * ray)), True))
    check("ring: 0.4 m nearer is out", set(u(at(*(-0.40 * ray)), True)) == {"radial_m"})
    check(
        "ring: the same printer turned about the base is the same",
        not u(RT.PrinterPose(RT.rot_z(1.0) @ RT.NOMINAL_ORIGIN, RT.NOMINAL_YAW + 1.0), True),
    )
    check("ring: but a narrow one refuses the turned printer", u(RT.PrinterPose(RT.rot_z(1.0) @ RT.NOMINAL_ORIGIN, RT.NOMINAL_YAW + 1.0), False) != {})  # fmt: skip
    wide, half = RT.WideRange(1.0), RT.WideRange(0.5)
    check("wide: nominal and the real printer in", not u(at(), wide) and not u(at(-0.0105, -0.0444, 8.85), wide))
    check("wide: 0.29 m nearer along the ray in", not u(at(*(-0.29 * ray)), wide))
    check("wide: 0.31 m out", set(u(at(0.31), wide)) == {"distance_m"})
    check("wide: +-29 deg in, 31 deg out", not u(at(dyaw=29.0), wide) and not u(at(dyaw=-29.0), wide) and set(u(at(dyaw=31.0), wide)) == {"yaw_deg"})  # fmt: skip
    check("wide: 0.28 m further along the ray is out of reach", set(u(at(*(0.28 * ray)), wide)) == {"reach"})
    check("wide: half the range is half the disc and the turn", set(u(at(*(-0.20 * ray), 20.0), half)) == {"distance_m", "yaw_deg"})  # fmt: skip
    for name, rng_ in (("narrow", False), ("ring", True), ("wide", wide)):
        check(
            f"{name}: -10 and +60 mm up in, -11 and +61 mm out for the height",
            not u(at(dz=-0.010), rng_)
            and not u(at(dz=0.060), rng_)
            and set(u(at(dz=-0.011), rng_)) == {"height_m"}
            and u(at(dz=0.061), rng_).get("height_m", (0, 0))[1] == 0.060,
            f"{u(at(dz=-0.011), rng_)} {u(at(dz=0.061), rng_)}",
        )


def wide_checkpoint(ring_ckpt: str) -> None:
    """A checkpoint with ``wide_place`` is known as wide (its range, the targets' annulus from its settings, the reach set its
    settings name, with heights or not), and one whose reach set is not the file's is refused at load."""
    import hashlib

    import torch

    print("a wide checkpoint:")
    ck = torch.load(ring_ckpt, map_location="cpu", weights_only=False)
    ck["wide_place"] = 0.5
    ck["settings"] = {
        **ck["settings"],
        "WIDE_FILE": RT.WIDE_FILE.name,
        "WIDE_FILE_SHA256": hashlib.sha256(RT.WIDE_FILE.read_bytes()).hexdigest(),
    }
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "wide.pt"
        torch.save(ck, path)
        policy = RT.Policy(str(path))
        check("known as wide, half the range", isinstance(policy.ring, RT.WideRange) and abs(policy.ring.disc_m - 0.15) < 1e-9, repr(policy.ring))  # fmt: skip
        check("its targets in the annulus it trained with", policy.ring_radius == tuple(ck["settings"].get("RING_RADIUS", RT.RING_RADIUS)), str(policy.ring_radius))  # fmt: skip
        up_file = RT.WIDE_FILE.with_name("place_wide_z.npz")
        ck["wide_place"] = 1.0
        ck["settings"] |= {
            "WIDE_FILE": up_file.name,
            "WIDE_FILE_SHA256": hashlib.sha256(up_file.read_bytes()).hexdigest(),
        }
        torch.save(ck, path)
        ring = RT.Policy(str(path)).ring
        check("one trained with the printer raised reads its own reach set, 0-50 mm up", abs(ring.axes[3][-1] - 0.05) < 1e-9, repr(ring))  # fmt: skip
        z = np.load(up_file)
        i = np.argwhere(z["reach"][..., 0] & ~z["reach"][..., -1])[0]

        def raised(up: float, cell=(z["dx"][i[0]], z["dy"][i[1]], z["dyaw"][i[2]])) -> RT.PrinterPose:
            return RT.PrinterPose(RT.NOMINAL_ORIGIN + np.array([cell[0], cell[1], up]), RT.NOMINAL_YAW + cell[2])

        check(
            "   a placement the arm reaches on the table is out of reach 50 mm up",
            not RT.untrained_placement(raised(0.0), ring)
            and set(RT.untrained_placement(raised(0.05), ring)) == {"reach"},
            f"cell {i}",
        )
        check(
            "   a printer 55 mm up is judged at 50 mm, not refused for its height; 90 mm up is",
            set(RT.untrained_placement(raised(0.055), ring)) == {"reach"}
            and not RT.untrained_placement(raised(0.055, (0.0, 0.0, 0.0)), ring)
            and set(RT.untrained_placement(raised(0.09, (0.0, 0.0, 0.0)), ring)) == {"height_m"},
        )
        ck["settings"]["WIDE_FILE_SHA256"] = "0" * 64
        torch.save(ck, path)
        try:
            RT.Policy(str(path))
            check("another reach set is refused", False)
        except ValueError as e:
            check("another reach set is refused", "sha256" in str(e), str(e))


def main() -> int:
    if len(sys.argv) < 5:
        print(__doc__)
        return 2
    ring, narrow, views, reg = sys.argv[1], sys.argv[2], Path(sys.argv[3]), Path(sys.argv[4])
    cap = Capture(views, sys.argv[5] if len(sys.argv) > 5 else "wp_002")
    real_frames(ring, reg, cap)
    refusals(ring, narrow, reg, cap)
    config(ring, reg, cap)
    tasks(ring, narrow)
    ranges()
    wide_checkpoint(ring)
    print(f"{sum(RESULT)}/{len(RESULT)} passed")
    return 0 if all(RESULT) else 1


if __name__ == "__main__":
    raise SystemExit(main())
