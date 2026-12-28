# SPDX-License-Identifier: Apache-2.0
"""The two-sighting finish and the printer-pose checks of ``DoorBackend``.

    UR5VLA_SRC=<ur5-VLA src> uv run python examples/10_ur5_cell/door_rl/test_pose_check.py

Sim-free (the checkpoints on the CPU, the camera's rays from ``backend_testlib``), then the recorded real runs.

1. The start check holds the arm: chunks at the measured joints with the gripper as it is, the normal horizon and cadence, the
   policy's own clock and inputs untouched (its first step equals a backend with no check fed the same observation).
2. It rejects a printer pose that is off (``printer_pose_off``, before any motion, with the measured offset in the detail), accepts
   one that is near, ends ``handle_not_seen`` when nothing is seen, and its keys work.
3. The running check ends ``printer_pose_off`` on a median off-circle distance over its limit.
4. The finish needs two sightings: one false high sighting cannot end an episode (opened, the 90 deg latch, ``released``), two true
   ones do; a second blob of the same frame is not a second sighting; with one sighting nothing finishes.
5. The recorded real runs: the four 21900 runs with the printer pose measured by touch pass the start check, the shadow run (the
   training's nominal pose, 24 mm off the handle's circle at every sighting) is rejected before moving; none of the four is ended by
   the running check; and how long the check takes.
"""

from __future__ import annotations

import collections
import sys
from pathlib import Path

import backend_testlib as L
import cv2
import door_backend as B
import door_policy_runtime as RT
import numpy as np
from ur5vla.policy.base import PolicyDone
from ur5vla.types import Frame, Observation

HERE = Path(__file__).resolve().parent
C26400 = str(HERE / "runs/ppo_door_v9_ring/candidate_26400.pt")
C21900 = str(HERE / "runs/ppo_door_v5_half/ckpt_21900.pt")
Q0 = np.radians([-19.49, -42.49, -91.12, -72.28, 93.36, -3.33])
DT = RT.POLICY_DT
RESULT: list[bool] = []


def check(name: str, cond: bool, detail: str = "") -> None:
    RESULT.append(bool(cond))
    print(f"  {'ok  ' if cond else 'FAIL'} {name}  {detail}")


def backend(ckpt: str, **params) -> B.DoorBackend:
    be = L.make_backend(ckpt, RT.PrinterPose.nominal(), **params)
    be.runner.policy.act = lambda x: np.full(
        RT.ACT_DIM, 0.1
    )  # a fixed action: the checks are decided before the network
    return be


def sight_at(be, k: int, along: float = 0.0, deg: float = 0.0, radial: float = 0.0, t_off: float = 0.0, camera="wrist"):
    """A sighting of the handle in the frame captured at step ``k``: the door at ``deg``, the pose wrong by ``along`` [m] in the
    printer frame's x (the camera's line of sight is mostly along it) and the sighting ``radial`` [m] off the handle's circle."""
    pr = be.runner.printer
    p = L.handle_point(pr, deg)[:2]
    ux = (pr.to_base(np.array([1.0, 0.0, 0.0])) - pr.origin)[:2]
    r = np.array([RT.HANDLE_LOCAL[0] - RT.HINGE[0], RT.HANDLE_LOCAL[1] - RT.HINGE[1], 0.0])
    ur = (pr.to_base(r / np.linalg.norm(r)) - pr.origin)[:2]
    o, d, ax = L.ray_to(be, p + along * ux + radial * ur, lean=(1.0, 0.0, 1.0))
    return be.sight(camera, o, d, L.T0 + k * DT + t_off, ax)


def obs_at(be, k: int, q=Q0, closure: float = 0.0):
    return L.observation(be, q, closure, L.T0 + k * DT)


def confirmed(be) -> float | None:
    d = be.runner.door_confirmed()
    return None if d is None else round(d, 6) + 0.0


def run_until(be, ks, **kw):
    """infer at steps ``ks`` with a sighting each (``kw`` to ``sight_at``); the chunks, and the PolicyDone that ended it."""
    out = []
    for k in ks:
        sight_at(be, k, **kw)
        try:
            out.append(be.infer(obs_at(be, k)))
        except PolicyDone as e:
            return out, e
    return out, None


def start_check() -> None:
    print("the start check holds the arm, keeps the policy's clock and inputs:")
    be, ref = backend(C26400), backend(C26400, start_check=False)
    be.begin(obs_at(be, 0))
    ref.begin(obs_at(ref, 0))
    chunks, done = run_until(be, range(0, 6), along=0.0)
    holds = [c for c in chunks if c.info.get("hold")]
    check(
        "no end, two holds then policy steps",
        done is None and len(holds) == 2 and len(chunks) == 6,
        f"{len(holds)} holds",
    )
    check(
        "a hold chunk: targets at the measured joints, the gripper as it is, the horizon and cadence",
        all(
            np.allclose(c.q_targets, Q0)
            and c.q_targets.shape == (be.cfg.horizon, 6)
            and np.allclose(c.gripper, be.cfg.gripper_open_reading)
            and abs(c.dt - DT) < 1e-12
            for c in holds
        ),
    )
    check(
        "the offset is in the hold's info",
        holds[0].info["checks"]["pose"]["frames"] == 1,
        str(holds[0].info["checks"]["pose"]),
    )
    # the reference gets the same sightings and the same observation at the check's end
    for k in range(0, 3):
        sight_at(ref, k)
    r = ref.infer(obs_at(ref, 2))
    first = chunks[2]
    check(
        "the policy's first step equals one with no check at that observation",
        np.array_equal(first.info["x"], r.info["x"]) and np.array_equal(first.q_targets, r.q_targets),
    )
    check(
        "the clock starts at the first policy step",
        be.runner.finish.t_start is not None and abs(be.runner.finish.t_start - be.clock(L.T0 + 2 * DT)) < 1e-9,
        f"t_start {be.runner.finish.t_start - be.clock(L.T0):.2f} s after the first observation",
    )
    be = backend(C21900, timeout_s=1.0)
    be.begin(obs_at(be, 0))
    chunks, done = run_until(be, range(0, 40), along=0.0)
    check(
        "timeout_s counts from the first policy step",
        done is not None and str(done) == "timeout" and len(chunks) == 12 - 2 + 2,
        f"{done!s} after {len(chunks)} chunks (12 = 0.2 s check + 1.0 s)",
    )
    # held arm and a policy step after: the chain starts from the observation after the check
    be = backend(C26400)
    be.begin(obs_at(be, 0))
    q_late = Q0 + 0.001
    sight_at(be, 0)
    be.infer(obs_at(be, 0))
    sight_at(be, 1)
    be.infer(obs_at(be, 1))
    sight_at(be, 2)
    c = be.infer(obs_at(be, 2, q=q_late))
    check("the first policy chunk starts from the joints after the check", np.allclose(c.q_targets[0], q_late))


def rejection() -> None:
    print("the start check's verdict:")
    for err, passes in ((0.0, True), (0.01, True), (0.02, True), (0.03, False), (0.04, False), (-0.04, False)):
        be = backend(C21900)
        be.begin(obs_at(be, 0))
        chunks, done = run_until(be, range(0, 4), along=err)
        moved = [c for c in chunks if not c.info.get("hold")]
        if passes:
            check(f"{1000 * err:+.0f} mm along the sight line passes", done is None and moved, "")
        else:
            d = getattr(done, "detail", {})
            check(
                f"{1000 * err:+.0f} mm along the sight line: printer_pose_off before moving",
                str(done) == "printer_pose_off" and not moved and abs(d["pose"]["offset_m"] - abs(err)) < 2e-3,
                f"measured {1000 * d['pose']['offset_m']:.1f} mm in {d['pose']['frames']} frames" if done else "no end",
            )
    be = backend(C21900)
    be.begin(obs_at(be, 0))
    done, holds = None, 0
    for k in range(0, 30):
        try:
            c = be.infer(obs_at(be, k))
        except PolicyDone as e:
            done = e
            break
        holds += bool(c.info.get("hold"))
    check(
        "no handle in view: handle_not_seen at 1.5 s, holding till then",
        str(done) == "handle_not_seen" and holds == 15,
        f"{holds} holds, then {done}",
    )
    be = backend(C21900, start_sightings=5, start_timeout_s=0.25)
    be.begin(obs_at(be, 0))
    chunks, done = run_until(be, range(0, 10), along=0.0)
    check(
        "start_timeout_s: with 4 of 5 frames in at the timeout it judges those (and passes)",
        done is None and sum(bool(c.info.get("hold")) for c in chunks) == 3,
        f"{sum(bool(c.info.get('hold')) for c in chunks)} holds",
    )
    be = backend(C21900, start_check=False)
    be.begin(obs_at(be, 0))
    chunks, done = run_until(be, range(0, 3), along=0.2)
    check("start_check false: no hold, no end", done is None and not any(c.info.get("hold") for c in chunks))
    try:
        RT.RuntimeConfig(start_sightings=0)
        check("start_sightings 0 is refused", False)
    except ValueError:
        check("start_sightings 0 is refused", True)


def running() -> None:
    print("the running check:")
    for off, ends in ((0.012, False), (0.025, True)):
        be = backend(C21900, start_check=False, running_check=True)
        be.begin(obs_at(be, 0))
        chunks, done = run_until(be, range(0, 30), radial=off)
        check(
            f"accepted sightings {1000 * off:.0f} mm off the circle: {'ends' if ends else 'goes on'}",
            (str(done) == "printer_pose_off") == ends and (done is None or done.detail["pose"]["phase"] == "running"),
            f"{done}, median {1000 * be.runner.pose.running()[1]:.1f} mm, after {len(chunks)} chunks",
        )


def finish() -> None:
    print("the finish needs two sightings:")
    for ckpt, label in ((C21900, "opened (21900)"), (C26400, "the 90 deg latch (26400)")):
        be = backend(ckpt, start_check=False, running_check=False)
        grip = 0.9 if ckpt == C26400 else 0.0  # a shut hand: the release cannot fire, only the latch is seen
        be.begin(obs_at(be, 0, closure=grip))
        for k in range(1, 6):
            sight_at(be, k)
            be.infer(obs_at(be, k, closure=grip))
        k0 = 20  # 1.4 s without a sighting: the jump gate has reopened
        v = sight_at(be, k0, deg=95.0)
        check(f"{label}: a high sighting after a gap is accepted", v.accepted, str(v.reason))
        try:
            be.infer(obs_at(be, k0, closure=grip))
            ended = None
        except PolicyDone as e:
            ended = str(e)
        check(
            f"{label}: one false high sighting cannot end the episode",
            ended is None and be.runner.finish.t_event is None,
            f"door estimate {be.runner.door_estimate()[0]:.0f} deg, confirmed {confirmed(be)}",
        )
        v = sight_at(be, k0, deg=95.0, t_off=0.0)
        check("a second blob of the same frame is not a second sighting", confirmed(be) == 0.0)
        v = sight_at(be, k0 + 1, deg=0.0)
        check(
            "the door back at 0 is too fast to be accepted (rejected sightings do not count)",
            not v.accepted and confirmed(be) == 0.0,
            str(v.reason),
        )
        sight_at(be, k0 + 1, deg=95.0)
        try:
            be.infer(obs_at(be, k0 + 1, closure=grip))
            ended = None
        except PolicyDone as e:
            ended = str(e)
        if be.runner.finish.kind == "opened":
            check(f"{label}: two consecutive true sightings end it", ended == "opened", str(ended))
        else:
            check(
                f"{label}: two consecutive true sightings latch the door open",
                ended is None and be.runner.finish.t_event is not None,
                str(ended),
            )
    # a first sighting alone, at the start: nothing finishes
    be = backend(C21900, start_check=False, running_check=False)
    be.begin(obs_at(be, 0))
    sight_at(be, 0, deg=95.0)
    check("with one sighting in the whole episode nothing finishes", be.runner.door_confirmed() is None)
    try:
        be.infer(obs_at(be, 0))
        check("... and infer goes on", True)
    except PolicyDone as e:
        check("... and infer goes on", False, str(e))
    check("confirm_sightings 1 is the old rule", RT.RuntimeConfig(confirm_sightings=1).confirm_sightings == 1)


def real() -> None:
    print("the recorded real runs (start check on, the arm as recorded):")
    import test_real_replay as R

    for run in R.RUNS:
        got = R.load(run)
        if got is None:
            continue
        ep, meta, chunks, ticks = got
        shadow = "shadow" in run.name
        be = R.backend_for(meta, start_check=True)
        be.reset()
        tt = ticks["t"]
        seen = collections.defaultdict(lambda: None)
        t0, t_prev, holds, verdict, end, worst = chunks[0]["t_obs"], -np.inf, 0, None, None, 0.0
        for i, c in enumerate(chunks):
            t = c["t_obs"]
            k = int(np.searchsorted(tt, t, side="right")) - 1
            win = (tt > t_prev) & (tt <= t)
            t_prev = t
            images = {}
            for name, f in c["frames"].items():
                if f["seq"] == seen[name]:
                    continue
                seen[name] = f["seq"]
                bgr = cv2.imread(str(ep / "cameras" / name / "rgb" / f"{f['seq']:08d}.jpg"))
                images[name] = Frame(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), None, f["t_capture"], f["seq"])
            lo = ticks["ft_min"][win].min(0) if win.any() else ticks["ft_min"][k]
            hi = ticks["ft_max"][win].max(0) if win.any() else ticks["ft_max"][k]
            obs = Observation(
                images,
                np.asarray(c["obs_q"]),
                c["obs_gripper"],
                None,
                be.task,
                t,
                ft=ticks["ft"][k],
                qd=ticks["qd"][k],
                ft_min=lo,
                ft_max=hi,
                held=bool(c["info"]["held"]),
            )
            if be._fresh:
                be.begin(obs)
            try:
                out = be.infer(obs)
            except PolicyDone as e:
                end = (i, round(t - t0, 2), str(e), getattr(e, "detail", {}).get("pose", {}))
                break
            if out.info.get("hold"):
                holds += 1
                continue
            if verdict is None:
                verdict = (round(t - t0, 2), be.runner.pose.done)
            be.chunk_refused()
            a = np.asarray(c["info"]["a"])
            be.runner.obs.note_action(a)
            be.runner.chain.step(np.asarray(c["obs_q"]), a)
            if len(be.runner.pose.window) >= be.rcfg.running_window:
                worst = max(worst, float(np.median(be.runner.pose.window)))
        if shadow:
            good = (
                end is not None and end[2] == "printer_pose_off" and end[3].get("phase") == "start" and verdict is None
            )
            print(
                f"  {run.name}: start offset {1000 * end[3]['offset_m']:.1f} mm -> {end[2]} at {end[1]} s, {end[0]} chunks of holding, no motion"
                if end
                else f"  {run.name}: NOT REJECTED"
            )
        else:
            good = bool(
                verdict is not None and verdict[1].reason is None and (end is None or end[2] != "printer_pose_off")
            )
            print(
                f"  {run.name}: start offset {1000 * verdict[1].offset_m:.1f} mm in {verdict[1].n} frames, passed after {verdict[0]} s ({holds} holds); "
                f"running median max {1000 * worst:.1f} mm; ended {end[2] if end else 'not by the backend'}"
            )
        check(f"{run.name} {'rejected at the start' if shadow else 'accepted'}", good)


def main() -> int:
    for part in (start_check, rejection, running, finish, real):
        part()
    ok = all(RESULT)
    print("POSE CHECK", "OK" if ok else "FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
