# SPDX-License-Identifier: Apache-2.0
"""``DoorBackend``'s sighting checks and its clearance guard.

    uv run python examples/10_ur5_cell/door_rl/test_backend_guard.py <checkpoint> [worlds] [steps]

1. True sightings are not rejected: the training environment's camera (its drop-outs, its out-of-view gaps mid-pull, its
   noise) feeds the backend's seam (``sight``) through a rollout of the checkpoint; no sighting may be rejected for
   ``off_circle`` or ``too_fast``. (``out_of_range``: the sim's range test is on the true handle, the backend's on the sighting; a
   few on the 0.20 m edge are counted, not gated.)
2. False sightings are rejected: a blob off the path, an on-path blob that jumps further than the door can move, a blob whose
   ray misses the handle's plane, a blob at the wrong depth.
3. The gate reopens: after a gap with no sightings mid-pull, and after a forced wrong accept, the next true sighting is
   accepted within a bounded time (the jump allowance grows with the time since the last accepted sighting).
4. The clearance guard's worst-case time on random arm poses with the door anywhere (the execution thread's budget is a tick, 8 ms).
"""

from __future__ import annotations

import collections
import sys
import time
from pathlib import Path

import backend_testlib as L
import door_backend as B
import door_policy_runtime as RT
import numpy as np

RESULT: list[bool] = []


def check(name: str, cond: bool, detail: str = "") -> None:
    RESULT.append(bool(cond))
    print(f"  {'ok  ' if cond else 'FAIL'} {name}  {detail}")


def fresh(ckpt: str):
    be = L.make_backend(ckpt, RT.PrinterPose.nominal())
    be.begin(L.observation(be, np.radians([-19.49, -42.49, -91.12, -72.28, 93.36, -3.33]), 0.0, L.T0))
    return be


def true_sight(be, deg, t, dist=0.5, off=0.0):
    """A sighting of the true handle at door angle ``deg``, ``off`` metres off the circle along the printer's x."""
    pr = be.runner.printer
    p = L.handle_point(pr, deg)[:2] + off * (pr.to_base(np.array([1.0, 0.0, 0.0])) - pr.origin)[:2]
    o, d, ax = L.ray_to(be, p, dist=dist)
    return be.sight("wrist", o, d, L.T0 + t, ax)


def injected(ckpt: str) -> None:
    print("false sightings and the gate (nominal printer, a door pulled at 40 deg/s):")
    be = fresh(ckpt)
    verdicts = collections.Counter()
    for i in range(1, 26):  # 2.5 s of true sightings every 0.1 s: 0 -> 100 deg
        v = true_sight(be, 40.0 * 0.1 * i, 0.1 * i)
        verdicts[v.reason or "accepted"] += 1
    check("true sightings of a pulled door", verdicts == {"accepted": 25}, str(dict(verdicts)))
    t, deg = 2.5, 100.0
    v = true_sight(be, deg, t + 0.1, off=0.10)
    check("a blob 100 mm off the path", v.reason == "off_circle", f"{v.reason}, {1000 * (v.off_circle_m or 0):.0f} mm")
    v = true_sight(be, deg, t + 0.1, off=0.025)
    check("a blob 25 mm off the path is the handle (under the 30 mm tolerance)", v.accepted)
    t += 0.2
    v = true_sight(be, 40.0, t + 0.1)
    check(
        "an on-path blob 60 deg away, 0.1 s later",
        v.reason == "too_fast",
        f"jump {v.jump_deg:.0f} deg, allowed {v.allowed_deg:.0f}",
    )
    o, d, ax = L.ray_to(be, (0.9, 0.0))
    v = be.sight("wrist", o, np.array([1.0, 0.0, 0.0]), L.T0 + t + 0.1, ax)
    check("a ray parallel to the handle's plane misses it", v.reason == "no_hit", str(v.reason))
    p = L.handle_point(be.runner.printer, 100.0)
    o, d, ax = L.ray_to(be, p[:2], dist=0.1)
    check(
        "a blob 0.1 m from the camera is out of range",
        be.sight("wrist", o, d, L.T0 + t + 0.1, ax).reason == "out_of_range",
    )
    o, d, ax = L.ray_to(be, p[:2], dist=3.0)
    check(
        "a blob 3 m from the camera is out of range",
        be.sight("wrist", o, d, L.T0 + t + 0.1, ax).reason == "out_of_range",
    )

    print("the gate reopens:")
    be = fresh(ckpt)
    for i in range(1, 11):  # pulled to 40 deg in 1 s
        true_sight(be, 40.0 * 0.1 * i, 0.1 * i)
    # a gap mid-pull with no sightings, the door goes on to 140 deg-worth of pull: 60 deg of door in 3 s
    t_gap = 4.0
    v = true_sight(be, 100.0, 1.0 + t_gap)
    check("first true sighting after a 4 s gap (door moved 60 deg)", v.accepted, str(v.reason))
    wait = []
    for jump_to, label in (
        (120.0, "wrong accept at 120 deg after a 1.5 s gap"),
        (60.0, "wrong accept at 60 deg after a 0.5 s gap"),
    ):
        be = fresh(ckpt)
        for i in range(1, 11):
            true_sight(be, 40.0 * 0.1 * i, 0.1 * i)
        t0 = 1.0 + (1.5 if jump_to == 120.0 else 0.5)
        v = true_sight(be, jump_to, t0)
        check(label, v.accepted, "accepted: a false sighting the gate cannot tell from the door")
        truth = 40.0 + 40.0 * (t0 - 1.0) * 0.5  # the door has really gone on a little
        k = 0
        while True:
            k += 1
            v = true_sight(be, truth, t0 + 0.1 * k)
            if v.accepted or k > 40:
                break
        check(
            f"  the true door ({truth:.0f} deg) is accepted again",
            v.accepted,
            f"after {0.1 * k:.1f} s ({k} sightings, jump {abs(jump_to - truth):.0f} deg)",
        )
        wait.append(0.1 * k)
    bound = (
        RT.RuntimeConfig().sighting_door_range_deg[1]
        - RT.RuntimeConfig().sighting_door_range_deg[0]
        - RT.RuntimeConfig().jump_slack_deg
    ) / RT.RuntimeConfig().jump_rate_deg_s
    check(
        "the wait is within the worst case ((range - slack) / rate)",
        max(wait) <= bound + 0.11,
        f"worst measured {max(wait):.1f} s, bound {bound:.2f} s",
    )


def uncalibrated(ckpt: str) -> None:
    print("a camera whose pose is only an estimate (calibrated=False) never changes the door state:")
    ctx = L.context({"base": L.CameraPose(T_base_cam=np.eye(4), calibrated=False, source="estimate")})
    ctx.intrinsics["base"] = ctx.intrinsics["wrist"]
    be = B.DoorBackend(
        tasks=L.tasks(ckpt),
        printer={"x": 0.9179, "y": -0.1958, "yaw_deg": 171.43},
        cameras={"wrist": {}, "base": {}},
        clearance_m=None,
    )
    be.attach(ctx)
    be.connect()
    be.begin(L.observation(be, np.radians([-19.49, -42.49, -91.12, -72.28, 93.36, -3.33]), 0.0, L.T0))
    p = L.handle_point(be.runner.printer, 50.0)
    o, d, ax = L.ray_to(be, p[:2])
    v = be.sight("base", o, d, L.T0 + 1.0, ax)
    check("its sighting is judged", v.accepted and abs(v.door_deg - 50.0) < 0.5, f"{v.door_deg:.1f} deg")
    check("the door estimate stays shut", abs(be.runner.door_estimate()[0]) < 1e-6 and abs(be._door[0]) < 1e-6)
    v = be.sight("wrist", o, d, L.T0 + 1.0, ax)
    check("the calibrated wrist camera's moves it", be.runner.door_estimate()[0] > 49.0)


def missing_ft(ckpt: str) -> None:
    print("the F/T fields ur5-VLA may leave None raise ConfigError naming them at connect():")
    from ur5vla.config import ConfigError

    for none in (("ft_tare_q",), ("tool_mass_kg",), ("ft_tare_q", "tool_mass_kg", "tool_com_m")):
        ctx = L.context()
        for k in none:
            setattr(ctx, k, None)
        be = B.DoorBackend(
            tasks=L.tasks(ckpt),
            printer={"x": 0.9179, "y": -0.1958, "yaw_deg": 171.43},
            cameras={"wrist": {}},
            clearance_m=None,
        )
        be.attach(ctx)
        try:
            be.connect()
            check(f"{', '.join(none)} None", False, "no error")
        except ConfigError as e:
            check(f"{', '.join(none)} None raises, naming it", all(k in str(e) for k in none), str(e)[:70])


def guard_time() -> None:
    print("the clearance guard (execution thread, one call per tick on the measured joints and one per target):")
    be = L.make_backend(
        str(Path(__file__).parent / "runs/ppo_door_v5_aware/deploy.pt"),
        RT.PrinterPose.nominal(),
        clearance_m=0.02,
    )
    rng = np.random.default_rng(0)
    qs = np.radians(rng.uniform([-60, -160, -150, -200, 40, -90], [20, -30, -40, 60, 260, 80], (400, 6)))
    worst = 0.0
    for cells, label in (
        (np.array([30.0]), "the door at one angle"),
        (RT.DOOR_CELLS[(RT.DOOR_CELLS >= 25.0) & (RT.DOOR_CELLS <= 45.0)], "anywhere over 20 deg"),
        (RT.DOOR_CELLS, "anywhere 0-106 deg (a closer, unseen)"),
    ):
        be._guard = cells
        ts = []
        for q in qs:
            t = time.perf_counter()
            be.clearance_guard(q)
            ts.append(time.perf_counter() - t)
        ts = np.array(ts) * 1e3
        worst = max(worst, ts.max())
        print(f"  {label:38s} median {np.median(ts):.3f} ms  p99 {np.percentile(ts, 99):.3f}  max {ts.max():.3f}")
    check("worst case well under a tick (8 ms)", worst < 2.0, f"{worst:.2f} ms")
    start = np.radians([-19.49, -42.49, -91.12, -72.28, 93.36, -3.33])
    be.begin(L.observation(be, start, 0.0, L.T0))
    check("an opener's guard starts on the shut door", be._guard.max() <= RT.SIGHT_ERR_DEG + RT.POSE_ERR_DEG)
    v = be.clearance_guard(start)
    check("the start pose is clear of the printer", v is None, "" if v is None else str(v.detail))

    print(
        "where the door may be (the infer thread, once a step), the hand going from the start pose to 30 mm before the handle:"
    )
    p0, R0 = RT.tcp_pose(start[None])
    goal = be.runner.printer.to_base(RT.HANDLE_LOCAL + np.array([0.03, 0.0, 0.0]))  # out from the glass
    path, q = [], start.copy()
    for p in p0[0] + np.linspace(0.0, 1.0, int(np.ceil(np.linalg.norm(goal - p0[0]) / 0.025)) + 1)[1:, None] * (
        goal - p0[0]
    ):
        for _ in range(10):  # the TCP on a straight line, 25 mm a step (the policy's 0.25 m/s)
            q = RT.ik_pose(q[None], p[None], R0)[0]
        path.append(q)
    path = np.array(path)
    ts = []
    for k, q in enumerate(path):
        nxt = path[min(k + 1, len(path) - 1)]
        t = time.perf_counter()
        be._follow(q, 0.0)
        be._plan(q, 0.0, np.stack([q, nxt, nxt, nxt]), [0.6] * 4)  # the gripper may close on the way
        ts.append(time.perf_counter() - t)
    ts = np.array(ts) * 1e3
    touch = be.sweep.contacts(path[-1:], 0.0, 0.0)[0].touch
    print(
        f"  follow + plan a step: median {np.median(ts):.1f} ms  max {ts.max():.1f}; the door may be at {be._span.ranges()}"
    )
    check("well inside the policy's step (100 ms)", ts.max() < 40.0, f"{ts.max():.1f} ms")
    check("the hand reaches the door's bounds", touch[: RT.DOOR_CELLS.searchsorted(10.0)].any())
    # the hand's bounds reach the glass: the door may be anywhere up to its solid parts, never past them
    check("the shut door stays near shut", not be._span.may[RT.DOOR_CELLS > 10.0].any(), str(be._span.ranges()))


def sim_true_sightings(ckpt: str, n: int, steps: int, exact: bool) -> None:
    import door_env_free as F  # noqa: F401
    import torch
    from train_door import ActorCritic

    ck = torch.load(ckpt, map_location="cuda:0", weights_only=False)
    env = L.free_env(ck, n, seed=4242)
    ac = ActorCritic(env.OBS_DIM, ck["model"]["critic.0.weight"].shape[1], env.ACT_DIM).cuda()
    ac.load_state_dict(ck["model"])
    obs, _ = env.reset()
    dt = RT.POLICY_DT

    def new(w):
        pr = L.printer_true(env.place[w]) if exact else L.printer_known(env.handle_seen[w], env.yaw_seen[w])
        be = L.make_backend(ckpt, pr)
        be.begin(L.observation(be, env.joint_q[w, env.arm], 0.0, L.T0))
        return be

    bes, k = [new(w) for w in range(n)], np.zeros(n, dtype=int)
    counts, gaps, accepted_after_gap, worst_gap = collections.Counter(), 0, 0, 0.0
    last = np.full(n, -1.0)
    fast = []
    fast_after_gap = 0
    for _ in range(steps):
        with torch.no_grad():
            a = ac.actor(ac.obs_norm(torch.as_tensor(obs, device="cuda:0"))).cpu().numpy()
        obs, _, _, done, trunc, _ = env.step(a)
        k += 1
        for w in range(n):
            if env.cam_age[w] <= dt + 1e-9 and not (done[w] or trunc[w]):  # an ended world was reset inside the step
                t = L.T0 + k[w] * dt
                o, d, ax = L.ray_to(bes[w], env.handle_live[w, :2])
                v = bes[w].sight("wrist", o, d, t - float(env.cam_age[w]), ax)
                counts[v.reason or "accepted"] += 1
                if v.reason == "too_fast":
                    fast.append((v.jump_deg, v.allowed_deg))
                if last[w] >= 0 and t - last[w] > 0.35:  # a gap in the sightings, mid-episode
                    gaps += 1
                    accepted_after_gap += bool(v.accepted)
                    fast_after_gap += v.reason == "too_fast"
                    worst_gap = max(worst_gap, t - last[w])
                last[w] = t
        for w in np.flatnonzero(done | trunc):
            bes[w], k[w], last[w] = new(w), 0, -1.0
    kind = (
        "the printer exactly known"
        if exact
        else "the printer as the training's inputs knew it (handle 5-8 mm, yaw 1.5-2.5 deg off)"
    )
    print(
        f"true sightings from the training's camera, {n} worlds x {steps} steps of {ckpt.rsplit('/', maxsplit=1)[-1]}, {kind}: {dict(counts)}"
    )
    if fast:
        j = np.array(fast)
        print(
            f"  too_fast: {len(fast)}, jump median {np.median(j[:, 0]):.0f} deg max {j[:, 0].max():.0f}, allowed median {np.median(j[:, 1]):.0f} min {j[:, 1].min():.0f}"
        )
    print(
        f"  after a gap of over 0.35 s ({gaps} gaps, longest {worst_gap:.1f} s) the next sighting was accepted {accepted_after_gap} times"
    )
    if exact:  # the gate: with the printer known, the camera's own noise must not trip it
        total = sum(counts.values())
        check(
            "no true sighting rejected as too_fast, and off_circle only in the camera noise's tail (8 mm per axis: 30 mm is its 0.09%)",
            counts["too_fast"] == 0 and counts["off_circle"] <= 0.002 * total and counts["accepted"] > 0,
            f"off_circle {counts['off_circle']} of {total}",
        )
        check(
            "the jump gate never rejects the first sighting after a gap",
            fast_after_gap == 0,
            f"accepted {accepted_after_gap}/{gaps}; the rest were off_circle noise",
        )
    else:  # informational: the training's estimate error is the training's, not the real cell's
        print(
            f"  (informational) rejected off_circle {counts['off_circle']}, too_fast {counts['too_fast']} of {sum(counts.values())}"
        )


if __name__ == "__main__":
    ckpt = sys.argv[1] if len(sys.argv) > 1 else str(Path(__file__).parent / "runs/ppo_door_v9_ring/candidate_26400.pt")
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 128
    steps = int(sys.argv[3]) if len(sys.argv) > 3 else 400
    injected(ckpt)
    uncalibrated(ckpt)
    missing_ft(ckpt)
    guard_time()
    sim_true_sightings(ckpt, n, steps, exact=False)
    sim_true_sightings(ckpt, n, steps, exact=True)
    print("GUARD", "OK" if all(RESULT) else "FAILED")
    sys.exit(0 if all(RESULT) else 1)
