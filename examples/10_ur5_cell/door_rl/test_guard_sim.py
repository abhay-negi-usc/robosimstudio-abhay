# SPDX-License-Identifier: Apache-2.0
"""The printer-clearance guard on simulated episodes. A checkpoint runs in its training environment; one ``DoorBackend`` per
world follows it (joints, gripper, the camera's sightings) as ``infer`` would. Each step, the guard's door angles are planned at
the last observation along the arm's path to the step's target, and the guard checks the measured joints and the target. It
reports how often the guard would stop an episode, how close the arm truly was then, and every step on which the true door was
outside the angles the guard held (a miss).

    uv run python test_guard_sim.py <checkpoint> [--worlds 128] [--episodes 512] [--handover 0.0] [--seed 9001]
                                    [--at X Y YAW_DEG] [--true-pose]

``--at``: every world's printer at this measured pose (the 2026-12-16 touch: 0.8996 -0.1380 179.81), else the training's
placements. ``--true-pose``: the backend is given the printer's true pose, not the one the training's inputs saw (5 mm and
1.5 deg of error): a miss is then the guard's own error, not the pose's.
"""

from __future__ import annotations

import argparse
import collections
import math
import sys
import time

import backend_testlib as L
import door_backend as B
import door_policy_runtime as RT
import numpy as np
import torch
from train_door import ActorCritic
from ur5vla.policy.base import PolicyDone

NOMINAL = (0.9179, -0.1958, 171.43)  # the training's nominal printer: x, y [m], yaw [deg]
RESULT: list[bool] = []


def check(name: str, cond: bool, detail: str = "") -> None:
    RESULT.append(bool(cond))
    print(f"  {'ok  ' if cond else 'FAIL'} {name}  {detail}")


def placed(env, at: tuple[float, float, float]) -> None:
    """Every world's printer at the measured pose ``at`` (x, y [m], yaw [deg]) on the table, in the env's placement terms."""
    th = RT.AzimuthFrame.from_printer(RT.PrinterPose.from_measured(at[0], at[1], math.radians(at[2]))).theta
    c, s = math.cos(-th), math.sin(-th)
    place = np.array(
        [
            c * at[0] - s * at[1] - NOMINAL[0],
            s * at[0] + c * at[1] - NOMINAL[1],
            math.radians(at[2] - NOMINAL[2]) - th,
            0.0,
        ]
    )
    put = env.place_printer
    env.place_printer = lambda worlds, _: put(worlds, np.tile(place, (len(worlds), 1)))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("checkpoint")
    ap.add_argument("--worlds", type=int, default=128)
    ap.add_argument("--episodes", type=int, default=512)
    ap.add_argument("--handover", type=float, default=0.0, help="a closer's share of starts from an opener's release")
    ap.add_argument("--seed", type=int, default=9001)
    ap.add_argument("--at", type=float, nargs=3, metavar=("X", "Y", "YAW_DEG"))
    ap.add_argument("--true-pose", action="store_true")
    args = ap.parse_args()

    ck = torch.load(args.checkpoint, map_location="cuda:0", weights_only=False)
    a_ = ck["settings"]["args"]
    close, n = bool(a_.get("close")), args.worlds
    # the training's inputs, printer placements and arm starts; at a measured pose, the arm starts where the real one does
    over = {
        "abs_obs": bool(a_.get("abs_obs")),
        "ring_scale": float(ck.get("ring_scale", 0.0)),
        "wide_place": float(a_.get("wide_place", 0.0)),
        "place_up": float(a_.get("place_up", 0.0)),
        "start_spread": 0.0 if args.at else float(ck.get("start_spread", 0.0)),
    }
    if close:
        env = L.free_env(ck, n, seed=args.seed, close=True, close_start_share=args.handover, **over)
    else:
        env = L.free_env(ck, n, seed=args.seed, **over)
    if args.at:
        placed(env, args.at)
    ac = ActorCritic(env.OBS_DIM, ck["model"]["critic.0.weight"].shape[1], env.ACT_DIM).cuda()
    ac.load_state_dict(ck["model"])

    snap: dict[str, np.ndarray] = {}  # the state at the step's end, before a finished world is reset
    observe = env._observe

    def observing():
        if not snap:
            snap.update(
                q=env.joint_q[:, env.arm].copy(), qd=env.joint_qd[:, env.arm_dof].copy(),
                closure=env.joint_q[:, env.drivers[0]] / env.grip_closed, wrench=env.wrench + env.ft_bias,
                u=env.u_period.copy(), live=env.handle_live.copy(), age=env.cam_age.copy(), door=env.door_deg.copy(),
                target=env.q_tgt.copy(),
            )  # fmt: skip
        return observe()

    env._observe = observing
    stats, misses, times = collections.Counter(), [], []

    class World:
        """One world's backend, from its episode's first step."""

        def __init__(self, w: int) -> None:
            self.w, self.k, self.ended, self.stop = w, 0, False, None
            pr = (
                L.printer_true(env.place[w]) if args.true_pose else L.printer_known(env.handle_seen[w], env.yaw_seen[w])
            )
            self.be = L.make_backend(args.checkpoint, pr, clearance_m=0.02, start_check=False)
            self.be.now = lambda: L.T0 + self.k * RT.POLICY_DT
            self.be.runner.policy.act = lambda x: np.zeros(
                RT.ACT_DIM
            )  # the env's policy moves the arm, not the backend's
            self.be._plan = lambda *a, **kw: None  # planned below, along the env's own target
            q, closure = env.joint_q[w, env.arm], float(env.joint_q[w, env.drivers[0]] / env.grip_closed)
            self.be.begin(
                self.obs(q, env.joint_qd[w, env.arm_dof], closure, env.wrench[w] + env.ft_bias[w], env.u_period[w])
            )
            self.prev = (np.asarray(q, dtype=float).copy(), closure)
            self.look(env.cam_age[w], env.handle_live[w])

        def obs(self, q, qd, closure, wrench, u):
            t = L.T0 + self.k * RT.POLICY_DT
            return L.observation(self.be, q, closure, t, wrench, u[0] * RT.F_LIMIT, u[1] * RT.TAU_LIMIT, qd=qd)

        def look(self, age: float, live: np.ndarray) -> None:
            if age <= RT.POLICY_DT + 1e-9:  # the env's camera found the handle this step
                o, d, ax = L.ray_to(self.be, live[:2])
                self.be.sight("wrist", o, d, L.T0 + self.k * RT.POLICY_DT - age, ax)

        def step(self, grip: float) -> None:
            self.k += 1
            if self.ended:
                return
            w, s = self.w, snap
            t0 = time.perf_counter()
            q, target, door = (
                np.asarray(s["q"][w], dtype=float),
                np.asarray(s["target"][w], dtype=float),
                float(s["door"][w]),
            )
            B.DoorBackend._plan(self.be, *self.prev, target[None], (grip,))
            cells = self.be._guard
            off = float(np.abs(cells - door).min())
            if off > 1.0:
                misses.append((off, door))
            stats["steps"] += 1
            stats["near"] += int(RT.watchdog_clearance(q, self.be.runner.printer, door) < 0.02)
            for which, qq in (("measured", q), ("target", target)):
                v = self.be.clearance_guard(qq) if self.stop is None else None
                if v is not None:
                    true = float(RT.watchdog_clearance(qq, L.printer_true(env.place[w]), door))
                    self.stop = (
                        self.k * RT.POLICY_DT,
                        which,
                        door,
                        v.detail["clearance_m"],
                        true,
                        v.detail["door_may_deg"],
                    )
            self.look(s["age"][w], s["live"][w])
            try:
                self.be.infer(self.obs(q, s["qd"][w], float(s["closure"][w]), s["wrench"][w], s["u"][w]))
            except PolicyDone:
                self.ended = True
            self.prev = (q.copy(), float(s["closure"][w]))
            times.append(time.perf_counter() - t0)

    obs, _ = env.reset()
    worlds = [World(w) for w in range(n)]
    episodes, t_start = [], time.time()
    while len(episodes) < args.episodes:
        snap.clear()
        with torch.no_grad():
            a = ac.actor(ac.obs_norm(torch.as_tensor(obs, device="cuda:0"))).cpu().numpy()
        obs, _, _, done, trunc, info = env.step(a)
        grip = np.clip((a[:, 6] + 1.0) / 2.0, 0.0, 1.0)
        for w in range(n):
            worlds[w].step(float(grip[w]))
        for w in np.flatnonzero(done | trunc):
            outcome = ("cleared", "failed") if close else ("released", "failed")
            episodes.append({"sim": next((k for k in outcome if info[k][w]), "other"), "stop": worlds[w].stop})
            worlds[w] = World(w)
        if episodes and stats["steps"] % 20000 < n:
            print(f"  ... {len(episodes)} episodes, {time.time() - t_start:.0f} s", flush=True)

    total, stops = len(episodes), [e["stop"] for e in episodes if e["stop"] is not None]
    pose = "true" if args.true_pose else "as the training's inputs saw it"
    print(f"{args.checkpoint}: {total} episodes; printer {args.at or 'placed as in training'}, its pose {pose}; "
          f"hand-over {args.handover}; sim {dict(collections.Counter(e['sim'] for e in episodes))}")  # fmt: skip
    print(f"guard stops: {len(stops)} of {total} ({100 * len(stops) / total:.1f}%)")
    for t, which, door, d, true, may in stops[:10]:
        print(
            f"  t {t:4.1f} s, {which} joints, door {door:5.1f} deg, held {may}: {100 * d:.1f} cm (at the true door {100 * true:.1f})"
        )
    print(f"steps {stats['steps']}; the arm truly within 2 cm of the printer on {stats['near']}")
    worst = max((m[0] for m in misses), default=0.0)
    print(f"steps with the true door over 1 deg outside the guard's angles: {len(misses)} (worst {worst:.1f} deg)")
    ms = np.array(times) * 1e3
    print(
        f"the backend a step (follow, plan, sightings, infer): median {np.median(ms):.1f} ms, p99 {np.percentile(ms, 99):.1f}"
    )
    if args.true_pose:
        check("the true door never outside the guard's angles (over 1 deg)", not misses, f"{len(misses)} steps")
    print("GUARD SIM", "OK" if all(RESULT) else "FAILED")
    sys.exit(0 if all(RESULT) else 1)


if __name__ == "__main__":
    main()
