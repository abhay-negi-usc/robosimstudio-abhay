# SPDX-License-Identifier: Apache-2.0
"""Holds ``DoorBackend``'s episode end (``PolicyDone``) to the simulator's: a checkpoint rolls out in the training environment,
the backend gets each step's state as an ``Observation`` and the handle's sightings through its seam (``sight``), and for each
episode the step at which it raises ``PolicyDone(reason)`` is compared with the step and outcome at which the simulator ended it.

    uv run python examples/10_ur5_cell/door_rl/test_finish_parity.py <checkpoint> [worlds] [episodes]

Opener checkpoints with ``args.release`` (26400) are compared on ``released`` / ``release_late`` / ``timeout``; those without
(15900, 21900) on ``opened`` (the simulator's success: the door at 90 deg) / ``timeout``. Each rollout has a ``feed``: ``camera``
(the printer pose and the handle as the training's inputs had them), ``printer`` (the true printer pose, the camera's handle) or
``oracle`` (both true, a sighting every step: the rules alone); and a ``policy``: ``mean`` (the checkpoint's action), ``hold``
(no motion: the door never opens, so ``timeout``) or ``grip`` (the action with the gripper held shut: the door opens and the hand
never clears, so ``release_late``; releasing checkpoints only). The oracle rollouts must agree on every episode (they gate the exit
code); the other feeds report how far the estimates move the end, and how many sightings the backend's checks rejected.

The simulator's clear test uses the true door angle and the true printer placement; the backend has the camera's estimates of
both. An episode the simulator ended as a failure (a force or contact stop) is the safety layer's: the backend must not have
fired before it. The policy inside the backend is stubbed (zero action): the end is decided before any target is computed.
"""

from __future__ import annotations

import collections
import os
import sys

import backend_testlib as L
import door_env as E
import door_env_free as F
import door_policy_runtime as RT
import numpy as np
import torch
from train_door import ActorCritic
from ur5vla.policy.base import PolicyDone

ckpt = sys.argv[1] if len(sys.argv) > 1 else "runs/ppo_door_v9_ring/candidate_26400.pt"
n = int(sys.argv[2]) if len(sys.argv) > 2 else 256
want = int(sys.argv[3]) if len(sys.argv) > 3 else 512
ck = torch.load(ckpt, map_location="cuda:0", weights_only=False)
a_ = ck["settings"]["args"]
release = bool(a_.get("release"))
assert a_.get("env") == "free" and not a_.get("close"), "an opener checkpoint of the free env"

assert (RT.RELEASE_MAX, RT.SUCCESS_DEG, RT.MAX_STEPS, RT.POLICY_DT) == (
    E.RELEASE_MAX,
    E.SUCCESS_DEG,
    F.MAX_STEPS,
    E.CTRL_DT * E.DECIMATION,
)

env = L.free_env(ck, n, seed=int(os.environ.get("SEED", "123")))
ac = ActorCritic(env.OBS_DIM, ck["model"]["critic.0.weight"].shape[1], env.ACT_DIM).cuda()
ac.load_state_dict(ck["model"])
DT = RT.POLICY_DT
BACKSTOP_EPISODES: list = []
PARAMS: dict = {}
"""The backend config of the rollout under way: the training's 15 s release limit (to compare with the sim), or the default."""
BACKEND_PARAMS = {k: float(v) for k, v in (kv.split("=") for kv in os.environ.get("BACKEND", "").split(",") if kv)}
NO_START_CHECK = {"start_check": False}
"""The start check holds the arm for its first sightings, which the simulator's episode has no step for: off here (``test_pose_check.py``
tests it). The running check and the two-sighting finish are on."""
"""Config keys for the backend under test, ``BACKEND=release_late_s=1000``: how the release backstop's size is measured."""

# The state each step ends in, before the worlds that ended are reset.
snap = {}
_observe = env._observe


def observe():
    if "q" not in snap:
        snap.update(
            q=env.joint_q[:, env.arm].copy(),
            closure=env.joint_q[:, env.drivers[0]] / env.grip_closed,
            live=env.handle_live.copy(),
            age=env.cam_age.copy(),
            door=env.door_deg.copy(),
            s=env.front_s(env.joint_q[:, env.arm], np.arange(n)),
        )
    return _observe()


env._observe = observe


class World:
    """One simulated world's backend for one episode, and the step it is at."""

    def __init__(self, w: int, feed: str, mode: str) -> None:
        self.w, self.feed, self.k, self.fired = w, feed, 0, None
        self.place = env.place[w].copy()  # the true printer of this episode (the world resets in the step that ends it)
        self.printer = (
            L.printer_known(env.handle_seen[w], env.yaw_seen[w]) if feed == "camera" else L.printer_true(self.place)
        )
        self.be = L.make_backend(ckpt, self.printer, **PARAMS)
        self.be.runner.policy.act = lambda x: np.zeros(RT.ACT_DIM)  # the end is decided before any target is computed
        q = env.joint_q[w, env.arm]
        cl = float(env.joint_q[w, env.drivers[0]] / env.grip_closed)
        self.be.begin(L.observation(self.be, q, cl, L.T0))
        self._feed(env.cam_age[w], env.handle_live[w], env.door_deg[w], 0)  # the look taken before the episode starts
        self._infer(q, cl, 0)

    def _feed(self, age, live, door, k):
        be, t = self.be, L.T0 + k * DT
        if self.feed == "oracle":  # the handle where the true door has put it, every step
            xy, t_cap = L.handle_point(L.printer_true(self.place), door)[:2], t
        elif age <= DT + 1e-9:  # the sim's camera found it this step: its measurement
            xy, t_cap = live[:2], t - age
        else:
            return
        o, d, ax = L.ray_to(be, xy)
        be.sight("wrist", o, d, t_cap, ax)

    def _infer(self, q, cl, k):
        try:
            self.be.infer(L.observation(self.be, q, cl, L.T0 + k * DT))
        except PolicyDone as e:
            self.fired = (k, str(e), float(self.be.runner.door_estimate()[0]))

    def advance(self, w):
        self.k += 1
        if self.fired is None:
            self._feed(snap["age"][w], snap["live"][w], snap["door"][w], self.k)
            self._infer(snap["q"][w], float(snap["closure"][w]), self.k)


def rollout(feed: str, mode: str) -> tuple[collections.Counter, collections.Counter, int]:
    obs, _ = env.reset()
    worlds = [World(w, feed, mode) for w in range(n)]
    episodes = []
    while len(episodes) < want:
        snap.clear()
        with torch.no_grad():
            a = ac.actor(ac.obs_norm(torch.as_tensor(obs, device="cuda:0"))).cpu().numpy()
        if mode == "hold":
            a = np.zeros_like(a)
        elif mode == "grip":
            a[:, 6] = 1.0
        obs, _, _, done, trunc, info = env.step(a)
        for w in range(n):
            worlds[w].advance(w)
        for w in np.flatnonzero(done | trunc):
            sim = (
                (
                    "released"
                    if info["released"][w]
                    else "release_late"
                    if info["release_timeout"][w]
                    else "failed"
                    if info["failed"][w]
                    else "timeout"
                )
                if release
                else ("opened" if info["success"][w] else "failed" if info["failed"][w] else "timeout")
            )
            wd = worlds[w]
            if wd.fired is None and sim not in ("failed", "timeout"):
                wd.advance(
                    w
                )  # the finish rules wait for a second sighting: one more observation, the arm and the door as they ended
            episodes.append(
                {
                    "sim": sim,
                    "sim_step": int(info["steps"][w]),
                    "rt": wd.fired,
                    "door_true": float(snap["door"][w]),
                    "door_est": float(wd.be.runner.door_estimate()[0]),
                    "t_open": wd.be.runner.finish.t_event,
                    "counts": dict(wd.be.runner._counts),
                }
            )
            worlds[w] = World(w, feed, mode)

    BACKSTOP_EPISODES[:] = episodes
    rows = collections.Counter()
    for e in episodes:
        rt, sim = e["rt"], e["sim"]
        if sim == "failed":
            kind = (
                "sim failed (safety layer's), runtime silent up to it"
                if rt is None
                else "sim failed, runtime fired first"
            )
        elif rt is None:
            kind = "runtime never fired"
        elif rt[1] != sim:
            kind = f"reason differs: sim {sim}, runtime {rt[1]}"
        elif rt[0] == e["sim_step"]:
            kind = "agree"
        elif rt[0] == e["sim_step"] + 1 and sim != "timeout":
            kind = "agree, one step later"  # the finish rules wait for a second sighting
        else:
            kind = f"{sim}: same reason, step differs by {rt[0] - e['sim_step']:+d}"
        rows[kind] += 1
        e["kind"] = kind
    total = len(episodes)
    print(f"{total} episodes, {n} worlds, {ckpt}, feed {feed}, policy {mode}")
    for kind, c in sorted(rows.items(), key=lambda kv: -kv[1]):
        print(f"  {c:4d}  {100 * c / total:5.1f}%  {kind}")
    sim_count = collections.Counter(e["sim"] for e in episodes)
    print("sim outcomes:", dict(sim_count))
    gap = [
        e["rt"][0] * DT - (e["t_open"] - L.T0)
        for e in episodes
        if e["rt"] and e["rt"][1] == "released" and e["t_open"] is not None
    ]
    if gap:
        print(
            f"seconds from the door first at 90 deg (the estimate) to released, {len(gap)} episodes: min {min(gap):.1f} median {np.median(gap):.1f} "
            f"p90 {np.percentile(gap, 90):.1f} p99 {np.percentile(gap, 99):.1f} p99.9 {np.percentile(gap, 99.9):.1f} max {max(gap):.1f}"
        )
        np.save(os.environ.get("GAP_NPY", "/tmp/release_gap.npy"), np.array(gap))
    gap_sim = [
        e["sim_step"] * DT - (e["t_open"] - L.T0)
        for e in episodes
        if e["sim"] == "released" and e["t_open"] is not None
    ]
    if gap_sim:
        print(
            f"seconds from the door first at 90 deg (the estimate) to the sim's true clear, {len(gap_sim)} episodes: min {min(gap_sim):.1f} "
            f"median {np.median(gap_sim):.1f} p90 {np.percentile(gap_sim, 90):.1f} p99 {np.percentile(gap_sim, 99):.1f} "
            f"p99.9 {np.percentile(gap_sim, 99.9):.1f} max {max(gap_sim):.1f}"
        )
        np.save(os.environ.get("GAP_NPY", "/tmp/release_gap.npy").replace(".npy", "_sim.npy"), np.array(gap_sim))
    verdicts = collections.Counter()
    for e in episodes:
        verdicts.update(e["counts"])
    print("sightings judged:", dict(verdicts))
    agree = sum(
        c for k, c in rows.items() if k in ("agree", "agree, one step later") or k.startswith("sim failed (safety")
    )
    print(
        f"agreement (same step and reason, or a failure the runtime did not pre-empt): {agree}/{total} = {100 * agree / total:.1f}%"
    )
    return rows, sim_count, total


ok = True
plan = [("oracle", "mean", True, "released" if release else "opened"), ("oracle", "hold", True, "timeout")]
if release:
    plan.append(("oracle", "grip", True, "release_late"))
plan += [("printer", "mean", False, ""), ("camera", "mean", False, "")]
RUNNING_OFF = {"running_check": False}
"""The simulator's look noise is the training's (8 mm per axis in 3D, its height amplified along the sight line): wider than the real
camera's, so the running check (tuned on the real runs) would end many camera-feed episodes. Off in the ungated feeds, which report
the finish's own offsets; the ``camera+running`` rollout reports how many it ends."""
if release and not os.environ.get("ROLLOUTS"):
    plan.append(("camera", "mean", False, "running"))
if os.environ.get("ROLLOUTS"):  # e.g. "camera:mean"
    plan = [p for p in plan if f"{p[0]}:{p[1]}" in os.environ["ROLLOUTS"].split(",")]
for feed, mode, gate, reason in plan:
    PARAMS.clear()
    PARAMS.update(
        {
            **NO_START_CHECK,
            **({"release_late_s": RT.RELEASE_MAX} if release else {}),
            **({} if gate or reason == "running" else RUNNING_OFF),
            **BACKEND_PARAMS,
        }
    )
    rows, sim_count, total = rollout(feed, mode)
    if gate:
        agreed = (
            rows["agree"]
            + rows["agree, one step later"]
            + sum(c for k, c in rows.items() if k.startswith("sim failed (safety"))
        )
        print(f"  GATE: same step {rows['agree']}, one step later {rows['agree, one step later']}, of {total}")
        ok &= agreed == total and sim_count[reason] > 0
if release and not os.environ.get("ROLLOUTS"):
    # the backstop: with the default config the gripper held shut never clears; nothing may run past release_late_s
    PARAMS.clear()
    PARAMS.update(NO_START_CHECK)
    limit = RT.RuntimeConfig().release_late_s
    rows, sim_count, total = rollout("oracle", "grip")
    late = [e for e in BACKSTOP_EPISODES if e["sim"] in ("release_late", "timeout") or (e["sim"] == "released")]
    over = [e for e in late if e["rt"] is None and e["sim"] == "release_late"]
    gaps = [e["rt"][0] * DT - (e["t_open"] - L.T0) for e in late if e["rt"] and e["rt"][1] == "release_late"]
    good = not over and gaps and all(limit - 1e-6 <= g <= limit + DT + 1e-6 for g in gaps)
    print(
        f"backstop (release_late_s {limit}): {len(gaps)} episodes ended release_late at {min(gaps):.1f}-{max(gaps):.1f} s after the door's 90 deg; "
        f"{len(over)} ran to the sim's 15 s limit with no end from the backend"
    )
    ok &= bool(good)
print("FINISH", "OK" if ok else "FAILED")
sys.exit(0 if ok else 1)
