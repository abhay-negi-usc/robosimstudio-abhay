# SPDX-License-Identifier: Apache-2.0
"""Holds a closer's episode end in ``DoorBackend`` to the simulator's: a closer checkpoint rolls out in its training
environment, the backend gets each step's state as an ``Observation`` (joints and their speeds, the gripper, the Axia80's
reading with the world's sensor bias) and the camera's sightings through ``sight``, and each episode's end in the backend
(``PolicyDone(reason)``) is set against how the simulator ended it and the true door angle then.

    uv run python examples/10_ur5_cell/door_rl/test_close_finish.py <closer checkpoint> [worlds] [episodes] [handoff share]

The backend knows the printer as the training's inputs did (the handle seen, the turn seen); the policy inside it is stubbed:
the end is decided before any target is computed. With no door sensor the backend latches the shut from a press on the shut
door or from the camera (``RuntimeConfig.close_*``) and ends ``closed`` when the hand is clear; a hand clear with nothing
latched ends ``clear_unconfirmed``. The gate (exit code): ``closed`` in at most 1% of the episodes, counting those the simulator
never shut; it also reports how often the door was still over 2 degrees open when ``closed`` fired.
"""

from __future__ import annotations

import collections
import os
import sys

import backend_testlib as L
import door_policy_runtime as RT
import numpy as np
import torch
from train_door import ActorCritic
from ur5vla.policy.base import PolicyDone

ckpt = sys.argv[1] if len(sys.argv) > 1 else "runs/ppo_door_c9_press/ckpt_04000.pt"
n = int(sys.argv[2]) if len(sys.argv) > 2 else 256
want = int(sys.argv[3]) if len(sys.argv) > 3 else 512
share = float(sys.argv[4]) if len(sys.argv) > 4 else 0.6
ck = torch.load(ckpt, map_location="cuda:0", weights_only=False)
a_ = ck["settings"]["args"]
assert a_.get("close"), "a closer checkpoint"
env = L.free_env(
    ck,
    n,
    seed=int(os.environ.get("SEED", "321")),
    close=True,
    abs_obs=bool(a_.get("abs_obs")),
    close_start_share=share,
    ring_scale=float(ck.get("ring_scale", 0.0)),
    start_spread=float(ck.get("start_spread", 0.0)),
)
ac = ActorCritic(env.OBS_DIM, ck["model"]["critic.0.weight"].shape[1], env.ACT_DIM).cuda()
ac.load_state_dict(ck["model"])
DT = RT.POLICY_DT

snap = {}
_observe = env._observe


def observe():
    """The state each step ends in, before the worlds that ended are reset."""
    if "q" not in snap:
        snap.update(
            q=env.joint_q[:, env.arm].copy(),
            qd=env.joint_qd[:, env.arm_dof].copy(),
            closure=env.joint_q[:, env.drivers[0]] / env.grip_closed,
            wrench=env.wrench + env.ft_bias,
            u=env.u_period.copy(),
            live=env.handle_live.copy(),
            age=env.cam_age.copy(),
            door=env.door_deg.copy(),
        )
    return _observe()


env._observe = observe


class World:
    """One world's backend for one episode."""

    def __init__(self, w: int) -> None:
        self.w, self.k, self.fired = w, 0, None
        self.be = L.make_backend(ckpt, L.printer_known(env.handle_seen[w], env.yaw_seen[w]))
        self.be.runner.policy.act = lambda x: np.zeros(RT.ACT_DIM)
        first = (
            env.joint_q[w, env.arm],
            env.joint_qd[w, env.arm_dof],
            float(env.joint_q[w, env.drivers[0]] / env.grip_closed),
            env.wrench[w] + env.ft_bias[w],
            env.u_period[w],
            env.cam_age[w],
            env.handle_live[w],
            env.door_deg[w],
        )  # the episode's first observation: the state the reset left (with the look taken before it starts)
        self.be.begin(self._obs(*first[:5], 0))
        self.step(*first)

    def _obs(self, q, qd, closure, wrench, u, k):
        return L.observation(self.be, q, closure, L.T0 + k * DT, wrench, u[0] * RT.F_LIMIT, u[1] * RT.TAU_LIMIT, qd=qd)

    def step(self, q, qd, closure, wrench, u, age, live, door):
        t = L.T0 + self.k * DT
        if age <= DT + 1e-9:  # the sim's camera found the handle this step: its measurement
            o, d, ax = L.ray_to(self.be, live[:2])
            self.be.sight("wrist", o, d, t - age, ax)
        try:
            self.be.infer(self._obs(q, qd, float(closure), wrench, u, self.k))
        except PolicyDone as e:
            self.fired = (self.k, str(e), float(door), self.be.runner.finish.how)

    def advance(self, w):
        self.k += 1
        if self.fired is None:
            self.step(
                snap["q"][w], snap["qd"][w], snap["closure"][w], snap["wrench"][w], snap["u"][w],
                snap["age"][w], snap["live"][w], snap["door"][w],
            )  # fmt: skip


obs, _ = env.reset()
worlds = [World(w) for w in range(n)]
episodes = []
while len(episodes) < want:
    snap.clear()
    with torch.no_grad():
        a = ac.actor(ac.obs_norm(torch.as_tensor(obs, device="cuda:0"))).cpu().numpy()
    obs, _, _, done, trunc, info = env.step(a)
    for w in range(n):
        worlds[w].advance(w)
    for w in np.flatnonzero(done | trunc):
        sim = (
            "cleared"
            if info["cleared"][w]
            else "failed"
            if info["failed"][w]
            else "late"
            if info["release_timeout"][w]
            else "timeout"
        )
        episodes.append(
            {"sim": sim, "sim_step": int(info["steps"][w]), "rt": worlds[w].fired, "door_end": float(snap["door"][w])}
        )
        worlds[w] = World(w)

rows = collections.Counter()
for e in episodes:
    rt = e["rt"]
    reason = "none" if rt is None else rt[1] + (f" ({rt[3]})" if rt[1] == "closed" else "")
    rows[f"runtime {reason:28s} | sim {e['sim']}"] += 1
total = len(episodes)
print(f"{total} episodes, {n} worlds, {ckpt}, hand-over share {share}")
for kind, c in sorted(rows.items(), key=lambda kv: -kv[1]):
    print(f"  {c:4d}  {100 * c / total:5.1f}%  {kind}")
closed = [e for e in episodes if e["rt"] is not None and e["rt"][1] == "closed"]
wrong = [e for e in closed if e["sim"] != "cleared"]
open_at = [e for e in closed if e["rt"][2] > 2.0]
never_shut = sum(e["sim"] != "cleared" for e in episodes)
print(
    f"closed: {len(closed)} ({100 * len(closed) / total:.1f}%), in episodes the sim never shut: {len(wrong)} of {never_shut}; "
    f"door over 2 deg when it fired: {len(open_at)}"
)
ok = len(wrong) <= 0.01 * total and len(closed) > 0
print("CLOSE FINISH", "OK" if ok else "FAILED")
sys.exit(0 if ok else 1)
