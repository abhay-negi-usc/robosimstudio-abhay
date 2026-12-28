# SPDX-License-Identifier: Apache-2.0
"""How much printer-pose error a door checkpoint tolerates in the simulator.

    uv run python sweep_pose_error.py <ckpt> <kind> <v1,v2,...> [worlds] [seed]  (one episode per world: a wave)

``kind``: ``along`` / ``across`` (cm, the printer as the policy knows it is off by that much along / across the wrist camera's
line of sight at the start pose, in the horizontal plane; the sign is drawn per episode) or ``yaw`` (degrees, signed likewise).
The error is put into what the training told the policy of the printer: ``handle_seen`` and ``yaw_seen``, on top of the training's
own noise (8 mm and 2.5 deg with ``rand``). The door estimate, the policy's inputs and the proximity inputs all follow from them
(``FreeDoorFleet._printer_est``); the camera still finds the handle where it truly is. Rates per error, one episode per world, ``worlds`` each:
the door opened, true success (opened within the force and torque limits), released, and failed (a force or contact stop).
"""

from __future__ import annotations

import json
import sys

import backend_testlib as L
import door_env_free as F
import numpy as np
import torch
from train_door import ActorCritic

ckpt, kind, values = sys.argv[1], sys.argv[2], [float(v) for v in sys.argv[3].split(",")]
n = int(sys.argv[4]) if len(sys.argv) > 4 else 256
seed = int(sys.argv[5]) if len(sys.argv) > 5 else 4401
assert kind in ("along", "across", "yaw")
ck = torch.load(ckpt, map_location="cuda:0", weights_only=False)
env = L.free_env(ck, n, seed=seed)
ac = ActorCritic(env.OBS_DIM, ck["model"]["critic.0.weight"].shape[1], env.ACT_DIM).cuda()
ac.load_state_dict(ck["model"])
rng = np.random.default_rng(seed + 7)

q0 = env.clean_q[0][env.arm]
cam = (F.fk_frames(q0[None])[-1] @ env.T_flange_cam)[0, :3, 3]
err = {"v": 0.0}
_reset = env._reset_worlds


def reset_worlds(worlds):
    _reset(worlds)
    worlds = np.asarray(worlds, dtype=int)
    if not len(worlds) or err["v"] == 0.0:
        return
    sign = rng.choice([-1.0, 1.0], len(worlds))
    if kind == "yaw":
        env.yaw_seen[worlds] += sign * np.radians(err["v"])
        return
    d = env.handle_pos[worlds] - cam
    d[:, 2] = 0.0
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    if kind == "across":
        d = np.stack([-d[:, 1], d[:, 0], np.zeros(len(worlds))], 1)
    env.handle_seen[worlds] += (sign * err["v"] / 100.0)[:, None] * d
    lost = env.cam_age[worlds] >= F.AGE_MAX  # a first look that found nothing falls back on the handle as told
    env.handle_live[worlds[lost]] = env.handle_seen[worlds[lost]]


env._reset_worlds = reset_worlds
print(f"{ckpt} {kind} {values} {n} episodes each, seed {seed}")
out = []
for v in values:
    err["v"] = v
    obs, _ = env.reset()
    rows, done_once = (
        [],
        np.zeros(n, dtype=bool),
    )  # each world's first episode only: a wave, so slow episodes are not censored
    while not done_once.all():
        with torch.no_grad():
            a = ac.actor(ac.obs_norm(torch.as_tensor(obs, device="cuda:0"))).cpu().numpy()
        obs, _, _, done, trunc, info = env.step(a)
        for w in np.flatnonzero((done | trunc) & ~done_once):
            done_once[w] = True
            rows.append(
                {k: bool(info[k][w]) for k in ("opened", "true_success", "released", "failed")}
                | {"peak_f": float(info["peak_force_n"][w]), "peak_tau": float(info["peak_torque_nm"][w])}
            )
    r = {k: float(np.mean([x[k] for x in rows])) for k in ("opened", "true_success", "released", "failed")}
    r["n"] = len(rows)
    r["err"] = v
    out.append(r)
    print(
        f"{kind} {v:g}: opened {r['opened']:.3f}  within limits {r['true_success']:.3f}  released {r['released']:.3f}  failed {r['failed']:.3f}  (n {len(rows)})",
        flush=True,
    )
print("RESULT", json.dumps(out))
