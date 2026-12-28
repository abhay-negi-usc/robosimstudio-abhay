# SPDX-License-Identifier: Apache-2.0
"""A warm start for the free policy (v3): behaviour cloning of the clean demo's tracker.

    uv run python examples/10_ur5_cell/door_rl/bc_door.py --worlds 1024 --name bc_v3

The demonstrator is :meth:`door_env_free.FreeDoorFleet.expert`: each world tracks the clean demo
(``clean_demo.py``) from wherever its episode started, at the demo's pace, through the same bounded
velocities and lead the policy has. Its actions are recorded against what the policy would observe
while the worlds execute them with noise added (DART: so the data holds the demonstrator's corrections
from states a little off its path, which is where a cloned policy finds itself). An actor is fitted to
them and written as ``runs/<name>/bc.pt``, which ``train_door.py --env free --init-actor`` starts from.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import door_env_free as F
import numpy as np
import torch
from train_door import ActorCritic

HERE = Path(__file__).resolve().parent

ap = argparse.ArgumentParser()
ap.add_argument("--worlds", type=int, default=1024)
ap.add_argument("--steps", type=int, default=700, help="policy steps of every world to record")
ap.add_argument("--noise", type=float, default=0.3, help="DART: the executed action's noise (std, action units)")
ap.add_argument("--epochs", type=int, default=30)
ap.add_argument("--demo-start-share", type=float, default=0.3)
ap.add_argument("--name", default="bc_v3")
args = ap.parse_args()
out = HERE / "runs" / args.name
out.mkdir(parents=True, exist_ok=True)

env = F.FreeDoorFleet(num_worlds=args.worlds, seed=7, demo_start_share=args.demo_start_share)
obs, critic = env.reset()
tau = env.clean_t[env.start_k].copy()
O, C, A = [], [], []
rng = np.random.default_rng(7)
t0 = time.time()
stats = []
for k in range(args.steps):
    a = env.expert(tau)
    O.append(obs), C.append(critic), A.append(a.astype(np.float32))
    noisy = a.copy()
    noisy[:, :6] += rng.normal(0.0, args.noise, (env.n, 6))
    obs, critic, _, done, trunc, info = env.step(np.clip(noisy, -1, 1))
    tau += 0.1
    ended = np.flatnonzero(done | trunc)
    for w in ended:
        stats.append((info["success"][w], info["best_door_deg"][w], info["points"][w], info["peak_torque_nm"][w]))
    tau[ended] = env.clean_t[env.start_k[ended]]
    if k % 100 == 0:
        print(f"recorded {k}/{args.steps} steps ({time.time() - t0:.0f} s)", flush=True)
O, C, A = (np.concatenate(x) for x in (O, C, A))
st = np.array(stats, dtype=float)
print(
    f"{len(O)} samples; the noisy demonstrator's {len(st)} episodes: success {st[:, 0].mean():.2f}, best door "
    f"median {np.median(st[:, 1]):.1f}, points {st[:, 2].mean():.0f}, peak torque median {np.median(st[:, 3]):.1f} N m"
)

dev = torch.device("cuda:0")
ac = ActorCritic(F.FreeDoorFleet.OBS_DIM, F.FreeDoorFleet.CRITIC_DIM, F.FreeDoorFleet.ACT_DIM, init_std=0.2).to(dev)
o, c, a = (torch.as_tensor(x, device=dev) for x in (O, C, A))
ac.obs_norm.update(o)
ac.critic_norm.update(c)
opt = torch.optim.Adam(ac.actor.parameters(), lr=1e-3)
perm_n = len(o)
held = torch.randperm(perm_n, device=dev)
val, train = held[: perm_n // 20], held[perm_n // 20 :]
for ep in range(args.epochs):
    order = train[torch.randperm(len(train), device=dev)]
    for i in range(0, len(order), 4096):
        b = order[i : i + 4096]
        loss = ((ac.actor(ac.obs_norm(o[b])) - a[b]) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        v = ((ac.actor(ac.obs_norm(o[val])) - a[val]) ** 2).mean().item()
    if ep % 5 == 0 or ep == args.epochs - 1:
        print(f"epoch {ep}: train mse {loss.item():.4f}, held-out mse {v:.4f}", flush=True)
settings = {"args": {"env": "free", "reward": "staged", "bc": vars(args)}}
torch.save({"model": ac.state_dict(), "iter": 0, "settings": settings}, out / "bc.pt")
(out / "bc.json").write_text(
    json.dumps(
        {
            "samples": len(O),
            "heldout_mse": v,
            "demonstrator_success": float(st[:, 0].mean()),
            "demonstrator_points": float(st[:, 2].mean()),
        },
        indent=1,
    )
)
print("wrote", out / "bc.pt")
