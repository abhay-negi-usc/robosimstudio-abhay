# SPDX-License-Identifier: Apache-2.0
"""Sim demo of ``door_find_printer``: find the printer's azimuth, turn to it, run the policy through the azimuth frame.

    uv run python examples/10_ur5_cell/door_rl/demo_find_printer.py --ckpt <copy of latest.pt> --phis 0,45,90,180,-90,-135

Per phi (the printer turned about the base's z; the base camera stays in the room) and each way of finding it: the
planner is run on each world's wrist camera (``env._look``, the training's own: the D415's field of view, range, drop
and noise) over the joint waypoints it returns, the arm taken to follow them exactly (the look depends only on the
joints, the door shut). The policy then starts from the plan's last pose with its frame theta from the finds, so a
plan that finds nothing is an episode lost. Nothing here touches a real arm.
"""

from __future__ import annotations

import argparse
import json
import math
import time

import door_find_printer as FP
import door_policy_runtime as RT
import numpy as np
import test_azimuth as T
import torch
from train_door import ActorCritic


def make_look(env, w: int):
    def look(q: np.ndarray, t: float):
        meas, ok = env._look(np.array([w]), q[None], np.zeros(1))
        return meas[0] if ok[0] else None

    return look


def run(env, ac, phi: float, mode: str, seed: int, prior_deg: float) -> dict:
    n = env.n
    if hasattr(env, "pan_extra"):
        del env.pan_extra
    T.reset_env(env, phi, seed)  # the worlds' printers: the looks are taken against them
    true_theta = np.array([RT.azimuth_of(env.handle_pos[w]) for w in range(n)])
    prior_rng = np.random.default_rng(seed + 1)
    prior = true_theta + np.radians(prior_rng.uniform(-prior_deg, prior_deg, n))
    t0 = time.time()
    res = [
        FP.find_with_prior(make_look(env, w), prior[w]) if mode == "prior" else FP.find_by_scan(make_look(env, w))
        for w in range(n)
    ]
    found = np.array([r.found for r in res])
    theta = np.array([r.theta for r in res])
    pan_end = np.array([r.waypoints[-1, 1] if r.found else FP.HOME_Q[0] for r in res])
    env.pan_extra = pan_end - FP.HOME_Q[0]  # the start: the canonical start turned to where the plan stopped
    rec = T.rollout(env, ac, phi, seed, thetas=np.where(found, theta, 0.0), check_chain=False)
    err = np.degrees(np.angle(np.exp(1j * (theta - true_theta))))[found]
    dur = np.array([r.duration for r in res])
    ok = rec["success"] == 1.0
    out = {
        "mode": mode,
        "phi": phi,
        "worlds": n,
        "found": float(found.mean()),
        "scanned": float(np.mean([r.used_scan for r in res])),
        "t_first_median": float(np.nanmedian([r.t_first for r in res])),
        "t_total_median": float(np.median(dur[found])) if found.any() else math.nan,
        "t_total_max": float(dur[found].max()) if found.any() else math.nan,
        "theta_err_deg_abs_mean": float(np.abs(err).mean()),
        "theta_err_deg_abs_max": float(np.abs(err).max()),
        "theta_first_err_deg_abs_mean": float(
            np.abs(np.degrees(np.angle(np.exp(1j * (np.array([r.theta_first for r in res]) - true_theta)))))[
                found
            ].mean()
        ),
        "success_all": float((ok & found).mean()),
        "success_found": float(ok[found].mean()) if found.any() else math.nan,
        "true_success_found": float((rec["true_success"] == 1.0)[found].mean()) if found.any() else math.nan,
        "failed_found": float((rec["failed"] == 1.0)[found].mean()) if found.any() else math.nan,
        "timeout_found": float((rec["truncated"] == 1.0)[found].mean()) if found.any() else math.nan,
        "cam_base": float(np.nanmean(rec["cam_base"][found])) if found.any() else math.nan,
        "plan_s": time.time() - t0,
    }
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--phis", default="0,45,90,180,-90,-135")
    ap.add_argument("--modes", default="prior,scan")
    ap.add_argument("--worlds", type=int, default=128)
    ap.add_argument("--seed", type=int, default=7717)
    ap.add_argument("--prior-deg", type=float, default=15.0)
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    ck = torch.load(args.ckpt, map_location="cuda:0", weights_only=False)
    env = T.build(ck, args.worlds, args.seed)
    ac = ActorCritic(env.OBS_DIM, ck["model"]["critic.0.weight"].shape[1], env.ACT_DIM).cuda()
    ac.load_state_dict(ck["model"])
    rows = []
    for phi in [float(x) for x in args.phis.split(",")]:
        for mode in args.modes.split(","):
            r = run(env, ac, phi, mode, args.seed, args.prior_deg)
            rows.append(r)
            print(" ".join(f"{k} {v:.3f}" if isinstance(v, float) else f"{k} {v}" for k, v in r.items()), flush=True)
            if args.out:
                json.dump(rows, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()
