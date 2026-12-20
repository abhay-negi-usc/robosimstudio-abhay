# SPDX-License-Identifier: Apache-2.0
"""The policy's azimuth frame, in simulation: the whole world turned about the base's z by phi, the policy run through
``door_policy_runtime.AzimuthFrame``, scored against phi = 0.

    uv run python examples/10_ur5_cell/door_rl/test_azimuth.py --ckpt <copy of latest.pt> --phis 0,45,90,180,-90,-135

The world is physically turned (``rotated_fleet.RotatedFleet``: the printer and the fresh start's pan by phi; the
workspace clamp turned too; the base camera stays in the room). Per phi, one episode in each of ``--worlds`` worlds, the
same canonical draws for every phi, the policy's mean action; the runtime's frame turns the observations by -phi
and the actions by +phi. Reports success, failure and within-stop rates, the base camera's share of looks, and
how much of the arm's reach is over the table (the scene's table is 3 ft x 6 ft: it does not follow the printer).
It also holds the runtime's ``Chain`` (its frame, clamp and all) to the env's joint targets, and the frame's inputs to
phi = 0's, step 0.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time

import door_env as E
import door_env_free as F
import door_policy_runtime as RT
import make_release_starts as M
import numpy as np
import torch
from rotated_fleet import RotatedFleet
from train_door import ActorCritic

TABLE = ((-0.46, 1.37), (-0.707, 0.207))  # cell.TABLE_IN_BASE
CHAIN_STEPS = 40


def build(ck: dict, worlds: int, seed: int) -> RotatedFleet:
    F.FreeDoorFleet = RotatedFleet  # build_env makes F.FreeDoorFleet
    return M.build_env(ck, worlds, seed, grip_comp=True, casing_starts=True, table_press=True, start_spread=1.0)


def over_table(p: np.ndarray) -> np.ndarray:
    return (p[..., 0] > TABLE[0][0]) & (p[..., 0] < TABLE[0][1]) & (p[..., 1] > TABLE[1][0]) & (p[..., 1] < TABLE[1][1])


def reset_env(env: RotatedFleet, phi_deg: float, seed: int):
    """The same canonical draws for every phi (and every call): the env's generators reseeded, the world turned, reset."""
    env.phi_az = math.radians(phi_deg)
    for name, off in (("rng", 0), ("_ring_rng", 104729), ("_spread_rng", 130873), ("_rs_rng", 7919)):
        setattr(env, name, np.random.default_rng(seed + off))
    return env.reset()


def rollout(env: RotatedFleet, ac, phi_deg: float, seed: int, thetas=None, check_chain: bool = True) -> dict:
    """One episode per world with the world turned by ``phi_deg``; each world's frame turns by ``thetas`` [rad]
    (default phi: the printer's azimuth exactly)."""
    n = env.n
    thetas = np.broadcast_to(math.radians(phi_deg) if thetas is None else np.asarray(thetas, dtype=float), (n,))
    env.clamp_theta = thetas
    obs, _ = reset_env(env, phi_deg, seed)
    frames = [RT.AzimuthFrame(t) for t in thetas]
    last = np.zeros((n, 7))
    first_obs = np.stack([f.obs(o) for f, o in zip(frames, obs, strict=True)])
    done_once = np.zeros(n, dtype=bool)
    rec = {
        k: np.full(n, np.nan)
        for k in (
            "success",
            "true_success",
            "real_true_success",
            "failed",
            "truncated",
            "opened",
            "released",
            "release_timeout",
            "cam_base",
            "cam_wrist",
            "cam_any",
            "peak_arm_n",
            "door_deg",
            "steps",
            "tcp_over_table",
            "tcp_min_z",
        )
    }
    n_over, n_tot = np.zeros(n), np.zeros(n)
    min_z = np.full(n, np.inf)
    chain_worst_q = 0.0
    for step in range(E.MAX_POLICY_STEPS + 50):
        o = np.stack([f.obs(o_w) for f, o_w in zip(frames, obs, strict=True)])
        o[:, 32:39] = last  # the policy's own last action, in its frame
        with torch.no_grad():
            a_c = (
                ac.actor(ac.obs_norm(torch.as_tensor(o, dtype=torch.float32, device="cuda:0")))
                .cpu()
                .numpy()
                .astype(np.float64)
            )
        a_c = np.clip(a_c, -1.0, 1.0)
        a_w = np.stack([f.action(a) for f, a in zip(frames, a_c, strict=True)])
        if check_chain and step < CHAIN_STEPS:
            q_meas = env.joint_q[:, env.arm].copy()
            pred = []
            gain = (
                env.vgain.copy()
            )  # the env scales the hand's velocity by its episode's speed gain; the runtime has none
            a_g = a_c.copy()
            a_g[:, :6] *= gain[:, None]
            usable = np.abs(a_g[:, :6]).max(1) <= 1.0  # (past the box the two clip differently: not compared)
            for w in range(n):
                c = RT.Chain(real_limits=False, reanchor_rad=float("inf"), frame=frames[w])
                c.reset(q_meas[w])
                c.q_tgt, c.q_prev = env.q_tgt[w].copy(), env.q_prev_tgt[w].copy()
                c.p_tgt, c.R_tgt = env.p_tgt[w].copy(), env.R_tgt[w].copy()
                pred.append(c.step(q_meas[w], a_g[w])[1])
            pred = np.stack(pred)
        obs, _, _, done, trunc, info = env.step(a_w)
        if check_chain and step < CHAIN_STEPS:
            live = ~(done | trunc) & usable
            if live.any():
                chain_worst_q = max(chain_worst_q, float(np.abs(pred[live] - env.q_tgt[live]).max()))
        p, _ = E.tcp_pose(env.joint_q[:, env.arm])
        fresh = ~done_once
        n_over += fresh * over_table(p)
        n_tot += fresh
        min_z = np.where(fresh, np.minimum(min_z, p[:, 2]), min_z)
        last = a_c.copy()
        ended = done | trunc
        last[ended] = 0.0
        for w in np.flatnonzero(ended & ~done_once):
            done_once[w] = True
            for k in (
                "success",
                "true_success",
                "real_true_success",
                "failed",
                "opened",
                "released",
                "release_timeout",
                "peak_arm_n",
                "door_deg",
                "steps",
            ):
                rec[k][w] = float(info[k][w])
            rec["truncated"][w] = float(info["truncated"][w])
            rec["cam_base"][w] = float(info["cam_base_share"][w])
            rec["cam_wrist"][w] = float(info["cam_wrist_share"][w])
            rec["cam_any"][w] = float(info["cam_any_share"][w])
        if done_once.all():
            break
    rec["tcp_over_table"] = n_over / np.maximum(n_tot, 1)
    rec["tcp_min_z"] = min_z
    rec["chain_worst_q"] = chain_worst_q
    rec["n_done"] = int(done_once.sum())
    rec["first_obs"] = first_obs
    return rec


def summarise(rec: dict) -> dict:
    m = lambda k: float(np.nanmean(rec[k]))  # noqa: E731
    return {
        "episodes": rec["n_done"],
        "success": m("success"),
        "true_success": m("true_success"),
        "real_within": m("real_true_success"),
        "failed": m("failed"),
        "timeout": m("truncated"),
        "opened": m("opened"),
        "released": m("released"),
        "arm_over": float(np.nanmean(rec["peak_arm_n"] > E.ARM_LIMIT)),
        "cam_base": m("cam_base"),
        "cam_wrist": m("cam_wrist"),
        "cam_any": m("cam_any"),
        "tcp_over_table": m("tcp_over_table"),
        "tcp_min_z": float(np.nanmin(rec["tcp_min_z"])),
        "steps": m("steps"),
        "chain_worst_q": rec["chain_worst_q"],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--phis", default="0,45,90,180,-90,-135")
    ap.add_argument("--worlds", type=int, default=128)
    ap.add_argument("--seed", type=int, default=5309)
    ap.add_argument(
        "--cam-follow", action="store_true", help="turn the base camera with the printer (the whole world turned)"
    )
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    ck = torch.load(args.ckpt, map_location="cuda:0", weights_only=False)
    env = build(ck, args.worlds, args.seed)
    env.cam_follow = args.cam_follow
    ac = ActorCritic(env.OBS_DIM, ck["model"]["critic.0.weight"].shape[1], env.ACT_DIM).cuda()
    ac.load_state_dict(ck["model"])
    print(
        f"ckpt iter {ck['iter']}, {args.worlds} worlds, seed {args.seed}, base camera {'turned with the printer' if args.cam_follow else 'fixed in the room'}",
        flush=True,
    )
    phis = [float(x) for x in args.phis.split(",")]
    out, base_first = {}, None
    for phi in phis:
        t0 = time.time()
        rec = rollout(env, ac, phi, args.seed)
        s = summarise(rec)
        if base_first is None:
            base_first = rec["first_obs"]
        diff = np.abs(rec["first_obs"] - base_first)  # step 0's canonical inputs against the first phi's
        s["first_obs_diff_by_col_max"] = diff.max(0).round(5).tolist()
        s["first_obs_diff_med"] = float(np.median(diff))
        out[str(phi)] = s
        print(
            f"phi {phi:6.1f}: "
            + " ".join(f"{k} {v:.3f}" for k, v in s.items() if not isinstance(v, list))
            + f"  [{time.time() - t0:.0f}s]",
            flush=True,
        )
    if args.out:
        json.dump(out, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    sys.exit(main())
