# SPDX-License-Identifier: Apache-2.0
"""Starts with the door shut and the fingertip out: what is left of a closing episode is the look and the finish.

A camera-confirmed closer (``--confirm-sightings``) earns its finish only once a camera has seen the door shut, and in many of
the printer's placements only the wrist camera can, turned to the handle after the hand has pulled out. Such looks come at the
end of long episodes; ``--close-after-share`` of a closing run's episodes start there instead (``door_env_free.AFTER_FILE``).

This rolls a closing checkpoint out in its own training worlds and keeps, for each episode, the state at the first step the
fingertip is out (``clear``) with the door shut, if the cameras have not yet confirmed it and no failure is on it: every
joint's position and velocity, the policy's joint target and gripper command, the door's angle and the printer's placement.

    uv run python examples/10_ur5_cell/door_rl/make_after_starts.py runs/ppo_door_c5_look/latest.pt --count 2400
"""

from __future__ import annotations

import argparse
from pathlib import Path

import door_env as E
import door_env_free as F
import numpy as np
import torch
from close_common import build_close
from train_door import ActorCritic

KEYS = ("joint_q", "joint_qd", "q_cmd", "g", "door_deg", "place", "closure", "front_s", "step", "round", "std_scale")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ckpt", help="a closing checkpoint on the camera-confirmed reward")
    ap.add_argument("--count", type=int, default=2400)
    ap.add_argument("--worlds", type=int, default=512)
    ap.add_argument("--round-steps", type=int, default=600)
    ap.add_argument("--max-rounds", type=int, default=12)
    ap.add_argument("--seed", type=int, default=9100)
    ap.add_argument("--out", default=str(F.AFTER_FILE))
    args = ap.parse_args()

    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    a = ck["settings"]["args"]
    if not a.get("confirm_sightings"):
        raise SystemExit(f"{args.ckpt} was not trained with --confirm-sightings")
    keep = ("abs_obs", "closed_deg", "confirm_sightings", "step_points", "shut_points", "look_points", "wrist_near")
    over = {k: a[k] for k in keep if k in a}
    over["finger_mask"] = bool(a.get("finger_mask", False))
    if a.get("confirm_deg", -1.0) >= 0:
        over["confirm_deg"] = a["confirm_deg"]
    env = build_close(
        args.worlds, args.seed, handoff=float(a["close_start_share"]), door_max=float(a["close_door_max"]), **over
    )
    ac = ActorCritic(env.OBS_DIM, ck["model"]["critic.0.weight"].shape[1], env.ACT_DIM).cuda()
    ac.load_state_dict(ck["model"])
    ac.eval()

    kept = {k: [] for k in KEYS}
    taken = np.zeros(env.n, dtype=bool)  # this episode's state is kept already
    stds = (1.0, 0.5)
    tally = {"ended": 0, "kept": 0}
    for rnd in range(args.max_rounds):
        if sum(len(x) for x in kept["door_deg"]) >= args.count:
            break
        env.rng = np.random.default_rng(args.seed + rnd)
        std = stds[rnd % len(stds)]
        obs, _ = env.reset()
        taken[:] = False
        for _ in range(args.round_steps):
            with torch.no_grad():
                mean = ac.actor(ac.obs_norm(torch.as_tensor(obs, device="cuda:0")))
                act = mean + std * ac.log_std.exp() * torch.randn_like(mean)
            obs, _, _, done, trunc, _ = env.step(act.cpu().numpy())
            end = done | trunc
            tally["ended"] += int(end.sum())
            taken[end] = False
            q = env.joint_q[:, env.arm]
            sane = (
                np.isfinite(env.joint_q).all(1)
                & np.isfinite(env.joint_qd).all(1)
                & np.isfinite(env.q_tgt).all(1)
                & (env.u_period.max(1) < 1.0)
                & (env.un_period.max(1) < 1.0)
            )
            w = np.flatnonzero(
                ~end & ~taken & env.opened & env.clear & (env.door_deg <= env.closed_deg) & sane
                & (env.confirm_n < env.confirm_sightings)
            )  # fmt: skip
            taken[w] = True
            if len(w):
                row = {
                    "joint_q": env.joint_q[w],
                    "joint_qd": env.joint_qd[w],
                    "q_cmd": env.q_tgt[w],
                    "g": env.g_cmd[w],
                    "door_deg": env.door_deg[w],
                    "place": env.place[w],
                    "closure": env.joint_q[w, env.drivers[0]] / env.grip_closed,
                    "front_s": env.front_s(q[w], w),
                    "step": env.steps[w],
                    "round": np.full(len(w), rnd),
                    "std_scale": np.full(len(w), std),
                }
                for k in KEYS:
                    kept[k].append(np.asarray(row[k]))
                tally["kept"] += len(w)
        print(f"round {rnd} (std {std:g}): {tally['kept']} kept, {tally['ended']} episodes ended", flush=True)
    out = {k: np.concatenate(v) for k, v in kept.items()}
    order = np.random.default_rng(args.seed).permutation(len(out["door_deg"]))[: args.count]
    out = {k: (v[order].astype(np.float32) if v.dtype.kind == "f" else v[order]) for k, v in out.items()}
    np.savez(args.out, **out)
    pl = out["place"]
    print(
        f"{len(out['door_deg'])} after starts -> {Path(args.out).name}\n door {np.percentile(out['door_deg'], [0, 50, 100]).round(2)} deg"
        f"\n place x {np.percentile(pl[:, 0] * 100, [0, 50, 100]).round(1)} cm, y {np.percentile(pl[:, 1] * 100, [0, 50, 100]).round(1)} cm, "
        f"yaw {np.degrees(np.percentile(pl[:, 2], [0, 50, 100])).round(1)} deg"
        f"\n closure (0 open, 1 shut) {np.percentile(out['closure'], [5, 50, 95]).round(2)}"
        f"\n front_s {np.percentile(out['front_s'], [5, 50, 95]).round(3)} m (clear at {E.CLOSE_CLEAR:.3f})"
        f"\n step out {np.percentile(out['step'], [5, 50, 95])}"
    )


if __name__ == "__main__":
    main()
