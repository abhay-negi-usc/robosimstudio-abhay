# SPDX-License-Identifier: Apache-2.0
"""Starts at the moment the door has just opened: the practice the release phase never gets.

With ``--release`` an episode goes on after the door reaches 90 degrees, until the hand is clear (gripper open,
the door still at 85 or more, the fingertips 10 cm in front of its outer edge). A policy that fails in the second
or two after the door opens never practises that. This rolls a checkpoint out in the training worlds (its own
flags, plus tool load, tip only, tip casing and the release) and, for each episode, keeps the state at the step
the door FIRST reaches 90 degrees without a failure: every joint's position and velocity, the policy's joint
target and gripper command, the door's angle and the printer's placement. ``--release-start-share`` of a run's
episodes then start from one of them (``door_env_free.RELEASE_FILE``), in their release phase from step 0.

A state is kept only if it is finite, no failure is on it, the wrist reads under the real stop (this period's
peak force and torque, scaled and unscaled), and the episode did not end that step.

    uv run python examples/10_ur5_cell/door_rl/make_release_starts.py --count 2000
"""

from __future__ import annotations

import argparse

import door_env as E
import door_env_free as F
import numpy as np
import torch
from train_door import ActorCritic


def build_env(ck: dict, worlds: int, seed: int, place_scale: float = 1.0, **over) -> F.FreeDoorFleet:
    """The training worlds of a checkpoint, as eval_door.py builds them, with the release on and the tool as trained
    (``over`` overrides any flag)."""
    a = ck["settings"].get("args", {})
    flags = {
        k: bool(a.get(k, False))
        for k in (
            "rand",
            "aware",
            "contact_rand",
            "actuation",
            "speed_reward",
            "jerk_penalty",
            "nongrip_half",
            "self_half",
            "over_penalty",
            "over_half",
            "case_half",
            "door_kicks",
            "joint_penalty",
            "base_cam",
        )
    }
    flags |= {
        "tool_load": True,
        "tip_only": True,
        "tip_casing": True,
        "release": True,
        "release_decay": float(a.get("release_decay", 0.0)),
    }
    flags |= over
    return F.FreeDoorFleet(
        num_worlds=worlds,
        seed=seed,
        demo_start_share=0.0,
        place_scale=place_scale,
        place_obs=ck["model"]["actor.0.weight"].shape[1] > 39,
        **flags,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=str(E.HERE / "runs/ppo_door_v6_load/candidate_22300.pt"))
    ap.add_argument("--count", type=int, default=2000, help="states to keep")
    ap.add_argument("--worlds", type=int, default=128)
    ap.add_argument("--seed", type=int, default=11, help="round i uses seed + i")
    ap.add_argument(
        "--place-scales", default="1.0,1.25", help="comma list, a round each in turn (training grows to 1.25)"
    )
    ap.add_argument(
        "--std-scales",
        default="0,0,1",
        help="comma list: the share of the policy's own std added to its "
        "mean actions, a round each in turn (0 is the mean)",
    )
    ap.add_argument("--round-steps", type=int, default=1200, help="policy steps a round runs")
    ap.add_argument("--max-rounds", type=int, default=40)
    ap.add_argument("--out", default=str(F.RELEASE_FILE))
    args = ap.parse_args()

    ck = torch.load(args.ckpt, map_location="cuda:0", weights_only=False)
    places = [float(x) for x in args.place_scales.split(",")]
    stds = [float(x) for x in args.std_scales.split(",")]
    env = build_env(ck, args.worlds, args.seed, places[0])
    ac = ActorCritic(env.OBS_DIM, ck["model"]["critic.0.weight"].shape[1], env.ACT_DIM).cuda()
    ac.load_state_dict(ck["model"])
    keys = (
        "joint_q",
        "joint_qd",
        "q_cmd",
        "g",
        "door_deg",
        "place",
        "closure",
        "front_s",
        "step",
        "round",
        "std_scale",
        "place_scale",
    )
    kept = {k: [] for k in keys}
    seen = rejected = episodes = 0
    for rnd in range(args.max_rounds):
        if sum(len(x) for x in kept["door_deg"]) >= args.count:
            break
        env.rng = np.random.default_rng(args.seed + rnd)
        env.place_scale, std = places[rnd % len(places)], stds[rnd % len(stds)]
        obs, _ = env.reset()
        was_open = np.zeros(env.n, dtype=bool)
        for _ in range(args.round_steps):
            with torch.no_grad():
                o = torch.as_tensor(obs, device="cuda:0")
                mean = ac.actor(ac.obs_norm(o))
                a = mean + std * ac.log_std.exp() * torch.randn_like(mean) if std > 0 else mean
            obs, _, _, done, trunc, info = env.step(a.cpu().numpy())
            ended = done | trunc
            episodes += int(ended.sum())
            first = info["opened"] & ~was_open & ~ended
            was_open = info["opened"] & ~ended
            w = np.flatnonzero(first)
            if not len(w):
                continue
            seen += len(w)
            q = env.joint_q[w][:, env.arm]
            closure = env.joint_q[w, env.drivers[0]] / env.grip_closed
            finite = (
                np.isfinite(env.joint_q[w]).all(1)
                & np.isfinite(env.joint_qd[w]).all(1)
                & np.isfinite(env.q_tgt[w]).all(1)
                & np.isfinite(env.door_deg[w])
            )
            sane = (
                finite
                & ~info["failed"][w]
                & (env.u_period[w].max(1) < 1.0)
                & (env.un_period[w].max(1) < 1.0)
                & (env.door_deg[w] >= E.SUCCESS_DEG)
            )
            rejected += int((~sane).sum())
            w, q, closure = w[sane], q[sane], closure[sane]
            if not len(w):
                continue
            row = {
                "joint_q": env.joint_q[w],
                "joint_qd": env.joint_qd[w],
                "q_cmd": env.q_tgt[w],
                "g": env.g_cmd[w],
                "door_deg": env.door_deg[w],
                "place": env.place[w],
                "closure": closure,
                "front_s": env.front_s(q, w),
                "step": env.steps[w],
                "round": np.full(len(w), rnd),
                "std_scale": np.full(len(w), std),
                "place_scale": np.full(len(w), env.place_scale),
            }
            for k in keys:
                kept[k].append(np.asarray(row[k]))
        n = sum(len(x) for x in kept["door_deg"])
        print(
            f"round {rnd} (place {env.place_scale:g}, std {std:g}): {n} kept of {seen} opened ({rejected} not sane), "
            f"{episodes} episodes",
            flush=True,
        )
    out = {k: np.concatenate(v) for k, v in kept.items()}
    out = {k: (v[: args.count].astype(np.float32) if v.dtype.kind == "f" else v[: args.count]) for k, v in out.items()}
    np.savez(args.out, **out)
    pl = out["place"]
    print(
        f"{len(out['door_deg'])} release starts -> {args.out}\n door {np.percentile(out['door_deg'], [5, 50, 95]).round(1)} deg"
        f"\n place x {np.percentile(pl[:, 0] * 100, [0, 50, 100]).round(1)} cm, y {np.percentile(pl[:, 1] * 100, [0, 50, 100]).round(1)} cm, "
        f"yaw {np.degrees(np.percentile(pl[:, 2], [0, 50, 100])).round(1)} deg"
        f"\n closure (0 open, 1 shut) {np.percentile(out['closure'], [5, 50, 95]).round(2)}, open (<{E.RELEASE_OPEN}) "
        f"{np.mean(out['closure'] < E.RELEASE_OPEN):.2f}\n front_s {np.percentile(out['front_s'], [5, 50, 95]).round(3)} m"
        f"\n step opened {np.percentile(out['step'], [5, 50, 95])}"
    )


if __name__ == "__main__":
    main()
