# SPDX-License-Identifier: Apache-2.0
"""Starts at the moment the opener hands over: the door open, the hand clear in front of it.

``--close`` trains a second policy that picks up where the door-opening policy leaves off: the opener
(``runs/ppo_door_up_v1/candidate_03200.pt``) opens the door to 90 degrees, lets go and backs out the front, and its episode
ends the step the hand is clear (:meth:`door_env.DoorFleet.clear_criteria`). This rolls that checkpoint out at its full training
range (its flags, ``ring_scale`` 1, ``start_spread`` 1, and a wide opener's own height; its wide range a share of the whole
each round, ``--wide-scales``, so a closer's curriculum finds hand-overs at every share) and, for each episode that clears,
keeps the state at the clear step: every joint's position and velocity, the policy's joint target and gripper command, the
door's angle and the printer's placement, in the sim's world and as drawn (``world``, which the curriculum draws by). ``--close-start-share`` of a closing run's episodes then start from one of them (``door_env_free.CLOSE_FILE``).

A state is kept only if it is finite, no failure is on it, the wrist reads under the real stop (this period's peak force and
torque, scaled and unscaled), and the door reads under the real stop's angle of 100 degrees.

The env resets a world in the step it ends, so the state is read by a hook on ``_reset_worlds`` before it runs.

    uv run python examples/10_ur5_cell/door_rl/make_close_starts.py --count 2400
"""

from __future__ import annotations

import argparse

import door_env as E
import door_env_free as F
import numpy as np
import torch
from train_door import ActorCritic

BOOL_FLAGS = (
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
    "tool_load",
    "tip_only",
    "tip_casing",
    "casing_foam",
    "release",
    "grip_comp",
    "casing_starts",
    "table_press",
)


def build_env(ck: dict, worlds: int, seed: int) -> F.FreeDoorFleet:
    """The opener's training worlds at their full range, as its last run built them (its flags, ``ring_scale`` 1 and
    ``start_spread`` 1; a wide opener's ``wide_place`` 1 and its own ``place_up`` and ``view_start_share``), with no release
    starts (those stand the printer at its old place, and begin after the opening)."""
    a = ck["settings"]["args"]
    flags = {k: bool(a.get(k, False)) for k in BOOL_FLAGS}
    env = F.FreeDoorFleet(
        num_worlds=worlds,
        seed=seed,
        demo_start_share=float(a["demo_start_share"]),
        scatter_share=float(a["scatter_share"]),
        place_scale=1.0,
        ring_scale=1.0,
        start_spread=1.0,
        table_clear=float(ck.get("table_clear", 0.0)),
        square_table=float(ck.get("square_table", 0.0)),
        upeak_cap=float(a.get("upeak_cap", 0.0)),
        release_decay=float(a.get("release_decay", 0.0)),
        place_obs=ck["model"]["actor.0.weight"].shape[1] > 39,
        abs_obs=bool(a.get("abs_obs", False)),
        wide_place=1.0 if float(a.get("wide_place") or 0.0) > 0 else 0.0,
        place_up=float(a.get("place_up") or 0.0),
        view_start_share=float(a.get("view_start_share") or 0.0),
        **flags,
    )
    env.act_blend = env.kick_blend = env.sing_blend = env.reward_blend = 1.0
    env.over_keep, env.sing_scale = float(ck["over_keep"]), float(ck["sing_scale"])
    return env


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=str(E.HERE / "runs/ppo_door_up_v1/candidate_03200.pt"))
    ap.add_argument("--count", type=int, default=2400, help="states to keep")
    ap.add_argument("--worlds", type=int, default=256)
    ap.add_argument("--seed", type=int, default=31, help="round i uses seed + i")
    ap.add_argument(
        "--std-scales",
        default="0,0,1",
        help="comma list: the share of the policy's own std added to its "
        "mean actions, a round each in turn (0 is the mean)",
    )
    ap.add_argument(
        "--wide-scales",
        default="0.25,0.5,0.75,1",
        help="comma list: a wide opener's share of its wide range (and height), a round each in turn",
    )
    ap.add_argument("--round-steps", type=int, default=400, help="policy steps a round runs")
    ap.add_argument("--max-rounds", type=int, default=40)
    ap.add_argument("--out", default=str(F.CLOSE_FILE))
    args = ap.parse_args()

    ck = torch.load(args.ckpt, map_location="cuda:0", weights_only=False)
    stds = [float(x) for x in args.std_scales.split(",")]
    wides = [float(x) for x in args.wide_scales.split(",")]
    env = build_env(ck, args.worlds, args.seed)
    ac = ActorCritic(env.OBS_DIM, ck["model"]["critic.0.weight"].shape[1], env.ACT_DIM).cuda()
    ac.load_state_dict(ck["model"])
    keys = (
        "joint_q",
        "joint_qd",
        "q_cmd",
        "g",
        "door_deg",
        "place",
        "world",
        "closure",
        "front_s",
        "step",
        "round",
        "std_scale",
        "ring_scale",
        "real_within",
    )
    kept = {k: [] for k in keys}
    tally = {"ended": 0, "cleared": 0, "unsane": 0}
    state = {"rnd": 0, "std": 0.0}
    first = [True]

    reset_worlds = env._reset_worlds

    def hooked(worlds: np.ndarray) -> None:
        """Read the worlds that cleared this step, before they are reset."""
        if first[0]:
            first[0] = False
        else:
            w = np.asarray(worlds, dtype=int)
            tally["ended"] += len(w)
            w = w[~np.isnan(env.release_s[w])]  # released: opened, clear, no failure, this step
            tally["cleared"] += len(w)
            q = env.joint_q[w][:, env.arm]
            finite = (
                np.isfinite(env.joint_q[w]).all(1)
                & np.isfinite(env.joint_qd[w]).all(1)
                & np.isfinite(env.q_tgt[w]).all(1)
                & np.isfinite(env.door_deg[w])
            )
            sane = (
                finite
                & (env.u_period[w].max(1) < 1.0)
                & (env.un_period[w].max(1) < 1.0)
                & (env.door_deg[w] <= E.RELEASE_STOP_DEG + 1.0)
            )
            tally["unsane"] += int((~sane).sum())
            w, q = w[sane], q[sane]
            if len(w):
                row = {
                    "joint_q": env.joint_q[w],
                    "joint_qd": env.joint_qd[w],
                    "q_cmd": env.q_tgt[w],
                    "g": env.g_cmd[w],
                    "door_deg": env.door_deg[w],
                    "place": env.place[w],
                    "world": env.ep_world[w],
                    "closure": env.joint_q[w, env.drivers[0]] / env.grip_closed,
                    "front_s": env.front_s(q, w),
                    "step": env.steps[w],
                    "round": np.full(len(w), state["rnd"]),
                    "std_scale": np.full(len(w), state["std"]),
                    "ring_scale": np.full(len(w), env.ring_scale),
                    "real_within": (env.real_f_peak[w] < E.F_LIMIT) & (env.real_t_peak[w] < E.TAU_LIMIT),
                }
                for k in keys:
                    kept[k].append(np.asarray(row[k]))
        reset_worlds(worlds)

    env._reset_worlds = hooked

    for rnd in range(args.max_rounds):
        if sum(len(x) for x in kept["door_deg"]) >= args.count:
            break
        env.rng = np.random.default_rng(args.seed + rnd)
        state["rnd"], state["std"] = rnd, stds[rnd % len(stds)]
        if env.wide_place > 0:
            env.wide_place = wides[rnd % len(wides)]
        obs, _ = env.reset()
        for _ in range(args.round_steps):
            with torch.no_grad():
                o = torch.as_tensor(obs, device="cuda:0")
                mean = ac.actor(ac.obs_norm(o))
                a = mean + state["std"] * ac.log_std.exp() * torch.randn_like(mean) if state["std"] > 0 else mean
            obs, _, _, _, _, _ = env.step(a.cpu().numpy())
        n = sum(len(x) for x in kept["door_deg"])
        print(
            f"round {rnd} (std {state['std']:g}, wide {env.wide_place:g}): {n} kept of {tally['cleared']} cleared ({tally['unsane']} not sane), "
            f"{tally['ended']} episodes ended",
            flush=True,
        )
    out = {k: np.concatenate(v) for k, v in kept.items()}
    out = {k: (v[: args.count].astype(np.float32) if v.dtype.kind == "f" else v[: args.count]) for k, v in out.items()}
    np.savez(args.out, **out)
    pl = out["place"]
    print(
        f"{len(out['door_deg'])} close starts -> {args.out}\n door {np.percentile(out['door_deg'], [0, 5, 50, 95, 100]).round(1)} deg"
        f"\n place x {np.percentile(pl[:, 0] * 100, [0, 50, 100]).round(1)} cm, y {np.percentile(pl[:, 1] * 100, [0, 50, 100]).round(1)} cm, "
        f"yaw {np.degrees(np.percentile(pl[:, 2], [0, 50, 100])).round(1)} deg, up {np.percentile(pl[:, 3] * 100, [0, 50, 100]).round(1)} cm"
        f"\n closure (0 open, 1 shut) {np.percentile(out['closure'], [5, 50, 95]).round(2)}"
        f"\n front_s {np.percentile(out['front_s'], [5, 50, 95]).round(3)} m"
        f"\n step cleared {np.percentile(out['step'], [5, 50, 95])}"
        f"\n episodes within the real stop {out['real_within'].mean():.2f}"
    )


if __name__ == "__main__":
    main()
