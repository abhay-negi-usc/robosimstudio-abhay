# SPDX-License-Identifier: Apache-2.0
"""Run a trained door policy deterministically and score it against the true limits.

    uv run python examples/10_ur5_cell/door_rl/eval_door.py runs/<name>/latest.pt --worlds 16 --episodes 32

Prints the success rates (true success: the door at 90 degrees or more and no force axis ever past 100 N
nor torque axis past 5 N m), the peak loads and the staged points, and writes next to the checkpoint
``<ckpt>.eval.json`` and two episodes the twin's ``policy_replay`` routine plays: ``<ckpt>.best.npz``
(the most points) and ``<ckpt>.median.npz`` (the median points) -- each one world's joint targets
every control step, and its readings.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import door_env as E
import numpy as np
import torch
from train_door import ActorCritic

ap = argparse.ArgumentParser()
ap.add_argument("ckpt")
ap.add_argument("--worlds", type=int, default=16)
ap.add_argument("--episodes", type=int, default=32)
ap.add_argument("--stochastic", action="store_true")
ap.add_argument(
    "--rand",
    type=int,
    default=-1,
    help="free: 1 draws v4's dynamics each episode, 0 does not (default: as the checkpoint was trained)",
)
ap.add_argument(
    "--actuation",
    type=int,
    default=-1,
    help="free: 1 the arm's lag, execution noise and pushes, 0 not (default: as the checkpoint was trained)",
)
ap.add_argument(
    "--pick-wrist",
    action="store_true",
    help="also save (as .wrist.best.npz, which the page then plays) the "
    "within-limits episode whose wrists turn furthest from the start pose",
)
ap.add_argument(
    "--release-start-share",
    type=float,
    default=0.0,
    help="free, with a --release checkpoint: the share "
    "of episodes started at the open door (starts_release.npz); the rows then say which (release_start)",
)
ap.add_argument("--place-scale", type=float, default=1.0, help="free: the share of PLACE_RANGE the printer is moved by")
ap.add_argument(
    "--ring-scale",
    type=float,
    default=0.0,
    help="free: the share of the ring (printer nearer or further "
    "along its ray, turned, the base camera at a random azimuth), 0 to 1",
)
ap.add_argument(
    "--start-spread", type=float, default=0.0, help="free: the share of the fresh starts' pan and joint spread, 0 to 1"
)
ap.add_argument(
    "--table-clear",
    type=float,
    default=-1.0,
    help="the tool's clearance cost over the table [points a "
    "step at the top] (door_env.TABLE_CLEAR_M); -1 (the default) is the checkpoint's, 0 off",
)
ap.add_argument(
    "--square-table",
    type=float,
    default=-1.0,
    help="the side [m] of a square table top about the robot "
    "base (door_env.square_table_cell); -1 (the default) is the checkpoint's, 0 off",
)
ap.add_argument(
    "--casing-foam",
    type=int,
    default=-1,
    help="free: 1 the foam-topped fingertip casings, 0 the rigid ones (default: as the checkpoint was trained)",
)
ap.add_argument(
    "--upeak-cap",
    type=float,
    default=-1.0,
    help="the most the actor's u_peak input shows; 0 off; -1 (the default) the checkpoint's",
)
ap.add_argument(
    "--out-dir", default="", help="write the .eval.json and episode files here (default: next to the checkpoint)"
)
args = ap.parse_args()

ck = torch.load(args.ckpt, map_location="cuda:0", weights_only=False)
mode = ck["settings"].get("args", {}).get("reward", "strict")
upeak_cap = float(ck["settings"].get("args", {}).get("upeak_cap", 0.0)) if args.upeak_cap < 0 else args.upeak_cap
table_clear = float(ck.get("table_clear", 0.0)) if args.table_clear < 0 else args.table_clear
square_table = (
    float(ck.get("square_table", ck["settings"].get("args", {}).get("square_table", 0.0)))
    if args.square_table < 0
    else args.square_table
)
casing_foam = (
    bool(ck["settings"].get("args", {}).get("casing_foam", False)) if args.casing_foam < 0 else bool(args.casing_foam)
)
if ck["settings"].get("args", {}).get("env", "demo") == "free":
    import door_env_free as F

    env = F.FreeDoorFleet(
        num_worlds=args.worlds,
        seed=123,
        demo_start_share=0.0,
        place_scale=args.place_scale,
        place_obs=ck["model"]["actor.0.weight"].shape[1] > 39,
        rand=bool(ck["settings"].get("args", {}).get("rand", False)) if args.rand < 0 else bool(args.rand),
        aware=bool(ck["settings"].get("args", {}).get("aware", False)),
        contact_rand=bool(ck["settings"].get("args", {}).get("contact_rand", False)) and args.rand != 0,
        actuation=bool(ck["settings"].get("args", {}).get("actuation", False))
        if args.actuation < 0
        else bool(args.actuation),
        speed_reward=bool(ck["settings"].get("args", {}).get("speed_reward", False)),
        jerk_penalty=bool(ck["settings"].get("args", {}).get("jerk_penalty", False)),
        nongrip_half=bool(ck["settings"].get("args", {}).get("nongrip_half", False)),
        self_half=bool(ck["settings"].get("args", {}).get("self_half", False)),
        over_penalty=bool(ck["settings"].get("args", {}).get("over_penalty", False)),
        over_half=bool(ck["settings"].get("args", {}).get("over_half", False)),
        case_half=bool(ck["settings"].get("args", {}).get("case_half", False)),
        tool_load=bool(ck["settings"].get("args", {}).get("tool_load", False)),
        tip_only=bool(ck["settings"].get("args", {}).get("tip_only", False)),
        tip_casing=bool(ck["settings"].get("args", {}).get("tip_casing", False)),
        release=bool(ck["settings"].get("args", {}).get("release", False)),
        release_decay=float(ck["settings"].get("args", {}).get("release_decay", 0.0)),
        grip_comp=bool(ck["settings"].get("args", {}).get("grip_comp", False)),
        release_start_share=args.release_start_share,
        door_kicks=bool(ck["settings"].get("args", {}).get("door_kicks", False)),
        joint_penalty=bool(ck["settings"].get("args", {}).get("joint_penalty", False)),
        base_cam=bool(ck["settings"].get("args", {}).get("base_cam", False)),
        casing_starts=bool(ck["settings"].get("args", {}).get("casing_starts", False)),
        table_press=bool(ck["settings"].get("args", {}).get("table_press", False)),
        table_clear=table_clear,
        ring_scale=args.ring_scale,
        start_spread=args.start_spread,
        ring_radius=tuple(ck["settings"].get("RING_RADIUS", F.RING_RADIUS)),
        square_table=square_table,
        casing_foam=casing_foam,
        upeak_cap=upeak_cap,
    )
else:
    env = E.DoorFleet(
        num_worlds=args.worlds,
        seed=123,
        reward=mode,
        table_clear=table_clear,
        square_table=square_table,
        upeak_cap=upeak_cap,
    )
Env = type(env)
ac = ActorCritic(env.OBS_DIM, ck["model"]["critic.0.weight"].shape[1], env.ACT_DIM).cuda()
ac.load_state_dict(ck["model"])
env.record = []
obs, _ = env.reset()
ep_place = env.place.copy()  # each world's current episode's printer placement
start = np.zeros(env.n, dtype=int)  # each world's current episode's first row in env.record
rows, episodes = [], []
while len(rows) < args.episodes:
    with torch.no_grad():
        o = torch.as_tensor(obs, device="cuda:0")
        a = ac.dist(o).sample() if args.stochastic else ac.actor(ac.obs_norm(o))
    obs, _, _, done, trunc, info = env.step(a.cpu().numpy())
    for w in np.flatnonzero(done | trunc):
        row = {
            "world": int(w),
            "success": bool(info["success"][w]),
            "true_success": bool(info["true_success"][w]),
            "failed": bool(info["failed"][w]),
            "door_deg": float(info["door_deg"][w]),
            "best_door_deg": float(info["best_door_deg"][w]),
            "peak_force_n": float(info["peak_force_n"][w]),
            "peak_torque_nm": float(info["peak_torque_nm"][w]),
            "peak_arm_n": float(info["peak_arm_n"][w]),
            "peak_self_n": float(info["peak_self_n"][w]),
            "peak_case_n": float(info["peak_case_n"][w]),
            "peak_joint_dps": float(info["peak_joint_dps"][w]),
            "jerk_points": float(info["jerk_points"][w]),
            "contact_losses": float(info["contact_losses"][w]),
            "shut_share": float(info["shut_share"][w]),
            "kicks": float(info["kicks"][w]),
            **{
                f"touched_{name}": bool(info["parts"][w][j])
                for j, name in enumerate(("handle", "edge", "outer", "inner"))
            },
            "hand_touch": bool(info["hand_touch"][w]),
            "peak_hand_n": float(info["peak_hand_n"][w]),
            "release_start": bool(info["release_start"][w]),
            "opened": bool(info["opened"][w]),
            "released": bool(info["released"][w]),
            "release_s": float(info["release_s"][w]),
            "release_timeout": bool(info["release_timeout"][w]),
            "door_push_n": float(info["door_push_n"][w]),
            "door_push_points": float(info["door_push_points"][w]),
            "points": float(info["points"][w]),
            **(
                {
                    "table_clear_points": float(info["table_clear_points"][w]),
                    "table_clear_steps": int(info["table_clear_steps"][w]),
                    "tool_low_min_mm": float(info["tool_low_min"][w]) * 1000,
                }
                if "table_clear_points" in info
                else {}
            ),
            "seconds": float(info["steps"][w]) * E.CTRL_DT * E.DECIMATION,
            "place_dx_cm": float(ep_place[w, 0] * 100),
            "place_dy_cm": float(ep_place[w, 1] * 100),
            "place_yaw_deg": float(np.degrees(ep_place[w, 2])),
            "place_up_mm": float(ep_place[w, 3] * 1000),
            **(
                {
                    "ring_radial_cm": float(info["ring_radial"][w] * 100),
                    "ring_turn_deg": float(np.degrees(info["ring_turn"][w])),
                    "start_pan_deg": float(np.degrees(info["start_pan"][w])),
                    "start_fell_back": bool(info["start_fell_back"][w]),
                    "cam_phi_deg": float(np.degrees(info["cam_phi"][w])),
                    "start_kind": int(info["start_kind"][w]),
                }
                if "ring_radial" in info
                else {}
            ),
        }
        ep_place[w] = env.place[w]
        rec = env.record[start[w] :]
        episodes.append(
            (row, np.array([r[0][w] for r in rec]), np.array([r[1][w] for r in rec]), np.array([r[2][w] for r in rec]))
        )
        rows.append(row)
        start[w] = len(env.record)


def mean(k, subset=None):
    v = [r[k] for r in (subset if subset is not None else rows)]
    return float(np.mean(v)) if v else float("nan")


succ = [r for r in rows if r["success"]]
summary = {
    "ckpt": args.ckpt,
    "iter": int(ck["iter"]),
    "reward": mode,
    "episodes": len(rows),
    "place_scale": float(getattr(env, "place_scale", 0.0)),
    "ring_scale": float(getattr(env, "ring_scale", 0.0)),
    "start_spread": float(getattr(env, "start_spread", 0.0)),
    "success_rate": mean("success"),
    "true_success_rate": mean("true_success"),
    "fail_rate": mean("failed"),
    "door_deg_end": mean("door_deg"),
    "best_door_deg": mean("best_door_deg"),
    "peak_force_n_median": float(np.median([r["peak_force_n"] for r in rows])),
    "peak_torque_nm_median": float(np.median([r["peak_torque_nm"] for r in rows])),
    "peak_arm_n_median": float(np.median([r["peak_arm_n"] for r in rows])),
    "arm_over_limit_rate": float(np.mean([r["peak_arm_n"] > E.ARM_LIMIT for r in rows])),
    "peak_self_n_median": float(np.median([r["peak_self_n"] for r in rows])),
    "self_over_limit_rate": float(np.mean([r["peak_self_n"] > E.SELF_LIMIT for r in rows])),
    "peak_case_n_median": float(np.median([r["peak_case_n"] for r in rows])),
    "peak_joint_dps_median": float(np.median([r["peak_joint_dps"] for r in rows])),
    "jerk_points_mean": float(np.mean([r["jerk_points"] for r in rows])),
    "hand_touch_rate": mean("hand_touch"),
    "opened_rate": mean("opened"),
    "released_rate": mean("released"),
    "release_timeout_rate": mean("release_timeout"),
    "release_s_median": float(np.nanmedian([r["release_s"] for r in rows]))
    if any(r["released"] for r in rows)
    else float("nan"),
    "door_push_n_mean": mean("door_push_n", [r for r in rows if r["opened"]]),
    "points_mean": mean("points"),
    "seconds_to_success": mean("seconds", succ),
    **(
        {
            "table_clear": table_clear,
            "table_clear_points_mean": mean("table_clear_points"),
            "table_clear_rate": float(np.mean([r["table_clear_steps"] > 0 for r in rows])),
            "tool_low_min_mm_median": float(np.median([r["tool_low_min_mm"] for r in rows])),
        }
        if table_clear > 0
        else {}
    ),
}
print(json.dumps(summary, indent=1))
base = Path(args.out_dir) / Path(args.ckpt).name if args.out_dir else Path(args.ckpt)
base.parent.mkdir(parents=True, exist_ok=True)
tag = "" if not hasattr(env, "place_scale") else f".place{args.place_scale:g}"
tag += f".ring{args.ring_scale:g}" if args.ring_scale > 0 else ""
tag += f".spread{args.start_spread:g}" if args.start_spread > 0 else ""
tag += ".rand" if getattr(env, "rand", False) else ""
tag += ".act" if getattr(env, "actuation", False) else ""
base = base.with_name(base.stem + tag + base.suffix)
base.with_suffix(".eval.json").write_text(json.dumps({"summary": summary, "episodes": rows}, indent=1))
order = np.argsort([r["points"] for r in rows])
picks = [("best", order[-1]), ("median", order[len(order) // 2])]
if args.pick_wrist:
    # How far the wrists turn from where they start, per episode, and how often wrist 2 crosses 180 degrees.
    turn = np.array([np.abs(np.degrees(q[:, 3:6] - q[:1, 3:6])).max() for _, _, q, _ in episodes])
    w2 = np.array([np.degrees(q[:, 4]).max() for _, _, q, _ in episodes])
    w1 = np.array([np.degrees(q[:, 3]).min() for _, _, q, _ in episodes])
    ok = np.array([r["true_success"] for r, *_ in episodes])
    print(
        f"wrists: largest turn from the start per episode, median {np.median(turn):.0f} deg (10-90%: "
        f"{np.percentile(turn, 10):.0f}-{np.percentile(turn, 90):.0f}); wrist 2 past 180 deg in {np.mean(w2 > 180):.2f} of episodes; "
        f"wrist 1 under -150 deg in {np.mean(w1 < -150):.2f}; of the episodes within limits, past 180: "
        f"{np.mean(w2[ok] > 180) if ok.any() else float('nan'):.2f}"
    )
    pool = np.flatnonzero(ok) if ok.any() else np.arange(len(episodes))
    picks.append(("wrist.best", pool[np.argmax(turn[pool])]))
for tag, i in picks:
    row, t_ref, q, g = episodes[i]
    np.savez(
        base.with_suffix(f".{tag}.npz"),
        t_ref=t_ref,
        q=q,
        g=g,
        ctrl_dt=E.CTRL_DT,
        t_start=getattr(env, "clean_t", [env.t_start])[0] if Env.__name__ == "FreeDoorFleet" else env.t_start,
        iter=int(ck["iter"]),
        place=np.array(
            [
                row.get("place_dx_cm", 0.0) / 100,
                row.get("place_dy_cm", 0.0) / 100,
                np.radians(row.get("place_yaw_deg", 0.0)),
            ]
        ),
        **row,
    )
    print(tag, "episode:", {k: (round(v, 2) if isinstance(v, float) else v) for k, v in row.items()})
