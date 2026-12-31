# SPDX-License-Identifier: Apache-2.0
"""What the hand does between the simulator's true clear and ``Observer.finished()`` firing, on the camera's feed.

The simulator ends an episode at its clear; the real loop runs until ``finished()`` fires. Here the simulator keeps
stepping past its own clear (the success end is switched off) for up to 150 policy steps while the checkpoint keeps
acting, and the runtime is fed the printer pose and handle sightings the training's inputs had.

    uv run python examples/10_ur5_cell/door_rl/measure_after_clear.py runs/ppo_door_v9_ring/candidate_26400.pt SEED [worlds] [runtime_clear]
"""

from __future__ import annotations

import sys

import door_env as E
import door_env_free as F
import door_policy_runtime as RT
import numpy as np
import torch
from train_door import ActorCritic

ckpt, seed = sys.argv[1], int(sys.argv[2])
n = int(sys.argv[3]) if len(sys.argv) > 3 else 256
if len(sys.argv) > 4:
    RT.RELEASE_CLEAR = float(sys.argv[4])  # the runtime's test only; the sim's constant is untouched
WINDOW, T_MAX = 150, 480
ck = torch.load(ckpt, map_location="cuda:0", weights_only=False)
a_ = ck["settings"]["args"]
env = F.FreeDoorFleet(
    num_worlds=n,
    seed=seed,
    demo_start_share=0.0,
    place_scale=1.0,
    place_obs=True,
    rand=bool(a_.get("rand")),
    aware=bool(a_.get("aware")),
    contact_rand=bool(a_.get("contact_rand")),
    actuation=bool(a_.get("actuation")),
    speed_reward=bool(a_.get("speed_reward")),
    jerk_penalty=bool(a_.get("jerk_penalty")),
    nongrip_half=bool(a_.get("nongrip_half")),
    self_half=bool(a_.get("self_half")),
    over_penalty=bool(a_.get("over_penalty")),
    over_half=bool(a_.get("over_half")),
    case_half=bool(a_.get("case_half")),
    tool_load=bool(a_.get("tool_load")),
    tip_only=bool(a_.get("tip_only")),
    tip_casing=bool(a_.get("tip_casing")),
    release=True,
    release_decay=float(a_.get("release_decay", 0.0)),
    grip_comp=bool(a_.get("grip_comp")),
    release_start_share=0.0,
    door_kicks=bool(a_.get("door_kicks")),
    joint_penalty=bool(a_.get("joint_penalty")),
    base_cam=bool(a_.get("base_cam")),
    casing_starts=bool(a_.get("casing_starts")),
    table_press=bool(a_.get("table_press")),
    table_clear=float(ck.get("table_clear", 0.0)),
    square_table=float(ck.get("square_table", a_.get("square_table", 0.0))),
    casing_foam=bool(a_.get("casing_foam")),
    upeak_cap=float(a_.get("upeak_cap", 0.0)),
)
ac = ActorCritic(env.OBS_DIM, ck["model"]["critic.0.weight"].shape[1], env.ACT_DIM).cuda()
ac.load_state_dict(ck["model"])

_finish, _observe = env._finish_step, env._observe


def finish(reward, failed, success, finite):  # a released door no longer ends the episode
    env.release_late[:] = False
    return _finish(reward, failed, np.zeros_like(success), finite)


snap = {}


def observe():
    if "q" not in snap:
        q = env.joint_q[:, env.arm]
        snap.update(
            q=q.copy(),
            closure=env.joint_q[:, env.drivers[0]] / env.grip_closed,
            live=env.handle_live.copy(),
            door=env.door_deg.copy(),
            s=env.front_s(q, np.arange(n)),
            opened=env.opened.copy(),
            f=env.u_period[:, 0] * RT.F_LIMIT,
            t=env.u_period[:, 1] * RT.TAU_LIMIT,
            dp=env.door_period.copy(),
            hp=env.hand_period.copy(),
            ap=env.arm_period.copy(),
            cp=env.case_period.copy(),
        )
    return _observe()


env._finish_step, env._observe = finish, observe
origin0, yaw0 = F.printer_door.placement()


def reach(door):
    return RT.HINGE[0] + RT.DOOR_SPAN * np.sin(np.radians(np.clip(door, 0.0, RT.RELEASE_STOP_DEG)))


obs, _ = env.reset()
rt = []
for w in range(n):
    pr = RT.PrinterPose(np.zeros(3), yaw0 + env.yaw_seen[w])
    pr.origin = env.handle_seen[w] - pr.to_base(RT.HANDLE_LOCAL)
    o = RT.Observer(pr)
    o.t_start = 0.0
    rt.append(o)
alive = np.ones(n, dtype=bool)
died = np.full(n, -1)
clear_at = np.full(n, -1)
fire = [None] * n
rec = [[] for _ in range(n)]  # per step: s, s_clear, door, door_est, g, f, t, dp, hp, ap, cp, closure
for k in range(1, T_MAX + 1):
    snap.clear()
    with torch.no_grad():
        a = ac.actor(ac.obs_norm(torch.as_tensor(obs, device="cuda:0"))).cpu().numpy()
    obs, _, _, done, trunc, info = env.step(a)
    for w in np.flatnonzero(alive):
        o = rt[w]
        o.handle_live = snap["live"][w]
        sc = reach(snap["door"][w]) + E.RELEASE_CLEAR
        true_clear = (
            snap["opened"][w]
            and snap["closure"][w] < E.RELEASE_OPEN
            and snap["door"][w] >= E.RELEASE_DEG
            and snap["s"][w] >= sc
        )
        if true_clear and clear_at[w] < 0 and not info["failed"][w]:
            clear_at[w] = k
        why = None if fire[w] else o.finished(snap["q"][w], float(snap["closure"][w]), k * RT.POLICY_DT)
        if why:
            fire[w] = (k, why)
        rec[w].append(
            (
                snap["s"][w],
                sc,
                snap["door"][w],
                o.door_deg(),
                (np.clip(a[w, 6], -1, 1) + 1) / 2,
                snap["f"][w],
                snap["t"][w],
                snap["dp"][w],
                snap["hp"][w],
                snap["ap"][w],
                snap["cp"][w],
                snap["closure"][w],
                info["failed"][w],
            )
        )
        if done[w] or trunc[w]:
            alive[w], died[w] = False, k
    if not alive.any() or all(clear_at[w] >= 0 and k >= clear_at[w] + WINDOW for w in np.flatnonzero(alive)):
        break


def first(mask: np.ndarray) -> int:
    return int(np.argmax(mask)) if mask.any() else 10**6


def after_clear(full: np.ndarray) -> dict:
    """The policy left running past the true clear: the steps from the clear to its turn-round points."""
    m = full[:, 0] - full[:, 1]
    return {
        "t_peak": int(np.argmax(m)),
        "t_reenter": first(m < 0),
        "t_press": first(full[:, 7] > 2.0),
        "t_grip": first(full[:, 4] > 0.5),
    }


rows = []
for w in range(n):
    c, f = clear_at[w], fire[w]
    if c < 0:
        continue
    r = np.array(rec[w], dtype=float)  # index k-1
    end = min(c + WINDOW, f[0] if f and f[0] >= c else 10**9, len(r))
    seg = r[c - 1 : end]  # the stretch from the true clear to the fire (or the window)
    dead = died[w] > 0 and died[w] < c + WINDOW and not f
    rows.append(
        dict(
            w=w,
            c=int(c),
            f=None if f is None else int(f[0]),
            why=None if f is None else f[1],
            early_gap=None if not f or f[0] >= c else float(r[f[0] - 1][1] - r[f[0] - 1][0]),
            early_ddoor=None if not f or f[0] >= c else float(r[f[0] - 1][3] - r[f[0] - 1][2]),
            margin0=float(seg[0, 0] - seg[0, 1]),
            margin_min=float(np.min(seg[:, 0] - seg[:, 1])),
            margin_end=float(seg[-1, 0] - seg[-1, 1]),
            margin_max=float(np.max(seg[:, 0] - seg[:, 1])),
            g_mean=float(seg[:, 4].mean()),
            closure_max=float(seg[:, 11].max()),
            f_max=float(seg[:, 5].max()),
            t_max=float(seg[:, 6].max()),
            door_n=float(seg[:, 7].max()),
            hand_n=float(seg[:, 8].max()),
            arm_n=float(seg[:, 9].max()),
            case_n=float(seg[:, 10].max()),
            failed=bool(seg[:, 12].any()),
            dead=bool(dead),
            ddoor_end=float(seg[-1, 3] - seg[-1, 2]),
            **after_clear(r[c - 1 : c - 1 + WINDOW + 1]),
        )
    )
import json
import os

if os.environ.get("AFTER_CLEAR_JSON"):
    json.dump(rows, open(os.environ["AFTER_CLEAR_JSON"], "w"))


def q(x, p):
    return float(np.percentile(x, p)) if len(x) else float("nan")


tot = len(rows)
late = [r["f"] - r["c"] for r in rows if r["f"] is not None and r["f"] >= r["c"]]
early = [r for r in rows if r["f"] is not None and r["f"] < r["c"]]
never = [r for r in rows if r["f"] is None and not r["dead"]]
gone = [r for r in rows if r["f"] is None and r["dead"]]
print(f"seed {seed}, {n} worlds, RELEASE_CLEAR(runtime) {RT.RELEASE_CLEAR}: {tot} episodes cleared in the sim")
print(
    f"  fired at or after the true clear: {len(late)}  steps after: median {q(late, 50):.0f} p90 {q(late, 90):.0f} max {max(late) if late else 0}"
)
print(f"  fired before it: {len(early)}   never fired in 15 s: {len(never)}   episode failed first: {len(gone)}")
print("  reasons:", {w: sum(r["why"] == w for r in rows) for w in ("released", "release_late", "timeout")})
if early:
    print(
        f"  early fires: true gap short of the clear line {1000 * q([r['early_gap'] for r in early], 50):.1f} mm median, "
        f"max {1000 * max(r['early_gap'] for r in early):.1f}; door estimate less truth {q([r['early_ddoor'] for r in early], 50):.1f} deg median; "
        f"steps early median {q([r['c'] - r['f'] for r in early], 50):.0f} max {max(r['c'] - r['f'] for r in early)}"
    )
full = [r for r in rows if r["t_peak"] < 10**6]
for key, what in (
    ("t_peak", "the hand's furthest out"),
    ("t_reenter", "back inside the clear line"),
    ("t_grip", "gripper command over 0.5"),
    ("t_press", "door pushed over 2 N"),
):
    v = np.array([r[key] for r in full])
    ok = v[v < 10**6]
    print(
        f"  policy left running, steps from the true clear to {what}: min {v.min()} p10 {q(v, 10):.0f} median {q(ok, 50):.0f}"
        f" (n {len(ok)} of {len(v)})"
    )
for name, grp in (
    ("fired after, to the fire", [r for r in rows if r["f"] is not None and r["f"] >= r["c"]]),
    ("fired early, the 15 s after the clear", early),
    ("never fired", never),
):
    if not grp:
        continue
    cols = {k: np.array([r[k] for r in grp]) for k in grp[0]}
    g = cols.__getitem__
    print(
        f"  stretch, {name} (n {len(grp)}): margin along the front normal at clear {1000 * np.median(g('margin0')):+.1f} mm, "
        f"end {1000 * np.median(g('margin_end')):+.1f}, min {1000 * np.median(g('margin_min')):+.1f}, max {1000 * np.median(g('margin_max')):+.1f}; "
        f"comes back (min under -10 mm): {int((g('margin_min') < -0.01).sum())}; gripper command mean {g('g_mean').mean():.2f}, "
        f"closure max {g('closure_max').max():.2f}; peak F {np.median(g('f_max')):.1f}/{g('f_max').max():.1f} N, T {np.median(g('t_max')):.2f}/{g('t_max').max():.2f} Nm "
        f"(median/max); door push >2 N: {int((g('door_n') > 2).sum())} (max {g('door_n').max():.1f} N), hand >0.5 N: {int((g('hand_n') > 0.5).sum())}, "
        f"arm >0.5: {int((g('arm_n') > 0.5).sum())}, case >0.5: {int((g('case_n') > 0.5).sum())}; failed {int(g('failed').sum())}; door est less truth at end {np.median(g('ddoor_end')):+.1f} deg"
    )
