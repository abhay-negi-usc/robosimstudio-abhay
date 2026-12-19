# SPDX-License-Identifier: Apache-2.0
"""Starts where the clean demo's way does not apply: the door ajar, the hand at it, the gripper open or shut.

Each candidate stands the door at 5 to 60 degrees and puts the TCP a few centimetres from it in one of
three places -- outside the free edge, behind the glass (against its inside face) or beside the edge --
turned as the clean demo's hand was at the door, plus a little. Behind the glass starts from the demo's own
grip during its drag (the fingertips 1 to 3 cm behind the glass, just past the edge, a finger either side
of it), moved 4 to 9 cm further behind -- the whole hand clear of the glass -- and up to 4 cm in along it,
at another angle of the door. The UR5's IK finds the joints
from the demo's own. A third of the starts are of each kind. ``--caged`` makes a fourth kind and adds it
to the file: the demo's drag grip as it is (a finger either side of the glass at its free edge), a little
off, at another angle of the door (10 to 70 degrees), the gripper open -- the edge caged between the fingers,
so a slip or a kick leaves it there.
Then the twin holds each for 0.5 s with the gripper's command applied, and keeps it only if nothing of the
robot presses on itself or the printer's case, the wrist reads under 15 N and 1.5 N m, the door stays put
within 2 degrees, and neither the TCP nor the flange is inside the case. The state after the hold is what
an episode starts from (``door_env_free.SCATTER_FILE``).

    uv run python examples/10_ur5_cell/door_rl/make_starts.py --count 3000
"""

from __future__ import annotations

import argparse
import math

import door_env as E
import door_env_free as F
import numpy as np
import printer_door
from door_env import CTRL_DT, _rotvec, tcp_pose
from door_env_free import _expmap, ik_pose

ap = argparse.ArgumentParser()
ap.add_argument("--count", type=int, default=3000)
ap.add_argument("--worlds", type=int, default=256)
ap.add_argument("--seed", type=int, default=7)
ap.add_argument("--caged", action="store_true", help="make --count caged-edge starts and add them to the file")
args = ap.parse_args()

env = F.FreeDoorFleet(num_worlds=args.worlds, seed=args.seed, demo_start_share=0.0, place_scale=0.0, aware=True)
env.reset()
rng = np.random.default_rng(args.seed)
n = env.n
everyone = np.arange(n)
gx, _, gh = printer_door.GLASS
GY1 = printer_door.GLASS_Y1
x_back, x_front = printer_door.GLASS_PROUD, printer_door.GLASS_PROUD + gx
contact_k = np.flatnonzero(env.clean_touched & (env.clean_door < 60.0))
drag_k = np.flatnonzero((env.clean_t > 33.0) & (env.clean_t < 42.0))
dep, wid, hgt = printer_door.CASE
_, yaw_p = printer_door.placement()


def rz(a: np.ndarray) -> np.ndarray:
    R = np.zeros((len(a), 3, 3))
    R[:, 0, 0], R[:, 0, 1], R[:, 1, 0], R[:, 1, 1], R[:, 2, 2] = np.cos(a), -np.sin(a), np.sin(a), np.cos(a), 1.0
    return R


def in_door(p: np.ndarray, th: np.ndarray) -> np.ndarray:
    """Points in ``base`` (nominal printer) to the door's frame (printer frame, door shut)."""
    origin, yaw = printer_door.placement()
    d = p - origin
    cy, sy = math.cos(yaw), math.sin(yaw)
    pl = np.stack([cy * d[:, 0] + sy * d[:, 1], -sy * d[:, 0] + cy * d[:, 1], d[:, 2]], 1)
    hx, hy = printer_door.HINGE
    rx, ry = pl[:, 0] - hx, pl[:, 1] - hy
    return np.stack([hx + np.cos(th) * rx - np.sin(th) * ry, hy + np.sin(th) * rx + np.cos(th) * ry, pl[:, 2]], 1)


quota = args.count if args.caged else args.count // 3
KINDS = (3,) if args.caged else (0, 1, 2)
kept = {"joint_q": [], "q_cmd": [], "g": [], "door_deg": [], "kind": []}
tries = 0


def per_kind() -> np.ndarray:
    return np.bincount(np.concatenate(kept["kind"]) if kept["kind"] else np.zeros(0, int), minlength=4)[list(KINDS)]


while per_kind().min() < quota and tries < 300:
    tries += 1
    need = np.maximum(quota - per_kind(), 0).astype(float)
    # 0 outside the free edge, 1 behind the glass, 2 beside the edge, 3 the edge caged in the open gripper
    kind = np.array(KINDS)[rng.choice(len(KINDS), n, p=need / need.sum())]
    th = np.where(kind == 3, rng.uniform(10.0, 70.0, n), rng.uniform(5.0, 60.0, n))
    z = rng.uniform(0.12, 0.32, n)
    x = np.select(
        [kind == 0, kind == 1],
        [x_front + rng.uniform(0.025, 0.06, n), x_back - rng.uniform(0.03, 0.06, n)],
        x_back + gx / 2 + rng.uniform(-0.02, 0.03, n),
    )
    y = np.select(
        [kind == 0, kind == 1],
        [GY1 - rng.uniform(0.0, 0.06, n), GY1 - rng.uniform(0.01, 0.06, n)],
        GY1 + rng.uniform(0.03, 0.07, n),
    )
    p_goal = env.door_to_base(np.stack([x, y, z], 1), np.radians(th), everyone)
    k = rng.choice(contact_k, n)
    seed_q = env.clean_cmd[k].astype(np.float64)
    _, R_demo = tcp_pose(seed_q)
    turn = -np.radians(th - env.clean_door[k]) * rng.uniform(0.5, 1.0, n)  # follow the door's turn
    Rz = np.zeros((n, 3, 3))
    Rz[:, 0, 0], Rz[:, 0, 1], Rz[:, 1, 0], Rz[:, 1, 1], Rz[:, 2, 2] = (
        np.cos(turn),
        -np.sin(turn),
        np.sin(turn),
        np.cos(turn),
        1.0,
    )
    R_goal = _expmap(rng.normal(0.0, math.radians(10.0), (n, 3))) @ Rz @ R_demo
    # Behind the glass: the demo's grip in its drag, moved behind and in, at this door angle.
    b = np.flatnonzero(kind == 1)
    if len(b):
        kd = rng.choice(drag_k, len(b))
        qd = env.clean_cmd[kd].astype(np.float64)
        pd, Rd = tcp_pose(qd)
        th_d = np.radians(env.clean_door[kd])
        rel = in_door(pd, th_d) + np.stack(
            [-rng.uniform(0.04, 0.09, len(b)), -rng.uniform(0.0, 0.04, len(b)), rng.normal(0.0, 0.02, len(b))], 1
        )
        p_goal[b] = env.door_to_base(rel, np.radians(th[b]), b)
        R_rel = np.transpose(rz(yaw_p - th_d), (0, 2, 1)) @ Rd
        R_goal[b] = _expmap(rng.normal(0.0, math.radians(8.0), (len(b), 3))) @ rz(yaw_p - np.radians(th[b])) @ R_rel
        seed_q[b] = qd
    q = ik_pose(seed_q, p_goal, R_goal, iters=40)
    p2, R2 = tcp_pose(q)
    err_p = np.linalg.norm(p2 - p_goal, axis=1)
    err_r = np.linalg.norm(_rotvec(R_goal @ np.transpose(R2, (0, 2, 1))), axis=1)
    reach = (err_p < 0.005) & (err_r < math.radians(3.0)) & (np.abs(q - seed_q).max(1) < 1.5)
    reach &= np.isfinite(q).all(1)
    q = np.where(reach[:, None], q, seed_q)  # an IK that failed (or went NaN) must not reach the sim
    # Caged: the demo's drag grip as it is, a little off, at this door angle, the gripper open.
    c = np.flatnonzero(kind == 3)
    if len(c):
        kd = rng.choice(drag_k, len(c))
        qd = env.clean_cmd[kd].astype(np.float64)
        pd, Rd = tcp_pose(qd)
        th_d = np.radians(env.clean_door[kd])
        rel = in_door(pd, th_d) + np.stack(
            [rng.normal(0.0, 0.003, len(c)), -rng.uniform(0.0, 0.02, len(c)), rng.normal(0.0, 0.02, len(c))], 1
        )
        p_goal[c] = env.door_to_base(rel, np.radians(th[c]), c)
        R_rel = np.transpose(rz(yaw_p - th_d), (0, 2, 1)) @ Rd
        R_goal[c] = _expmap(rng.normal(0.0, math.radians(4.0), (len(c), 3))) @ rz(yaw_p - np.radians(th[c])) @ R_rel
        seed_q[c] = qd
        q[c] = ik_pose(qd, p_goal[c], R_goal[c], iters=40)
        p2, R2 = tcp_pose(q)
        err_p = np.linalg.norm(p2 - p_goal, axis=1)
        err_r = np.linalg.norm(_rotvec(R_goal @ np.transpose(R2, (0, 2, 1))), axis=1)
        reach = (
            (err_p < 0.005) & (err_r < math.radians(3.0)) & (np.abs(q - seed_q).max(1) < 1.5) & np.isfinite(q).all(1)
        )
        q = np.where(reach[:, None], q, seed_q)
    g = np.where(kind == 3, 0.0, (rng.random(n) < 0.5).astype(float))
    # Hold each for 0.5 s.
    rows = np.tile(env.clean_q[0].astype(np.float64), (n, 1))
    rows[:, env.arm] = q
    rows[:, env.door] = np.radians(th)
    jq, jqd = rows.reshape(-1), np.zeros(n * env.dpw)
    env._write_state(jq, jqd)
    env._write_arm_targets(q, g)
    for buf in (env._f_max, env._t_max, env._arm_max, env._self_max):
        buf.zero_()
    for _ in range(int(0.5 / CTRL_DT)):
        env.sim.step_teleop()
    env._read()
    origin, c, s = env._printer_est()
    pts = np.stack([tcp_pose(q)[0], E.fk_frames(q)[6][:, :3, 3]], 1) - origin[:, None, :]
    local = np.stack(
        [
            c[:, None] * pts[..., 0] + s[:, None] * pts[..., 1],
            -s[:, None] * pts[..., 0] + c[:, None] * pts[..., 1],
            pts[..., 2],
        ],
        -1,
    )
    _, sd = env._box_near(local, (-dep, -wid / 2, 0.0), (0.0, wid / 2, hgt))
    fm, tm = env.u_period[:, 0] * E.F_LIMIT, env.u_period[:, 1] * E.TAU_LIMIT
    good = (
        reach
        & (env.arm_period < 1.0)
        & (env.self_period < 1.0)
        & (fm < 15.0)
        & (tm < 1.5)
        & (np.abs(env.door_deg - th) < 2.0)
        & (sd.min(1) > 0.01)
        & np.isfinite(env.joint_q).all(1)
    )
    w = np.flatnonzero(good)
    kept["joint_q"].append(env.joint_q[w].astype(np.float32))
    kept["q_cmd"].append(q[w].astype(np.float32))
    kept["g"].append(g[w].astype(np.float32))
    kept["door_deg"].append(env.door_deg[w].astype(np.float32))
    kept["kind"].append(kind[w])
    total = per_kind()
    behind = reach & (kind == 1)
    if behind.any():
        print(
            f"  behind: {behind.sum()} reached; arm/case {np.mean(env.arm_period[behind] >= 1):.2f} self "
            f"{np.mean(env.self_period[behind] >= 1):.2f} wrist {np.mean((fm[behind] >= 15) | (tm[behind] >= 1.5)):.2f} "
            f"door {np.mean(np.abs(env.door_deg - th)[behind] >= 2):.2f} inside {np.mean(sd.min(1)[behind] <= 0.01):.2f}; "
            f"case press median {np.median(env.case_period[behind]):.1f} N",
            flush=True,
        )
    blown = np.flatnonzero(~np.isfinite(env.joint_q).all(1))
    env.recover(blown)
    print(
        f"batch {tries}: reached {reach.mean():.2f}, kept {good.mean():.2f} ({total} so far); rejects: "
        f"arm/case {np.mean(reach & (env.arm_period >= 1.0)):.2f}, self {np.mean(reach & (env.self_period >= 1.0)):.2f}, "
        f"wrist {np.mean(reach & ((fm >= 15.0) | (tm >= 1.5))):.2f}, door moved {np.mean(reach & (np.abs(env.door_deg - th) >= 2.0)):.2f}, "
        f"inside {np.mean(reach & (sd.min(1) <= 0.01)):.2f}, blew up {len(blown)}",
        flush=True,
    )
allk = {k: np.concatenate(v) for k, v in kept.items()}
take = np.concatenate([np.flatnonzero(allk["kind"] == i)[:quota] for i in KINDS])
out = {k: v[take] for k, v in allk.items()}
if args.caged:  # added to the starts already made
    old = dict(np.load(F.SCATTER_FILE))
    if old["joint_q"].shape[1] != out["joint_q"].shape[1]:  # older starts lack the handle's coordinate
        old["joint_q"] = np.insert(old["joint_q"], env.handle_spin, 0.0, axis=1)
    old_n = int(np.sum(old["kind"] == 3))
    keep = old["kind"] != 3
    out = {k: np.concatenate([old[k][keep], out[k]]) for k in out}
    print(f"replaced {old_n} caged starts, kept {int(keep.sum())} others")
np.savez(F.SCATTER_FILE, **out)
print(
    f"{len(out['g'])} starts -> {F.SCATTER_FILE}; by kind {np.bincount(out['kind'], minlength=4)}; door "
    f"{np.percentile(out['door_deg'], [5, 50, 95]).round(1)} deg; gripper shut {out['g'].mean():.2f}"
)
