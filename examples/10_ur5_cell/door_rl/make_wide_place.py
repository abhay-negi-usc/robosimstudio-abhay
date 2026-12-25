# SPDX-License-Identifier: Apache-2.0
"""The printer placements the arm can open the door at: ``door_env_free``'s ``wide_place`` draws from them.

The wide range is the printer's origin up to :data:`DISC_M` from its nominal place in ``base`` x and y, its yaw up to
:data:`YAW_DEG` from the nominal yaw, and the printer raised up to :data:`UP_M` off the table (on something under it), wherever
the arm reaches. Reach is decided on the opener's own way of opening:

1. ``--phase paths`` (the simulator): a checkpoint opens the door at the nominal placement from its fresh start, mean
   actions, and each episode that releases without a failure keeps its arm's joints from the step the TCP first comes
   within :data:`NEAR_M` of the handle to the release (one or more checkpoints: more ways of opening). Writes
   ``runs/wide_place/paths.npz``.
2. ``--phase grid`` (no simulator): every placement on a grid over the disc, the yaw range and the height moves those paths with the
   printer -- each TCP pose rigidly, as the printer moves, and turned about the vertical through the TCP by each of
   :data:`TURNS_DEG` -- and follows them by IK from the nominal joints, the placement grown to its own in
   :data:`HOMOTOPY` steps. A placement is reachable when one path and turn holds at every step: the IK within 2 mm and
   1 degree, the real cell's joint limits (:data:`JOINT_MIN_DEG`, :data:`JOINT_MAX_DEG`), no joint jumping more than
   :data:`Q_JUMP` between steps (a branch change), the TCP outside :data:`door_env_free.RING_RADIUS`'s inner radius (the policy's target
   annulus), every DH frame origin :data:`TABLE_M` over the table, no two arm capsules touching, and the runtime's
   clearance guard (``door_policy_runtime.watchdog_clearance``: the flange, the D415, the wrist, the forearm and the
   elbow off the case, the AMS and the glass at the step's door angle) at :data:`GUARD_M` or more. The real cell's start
   (``door_find_printer.HOME_Q``, printer_view, where the run finds the printer and stays until the policy's first step)
   must also be clear of the printer (``door_env_free``'s start checks). Each placement's least annulus outer radius that
   some path and turn needs is kept as ``ring_need``. Writes ``place_wide_z.npz`` (``place_wide.npz``, the range without
   height that ``ppo_door_wide_v1`` trained on, is kept for it).

    uv run python examples/10_ur5_cell/door_rl/make_wide_place.py --phase paths --ckpt CKPT [CKPT ...]
    uv run python examples/10_ur5_cell/door_rl/make_wide_place.py --phase grid
"""

from __future__ import annotations

import argparse
import inspect
import math
import multiprocessing
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]

DISC_M = 0.30
YAW_DEG = 30.0
STEP_M = 0.02
"""The grid's spacing in x and y [m]."""
STEP_DEG = 2.5
"""The grid's spacing in yaw [deg]."""
UP_M = 0.05
STEP_UP_M = 0.0125
"""How far the printer may be raised off the table [m], and the grid's spacing in it."""
NEAR_M = 0.08
"""A path starts where the TCP first comes this close to the handle [m]."""
TURNS_DEG = (-30.0, -15.0, 0.0, 15.0, 30.0)
"""The turns of the hand about the vertical through the TCP tried on each path [deg]."""
JOINT_MIN_DEG = (-90.0, -160.0, -151.4, -360.0, -360.0, -360.0)
JOINT_MAX_DEG = (90.0, -23.0, -20.0, 360.0, 360.0, 360.0)
"""The real cell's joint limits for the door policies (ur5-VLA ``configs/door.yaml``, 2026-12-16)."""
Q_JUMP = 0.5
"""The most any joint may move between two path steps [rad] (0.2 s apart; the policy moves under 1 rad/s)."""
TABLE_M = 0.02
GUARD_M = 0.02
"""The clearance guard's stop distance [m] (``door_policy_runtime.watchdog_clearance``: 'stop when it falls under about 0.02')."""
HOMOTOPY = 10
STRIDE = 2
"""Path steps used: every this many policy steps (0.1 s each)."""
PATHS_FILE = HERE / "runs" / "wide_place" / "paths.npz"
OUT_FILE = HERE / "place_wide_z.npz"


def fleet_from_ckpt(ck: dict, worlds: int, seed: int, **over):
    """The training worlds of a checkpoint: its saved flags that ``FreeDoorFleet`` takes, then ``over``."""
    import door_env_free as F

    a = dict(ck["settings"]["args"])
    a["table_clear"] = float(ck.get("table_clear", a.get("table_clear", 0.0)))
    a["confirm_deg"] = None if a.get("confirm_deg", -1.0) < 0 else a["confirm_deg"]
    if "press_pay_n" in a:
        a["press_pay_n"] = tuple(a["press_pay_n"])
    params = inspect.signature(F.FreeDoorFleet).parameters
    kw = {k: a[k] for k in params if k in a and k not in ("num_worlds", "seed")}
    kw["place_obs"] = not a.get("no_place_obs", False)
    kw["demo"] = a.get("demo") or None
    kw["ring_radius"] = tuple(ck["settings"].get("RING_RADIUS", F.RING_RADIUS))
    kw |= over
    env = F.FreeDoorFleet(num_worlds=worlds, seed=seed, **kw)
    env.act_blend = env.kick_blend = env.sing_blend = env.reward_blend = 1.0
    env.sing_scale = float(ck.get("sing_scale", 1.0))
    return env


def record_paths(ckpt: str, worlds: int, seed: int) -> tuple[list[np.ndarray], int]:
    """One checkpoint's paths at the nominal placement: each released episode's ``[T, 7]`` (the arm's joints, the door's
    angle) from the step the TCP first comes within :data:`NEAR_M` of the handle; and how many episodes released."""
    import door_env_free as F
    import torch
    from train_door import ActorCritic

    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    env = fleet_from_ckpt(
        ck,
        worlds,
        seed,
        demo_start_share=0.0,
        scatter_share=0.0,
        release_start_share=0.0,
        ring_scale=0.0,
        start_spread=0.0,
        place_scale=0.0,
    )
    ac = ActorCritic(env.OBS_DIM, ck["model"]["critic.0.weight"].shape[1], env.ACT_DIM).cuda()
    ac.load_state_dict(ck["model"])
    ac.eval()
    obs, _ = env.reset()
    hist = [[] for _ in range(env.n)]
    kept, done = [], np.zeros(env.n, dtype=bool)
    for _ in range(2000):
        with torch.no_grad():
            a = ac.actor(ac.obs_norm(torch.as_tensor(obs, device="cuda", dtype=torch.float32))).clamp(-1, 1)
        q_before = env.joint_q[:, env.arm].copy()
        door_before = env.door_deg.copy()
        obs, _, _, d, tr, info = env.step(a.cpu().numpy())
        ended = d | tr
        for w in range(env.n):
            if done[w]:
                continue
            hist[w].append(np.r_[q_before[w], door_before[w]])
            if ended[w]:
                done[w] = True
                if info["released"][w] and not info["failed"][w]:
                    kept.append(np.array(hist[w]))
        if done.all():
            break
    handle = np.asarray(env.handle_pos[0])
    rows = []
    for h in kept:
        near = np.flatnonzero(np.linalg.norm(F.tcp_pose(h[:, :6])[0] - handle, axis=1) < NEAR_M)
        if len(near):
            rows.append(h[near[0] :])
    print(f"{ckpt}: {len(kept)} of {env.n} episodes released without a failure", flush=True)
    return rows, len(kept)


def phase_paths(args) -> None:
    rows, names = [], []
    for ckpt in args.ckpt:
        r, _ = record_paths(ckpt, args.worlds, args.seed)
        rows += r
        names += [Path(ckpt).parent.name + "/" + Path(ckpt).stem] * len(r)
    PATHS_FILE.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        PATHS_FILE,
        q=np.concatenate([r[:, :6] for r in rows]),
        door_deg=np.concatenate([r[:, 6] for r in rows]),
        length=np.array([len(r) for r in rows]),
        ckpt=np.array(names),
    )
    print(f"{len(rows)} paths -> {PATHS_FILE}", flush=True)


def _rz(a: np.ndarray) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    R = np.zeros((*np.shape(a), 3, 3))
    R[..., 0, 0], R[..., 0, 1], R[..., 1, 0], R[..., 1, 1], R[..., 2, 2] = c, -s, s, c, 1.0
    return R


class Placements:
    """``k`` printer placements, offsets from the nominal in ``base`` (``dx``, ``dy`` [m], ``dyaw`` [rad], ``dz`` [m])."""

    def __init__(self, d: np.ndarray) -> None:
        import printer_door

        self.d = np.asarray(d, dtype=np.float64)
        self.o0, self.yaw0 = printer_door.placement()

    def move(self, p: np.ndarray, R: np.ndarray, s: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
        """TCP poses ``p [k, 3]``, ``R [k, 3, 3]`` held against the nominal printer, moved with ``s`` of each placement."""
        Rz = _rz(self.d[:, 2] * s)
        return (
            self.o0 + self.d[:, [0, 1, 3]] * s + np.einsum("kij,kj->ki", Rz, p - self.o0),
            Rz @ R,
        )


def _guard_clearance(q: np.ndarray, door_deg: np.ndarray, pl: Placements) -> np.ndarray:
    """``door_policy_runtime.watchdog_clearance`` for ``q [k, 6]`` against each placement at ``door_deg [k]``, vectorised."""
    import door_policy_runtime as R

    frames = R.fk_frames(q)
    cam = (frames[6] @ R.T_FLANGE_CAM)[:, :3, 3]
    pts = np.stack(
        [
            frames[6][:, :3, 3],
            cam,
            frames[4][:, :3, 3],
            (frames[2][:, :3, 3] + frames[3][:, :3, 3]) / 2,
            frames[2][:, :3, 3],
        ],
        1,
    )  # [k, 5, 3]
    yaw = pl.yaw0 + pl.d[:, 2]
    org = pl.o0 + pl.d[:, [0, 1, 3]]
    rel = pts - org[:, None]
    c, s = np.cos(yaw)[:, None], np.sin(yaw)[:, None]
    local = np.stack([c * rel[..., 0] + s * rel[..., 1], -s * rel[..., 0] + c * rel[..., 1], rel[..., 2]], -1)
    dep, wid, hgt = R.CASE
    _, s1 = R.box_near(local, (-dep, -wid / 2, 0.0), (0.0, wid / 2, hgt))
    _, s2 = R.box_near(
        local, (-(dep + R.AMS[0]) / 2, -R.AMS[1] / 2, hgt), (-(dep - R.AMS[0]) / 2, R.AMS[1] / 2, hgt + R.AMS[2])
    )
    hx, hy = R.HINGE
    th = np.radians(door_deg)[:, None]
    ct, st = np.cos(th), np.sin(th)
    rx, ry = local[..., 0] - hx, local[..., 1] - hy
    in_door = np.stack([hx + ct * rx - st * ry, hy + st * rx + ct * ry, local[..., 2]], -1)
    _, s3 = R.box_near(in_door, *R.GLASS_BOX)
    return np.minimum(np.minimum(s1, s2), s3).min(1)


def _arm_checks(q: np.ndarray) -> dict[str, np.ndarray]:
    """For ``q [k, 6]``: within the joint limits, the DH frame origins over the table, the arm's capsules apart, the TCP
    outside the policy's target annulus's inner radius."""
    import door_env_free as F
    import printer_door

    frames = F.fk_frames(q)
    origins = [f[:, :3, 3] for f in frames] + [F.tcp_pose(q)[0]]
    clear = np.ones(len(q), dtype=bool)
    for a in range(len(F.ARM_CAPSULES)):
        for b in range(a + F.SELF_PAIR_GAP, len(F.ARM_CAPSULES)):
            (i, j, ra), (m, n, rb) = F.ARM_CAPSULES[a], F.ARM_CAPSULES[b]
            clear &= F._seg_seg_dist(origins[i], origins[j], origins[m], origins[n]) >= ra + rb
    return {
        "limits": ((q >= np.radians(JOINT_MIN_DEG)) & (q <= np.radians(JOINT_MAX_DEG))).all(1),
        "table": np.stack(origins[2:], 1)[..., 2].min(1) >= printer_door.TABLE_Z_IN_BASE + TABLE_M,
        "self": clear,
        "annulus": np.linalg.norm(origins[-1][:, :2], axis=1) >= F.RING_RADIUS[0],
    }


FAILS = ("none", "ik", "limits", "table", "self", "annulus", "jump", "guard")
"""The first rule a placement's path broke, by code (``follow``'s ``why``)."""


def follow(
    path_q: np.ndarray, path_door: np.ndarray, turn: float, pl: Placements
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Follow one path (``path_q [T, 6]`` at the nominal printer) turned by ``turn`` [rad] at every placement; returns
    whether it held at every step ``[k]``, the first rule it broke (an index into :data:`FAILS`, 0 for none) ``[k]``, and the
    TCP's farthest distance from the base's axis on it ``[k]`` (the annulus's outer radius is judged from it)."""
    import door_env_free as F

    k = len(pl.d)
    p0, R0 = F.tcp_pose(path_q[::STRIDE])
    door = path_door[::STRIDE]
    T = len(p0)
    R0 = np.einsum("tij,tjk->tik", _rz(np.full(T, turn)), R0)  # the hand turned about the vertical through the TCP
    q = np.tile(path_q[0], (k, 1))
    # the first step: the nominal joints, grown to each placement
    for i in range(1, HOMOTOPY + 1):
        pg, Rg = pl.move(np.tile(p0[0], (k, 1)), np.tile(R0[0], (k, 1, 1)), i / HOMOTOPY)
        q = F.ik_pose(q, pg, Rg, iters=6)
    ok = np.ones(k, dtype=bool)
    why = np.zeros(k, dtype=np.int8)
    r_max = np.zeros(k)
    q_prev = q
    for t in range(T):
        pg, Rg = pl.move(np.tile(p0[t], (k, 1)), np.tile(R0[t], (k, 1, 1)))
        q = F.ik_pose(q_prev, pg, Rg, iters=6 if t else 10)
        p, R = F.tcp_pose(q)
        checks = {
            "ik": (np.linalg.norm(p - pg, axis=1) < 0.002)
            & (np.linalg.norm(F._rotvec(Rg @ np.transpose(R, (0, 2, 1))), axis=1) < math.radians(1.0)),
            **_arm_checks(q),
            "jump": np.abs(q - q_prev).max(1) <= Q_JUMP if t else np.ones(k, dtype=bool),
            "guard": _guard_clearance(q, np.full(k, door[t]), pl) >= GUARD_M,
        }
        for name, good in checks.items():
            why[(why == 0) & ~good] = FAILS.index(name)
            ok &= good
        r_max = np.maximum(r_max, np.linalg.norm(p[:, :2], axis=1))
        q_prev = q
    return ok, why, r_max


def start_ok(pl: Placements) -> np.ndarray:
    """Whether the real cell's start (``door_find_printer.HOME_Q``, printer_view: the arm does not move before the policy's
    first step) is clear of each placement's printer (``FreeDoorFleet``'s start checks: the table, the case and AMS, the
    arm's own capsules)."""
    import door_env_free as F
    from door_find_printer import HOME_Q

    q = np.tile(HOME_Q, (len(pl.d), 1))
    probe = F.FreeDoorFleet.__new__(F.FreeDoorFleet)
    probe.place = pl.d
    bad = F.FreeDoorFleet._start_checks(probe, q, np.arange(len(pl.d)))
    return ~np.any(list(bad.values()), axis=0) & np.all(list(_arm_checks(q).values()), axis=0)


def phase_grid(args) -> None:
    import door_env_free as F

    ring_max = F.RING_RADIUS[1]  # the policy's TCP target is held inside it (door_policy_runtime.Chain too)
    z = np.load(PATHS_FILE)
    qs = np.split(z["q"], np.cumsum(z["length"])[:-1])
    ds = np.split(z["door_deg"], np.cumsum(z["length"])[:-1])
    names = z["ckpt"]  # each path's checkpoint
    pick = []  # an even share of each checkpoint's paths, spread over them (each one's are stored fastest first)
    for name in dict.fromkeys(names):
        own = np.flatnonzero(names == name)
        k = min(len(own), args.paths // len(set(names)))
        pick += list(own[np.unique(np.linspace(0, len(own) - 1, k).round().astype(int))])
    qs, ds = [qs[i] for i in pick], [ds[i] for i in pick]
    xy = np.arange(-DISC_M, DISC_M + 1e-9, STEP_M)
    yaw = np.radians(np.arange(-YAW_DEG, YAW_DEG + 1e-9, STEP_DEG))
    up = np.arange(0.0, UP_M + 1e-9, STEP_UP_M)
    X, Y, A, Z = np.meshgrid(xy, xy, yaw, up, indexing="ij")
    inside = np.hypot(X, Y) <= DISC_M + 1e-9
    d = np.stack([X[inside], Y[inside], A[inside], Z[inside]], 1)
    pl = Placements(d)
    need = np.full(len(d), np.inf)
    """Per placement, the least annulus outer radius [m] some path and turn holds at every step within (inf: none holds)."""
    why_count = np.zeros((len(d), len(FAILS)), dtype=np.int32)
    tasks = [(pq, pd, math.radians(turn), d) for pq, pd in zip(qs, ds, strict=True) for turn in TURNS_DEG]
    with multiprocessing.Pool(args.jobs) as pool:
        for i, (ok, why, r_max) in enumerate(pool.imap(_follow_task, tasks)):
            need = np.where(ok, np.minimum(need, r_max), need)
            why_count[np.arange(len(d)), why] += 1
            if (i + 1) % len(TURNS_DEG) == 0:
                print(
                    f"path {(i + 1) // len(TURNS_DEG)}/{len(qs)}: reachable so far {np.mean(need <= ring_max):.3f} "
                    f"(any annulus {np.mean(np.isfinite(need)):.3f})",
                    flush=True,
                )
    reach = need <= ring_max
    start = start_ok(pl)
    out = np.zeros(X.shape, dtype=bool)
    out[inside] = reach & start
    np.savez(
        OUT_FILE,
        dx=xy,
        dy=xy,
        dyaw=yaw,
        dz=up,
        reach=out,
        inside=inside,
        path_reach=_scatter(inside, reach),
        ring_need=_fill(inside, need, np.inf),
        ring_max=ring_max,
        start_ok=_scatter(inside, start),
        fail_counts=why_count,
        fails=np.array(FAILS),
        ckpt=np.array(sorted(set(names[pick]))),
        paths=len(qs),
        turns_deg=np.array(TURNS_DEG),
        joint_min_deg=np.array(JOINT_MIN_DEG),
        joint_max_deg=np.array(JOINT_MAX_DEG),
        guard_m=GUARD_M,
    )
    print(
        f"reachable {out[inside].mean():.3f} of the disc x yaw x height ({inside.sum()} placements): paths {reach.mean():.3f}, "
        f"start {start.mean():.3f} -> {OUT_FILE.name}",
        flush=True,
    )


def _follow_task(task: tuple) -> tuple[np.ndarray, np.ndarray]:
    pq, pd, turn, d = task
    return follow(pq, pd, turn, Placements(d))


def _scatter(inside: np.ndarray, v: np.ndarray) -> np.ndarray:
    return _fill(inside, v, False)


def _fill(inside: np.ndarray, v: np.ndarray, rest) -> np.ndarray:
    out = np.full(inside.shape, rest, dtype=np.asarray(v).dtype)
    out[inside] = v
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=("paths", "grid"), required=True)
    ap.add_argument("--ckpt", nargs="+", help="paths: the openers whose own ways of opening decide reach")
    ap.add_argument("--worlds", type=int, default=128)
    ap.add_argument("--seed", type=int, default=50100)
    ap.add_argument("--paths", type=int, default=32, help="grid: how many of the recorded paths to try")
    ap.add_argument("--jobs", type=int, default=16, help="grid: processes")
    args = ap.parse_args()
    if args.phase == "paths":
        phase_paths(args)
    else:
        phase_grid(args)


if __name__ == "__main__":
    main()
