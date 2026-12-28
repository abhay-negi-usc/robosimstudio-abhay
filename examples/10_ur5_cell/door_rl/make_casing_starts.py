# SPDX-License-Identifier: Apache-2.0
"""Start states that fit the fingertip casings (``--tip-casing``): ``door_env_free``'s ``casing_starts``.

The part-way starts (``demo_clean_states.npz``, ``clean_demo.py``) and the scattered starts (``starts_scatter.npz``,
``make_starts.py``) were saved before the casing existed. It is 7 mm longer at the tip, 7.5 mm thicker on the outside
and 7 mm wider each side than the pads, so in the casing worlds many of those states start with it inside the glass,
the handle or the handle-side post, and the first control step throws the wrist past its hard stop.

Each stored state is loaded in the casing worlds at the nominal placement, its command applied, and held for 0.5 s as
``make_starts.py`` holds its starts (hinge, magnet and grip at their nominal values; the wrist reads contact alone).
It is kept as it is when the casing does not sink in -- the deepest penetration of a tool shape into anything in the
first control step is under :data:`PEN_SINK` -- and the hold's load passes:

* a scattered start, ``make_starts.py``'s limits: the wrist under 15 N and 1.5 N m on every axis, no press of the
  robot on itself or of the arm on the printer over 1 N, the door within 2 degrees, the TCP and flange 1 cm out of
  the case;
* a part-way start, its own load in the casing-free worlds held the same way, plus a margin (:data:`DEMO_REL` of it
  and :data:`DEMO_F`, :data:`DEMO_T`, :data:`DEMO_PRESS` more), and no new touch of the hand on the printer: the
  hand may be dragging the door legitimately.

Otherwise it is repaired: the hand is moved -- the state's arm joints and its command alike, by IK on the TCP, its
turn kept -- by the smallest offset that clears the interference: :data:`OFFSETS` along each of :data:`DIR_NAMES`. The
offsets that clear it (the deepest penetration under :data:`PEN_CLEAR` in the first control step) are held in order of
size, and the first whose hold passes is kept. What none clears is dropped. The state after the hold is
what is saved.

    uv run python examples/10_ur5_cell/door_rl/make_casing_starts.py

Writes ``starts_scatter_casing.npz`` (the kept and repaired starts, with ``src``, ``status`` and ``offset``) and
``demo_clean_states_casing.npz`` (every row of the clean demo, the checked ones replaced by their held state, with a
``valid`` mask the part-way starts are drawn from). Each phase runs in its own process (Newton's USD import can abort
at scene build, exit 134: the phase is run again) and caches its result in ``--work``, by default a folder named for
:func:`cache_key` (the stored states, the printer's and the casing's geometry), so a changed door is never served an old result.
"""

from __future__ import annotations

import argparse
import hashlib
import math
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
HOLD_STEPS = 25
"""The hold: 0.5 s of control steps, as ``make_starts.py``'s."""
PEN_SINK = 0.001
"""A start whose tool is deeper than this inside anything in its first control step needs repair [m]. (Held contact
sinks the casing 0.02 to 0.2 mm, at 5 to over 60 N.)"""
PEN_CLEAR = 0.0005
"""An offset clears the interference when the deepest tool penetration in the first control step is under this [m]."""
OFFSETS = np.array([1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0]) * 1e-3
"""The offsets tried along each direction [m]: the stored states sink the casing in up to 12.3 mm."""
SC_F, SC_T, SC_PRESS, SC_DOOR, SC_INSIDE = 15.0, 1.5, 1.0, 2.0, 0.01
"""Scattered starts (``make_starts.py``): wrist force [N] and torque [N m] axes, the arm's press on the printer and the
robot's on itself [N], the door's move [deg], the TCP and flange out of the case [m]."""
DEMO_REL, DEMO_F, DEMO_T, DEMO_PRESS, DEMO_DOOR = 0.25, 10.0, 0.5, 1.0, 2.0
"""Part-way starts, against the same state's hold in the casing-free worlds: the wrist's force and torque axes, the
gripper's press on the case and the hand's on the printer may be this share and this much more [N, N m, N, N], the
hand's only where it pressed already (over ``NONGRIP_TOUCH_N``: a new touch halves the episode); the arm's press on
the printer and the robot's on itself this much more [N]; the door's move this many degrees more."""
DIR_NAMES = ("normal", "normal_sum", "normal_end", "+x", "-x", "+y", "-y", "+z", "-z")
"""The directions an offset is tried along: the deepest tool contact's normal in the first control step, the
depth-weighted sum of its penetrating contacts' normals, the deepest contact's normal at the hold's end (the one
that carries a press that did not sink in), and the hand's own axes (TCP frame)."""


# ---------------------------------------------------------------- the worlds (a phase's process)


def build(casing: bool, worlds: int, seed: int):
    import door_env_free as F
    import printer_door
    import warp as wp

    from robosimstudio.core.schedule import Stage

    env = F.FreeDoorFleet(
        num_worlds=worlds,
        seed=seed,
        demo_start_share=0.0,
        place_scale=0.0,
        aware=True,
        tip_only=True,
        tip_casing=casing,
        grip_comp=True,
    )
    env.reset()
    every = np.arange(env.n)
    one = np.ones(env.n)
    env.set_dynamics(
        every,
        one * printer_door.DOOR_FRICTION,
        one * printer_door.DOOR_DAMPING,
        one * printer_door.MAGNET_FORCE,
        grip=one,
    )

    @wp.kernel
    def _k_min(
        nacon: wp.array(dtype=wp.int32),
        geom: wp.array(dtype=wp.vec2i),
        worldid: wp.array(dtype=wp.int32),
        dist: wp.array(dtype=wp.float32),
        is_tool: wp.array(dtype=wp.int32),
        mind: wp.array(dtype=wp.float32),
    ):
        i = wp.tid()
        if i >= nacon[0]:
            return
        g = geom[i]
        if is_tool[g[0]] != is_tool[g[1]]:
            wp.atomic_min(mind, worldid[i], dist[i])

    @wp.kernel
    def _k_dir(
        nacon: wp.array(dtype=wp.int32),
        geom: wp.array(dtype=wp.vec2i),
        worldid: wp.array(dtype=wp.int32),
        dist: wp.array(dtype=wp.float32),
        frame: wp.array(dtype=wp.mat33),
        is_tool: wp.array(dtype=wp.int32),
        mind: wp.array(dtype=wp.float32),
        deep_n: wp.array(dtype=wp.vec3),
        sum_n: wp.array(dtype=wp.vec3),
        pair: wp.array2d(dtype=wp.int32),
    ):
        # The way out for the tool: the contact normal points from geom 0 to geom 1.
        i = wp.tid()
        if i >= nacon[0]:
            return
        g = geom[i]
        if is_tool[g[0]] == is_tool[g[1]]:
            return
        w = worldid[i]
        fr = frame[i]
        n = wp.vec3(fr[0, 0], fr[0, 1], fr[0, 2])
        if is_tool[g[0]] == 1:
            n = -n
        if dist[i] == mind[w]:
            deep_n[w] = n
            pair[w, 0] = g[0]
            pair[w, 1] = g[1]
        if dist[i] < -0.0002:
            wp.atomic_add(sum_n, w, n * (-dist[i]))

    dev = env.device
    probe = {
        "mind": wp.zeros(env.n, dtype=wp.float32, device=dev),
        "deep": wp.zeros(env.n, dtype=wp.vec3, device=dev),
        "sum": wp.zeros(env.n, dtype=wp.vec3, device=dev),
        "pair": wp.zeros((env.n, 2), dtype=wp.int32, device=dev),
    }

    def stage(state, dt) -> None:
        del state, dt
        d = env.solver.mjw_data
        c = d.contact
        wp.launch(
            _k_min,
            dim=len(env._ids),
            device=dev,
            inputs=[d.nacon, c.geom, c.worldid, c.dist, env._is_tool, probe["mind"]],
        )
        wp.launch(
            _k_dir,
            dim=len(env._ids),
            device=dev,
            inputs=[
                d.nacon,
                c.geom,
                c.worldid,
                c.dist,
                c.frame,
                env._is_tool,
                probe["mind"],
                probe["deep"],
                probe["sum"],
                probe["pair"],
            ],
        )

    env.pipeline.schedule.add(Stage(name="casing-starts-probe", fn=stage, phase="post_solve"))
    env.pipeline.invalidate_graph()
    env._casing_probe = probe
    spw = env.worlds.shapes_per_world
    labels = [str(s).rsplit("/", 1)[-1] for s in list(env.model.shape_label)[:spw]]
    env._geom_label = [labels[s] if s >= 0 else "?" for s in env.solver.mjc_geom_to_newton_shape.numpy()[0]]
    return env


def hold(env, rows: np.ndarray, vel: np.ndarray, q_cmd: np.ndarray, g: np.ndarray, steps: int) -> dict:
    """Load ``rows [k, coords]`` (velocities ``vel``), command ``q_cmd [k, 6]`` and gripper ``g``, step ``steps``
    control steps, and read: the first step's deepest tool penetration, its way out and pair, the last step's, the
    hold's loads and the state after it. ``k`` is up to the worlds; the rest hold copies of the first."""
    import door_env as E

    k, n = len(rows), env.n
    pad = np.r_[np.arange(k), np.zeros(n - k, dtype=int)]
    rows, vel, q_cmd, g = rows[pad], vel[pad], q_cmd[pad], g[pad]
    env._write_state(rows.astype(np.float32).reshape(-1), vel.astype(np.float32).reshape(-1))
    env._write_arm_targets(q_cmd, g)
    for buf in (env._f_max, env._t_max, env._arm_max, env._self_max, env._case_max, env._hand_max, env._door_max):
        buf.zero_()
    p = env._casing_probe
    p["mind"].fill_(1.0)
    p["deep"].zero_()
    p["sum"].zero_()
    p["pair"].fill_(-1)
    env.sim.step_teleop()
    out = {
        "pen0": p["mind"].numpy().copy(),
        "n_deep": p["deep"].numpy().copy(),
        "n_sum": p["sum"].numpy().copy(),
        "pair": p["pair"].numpy().copy(),
    }
    for i in range(1, steps):
        if i == steps - 1:
            p["mind"].fill_(1.0)
            p["deep"].zero_()
        env.sim.step_teleop()
    out["pen_end"] = p["mind"].numpy().copy() if steps > 1 else out["pen0"]
    out["n_end"] = p["deep"].numpy().copy()
    env._read()
    out |= {
        "F": env.u_period[:, 0] * E.F_LIMIT,
        "T": env.u_period[:, 1] * E.TAU_LIMIT,
        "arm": env.arm_period.copy(),
        "self": env.self_period.copy(),
        "case": env.case_period.copy(),
        "hand": env.hand_period.copy(),
        "door": env.door_deg.copy(),
        "joint_q": env.joint_q.copy(),
        "joint_qd": env.joint_qd.copy(),
    }
    out["finite"] = np.isfinite(out["joint_q"]).all(1) & np.isfinite(env.wrench).all(1)
    env.recover(np.flatnonzero(~out["finite"]))
    return {key: v[:k] for key, v in out.items()}


def hold_all(env, rows, vel, q_cmd, g, steps: int, label: str) -> dict:
    res: dict[str, list] = {}
    t0 = time.time()
    for s in range(0, len(rows), env.n):
        sl = slice(s, s + env.n)
        for key, v in hold(env, rows[sl], vel[sl], q_cmd[sl], g[sl], steps).items():
            res.setdefault(key, []).append(v)
    print(f"  {label}: {len(rows)} states held {steps} steps in {time.time() - t0:.0f} s", flush=True)
    return {key: np.concatenate(v) for key, v in res.items()}


# ---------------------------------------------------------------- the stored states


def demo_range(t: np.ndarray) -> np.ndarray:
    """The clean demo's rows the part-way starts are drawn from (``door_env_free``'s ``_demo_range``)."""
    from door_env import CTRL_DT

    return np.arange(int(8.0 / CTRL_DT), len(t) - int(5.0 / CTRL_DT))


def load_states(env) -> dict:
    """Every stored start as the env loads it: rows, velocities, command, gripper, door; the demo's rows first."""
    import door_env_free as F

    clean = dict(np.load(HERE / "demo_clean_states.npz"))
    sc = dict(np.load(F.SCATTER_FILE))

    def fit(rows: np.ndarray, width: int, at: int | None) -> np.ndarray:
        return np.insert(rows, at, 0.0, axis=1) if at is not None and rows.shape[1] == width - 1 else rows

    cq = fit(clean["joint_q"], env.cpw, env.handle_spin).astype(np.float64)
    cqd = fit(clean["joint_qd"], env.dpw, env.handle_spin_dof).astype(np.float64)
    ks = demo_range(clean["t"])
    d_rows, d_vel = cq[ks].copy(), cqd[ks].copy()
    d_rows[:, env.door] = np.radians(clean["door_deg"][ks])
    d_vel[:, env.arm_dof] = 0.0  # as the env starts them
    s_rows = fit(sc["joint_q"], env.cpw, env.handle_spin).astype(np.float64)
    s_rows[:, env.door] = np.radians(sc["door_deg"])
    touched = np.maximum.accumulate(clean["handle_dist"] < 0.05)
    return {
        "rows": np.r_[d_rows, s_rows],
        "vel": np.r_[d_vel, np.zeros((len(s_rows), env.dpw))],
        "q_cmd": np.r_[clean["q_cmd"][ks], sc["q_cmd"]].astype(np.float64),
        "g": np.r_[clean["g_cmd"][ks], sc["g"]].astype(np.float64),
        "door0": np.r_[clean["door_deg"][ks], sc["door_deg"]].astype(np.float64),
        "is_demo": np.r_[np.ones(len(ks), bool), np.zeros(len(s_rows), bool)],
        "src": np.r_[ks, np.arange(len(s_rows))],
        "kind": np.r_[np.full(len(ks), -1), sc["kind"]],
        "touched": np.r_[touched[ks], np.zeros(len(s_rows), bool)],
    }


def inside_case(q: np.ndarray) -> np.ndarray:
    """The TCP's and flange's least signed distance to the nominal case box [m] (``make_starts.py``'s check)."""
    import door_env as E
    import door_env_free as F
    import printer_door

    origin, yaw = printer_door.placement()
    pts = np.stack([E.tcp_pose(q)[0], E.fk_frames(q)[6][:, :3, 3]], 1) - origin
    c, s = math.cos(yaw), math.sin(yaw)
    local = np.stack([c * pts[..., 0] + s * pts[..., 1], -s * pts[..., 0] + c * pts[..., 1], pts[..., 2]], -1)
    dep, wid, hgt = printer_door.CASE
    _, sd = F.FreeDoorFleet._box_near(local, (-dep, -wid / 2, 0.0), (0.0, wid / 2, hgt))
    return sd.min(1)


CHECKS = ("finite", "sinks", "sinks_end", "force", "torque", "arm", "self", "door", "case", "hand", "inside")


def failures(r: dict, S: dict, idx: np.ndarray, ref: dict, q_arm: np.ndarray) -> np.ndarray:
    """Which of :data:`CHECKS` held states ``r`` (of stored states ``idx``) fail ``[k, len(CHECKS)]``: none to keep."""
    import door_env as E

    demo = S["is_demo"][idx]
    j = np.where(demo, idx, 0)  # the reference rows are the demo's, first in the stored order
    moved = np.abs(r["door"] - S["door0"][idx])
    over = lambda a, b, extra: a > b * (1.0 + DEMO_REL) + extra  # noqa: E731
    new_touch = (r["hand"] > E.NONGRIP_TOUCH_N) & (ref["hand"][j] <= E.NONGRIP_TOUCH_N)
    by_kind = lambda d, s_: np.where(demo, d, s_)  # noqa: E731
    f = {
        "finite": ~r["finite"],
        "sinks": r["pen0"] <= -PEN_SINK,
        "sinks_end": r["pen_end"] <= -PEN_SINK,
        "force": by_kind(over(r["F"], ref["F"][j], DEMO_F), r["F"] >= SC_F),
        "torque": by_kind(over(r["T"], ref["T"][j], DEMO_T), r["T"] >= SC_T),
        "arm": by_kind(r["arm"] > ref["arm"][j] + DEMO_PRESS, r["arm"] >= SC_PRESS),
        "self": by_kind(r["self"] > ref["self"][j] + DEMO_PRESS, r["self"] >= SC_PRESS),
        "door": by_kind(moved > np.abs(ref["door"][j] - S["door0"][j]) + DEMO_DOOR, moved >= SC_DOOR),
        "case": demo & over(r["case"], ref["case"][j], DEMO_F),
        "hand": demo & (over(r["hand"], ref["hand"][j], DEMO_F) | new_touch),
        "inside": ~demo & (inside_case(q_arm) <= SC_INSIDE),
    }
    return np.stack([f[c] for c in CHECKS], 1)


# ---------------------------------------------------------------- the phases


def phase_ref(args) -> None:
    """The part-way starts held in the casing-free worlds: their own loads."""
    env = build(False, args.worlds, args.seed)
    S = load_states(env)
    d = np.flatnonzero(S["is_demo"])
    r = hold_all(env, S["rows"][d], S["vel"][d], S["q_cmd"][d], S["g"][d], HOLD_STEPS, "casing-free part-way")
    np.savez(args.work / "ref_demo.npz", **r)


def phase_casing(args) -> None:
    """Every stored state held in the casing worlds; the offsets for those that do not keep; the repairs."""
    from door_env import tcp_pose
    from door_env_free import _rotvec, ik_pose

    env = build(True, args.worlds, args.seed)
    S = load_states(env)
    N = len(S["rows"])
    ref = dict(np.load(args.work / "ref_demo.npz"))
    q0 = S["rows"][:, env.arm]
    if (args.work / "check0.npz").exists():
        r0 = dict(np.load(args.work / "check0.npz"))
    else:
        r0 = hold_all(env, S["rows"], S["vel"], S["q_cmd"], S["g"], HOLD_STEPS, "as stored")
        np.savez(args.work / "check0.npz", **r0)
    np.save(args.work / "geom_label.npy", np.array(env._geom_label))
    if args.check_only:
        return
    why = failures(r0, S, np.arange(N), ref, q0)
    keep0 = ~why.any(1)
    status = np.where(keep0, 0, 2)
    why_last = why.copy()  # the last hold's failed checks, for those that do not keep
    n_clear = np.zeros(N, dtype=int)
    final = {
        "joint_q": r0["joint_q"].copy(),
        "joint_qd": r0["joint_qd"].copy(),
        "door": r0["door"].copy(),
        "q_cmd": S["q_cmd"].copy(),
        "offset": np.zeros((N, 3)),
    }

    # Candidate offsets for the rest: each direction times each size, by IK on the TCP (its turn kept).
    bad = np.flatnonzero(~keep0)
    _, R = tcp_pose(q0[bad])
    nd, ns, ne = r0["n_deep"][bad], r0["n_sum"][bad], r0["n_end"][bad]
    unit = lambda v: v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)  # noqa: E731
    dirs = np.stack(
        [unit(nd), unit(ns), unit(ne), R[:, :, 0], -R[:, :, 0], R[:, :, 1], -R[:, :, 1], R[:, :, 2], -R[:, :, 2]], 1
    )
    has = np.stack(
        [np.linalg.norm(nd, axis=1) > 0.5, np.linalg.norm(ns, axis=1) > 1e-6, np.linalg.norm(ne, axis=1) > 0.5]
        + [np.ones(len(bad), bool)] * 6,
        1,
    )
    B, D, M = len(bad), dirs.shape[1], len(OFFSETS)
    item = np.repeat(bad, D * M)
    di = np.tile(np.repeat(np.arange(D), M), B)
    mi = np.tile(np.arange(M), B * D)
    off = dirs.reshape(B * D, 3).repeat(M, 0) * OFFSETS[mi][:, None]

    def moved(q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        p, Rq = tcp_pose(q)
        q2 = ik_pose(q, p + off, Rq, iters=10)
        p2, R2 = tcp_pose(q2)
        err_p = np.linalg.norm(p2 - p - off, axis=1)
        err_r = np.linalg.norm(_rotvec(Rq @ np.transpose(R2, (0, 2, 1))), axis=1)
        return q2, (err_p < 5e-4) & (err_r < math.radians(0.2)) & (np.abs(q2 - q).max(1) < 0.3) & np.isfinite(q2).all(1)

    qa, ok_a = moved(q0[item])
    qc, ok_c = moved(S["q_cmd"][item])
    cand = np.flatnonzero(has.reshape(-1).repeat(M) & ok_a & ok_c)
    print(f"  {B} states to repair, {len(cand)} candidate offsets (of {len(item)}) reached by IK", flush=True)
    if (args.work / "cand.npz").exists() and len(np.load(args.work / "cand.npz")["pen0"]) == len(cand):
        pen_c = np.load(args.work / "cand.npz")["pen0"]
    else:
        rows = S["rows"][item[cand]].copy()
        rows[:, env.arm] = qa[cand]
        pen_c = hold_all(env, rows, S["vel"][item[cand]], qc[cand], S["g"][item[cand]], 1, "offsets, first step")[
            "pen0"
        ]
        np.savez(args.work / "cand.npz", pen0=pen_c)
    # Per state, the offsets that clear, smallest first (at a size, in DIR_NAMES's order).
    order: dict[int, list[int]] = {}
    for c in np.argsort(mi[cand] + 1e-3 * di[cand], kind="stable"):
        if pen_c[c] > -PEN_CLEAR:
            order.setdefault(int(item[cand[c]]), []).append(int(c))
    for i, lst in order.items():
        n_clear[i] = len(lst)
    tries: dict[str, list] = {}
    for t in range(D * M):
        todo = [(i, lst[t]) for i, lst in order.items() if status[i] == 2 and t < len(lst)]
        if not todo:
            break
        ii = np.array([i for i, _ in todo])
        cc = cand[np.array([c for _, c in todo])]
        rows = S["rows"][ii].copy()
        rows[:, env.arm] = qa[cc]
        r = hold_all(env, rows, S["vel"][ii], qc[cc], S["g"][ii], HOLD_STEPS, f"repair round {t + 1}")
        w = failures(r, S, ii, ref, qa[cc])
        good = ~w.any(1)
        why_last[ii] = w
        for key in ("F", "T", "case", "hand", "pen0"):
            tries.setdefault(key, []).append(r[key])
        tries.setdefault("item", []).append(ii)
        tries.setdefault("size", []).append(np.linalg.norm(off[cc], axis=1))
        tries.setdefault("dir", []).append(di[cc])
        g_i, g_c = ii[good], cc[good]
        status[g_i] = 1
        for key, src in (("joint_q", r["joint_q"]), ("joint_qd", r["joint_qd"]), ("door", r["door"])):
            final[key][g_i] = src[good]
        final["q_cmd"][g_i], final["offset"][g_i] = qc[g_c], off[g_c]
        print(f"    round {t + 1}: {good.sum()} of {len(ii)} repaired", flush=True)
    chosen_dir = np.full(N, -1)
    rep = np.flatnonzero(status == 1)
    pos = np.searchsorted(bad, rep)
    chosen_dir[rep] = np.argmax(np.abs(np.einsum("kdi,ki->kd", dirs[pos], final["offset"][rep])), 1)
    np.savez(args.work / "tries.npz", **{k: np.concatenate(v) for k, v in tries.items()})
    np.savez(
        args.work / "result.npz",
        status=status,
        chosen_dir=chosen_dir,
        why0=why,
        why_last=why_last,
        n_clear=n_clear,
        spin=np.array([env.handle_spin, env.handle_spin_dof]),
        **final,
    )
    print(
        f"  kept {np.sum(status == 0)}, repaired {np.sum(status == 1)}, dropped {np.sum(status == 2)} of {N}",
        flush=True,
    )


def write_outputs(args) -> None:
    """The two start files, from the cached result."""
    import door_env_free as F

    res = dict(np.load(args.work / "result.npz"))
    clean = dict(np.load(HERE / "demo_clean_states.npz"))
    sc = dict(np.load(F.SCATTER_FILE))
    ks = demo_range(clean["t"])
    nd = len(ks)
    st = res["status"]
    spin_q, spin_d = (int(x) for x in res["spin"])
    # The demo: every row as it was (with the handle's coordinate), the checked rows that keep replaced by their hold.
    jq, jqd = clean["joint_q"], clean["joint_qd"]
    jq = (jq if jq.shape[1] == res["joint_q"].shape[1] else np.insert(jq, spin_q, 0.0, axis=1)).astype(np.float32)
    jqd = (jqd if jqd.shape[1] == res["joint_qd"].shape[1] else np.insert(jqd, spin_d, 0.0, axis=1)).astype(np.float32)
    door, q_cmd = clean["door_deg"].astype(np.float32).copy(), clean["q_cmd"].copy()
    T = len(clean["t"])
    valid, status, offset = np.zeros(T, bool), np.full(T, -1, np.int8), np.zeros((T, 3), np.float32)
    status[ks] = st[:nd]
    gi = np.flatnonzero(st[:nd] != 2)
    good = ks[gi]
    valid[good] = True
    jq[good], jqd[good] = res["joint_q"][gi], res["joint_qd"][gi]
    door[good], q_cmd[good], offset[good] = res["door"][gi], res["q_cmd"][gi], res["offset"][gi]
    np.savez(
        F.DEMO_CASING_FILE,
        t=clean["t"],
        joint_q=jq,
        joint_qd=jqd,
        door_deg=door,
        handle_dist=clean["handle_dist"],
        q_cmd=q_cmd,
        g_cmd=clean["g_cmd"],
        valid=valid,
        status=status,
        offset=offset,
    )
    # The scattered starts: those that keep, as held.
    s = np.flatnonzero(st[nd:] != 2)
    np.savez(
        F.SCATTER_CASING_FILE,
        joint_q=res["joint_q"][nd + s].astype(np.float32),
        q_cmd=res["q_cmd"][nd + s].astype(np.float32),
        g=sc["g"][s],
        door_deg=res["door"][nd + s].astype(np.float32),
        kind=sc["kind"][s],
        src=s,
        status=st[nd + s].astype(np.int8),
        offset=res["offset"][nd + s].astype(np.float32),
    )
    print(
        f"wrote {F.DEMO_CASING_FILE.name}: {valid.sum()} of {nd} part-way rows valid; {F.SCATTER_CASING_FILE.name}: "
        f"{len(s)} of {len(sc['g'])} scattered starts",
        flush=True,
    )


def report(args) -> None:
    res = dict(np.load(args.work / "result.npz"))
    chk = dict(np.load(args.work / "check0.npz"))
    clean = dict(np.load(HERE / "demo_clean_states.npz"))
    sc = dict(np.load(HERE / "starts_scatter.npz"))
    labels = np.load(args.work / "geom_label.npy")
    ks = demo_range(clean["t"])
    nd = len(ks)
    st = res["status"]
    touched = np.maximum.accumulate(clean["handle_dist"] < 0.05)[ks]
    door = np.r_[clean["door_deg"][ks], sc["door_deg"]]

    def demo_bin(i: int) -> str:
        d = door[i]
        if d < 3.0:
            return "hook (<3 deg)" if touched[i] else "approach"
        return "swing 3-30" if d < 30 else ("swing 30-60" if d < 60 else "swing 60-90")

    def sc_bin(i: int) -> str:
        d = door[i]
        return "5-20" if d < 20 else ("20-40" if d < 40 else ("40-55" if d < 55 else "55-70"))

    kinds = ("outside edge", "behind glass", "beside edge", "edge caged")
    rows = Counter()
    for i in range(len(st)):
        key = ("part-way", demo_bin(i)) if i < nd else (f"scattered: {kinds[int(sc['kind'][i - nd])]}", sc_bin(i))
        rows[(*key, int(st[i]))] += 1
    print("\n| start | door [deg] | states | kept | repaired | dropped | usable |\n|---|---|---|---|---|---|---|")
    groups = sorted({k[:2] for k in rows}, key=lambda k: (k[0] != "part-way", k[0], k[1]))
    for g in groups:
        n = [rows[(*g, s)] for s in (0, 1, 2)]
        tot = sum(n)
        print(f"| {g[0]} | {g[1]} | {tot} | {n[0]} | {n[1]} | {n[2]} | {100 * (n[0] + n[1]) / max(tot, 1):.0f}% |")
    for name, sel in (("part-way", np.arange(nd)), ("scattered", np.arange(nd, len(st)))):
        n = [int(np.sum(st[sel] == s)) for s in (0, 1, 2)]
        pen = -chk["pen0"][sel] * 1000
        deep = pen > PEN_SINK * 1000
        print(
            f"{name}: {len(sel)} states: kept {n[0]}, repaired {n[1]}, dropped {n[2]}; as stored, the casing deeper "
            f"than {PEN_SINK * 1000:.0f} mm in {deep.mean():.3f} (median of those {np.median(pen[deep]) if deep.any() else 0:.1f} mm, "
            f"max {pen.max():.1f}); not kept with no sinking in {np.mean(~deep & (st[sel] != 0)):.3f}"
        )
        rep = sel[st[sel] == 1]
        if len(rep):
            mag = np.linalg.norm(res["offset"][rep], axis=1) * 1000
            print(
                f"  repaired offsets: median {np.median(mag):.1f} mm, 90% {np.percentile(mag, 90):.1f}, "
                f"max {mag.max():.1f}; direction {Counter(DIR_NAMES[d] for d in res['chosen_dir'][rep]).most_common()}"
            )
        pairs = Counter("-".join(sorted([labels[chk["pair"][i, 0]], labels[chk["pair"][i, 1]]])) for i in sel[deep])
        print(f"  deepest pairs, as stored: {pairs.most_common(6)}")


def cache_key(args) -> str:
    """What the cached result depends on, hashed: the stored states it holds (their files' bytes), the printer's geometry and
    placement (``printer_door``'s constants), the casing's (``door_env``'s), and the worlds and seed."""
    import door_env as E
    import printer_door

    h = hashlib.sha256()
    for path in (HERE / "demo_clean_states.npz", HERE / "starts_scatter.npz"):
        h.update(path.name.encode() + path.read_bytes())
    geometry = {
        k: v
        for k, v in sorted(vars(printer_door).items())
        if k.isupper() and isinstance(v, (int, float, str, tuple, dict))
    }
    casing = {
        k: v for k, v in sorted(vars(E).items()) if k.startswith("CASING_") and isinstance(v, (int, float, str, tuple))
    }
    h.update(repr((geometry, casing, args.worlds, args.seed)).encode())
    return h.hexdigest()[:16]


def run_phase(name: str, args) -> None:
    cmd = [
        sys.executable,
        __file__,
        "--phase",
        name,
        "--work",
        str(args.work),
        "--worlds",
        str(args.worlds),
        "--seed",
        str(args.seed),
    ] + (["--check-only"] if args.check_only else [])
    for attempt in range(6):
        code = subprocess.run(cmd, cwd=HERE, check=False).returncode
        if code == 0:
            return
        print(f"phase {name}: exit {code} (attempt {attempt + 1})", flush=True)
        if code != 134 and code != -6:
            break
        time.sleep(5)
    raise SystemExit(f"phase {name} failed")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", default="all", choices=("all", "ref", "casing", "write", "report"))
    ap.add_argument(
        "--work",
        type=Path,
        default=None,
        help="the cache (default: runs/casing_starts/<cache_key>, a new one per geometry)",
    )
    ap.add_argument("--worlds", type=int, default=128)
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--check-only", action="store_true", help="casing phase: hold the states as stored and stop")
    args = ap.parse_args()
    sys.path.insert(0, str(HERE))
    if args.work is None:
        args.work = HERE / "runs" / "casing_starts" / cache_key(args)
    args.work.mkdir(parents=True, exist_ok=True)
    if args.phase == "ref":
        return phase_ref(args)
    if args.phase == "casing":
        return phase_casing(args)
    if args.phase == "write":
        return write_outputs(args)
    if args.phase == "report":
        return report(args)
    if not (args.work / "ref_demo.npz").exists():
        run_phase("ref", args)
    if not (args.work / "result.npz").exists():
        run_phase("casing", args)
    if args.check_only:
        return
    write_outputs(args)
    report(args)


if __name__ == "__main__":
    main()
