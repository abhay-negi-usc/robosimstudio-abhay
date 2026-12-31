# SPDX-License-Identifier: Apache-2.0
"""One recorded ur5-VLA episode as a twin-ready demo: its measured joints and gripper, moved into the twin's printer frame.

    uv run --no-sync python demo_from_episode.py EPISODE_DIR NAME [--worlds 16] [--no-replay] [--door0 DEG]

``EPISODE_DIR`` is one ``ep_NNN`` folder of a recorded run (``ticks.npz``, ``meta.json``); the files go to
``demos_1217/NAME.npz`` (``t``, ``q``, ``g`` at 50 Hz, the keys of ``demo_clean.npz``),
``demos_1217/NAME_states.npz`` (the twin's whole state every control step, the keys of ``demo_clean_states.npz``) and
``demos_1217/NAME_info.json`` (the printer fit and the replay's numbers).

* ``q`` and ``g`` are the measured arm and gripper, never ``q_ref``: the policies run rigid and the measured path is
  what the door felt. Leading and trailing idle time is cut to :data:`PAD_S`; nothing else is spliced.
* The printer pose is read off the data. While the hand holds the handle its TCP runs on an arc about the door's hinge
  (:func:`hold_arc`). The arcs of every episode of the run (one printer, never moved between them) are fitted together:
  one hinge centre, one radius per episode, and the turn from where the openers' arcs start (the door shut). Each
  episode's own fit and its residual under the pooled pose are printed.
* The path is moved rigidly from that pose to the twin's nominal one: the flange's pose turned about the base's z and
  shifted, the joints by damped least-squares IK from the turned joints (:func:`to_nominal`).
* The replay plays the path in the twin (:class:`DoorFleet`, the training's fingertip casings and foam, the nominal
  printer), reads the Axia80 twin's peak load, and compares it with the real one taken off the tool's weight.
  An open ends a success past 90 degrees; a close must end shut, started with the door at the angle it had.

What the env would need to train from these files (it reads ``ticks_ep008.npz`` through ``E.Demo.load()`` and
``demo_clean*.npz`` through ``FreeDoorFleet``): a path argument to ``Demo.load`` and the states file name.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import door_policy_runtime as R

OUT = HERE / "demos_1217"
CTRL_DT = 0.02
TCP_REAL = 0.2339
"""The real cell's TCP along the flange's z [m]; the twin's is ``R.TCP`` (0.215)."""
Q_TARE = np.radians([0.0, -90.0, -90.0, -90.0, 90.0, 0.0])
PAD_S = 0.5
"""Idle time kept before the first and after the last motion [s]."""
MOVE_RAD = 2e-3
H_LO, H_HI = 0.20, 0.40
"""The TCP heights [m, in base] that can be holding the handle (it is at 0.237)."""
R_HANDLE = math.hypot(R.HANDLE_LOCAL[0] - R.HINGE[0], R.HANDLE_LOCAL[1] - R.HINGE[1])
A_HANDLE = math.atan2(R.HANDLE_LOCAL[1] - R.HINGE[1], R.HANDLE_LOCAL[0] - R.HINGE[0])
"""The handle's distance from the hinge [m] and its direction from it in the printer frame, the door shut."""
SEED_POSE = (0.8996, -0.1380, math.radians(179.81))
"""The last touch-off of the printer (2026-12-16 20:12), only the arc fit's starting point."""
KEPT_POSE = (0.88690, -0.13803, -178.5138)
"""The printer pose the demos are placed at [m, m, deg]: the pooled fit made against the earlier hand-measured door (0.8879, -0.1335), moved 1 and 4.5 mm in the
printer's frame as it was for the 2026-12-16 CAD. Against the 2026-12-22 door, the pooled fit (``--fit``: 0.8766, -0.1327, -176.49) leaves open_a at 43 N and open_b not replaying, and
the fit moved so the new handle axis stands where the old fit put the old one (0.8784, -0.1351) pushes open_a and open_b at 46
and 49 N, where this pose opens all three at 11 to 12 N (the real Axia80 read 4.7 to 9 N as the door came off its magnet).
See ``door_rl/README``."""
SHUT_DEG = 0.75
STEPS = 20
HOLD_STEPS = 25
HOLD_REL, HOLD_F, HOLD_T, HOLD_PRESS, HOLD_DOOR = 0.25, 10.0, 0.5, 1.0, 2.0
SING_LO, SING_HI = 0.12, 0.25
FADE_NEAR, FADE_FAR = 0.50, 0.70
"""The TCP's distance from the hinge [m] within which the path is moved in full, and past which it is not moved."""


# ---------------------------------------------------------------- the episode


class Episode:
    """One recorded episode: its raw ticks, kind, and the TCP the real cell reads."""

    def __init__(self, folder: Path) -> None:
        self.folder = Path(folder)
        z = np.load(self.folder / "ticks.npz")
        self.t = z["t"] - z["t"][0]
        self.q, self.g, self.ft = z["q"], z["gripper"].astype(np.float64), z["ft"]
        meta = json.loads((self.folder / "meta.json").read_text())
        self.kind = "close" if "close" in meta["scenario"] else "open"
        self.label = meta["outcome"]["label"]
        self.tcp = tcp_at(self.q, TCP_REAL)

    def grid(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """``t, q, g`` at 50 Hz with the leading and trailing idle cut to :data:`PAD_S`."""
        moving = (np.abs(self.q - self.q[0]).max(1) > MOVE_RAD) | (np.abs(self.g - self.g[0]) > 0.02)
        k0 = int(np.argmax(moving))
        last = np.flatnonzero((np.abs(self.q - self.q[-1]).max(1) > MOVE_RAD) | (np.abs(self.g - self.g[-1]) > 0.02))
        k1 = int(last[-1]) + 1 if len(last) else len(self.t) - 1
        t0, t1 = max(self.t[k0] - PAD_S, 0.0), min(self.t[k1] + PAD_S, self.t[-1])
        t = np.arange(0.0, t1 - t0, CTRL_DT)
        q = np.stack([np.interp(t + t0, self.t, self.q[:, j]) for j in range(6)], 1)
        g = np.interp(t + t0, self.t, self.g)
        self.cut = (t0, t1)
        return t, q, g


def tcp_at(q: np.ndarray, reach: float) -> np.ndarray:
    F = R.fk_frames(q)[-1]
    return F[:, :3, 3] + F[:, :3, 2] * reach


# ---------------------------------------------------------------- the printer, from the hold's arc


def hold_arc(ep: Episode, seed_pose: R.PrinterPose) -> dict:
    """The stretch of the episode on the door's arc, and the circle (centre, radius) fitted to it.

    The TCP is near the hinge's circle at the handle's radius and at handle height while the hand pulls or pushes the
    door. Starting from ``seed_pose``'s hinge, a soft-L1 circle fit with the radius held near the handle's (an arc of
    under 100 degrees fits a free radius poorly) and the candidates re-picked from each fit.
    """
    p = ep.tcp
    c, r = seed_pose.to_base(np.array([*R.HINGE, 0.0]))[:2], R_HANDLE
    for it in range(8):
        d = np.hypot(*(p[:, :2] - c).T)
        on = (p[:, 2] > H_LO) & (p[:, 2] < H_HI) & (np.abs(d - r) < (0.06 if it < 3 else 0.025))
        P = p[on]

        def res(x, P=P):
            d = np.hypot(P[:, 0] - x[0], P[:, 1] - x[1]) - x[2]
            return np.concatenate([d / math.sqrt(len(d)) * 100.0, [(x[2] - R_HANDLE) * 30.0]])

        s = least_squares(res, [*c, r], loss="soft_l1", f_scale=1.0)
        c, r = s.x[:2], s.x[2]
    idx = np.flatnonzero(on)
    ang = np.arctan2(p[:, 1] - c[1], p[:, 0] - c[0])
    return {
        "idx": idx,
        "centre": c,
        "radius": r,
        "a_first": float(np.median(ang[idx[:60]])),
        "a_last": float(np.median(ang[idx[-60:]])),
    }


def pooled_pose(arcs: list[tuple[Episode, dict]]) -> tuple[R.PrinterPose, list[float]]:
    """One printer for the run: a shared hinge centre, a radius per episode, the turn from the openers' arc starts."""
    c0 = np.mean([a["centre"] for _, a in arcs], 0)
    parts = [ep.tcp[a["idx"], :2] for ep, a in arcs]

    def res(x):
        out = [np.hypot(P[:, 0] - x[0], P[:, 1] - x[1]) - x[2 + i] for i, P in enumerate(parts)]
        out = [o / math.sqrt(len(o)) * 100.0 for o in out]
        return np.concatenate([*out, (x[2:] - R_HANDLE) * 30.0])

    s = least_squares(res, [*c0, *[a["radius"] for _, a in arcs]], loss="soft_l1", f_scale=1.0)
    c, radii = s.x[:2], list(s.x[2:])
    firsts = [a["a_first"] for ep, a in arcs if ep.kind == "open"]
    yaw = float(np.angle(np.exp(1j * (np.angle(np.mean(np.exp(1j * np.array(firsts)))) - A_HANDLE))))
    cy, sy = math.cos(yaw), math.sin(yaw)
    hx, hy = R.HINGE
    origin = np.array([c[0] - (cy * hx - sy * hy), c[1] - (sy * hx + cy * hy), R.NOMINAL_ORIGIN[2]])
    return R.PrinterPose(origin, yaw), radii


def own_pose(a: dict, ep: Episode) -> tuple[float, float, float]:
    """One episode's own printer fit: its hinge centre, and (an open's arc starts shut) the turn; NaN for a close."""
    yaw = a["a_first"] - A_HANDLE if ep.kind == "open" else float("nan")
    cy, sy = math.cos(yaw), math.sin(yaw)
    hx, hy = R.HINGE
    return a["centre"][0] - (cy * hx - sy * hy), a["centre"][1] - (sy * hx + cy * hy), yaw


def arc_residual(ep: Episode, a: dict, pose: R.PrinterPose, radius: float | None = None) -> float:
    """The hold's rms distance [m] from the circle about the printer's hinge at ``pose``; ``radius`` None: the best radius."""
    hinge = pose.to_base(np.array([*R.HINGE, 0.0]))[:2]
    d = np.hypot(*(ep.tcp[a["idx"], :2] - hinge).T)
    d = d - (d.mean() if radius is None else radius)
    return float(np.sqrt(np.mean(d**2)))


# ---------------------------------------------------------------- into the nominal frame


def smooth(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def fade(q: np.ndarray, pose: R.PrinterPose) -> np.ndarray:
    """How much of the move to apply at joints ``q [N, 6]``: 1 with the TCP within :data:`FADE_NEAR` of the hinge, 0
    past :data:`FADE_FAR`, and 0 with the wrist's centre within :data:`SING_LO` of the base's axis (the start pose is
    on that shoulder singularity, where the IK cannot shift the hand), smoothly between."""
    p = tcp_at(q, R.TCP)
    hinge = pose.to_base(np.array([*R.HINGE, 0.0]))[:2]
    near = 1.0 - smooth((np.hypot(*(p[:, :2] - hinge).T) - FADE_NEAR) / (FADE_FAR - FADE_NEAR))
    wrist = R.fk_frames(q)[4][:, :3, 3]
    return near * smooth((np.hypot(wrist[:, 0], wrist[:, 1]) - SING_LO) / (SING_HI - SING_LO))


def to_nominal(q: np.ndarray, pose: R.PrinterPose) -> tuple[np.ndarray, np.ndarray, float, float]:
    """The path ``q [N, 6]`` as a printer at ``pose`` saw it, moved rigidly to the nominal printer near the printer.

    Returns the joints, the move's share at each sample (:func:`fade`), and the IK's worst position and rotation
    errors. The flange's frame moves; the UR's chain is symmetric about the base's z, so turning by ``delta`` is
    ``q[:, 0] + delta`` and the shift is the IK's to make, in small steps.
    """
    delta = float(np.angle(np.exp(1j * (R.NOMINAL_YAW - pose.yaw))))
    c, s = math.cos(delta), math.sin(delta)
    shift = R.NOMINAL_ORIGIN - np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]) @ pose.origin
    w = fade(q, pose)
    ca, sa = np.cos(w * delta), np.sin(w * delta)
    Rz = np.zeros((len(q), 3, 3))
    Rz[:, 0, 0], Rz[:, 0, 1], Rz[:, 1, 0], Rz[:, 1, 1], Rz[:, 2, 2] = ca, -sa, sa, ca, 1.0
    F = R.fk_frames(q)[-1]
    p_goal = (
        np.einsum("nij,nj->ni", Rz, F[:, :3, 3]) + w[:, None] * shift + np.einsum("nij,nj->ni", Rz, F[:, :3, 2]) * R.TCP
    )
    R_goal = Rz @ F[:, :3, :3]
    q_new = q.copy()
    q_new[:, 0] += w * delta
    p0, _ = R.tcp_pose(q_new)
    for a in np.linspace(0.0, 1.0, STEPS + 1)[1:]:  # the shift in small steps: a long one diverges near the arm's reach
        q_new = R.ik_pose(q_new, p0 + a * (p_goal - p0), R_goal, iters=4, damping=0.02)
    q_new = R.ik_pose(q_new, p_goal, R_goal, iters=6, damping=0.005)
    p, Rm = R.tcp_pose(q_new)
    err_p = float(np.linalg.norm(p - p_goal, axis=1).max())
    err_r = float(np.linalg.norm(R.rotvec(R_goal @ np.transpose(Rm, (0, 2, 1))), axis=1).max())
    return q_new, w, err_p, err_r


# ---------------------------------------------------------------- the real peak load


def real_peaks(ep: Episode, t_cut: tuple[float, float]) -> dict:
    """Peak ``|F_axis|`` and ``|tau_axis|`` of the tool-weight-compensated reading, over the whole episode and the cut."""
    tw = R.ToolWeight(Q_TARE)
    ft = np.array([tw.compensate(q, f) for q, f in zip(ep.q, ep.ft, strict=True)])
    inside = (ep.t >= t_cut[0]) & (ep.t <= t_cut[1])
    f = np.abs(ft[:, :3]).max(1)
    m = np.abs(ft[:, 3:]).max(1)
    return {
        "force_n": float(f[inside].max()),
        "torque_nm": float(m[inside].max()),
        "force_p99_n": float(np.percentile(f[inside], 99)),
        "torque_p99_nm": float(np.percentile(m[inside], 99)),
        "force_median_n": float(np.median(f[inside])),
    }


# ---------------------------------------------------------------- the replay in the twin


def replay(t, q, g, door0_deg: float, worlds: int, tail_s: float = 1.0) -> dict:
    """The path in ``worlds`` twins of the nominal printer: the door's angle, the peak loads, the states of world 0."""
    import door_env as E
    import printer_door as P

    from robosimstudio.core.streams import reading

    env = E.DoorFleet(
        num_worlds=worlds,
        reward="staged",
        tip_only=True,
        tip_casing=True,
        casing_foam=True,
        grip_comp=True,
        square_table=2.0,
        table_clear=2.0,
        seed=1,
    )
    n_tail = int(round(tail_s / CTRL_DT))
    qq = np.concatenate([q, np.repeat(q[-1:], n_tail, 0)])
    gg = np.concatenate([g, np.repeat(g[-1:], n_tail, 0)])
    rng = np.random.default_rng(0)
    jq = np.tile(env._start_row, worlds).astype(np.float32)
    for w in range(worlds):
        base = w * env.cpw
        jq[base + env.arm] = q[0] + (rng.normal(0.0, 0.002, 6) if w else 0.0)
        jq[base + env.door] = math.radians(door0_deg)
    env._write_state(jq.astype(np.float32), np.zeros(env.dpw * worlds, dtype=np.float32))
    for _ in range(25):
        env._write_arm_targets(np.repeat(q[:1], worlds, 0), np.repeat(g[:1], worlds))
        env.sim.step_teleop()
    handle = P.handle_centre()
    rows_q, rows_qd, door, dist = [], [], [], []
    f_pk, t_pk, arm_pk = np.zeros(worlds), np.zeros(worlds), np.zeros(worlds)
    f_step, t_step = [], []
    for k in range(len(qq)):
        env._f_max.zero_()
        env._t_max.zero_()
        env._arm_max.zero_()
        env._write_arm_targets(np.repeat(qq[k : k + 1], worlds, 0), np.repeat(gg[k : k + 1], worlds))
        env.sim.step_teleop()
        with reading():
            a = env.pipeline.state_0.joint_q.numpy().reshape(worlds, env.cpw).astype(np.float64)
            b = env.pipeline.state_0.joint_qd.numpy().reshape(worlds, env.dpw).astype(np.float64)
            fm, tm, am = env._f_max.numpy().copy(), env._t_max.numpy().copy(), env._arm_max.numpy().copy()
        f_pk, t_pk, arm_pk = np.maximum(f_pk, fm), np.maximum(t_pk, tm), np.maximum(arm_pk, am)
        f_step.append(fm)
        t_step.append(tm)
        rows_q.append(a[0])
        rows_qd.append(b[0])
        door.append(np.degrees(a[:, env.door]))
        dist.append(float(np.linalg.norm(E.tcp_pose(a[:1, env.arm])[0][0] - handle)))
    door = np.array(door)
    f_arr, t_arr = np.array(f_step), np.array(t_step)
    states = {
        "t": np.arange(len(qq)) * CTRL_DT,
        "joint_q": np.array(rows_q),
        "joint_qd": np.array(rows_qd),
        "door_deg": door[:, 0],
        "handle_dist": np.array(dist),
        "q_cmd": qq,
        "g_cmd": gg,
        "load_f": f_arr[:, 0],
        "load_t": t_arr[:, 0],
    }
    states["valid"] = hold_valid(env, states)
    return {
        "states": states,
        "door": door,
        "f_peak": f_pk,
        "t_peak": t_pk,
        "arm_peak": arm_pk,
        "f_step": f_arr,
        "t_step": t_arr,
    }


def hold_valid(env, states: dict, hold_steps: int = HOLD_STEPS) -> np.ndarray:
    """Which rows of ``states`` a part-way start may begin from: each loaded into a twin, its command applied and held for
    0.5 s (``make_casing_starts.py``'s hold). The rows are the casing worlds' own states, so the casing sits where it sat;
    what is checked is that the held state reads no more load than the replay did over the same half second, plus the
    margin the clean demo's part-way starts were given (:data:`HOLD_REL`, :data:`HOLD_F`, :data:`HOLD_T`), that the arm
    does not press on the printer, and that the door does not move more than it did, plus :data:`HOLD_DOOR` degrees."""
    n_rows, w = len(states["t"]), env.n
    valid = np.zeros(n_rows, dtype=bool)
    from robosimstudio.core.streams import reading

    own_f, own_t = states["load_f"], states["load_t"]
    for lo in range(0, n_rows, w):
        ks = np.minimum(np.arange(lo, lo + w), n_rows - 1)
        jq = states["joint_q"][ks].astype(np.float32).ravel()
        jqd = states["joint_qd"][ks].astype(np.float32).ravel()
        env._write_state(jq, jqd)
        fm, tm, am = np.zeros(w), np.zeros(w), np.zeros(w)
        for _ in range(hold_steps):
            env._f_max.zero_()
            env._t_max.zero_()
            env._arm_max.zero_()
            env._write_arm_targets(states["q_cmd"][ks], states["g_cmd"][ks])
            env.sim.step_teleop()
            with reading():
                fm = np.maximum(fm, env._f_max.numpy())
                tm = np.maximum(tm, env._t_max.numpy())
                am = np.maximum(am, env._arm_max.numpy())
                door = env.pipeline.state_0.joint_q.numpy().reshape(w, env.cpw)[:, env.door]
        ahead = np.minimum(ks[:, None] + 1 + np.arange(hold_steps), n_rows - 1)
        f_own, t_own = own_f[ahead].max(1), own_t[ahead].max(1)
        moved = np.abs(np.degrees(door) - states["door_deg"][ks])
        moved_own = np.abs(states["door_deg"][ahead[:, -1]] - states["door_deg"][ks])
        ok = (
            (fm <= HOLD_REL * f_own + f_own + HOLD_F)
            & (tm <= HOLD_REL * t_own + t_own + HOLD_T)
            & (am <= HOLD_PRESS)
            & (moved <= moved_own + HOLD_DOOR)
        )
        valid[lo : lo + w] = ok[: min(w, n_rows - lo)]
    return valid


def summarise(kind: str, rep: dict) -> dict:
    d = rep["door"]
    fin = d[-1]
    out = {
        "door_final_deg": [float(fin.min()), float(np.median(fin)), float(fin.max())],
        "door_max_deg": [float(d.max(0).min()), float(np.median(d.max(0))), float(d.max(0).max())],
        "door_min_deg": [float(d.min(0).min()), float(np.median(d.min(0))), float(d.min(0).max())],
        "force_peak_n": [float(rep["f_peak"].min()), float(np.median(rep["f_peak"])), float(rep["f_peak"].max())],
        "torque_peak_nm": [float(rep["t_peak"].min()), float(np.median(rep["t_peak"])), float(rep["t_peak"].max())],
        "arm_on_printer_peak_n": float(np.median(rep["arm_peak"])),
    }
    before = np.concatenate([np.full((1, d.shape[1]), 90.0), d[:-1]]) > 2.0  # the step began with the door off its stop
    keep = before if kind == "close" else np.ones_like(before)
    out["pre_shut_force_n"] = float(np.median(np.where(keep, rep["f_step"], 0.0).max(0)))
    out["pre_shut_torque_nm"] = float(np.median(np.where(keep, rep["t_step"], 0.0).max(0)))
    if kind == "open":
        out["success"] = float((d.max(0) >= 90.0).mean())
    else:
        out["success"] = float((fin <= SHUT_DEG).mean())
    return out


# ---------------------------------------------------------------- main


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("episode", type=Path)
    ap.add_argument("name")
    ap.add_argument("--worlds", type=int, default=16)
    ap.add_argument("--no-replay", action="store_true")
    ap.add_argument(
        "--door0", type=float, default=None, help="a close's starting door angle [deg]; default: read off the arcs"
    )
    ap.add_argument(
        "--pose", type=float, nargs=3, metavar=("X", "Y", "YAW_DEG"), help="use this printer pose, not KEPT_POSE"
    )
    ap.add_argument("--fit", action="store_true", help="use the pooled fit's printer pose, not KEPT_POSE")
    args = ap.parse_args()

    folders = sorted(args.episode.resolve().parent.glob("ep_*"))
    eps = {f.name: Episode(f) for f in folders}
    me = eps[args.episode.resolve().name]
    seed = R.PrinterPose.from_measured(SEED_POSE[0], SEED_POSE[1], SEED_POSE[2])
    arcs = {k: hold_arc(e, seed) for k, e in eps.items()}
    fit_pose, radii = pooled_pose([(eps[k], arcs[k]) for k in eps])
    pose = fit_pose
    if not args.fit:
        pose = R.PrinterPose.from_measured(KEPT_POSE[0], KEPT_POSE[1], math.radians(KEPT_POSE[2]))
    if args.pose:
        pose = R.PrinterPose.from_measured(args.pose[0], args.pose[1], math.radians(args.pose[2]))
    names = list(eps)
    mine = names.index(args.episode.resolve().name)
    a = arcs[me.folder.name]
    ox, oy, oyaw = own_pose(a, me)
    resid_fit = arc_residual(me, a, fit_pose, radii[mine])
    resid = arc_residual(me, a, pose)
    print(
        f"{me.folder.name} {me.kind} ({me.label}), {me.t[-1]:.1f} s recorded; hold {me.t[a['idx'][0]]:.1f} to {me.t[a['idx'][-1]]:.1f} s"
    )
    print(
        f"  own arc fit: hinge ({a['centre'][0]:.3f}, {a['centre'][1]:.3f}) r {a['radius']:.3f}; printer ({ox:.4f}, {oy:.4f}, {math.degrees(oyaw):.2f} deg)"
    )
    print(
        f"  pooled fit: ({fit_pose.origin[0]:.4f}, {fit_pose.origin[1]:.4f}) yaw {math.degrees(fit_pose.yaw):.2f} deg; radius {radii[mine]:.3f}, arc residual rms {resid_fit * 1000:.1f} mm\n"
        f"  placed at: ({pose.origin[0]:.4f}, {pose.origin[1]:.4f}) yaw {math.degrees(pose.yaw):.2f} deg; arc residual rms at its best radius {resid * 1000:.1f} mm"
    )

    t, q, g = me.grid()
    q_new, share, err_p, err_r = to_nominal(q, pose)
    print(
        f"  moved to nominal: IK worst {err_p * 1000:.3f} mm, {math.degrees(err_r):.3f} deg; joints moved up to {np.degrees(np.abs(q_new - q)).max(0).round(1)} deg; move in full from {t[share > 0.999][0]:.1f} to {t[share > 0.999][-1]:.1f} s"
    )
    OUT.mkdir(exist_ok=True)
    np.savez(OUT / f"{args.name}.npz", t=t, q=q_new, g=g)

    # the door's angle at the start of this episode: where the opener before it left it (the 90th percentile of the
    # door angle the hand held it at; the hand's retreat after the shut is not it), and, to compare, where this hold's
    # arc starts (the hand may pass the circle beyond the door, in the air, before it meets the handle)
    deg_first = pose.door_deg(me.tcp[a["idx"][0]])
    prev = arcs[names[mine - 1]] if mine else None
    prev_open = prev is not None and eps[names[mine - 1]].kind == "open"
    deg_prev = float("nan")
    if prev_open:
        deg_prev = float(np.percentile([pose.door_deg(eps[names[mine - 1]].tcp[k]) for k in prev["idx"]], 90))
    door0 = 0.0
    if me.kind == "close":
        door0 = args.door0 if args.door0 is not None else (deg_prev if prev_open else deg_first)
        print(
            f"  door at the start: {deg_first:.1f} deg from this hold's first sample, {deg_prev:.1f} deg where the opener before it left it; using {door0:.1f}"
        )
    real = real_peaks(me, me.cut)
    info = {
        "episode": f"{args.episode.resolve().parent.name}/{me.folder.name}",
        "kind": me.kind,
        "label": me.label,
        "recorded_s": float(me.t[-1]),
        "cut_s": [float(x) for x in me.cut],
        "demo_s": float(t[-1]),
        "own_fit": {
            "hinge_xy": [float(v) for v in a["centre"]],
            "radius": float(a["radius"]),
            "printer_xy": [ox, oy],
            "yaw_deg": math.degrees(oyaw),
        },
        "pooled_printer": {"x": float(pose.origin[0]), "y": float(pose.origin[1]), "yaw_deg": math.degrees(pose.yaw)},
        "pooled_fit": {
            "x": float(fit_pose.origin[0]),
            "y": float(fit_pose.origin[1]),
            "yaw_deg": math.degrees(fit_pose.yaw),
            "radius": float(radii[mine]),
        },
        "arc_residual_fit_rms_m": resid_fit,
        "arc_residual_rms_m": resid,
        "hold_s": [float(me.t[a["idx"][0]]), float(me.t[a["idx"][-1]])],
        "door0_deg": door0,
        "door_first_hold_deg": deg_first,
        "door_opener_end_deg": deg_prev,
        "ik_worst_m": err_p,
        "ik_worst_deg": math.degrees(err_r),
        "real_peaks": real,
    }
    print(
        f"  real peak (tool weight off): {real['force_n']:.1f} N, {real['torque_nm']:.2f} N m (p99 {real['force_p99_n']:.1f} N, {real['torque_p99_nm']:.2f} N m)"
    )
    if not args.no_replay:
        rep = replay(t, q_new, g, door0, args.worlds)
        np.savez(OUT / f"{args.name}_states.npz", **rep["states"])
        info["replay"] = summarise(me.kind, rep)
        r = info["replay"]
        print(
            f"  twin ({args.worlds} worlds): door start {door0:.1f}, max {r['door_max_deg']} min {r['door_min_deg']} final {r['door_final_deg']} deg; success {r['success']:.2f}"
        )
        print(
            f"  twin peak {r['force_peak_n'][1]:.0f} N (range {r['force_peak_n'][0]:.0f}-{r['force_peak_n'][2]:.0f}), {r['torque_peak_nm'][1]:.2f} N m; before the door meets its stop {r['pre_shut_force_n']:.1f} N, {r['pre_shut_torque_nm']:.2f} N m; arm on printer {r['arm_on_printer_peak_n']:.1f} N"
        )
    (OUT / f"{args.name}_info.json").write_text(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
