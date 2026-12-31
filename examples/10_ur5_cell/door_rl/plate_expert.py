# SPDX-License-Identifier: Apache-2.0
"""The scripted plate removal as the environment's actions: the warm start's demonstration.

:class:`x1e_plate.Routine` (the user's routine of 2026-12-17: roll and approach, turn, bite, pinch and lift the lip,
re-grip the plate whole, lift it off the magnet, centre it in the door's opening, pull it out) turned into the fleet's
action, as ``door_env_free.FreeDoorFleet.expert`` does for the door: each policy step the expert gives the TCP's and the
fingers' command at the end of the step, and the action is how far the fleet's target stands from it (a share of
``V_MAX`` and ``W_MAX`` per 0.1 s). The routine's own sensing carries over: it lifts until the sheet reports CARRIED
and trims the hand's sag out of the target until the pinch.

An episode starts at the opener's hand-over, which is nowhere near the routine's first pose, so the expert first moves the
arm there in joint space (:data:`MOVE_SPEEDS`), then plays the routine. It has no tilt (``Routine.peel_tilt`` and
``peel_tilt_deg`` are 0 in the default routine) and no hand jitter.
"""

from __future__ import annotations

import math

import door_env as E
import door_env_free as F
import numpy as np
import x1e_plate as XP
from door_env import CTRL_DT, DECIMATION, _rotvec, tcp_pose

MOVE_SPEEDS = (0.5, 0.15, math.radians(30.0))
"""The move to the routine's first pose, at most: the fastest joint [rad/s], the TCP's linear [m/s] and angular [rad/s]
speed along it (peaks of the smooth start-stop profile, which runs 1.5 times its mean)."""
MOVE_MIN_S = 1.5
"""The move takes at least this long [s]."""
TRIM_GAIN = 0.5
"""The share of the hand's sag the trim takes out of the target each policy step before the pinch (the routine takes it
each control step; a policy step is five)."""
TRIM_MAX = 0.01
"""The most the trim moves the target [m] along each axis."""
PULL_MARGIN = 0.01
"""The expert pulls this much past the routine's own distance [m], so a plate that lags a millimetre on the sheet still crosses the success line."""


def _smooth(u: np.ndarray) -> np.ndarray:
    """A start-stop profile on ``[0, 1]``: ``3u^2 - 2u^3``."""
    return u * u * (3.0 - 2.0 * u)


class PlateExpert:
    """Every world's scripted removal, one policy step per :meth:`action` call.

    Per world: ``c`` control steps since the reset, ``M`` of them the joint-space move; the routine's script after that
    (:func:`x1e_plate.routine_script`, ``K`` steps), then its stages (lift to separation, carry clear and across, pull,
    hold) driven by the sheet's mode as the routine's loop does.
    """

    def __init__(self, env, routine: XP.Routine = XP.DEFAULT_ROUTINE, flip: bool = False) -> None:
        self.env, self.r = env, routine
        n = env.n
        cmds, tips, gaps = env.cmds, env.tips, env.gaps
        order = np.argsort(gaps)
        self.tip_z = lambda g: np.interp(g, cmds, tips)
        gap_of = lambda g: float(np.interp(g, cmds, gaps))  # noqa: E731
        cmd_of_gap = lambda x: float(np.interp(x, gaps[order], cmds[order]))  # noqa: E731
        self.sc = sc = XP.routine_script(routine, XP.BED_TOP_Z, gap_of, cmd_of_gap, CTRL_DT)
        self.K = len(sc["grip"])
        half_turn = 180.0 if flip else 0.0
        self.R_script = XP.rolled_rotation(routine, sc["roll"] + half_turn)
        self.R_stage = XP.rolled_rotation(routine, [half_turn])[0]
        self.d = sc["dir"]
        self.bite_pt = sc["bite_pt"]
        self.t_trim_end = int(np.flatnonzero(sc["phase"] >= 4)[0])
        bite = np.flatnonzero(sc["phase"] == (8 if routine.regrip else 4))
        self.t_bite = int(bite[0])
        """The script's step [control steps] the last bite starts to close."""
        self.t_hold = int(bite[np.isclose(sc["grip"][bite], routine.grip_cmd)][0])
        """The script's step the last bite is squeezed shut and holds."""
        self.cap_h = routine.lift2_cap
        self.pull_dist = (-XP.x1e_cad.PLATE_TAB_REAR_X + routine.pull_clear) / abs(self.d[0]) + PULL_MARGIN
        z = lambda dt=float: np.zeros(n, dtype=dt)  # noqa: E731
        self.c, self.M, self.stage = z(int), z(int), z(int)
        self.lift_h, self.sep_lift, self.shift_y, self.pulled, self.timer = z(), z(), z(), z(), z()
        self.carry_y = z()
        self.q0, self.q1 = np.zeros((n, 6)), np.zeros((n, 6))
        self.g0 = z()
        self.offset = np.zeros((n, 3))
        self.y_shift = env.grip_y - routine.pinch_y
        """Per world, where its hand bites the lip's edge across the printer, from the routine's [m]."""
        self.script_steps = z(int)
        """Per world, the policy steps the move and the routine's script take: what a part-way start is drawn along."""

    # ------------------------------------------------------------ the move to the first pose
    def reset(self, worlds: np.ndarray) -> None:
        """Start ``worlds``' expert at their current joints (the fleet has just put the arm there)."""
        env, sc = self.env, self.sc
        self.c[worlds], self.stage[worlds] = 0, 0
        for a in (self.lift_h, self.sep_lift, self.shift_y, self.pulled, self.timer):
            a[worlds] = 0.0
        self.offset[worlds] = 0.0
        self.carry_y[worlds] = [XP.door_centre_y(float(d)) for d in env.door_deg[worlds]]
        q0 = env.q[worlds]
        self.q0[worlds] = q0
        self.g0[worlds] = env.drv[worlds]
        p_tip = np.broadcast_to(sc["tip"][0], (len(worlds), 3))
        p_base = env.printer_to_base(
            p_tip + np.stack([np.zeros(len(worlds)), self.y_shift[worlds], np.zeros(len(worlds))], 1)
        )
        R0 = np.broadcast_to(self.R_script[0], (len(worlds), 3, 3)).copy()
        tz = float(self.tip_z(sc["grip"][0]))
        q1, err = XP.solve_ik(p_base, R0, q0, iters=150, tip_z=tz)
        for i in np.flatnonzero(err > 2e-4):  # that seed found no pose: the others, the nearest solution
            best = None
            for s in (*map(np.radians, XP.SEEDS_DEG),):
                qq, ee = XP.solve_ik(p_base[i : i + 1], R0[i : i + 1], s[None], iters=150, tip_z=tz)
                if ee[0] < 2e-4 and (best is None or np.linalg.norm(qq[0] - q0[i]) < np.linalg.norm(best - q0[i])):
                    best = qq[0]
            q1[i] = best if best is not None else q1[i]
        self.q1[worlds] = q1
        self.M[worlds] = self._move_steps(q0, q1)
        self.script_steps[worlds] = (self.M[worlds] + self.K) // DECIMATION

    def _move_steps(self, q0: np.ndarray, q1: np.ndarray) -> np.ndarray:
        """Control steps (a whole number of policy steps) the move from ``q0`` to ``q1`` takes at :data:`MOVE_SPEEDS`."""
        j_max, v_max, w_max = MOVE_SPEEDS
        s = np.linspace(0.0, 1.0, 41)
        dq = q1 - q0
        frames = [tcp_pose(q0 + dq * u) for u in s]
        p = np.stack([f[0] for f in frames])  # [41, k, 3]
        R = np.stack([f[1] for f in frames])
        length = np.linalg.norm(np.diff(p, axis=0), axis=2).sum(0)
        turn = sum(np.linalg.norm(_rotvec(R[i + 1] @ np.transpose(R[i], (0, 2, 1))), axis=1) for i in range(len(s) - 1))
        t = 1.5 * np.max([np.abs(dq).max(1) / j_max, length / v_max, turn / w_max], axis=0)
        t = np.maximum(t, MOVE_MIN_S)
        return (np.ceil(t / CTRL_DT / DECIMATION) * DECIMATION).astype(int)

    # ------------------------------------------------------------ the clock
    def _advance(self) -> None:
        """One control step of the routine's stages, as :func:`x1e_plate.routine_steps` has them after its script."""
        r, dt = self.r, CTRL_DT
        mode = self.env.mode
        past = self.c - self.M >= self.K
        self.stage = np.where(past & (self.stage == 0), 1, self.stage)
        m1 = self.stage == 1
        carried = mode == XP.CARRIED
        to2 = m1 & carried
        self.sep_lift = np.where(to2, self.lift_h, self.sep_lift)
        self.timer = np.where(to2, 0.0, self.timer)
        give_up = m1 & ~carried & ((self.lift_h >= self.cap_h - 1e-9) | (mode == XP.FREE))
        grow = m1 & ~carried & ~give_up
        self.lift_h = np.where(grow, np.minimum(self.lift_h + r.lift2_speed * dt, self.cap_h), self.lift_h)
        self.stage = np.where(to2, 2, np.where(give_up, 5, self.stage))
        m2 = self.stage == 2
        target = self.sep_lift + r.carry_clear
        self.lift_h = np.where(m2, np.minimum(self.lift_h + r.lift2_speed * dt, target), self.lift_h)
        self.shift_y = np.where(
            m2,
            self.shift_y + np.clip(self.carry_y - self.shift_y, -r.carry_y_speed * dt, r.carry_y_speed * dt),
            self.shift_y,
        )
        self.timer = np.where(m2, self.timer + dt, self.timer)
        ready = (
            m2
            & (self.timer >= r.carried_hold)
            & (self.lift_h >= target - 1e-9)
            & (np.abs(self.shift_y - self.carry_y) < 1e-9)
        )
        self.stage = np.where(ready, 3, self.stage)
        self.timer = np.where(ready, 0.0, self.timer)
        m3 = self.stage == 3
        self.pulled = np.where(m3, np.minimum(self.pulled + r.pull_speed * dt, self.pull_dist), self.pulled)
        self.stage = np.where(m3 & (self.pulled >= self.pull_dist - 1e-9), 4, self.stage)
        m4 = self.stage == 4
        self.timer = np.where(m4, self.timer + dt, self.timer)
        self.stage = np.where(m4 & (self.timer >= r.end_hold), 5, self.stage)
        self.c = self.c + 1

    # ------------------------------------------------------------ the command
    def _command(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Every world's TCP pose in ``base`` (``[n, 3]``, ``[n, 3, 3]``) and finger command [rad], at its clock."""
        env, sc, r = self.env, self.sc, self.r
        t = self.c - self.M
        moving = t < 0
        scripting = (t >= 0) & (t < self.K)
        ti = np.clip(t, 0, self.K - 1)
        tip = np.where(scripting[:, None], sc["tip"][ti], sc["tip"][-1])
        R = np.where(scripting[:, None, None], self.R_script[ti], self.R_stage[None])
        g = np.where(scripting, sc["grip"][ti], r.grip_cmd)
        staged = t >= self.K
        lifted = tip + np.array([0.0, 0.0, 1.0])[None] * self.lift_h[:, None] - self.d[None] * self.pulled[:, None]
        lifted[:, 1] += self.shift_y
        tip = np.where(staged[:, None], lifted, tip)
        tip[:, 1] += self.y_shift
        p_tcp = env.printer_to_base(tip + self.offset) - R[:, :, 2] * (self.tip_z(g)[:, None] - E.TCP)
        if moving.any():
            u = _smooth(np.clip(self.c / np.maximum(self.M, 1), 0.0, 1.0))[:, None]
            q = self.q0 + (self.q1 - self.q0) * u
            pm, Rm = tcp_pose(q)
            p_tcp = np.where(moving[:, None], pm, p_tcp)
            R = np.where(moving[:, None, None], Rm, R)
            g_move = self.g0 + (sc["grip"][0] - self.g0) * u[:, 0]
            g = np.where(moving, g_move, g)
        return p_tcp, R, g

    def action(self) -> np.ndarray:
        """The action for every world's next policy step: ``[n, 7]`` in ``[-1, 1]``."""
        env = self.env
        t = self.c - self.M
        trimming = (t >= 0) & (t < self.t_trim_end)
        if trimming.any():  # the servo's sag: walk the target until the tip is on the script
            g_now = env.drv
            act = env_tip_printer(env, g_now)
            want = self.sc["tip"][np.clip(t, 0, self.K - 1)] + np.stack(
                [np.zeros(env.n), self.y_shift, np.zeros(env.n)], 1
            )
            self.offset = np.where(
                trimming[:, None], np.clip(self.offset + TRIM_GAIN * (want - act), -TRIM_MAX, TRIM_MAX), self.offset
            )
        for _ in range(DECIMATION):
            self._advance()
        p_des, R_des, g = self._command()
        dt = CTRL_DT * DECIMATION
        v = (p_des - env.p_tgt) / dt / F.V_MAX
        w = _rotvec(R_des @ np.transpose(env.R_tgt, (0, 2, 1))) / dt / F.W_MAX
        grip = (g / XP.GRIP_CMD) * 2.0 - 1.0
        return np.clip(np.concatenate([v, w, grip[:, None]], 1), -1.0, 1.0)


def env_tip_printer(env, drv: np.ndarray) -> np.ndarray:
    """The fingertips' midpoint at the fleet's joints, in the printer's frame [m]."""
    return env._tip_printer(env.q, drv)
