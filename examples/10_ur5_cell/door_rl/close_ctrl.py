"""A scripted closer for FreeDoorFleet(close=True), through the policy's own 7-dim action (TCP velocity, rotation, gripper).

A stateless field over the measured state (so DAgger can label any state the student reaches). In the door's own frame (hinge
at the origin, ``rx`` along the face's outward normal, ``ry`` along the door's width) the fingertip is in one of

  AROUND  behind the door's plane (the opener's hand-over: just inside the swing, pointing at the glass's inner face): tool up
          to near-vertical and the camera round to the far side, then out along the width to ``y_around``, past the free edge;
  OUT     past the edge, on the inside still, tool turned: out through the gap to the outer side (``rx_out``);
  OVER    on the outer side, off the door: in along the width to the contact point ``r_c``, the tool turned to the door
          (azimuth ``180 deg - door``), then down to ``z_c``;
  PUSH    in line with the contact point, at height: in along ``-n`` to the glass and on at the closing speed the door's angle
          and the press allow (a slower and slower arc, the press kept under ``f_cap``);
  CLEAR   the door shut: straight out along the printer's front normal, to the clear line plus a margin.

The tool's pitch is the steepest that the arm reaches (a closed-form reach test, ``reach_ok``): near vertical to go round, and
lower and lower as the door closes and the front of the printer is farther from the base. The contact point ``r_c`` is where
the arm reaches best over the whole swing. The camera (the flange's -y side) is kept off the glass, the handle and the table.
The gripper is shut. It reads the printer and door as the env estimates them unless ``privileged``.
"""

import math

import numpy as np
from close_common import E, F, P

HX, HY = P.HINGE
FACE = P.GLASS_BOX[1][0] - P.HINGE[0]  # the glass's front face, from the hinge along n [m]
SHOULDER = np.array([0.0, 0.0, 0.089])
PITCHES = np.radians(np.arange(15.0, 81.0, 5.0))


class ScriptedCloser:
    def __init__(
        self,
        privileged=True,
        z_c=0.10,
        z_pass=0.16,
        pitch_move=80.0,
        pitch_pref=50.0,
        y_around=0.52,
        rx_out=0.13,
        rx_touch=0.035,
        v_move=0.15,
        v_approach=0.06,
        v_push_max=0.05,
        w_floor=3.0,
        w_per_deg=0.4,
        f_cap=8.0,
        clear_margin=0.07,
        rot_gain=1.0,
        rot_cap=0.5,
        ori_tol=0.35,
        reach_d=0.80,
        reach_l=0.40,
        roll_free=0.0,
        r_lo=0.20,
        r_hi=0.31,
        r_min=0.36,
    ):
        self.privileged = privileged
        self.z_c, self.z_pass = z_c, z_pass
        self.pitch_move, self.pitch_pref = math.radians(pitch_move), math.radians(pitch_pref)
        self.y_around, self.rx_out, self.rx_touch = y_around, rx_out, rx_touch
        self.v_move, self.v_approach, self.v_push_max = v_move, v_approach, v_push_max
        self.w_floor, self.w_per_deg, self.f_cap = w_floor, w_per_deg, f_cap
        self.clear_margin, self.rot_gain, self.rot_cap = clear_margin, rot_gain, rot_cap
        self.ori_tol, self.reach_d, self.reach_l = ori_tol, reach_d, reach_l
        self.r_lo, self.r_hi, self.r_min = r_lo, r_hi, r_min
        self.roll_free = math.radians(roll_free)
        self.last = {}

    # ---- frames
    def frames(self, env):
        if self.privileged:
            origin, yaw = P.placement()
            a = yaw + env.place[:, 2]
            org = origin[None] + np.c_[env.place[:, :2], np.zeros(env.n)]
            c, s = np.cos(a), np.sin(a)
            door = env.door_deg
        else:
            org, c, s = env._printer_est()
            door = env._door_est(org, c, s)
        return org, c, s, door

    @staticmethod
    def to_printer(p, org, c, s):
        d = p - org
        return np.stack([c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1], d[:, 2]], 1)

    @staticmethod
    def from_printer(p, org, c, s):
        return org + np.stack([c * p[:, 0] - s * p[:, 1], s * p[:, 0] + c * p[:, 1], p[:, 2]], 1)

    @staticmethod
    def vec_to_base(v, c, s):
        return np.stack([c * v[:, 0] - s * v[:, 1], s * v[:, 0] + c * v[:, 1], v[:, 2]], 1)

    # ---- reach
    def pitch_for(self, tip_b, h_b, pref):
        """The pitch nearest ``pref`` the arm reaches for a tip at ``tip_b`` with the tool's horizontal direction ``h_b``
        (``[n, 3]``, unit), by the closed-form test |tip - L t - shoulder| <= D; if none, the one with the least distance."""
        t = np.cos(PITCHES)[None, :, None] * h_b[:, None, :] + np.sin(PITCHES)[None, :, None] * np.array(
            [0.0, 0.0, -1.0]
        )
        d = np.linalg.norm(tip_b[:, None, :] - self.reach_l * t - SHOULDER, axis=2)
        ok = d <= self.reach_d
        cost = np.where(ok, np.abs(PITCHES[None] - pref[:, None]), 10.0 + d)
        return PITCHES[np.argmin(cost, axis=1)], ok.any(axis=1)

    def contact_radius(self, env, org, c, s):
        """Each world's contact point along the door [m]: where the tool is best reached over the swing's span (90, 45 and 5 degrees)."""
        n_w = env.n
        grid = np.arange(self.r_lo, self.r_hi + 1e-9, 0.01)
        best = np.full(n_w, -1.0)
        r_best = np.full(n_w, self.r_lo)
        for r in grid:
            score = np.full(n_w, 10.0)
            for a_deg in (90.0, 45.0, 5.0):
                a = math.radians(a_deg)
                xy = (
                    np.array([HX, HY])
                    + r * np.array([math.sin(a), math.cos(a)])
                    + self.rx_touch * np.array([math.cos(a), -math.sin(a)])
                )
                tip_b = self.from_printer(np.tile([xy[0], xy[1], self.z_c], (n_w, 1)), org, c, s)
                az = math.pi - a
                h_b = self.vec_to_base(np.tile([math.cos(az), math.sin(az), 0.0], (n_w, 1)), c, s)
                p, _ = self.pitch_for(tip_b, h_b, np.full(n_w, self.pitch_pref))
                d = np.linalg.norm(
                    tip_b
                    - self.reach_l * (np.cos(p)[:, None] * h_b + np.sin(p)[:, None] * np.array([0.0, 0.0, -1.0]))
                    - SHOULDER,
                    axis=1,
                )
                score = np.minimum(
                    score, self.reach_d - d
                )  # margin: how far inside the reach limit, at the worst angle
            better = score > best + 0.004  # a smaller r_c unless clearly better (the grid goes up)
            best = np.where(better, score, best)
            r_best = np.where(better, r, r_best)
        return r_best

    def around_width(self, org, c, s, u, nrm):
        """How far past the hinge along the door the hand goes round the free edge [m]: ``y_around`` unless that would put it
        nearer the base's axis than ``r_min`` (a printer placed near the robot), but never inside the swing's edge + 8 cm."""
        n_w = len(c)
        out = np.full(n_w, 0.0)
        for ry in np.arange(0.42, self.y_around + 1e-9, 0.02):
            ok = np.ones(n_w, dtype=bool)
            for rxx in (-0.05, self.rx_out):
                xy = np.array([HX, HY]) + ry * u + rxx * nrm
                pb = self.from_printer(np.c_[xy, np.zeros(n_w)], org, c, s)
                ok &= np.linalg.norm(pb[:, :2], axis=1) >= self.r_min
            out = np.where(ok, ry, out)
        return np.where(out > 0, out, 0.42)

    # ---- orientation
    def orient(self, t_h_printer, pitch, cam_p, c, s, y_cur=None):
        """Rotation matrices (base): tool z at ``pitch`` below horizontal along printer-frame horizontal ``t_h_printer`` (``[n, 2]``
        unit), the camera (flange -y) within ``roll_free`` of ``cam_p`` (printer frame, ``[n, 3]``): the roll nearest the current
        one (``y_cur``, the flange's y axis in base) that does."""
        t_p = np.c_[np.cos(pitch)[:, None] * t_h_printer, -np.sin(pitch)]
        t_b = self.vec_to_base(t_p, c, s)
        cam_b = self.vec_to_base(cam_p, c, s)
        d = cam_b - np.einsum("ij,ij->i", cam_b, t_b)[:, None] * t_b
        d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)
        if y_cur is not None and self.roll_free > 0:
            cur = -(y_cur - np.einsum("ij,ij->i", y_cur, t_b)[:, None] * t_b)
            cur /= np.maximum(np.linalg.norm(cur, axis=1, keepdims=True), 1e-9)
            th = np.arctan2(np.einsum("ij,ij->i", t_b, np.cross(cur, d)), np.einsum("ij,ij->i", cur, d))
            rot = th - np.clip(th, -self.roll_free, self.roll_free)  # how far past the free cone
            cs, sn = np.cos(rot)[:, None], np.sin(rot)[:, None]
            d = cur * cs + np.cross(t_b, cur) * sn + t_b * np.einsum("ij,ij->i", t_b, cur)[:, None] * (1 - cs)
        yf = -d
        xf = np.cross(yf, t_b)
        return np.stack([xf, yf, t_b], 2)

    def act(self, env):
        n_w = env.n
        dt = E.CTRL_DT * E.DECIMATION
        org, c, s, door = self.frames(env)
        a_deg = np.clip(door, 0.0, 100.0)
        a = np.radians(a_deg)
        r_c = self.contact_radius(env, org, c, s)
        q = env.joint_q[:, env.arm]
        Fr = E.fk_frames(q)[-1]
        tip = Fr[:, :3, 3] + Fr[:, :3, 2] * E.RELEASE_TIP
        tip_p = self.to_printer(tip, org, c, s)
        t_cur = self.to_printer(Fr[:, :3, 2], np.zeros((n_w, 3)), c, s)
        u = np.stack([np.sin(a), np.cos(a)], 1)  # along the door's width, printer xy
        nrm = np.stack([np.cos(a), -np.sin(a)], 1)  # the face's outward normal
        d_xy = tip_p[:, :2] - np.array([HX, HY])
        ry = np.einsum("ij,ij->i", d_xy, u)
        rx = np.einsum("ij,ij->i", d_xy, nrm)
        z = tip_p[:, 2]
        tip_t = env.p_tgt + env.R_tgt[:, :, 2] * (E.RELEASE_TIP - E.TCP)
        tip_tp = self.to_printer(tip_t, org, c, s)
        dt_xy = tip_tp[:, :2] - np.array([HX, HY])
        ryt = np.einsum("ij,ij->i", dt_xy, u)
        rxt = np.einsum("ij,ij->i", dt_xy, nrm)
        zt_ = tip_tp[:, 2]
        shut = a_deg <= E.SHUT_DEG
        y_around = self.around_width(org, c, s, u, nrm)
        inner = rx < FACE + 0.01
        beyond = ry > y_around - 0.04
        outer = ~inner
        aligned = np.abs(ry - r_c) < 0.03
        low = z < self.z_c + 0.04
        # ---- orientation goals. Going round (the inner side): the tool steep with its azimuth held, the camera along +u.
        # On the outer side: the tool along -n (azimuth 180 deg - door), the camera off the glass (outward when steep, up when
        # low), at the pitch the arm reaches at the hand and at the contact point, nearest the preferred.
        tip_t_b = self.from_printer(tip_tp, org, c, s)
        az_cur = np.arctan2(t_cur[:, 1], t_cur[:, 0])
        h_cur = np.c_[np.cos(az_cur), np.sin(az_cur)]
        h_cur_b = self.vec_to_base(np.c_[h_cur, np.zeros(n_w)], c, s)
        p_move, _ = self.pitch_for(tip_t_b, h_cur_b, np.full(n_w, self.pitch_move))
        R_move = self.orient(h_cur, p_move, np.c_[u, np.zeros(n_w)], c, s, env.R_tgt[:, :, 1])
        h_door = -nrm
        h_door_b = self.vec_to_base(np.c_[h_door, np.zeros(n_w)], c, s)
        cp_p = np.c_[np.array([HX, HY])[None] + r_c[:, None] * u + self.rx_touch * nrm, np.full(n_w, self.z_c)]
        cp_b = self.from_printer(cp_p, org, c, s)
        p_hand, _ = self.pitch_for(tip_t_b, h_door_b, np.full(n_w, self.pitch_pref))
        p_cont, _ = self.pitch_for(cp_b, h_door_b, np.full(n_w, self.pitch_pref))
        p_goal = np.minimum(p_hand, p_cont)
        cam_n = np.c_[nrm * np.sin(p_goal)[:, None], np.cos(p_goal)]
        R_out = self.orient(h_door, p_goal, cam_n, c, s, env.R_tgt[:, :, 1])
        err_in = np.linalg.norm(F._rotvec(R_move @ np.transpose(env.R_tgt, (0, 2, 1))), axis=1)
        out = inner & beyond & (err_in < self.ori_tol)
        around = inner & ~out
        hold = np.zeros(n_w, dtype=bool)
        over = outer & ~(aligned & low)
        push = outer & aligned & low
        R_goal = np.where(outer[:, None, None], R_out, R_move)
        R_goal = np.where(shut[:, None, None], np.broadcast_to(Fr[:, :3, :3], R_goal.shape), R_goal)
        rv = F._rotvec(R_goal @ np.transpose(env.R_tgt, (0, 2, 1)))
        w = self.rot_gain * rv / dt
        wn = np.linalg.norm(w, axis=1, keepdims=True)
        w = w * np.minimum(1.0, self.rot_cap * F.W_MAX / np.maximum(wn, 1e-9))
        # ---- translation
        gx, gy, gz = np.zeros(n_w), np.zeros(n_w), np.zeros(n_w)
        gx = np.where(around, np.minimum(rxt, -0.05) - rxt, gx)
        gy = np.where(around, y_around - ryt, gy)
        gz = np.where(around, self.z_pass - zt_, gz)
        gx = np.where(out, self.rx_out - rxt, gx)
        gy = np.where(out, np.maximum(0.0, y_around - 0.02 - ryt), gy)
        gz = np.where(out, self.z_pass - zt_, gz)
        near_line = np.abs(ry - r_c) < 0.05
        gx = np.where(over, self.rx_out - rxt, gx)
        gy = np.where(over, r_c - ryt, gy)
        gz = np.where(over, np.where(near_line, self.z_c - zt_, self.z_pass - zt_), gz)
        v_n = np.clip(gx / dt, -self.v_move, self.v_move)
        v_u = np.clip(gy / dt, -self.v_move, self.v_move)
        v_z = np.clip(gz / dt, -self.v_move, self.v_move)
        w_dps = np.clip(self.w_floor + self.w_per_deg * a_deg, self.w_floor, np.degrees(self.v_push_max / r_c))
        v_push = np.radians(w_dps) * r_c
        f_door = env.door_period
        ease = np.clip(1.0 - f_door / self.f_cap, -0.5, 1.0)
        v_in = np.where(rx > self.rx_touch, self.v_approach, v_push * ease)
        v_n = np.where(push, -v_in, v_n)
        v_u = np.where(push, np.clip((r_c - ryt) / dt * 0.5, -0.05, 0.05), v_u)
        v_z = np.where(push, np.clip((self.z_c - zt_) / dt * 0.5, -0.05, 0.05), v_z)
        v_n = np.where(hold, 0.0, v_n)
        v_u = np.where(hold, 0.0, v_u)
        v = np.zeros((n_w, 3))
        v[:, :2] = v_n[:, None] * nrm + v_u[:, None] * u
        v[:, 2] = v_z
        v_clear = np.zeros((n_w, 3))
        v_clear[:, 0] = np.clip((E.CLOSE_CLEAR + self.clear_margin - tip_tp[:, 0]) / dt, 0.0, self.v_move)
        v = np.where(shut[:, None], v_clear, v)
        sp = np.linalg.norm(v, axis=1, keepdims=True)
        v = v * np.minimum(1.0, self.v_move / np.maximum(sp, 1e-9))
        out_a = np.zeros((n_w, 7))
        out_a[:, :3] = self.vec_to_base(v, c, s) / F.V_MAX
        out_a[:, 3:6] = w / F.W_MAX
        out_a[:, 6] = 1.0
        self.last = {
            "rx": rx,
            "ry": ry,
            "z": z,
            "push": push,
            "shut": shut,
            "a": a_deg,
            "f_door": f_door,
            "tip_p": tip_p,
            "t_cur": t_cur,
            "r_c": r_c,
            "pitch": np.degrees(np.where(outer, p_goal, p_move)),
            "ph": np.where(shut, 4, np.where(push, 3, np.where(over, 2, np.where(out, 1, 0)))),
        }
        return np.clip(out_a, -1.0, 1.0)

    def phase(self):
        return self.last["ph"]
