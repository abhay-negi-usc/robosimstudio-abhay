# SPDX-License-Identifier: Apache-2.0
"""Calibrate the foam casing (``--casing-foam``): quasi-static presses of a fingertip casing into flat fixtures.

Five worlds in the real env (the UR5, its servos, Newton's MuJoCo solver), each pressing a casing into a static fixture by
ramping the arm's TCP target 0.3 mm every 8 control steps and reading, over the last 4, the contact force on the casing
and its deepest penetration (``-dist``; the solver's margin is 0, force starts at dist 0):

  tip      both casings' tip faces flat on the table (hand pointing down)
  edge     the hand tilted 20 degrees about the closing axis: the tip and top slabs' edge on the table
  inside   one casing's inside face flat on a thin plate between the open fingers (the hand moves sideways)
  post     the inside face on a handle-sized vertical post (a line contact)
  outside  one casing's outside face (rigid core, no foam) on a thin wall

    python calibrate_foam.py rigid <tag>                          # the one-box casing
    python calibrate_foam.py foam <tag> ["<solref>" "<solimp>"]   # the foam casing (door_env's constants by default)

Prints the sink [mm] at 5, 10, 20, 40 and 80 N, and the force at 0.25, 0.5, 0.75 and 1.0 mm; the curves go to
``$OUT/press_<tag>.json`` (default: here). ``HOLD=24`` presses more slowly.
"""

import json
import sys
import time

sys.path.insert(0, ".")
import door_env as E
import numpy as np
import warp as wp
from door_env import reading
from scipy.spatial.transform import Rotation as Rot

import robosimstudio as rss

variant = sys.argv[1]
tag = sys.argv[2] if len(sys.argv) > 2 else variant
if variant == "foam" and len(sys.argv) > 3:
    E.CASING_FOAM_SOLREF = sys.argv[3]
    if len(sys.argv) > 4:
        E.CASING_FOAM_SOLIMP = sys.argv[4]
G_HOLD = float(__import__("os").environ.get("G_HOLD", "0.9"))
BASE = np.array([-0.525, 0.2, 0.7673])
TABLE_Z = 0.75
CLEAR = 0.003
WALL_Z = 0.018
FIXTURES: list = []


class Scene(rss.Scene):
    def build(self, *a, **k):
        for fx in FIXTURES:
            self.add(fx)
        return super().build(*a, **k)


rss.Scene = Scene
casing_foam = variant == "foam"


def make_env(n):
    return E.DoorFleet(num_worlds=n, seed=1, tip_only=True, tip_casing=True, casing_foam=casing_foam, grip_comp=True)


def ik(p_w, R, q0, iters=80):
    q = q0[None].copy()
    eye = np.eye(6) * 1e-4
    for _ in range(iters):
        J, p, Rc = E.tcp_jacobian(q)
        e = np.concatenate([(p_w - BASE)[None] - p, E._rotvec(R[None] @ np.transpose(Rc, (0, 2, 1)))], 1)
        dq = np.einsum(
            "nij,nj->ni",
            np.transpose(J, (0, 2, 1)),
            np.linalg.solve(J @ np.transpose(J, (0, 2, 1)) + eye, e[..., None])[..., 0],
        )
        q = q + np.clip(dq, -0.2, 0.2)
    return q[0]


def ik_path(p_w, R, q0, n=80):
    P0, R0 = E.tcp_pose(q0[None])
    P0, R0 = P0[0] + BASE, R0[0]
    rv = Rot.from_matrix(R0.T @ R).as_rotvec()
    q = q0.copy()
    for i in range(1, n + 1):
        a = i / n
        q = ik(P0 + a * (p_w - P0), R0 @ Rot.from_rotvec(a * rv).as_matrix(), q, iters=8)
    q = ik(p_w, R, q, iters=60)
    P, Rc = E.tcp_pose(q[None])
    assert np.abs(P[0] + BASE - p_w).max() < 1e-4 and np.abs(Rc[0] - R).max() < 1e-3, (p_w, q)
    return q


def frame(xt, zt):
    xt, zt = np.asarray(xt, float), np.asarray(zt, float)
    yt = np.cross(zt, xt)
    return np.stack([xt, yt, zt], 1)


def rot_about(axis, deg):
    return Rot.from_rotvec(np.radians(deg) * np.asarray(axis, float)).as_matrix()


# scenarios: tool frame (columns x_t closing axis [left finger at +x_t], y_t lateral, z_t approach), TCP world position guess
DOWN = frame((0, -1, 0), (0, 0, -1))
SIDE = frame((0, -1, 0), (np.cos(np.radians(31)), 0, -np.sin(np.radians(31))))
SCEN = {
    "tip": {"R": DOWN, "p": (-0.25, 0.20, 1.02), "press": "down", "g": 0.75},
    "edge": {"R": DOWN @ rot_about((1, 0, 0), 20), "p": (-0.10, -0.20, 1.02), "press": "down", "g": 0.75},
    "inside": {"R": SIDE, "p": (-0.05, 0.12, 0.88), "press": "inside", "fx": "plate", "g": 0.75},
    "post": {"R": SIDE, "p": (-0.05, 0.20, 1.00), "press": "inside", "fx": "post", "g": 0.5},
    "outside": {"R": SIDE, "p": (-0.05, 0.28, 1.12), "press": "outside", "fx": "wall", "g": 0.75},
}
NAMES = list(SCEN)
Q_HOME = None


def settle(env, qs, g, steps=200, init=None):
    jq = env.pipeline.state_0.joint_q.numpy().copy().reshape(env.n, env.cpw)
    if init is not None:
        jq[:] = init
    for w, q in enumerate(qs):
        jq[w, env.arm] = q
    env._write_state(jq.ravel(), np.zeros(env.n * env.dpw))
    gg = np.asarray(g, float)
    for _ in range(steps):
        env._write_arm_targets(np.asarray(qs), gg)
        env.sim.step_teleop()


def casing_frames(env):
    bl = [str(b) for b in list(env.model.body_label)[: env.bpw]]
    out = []
    with reading():
        bq = env.pipeline.state_0.body_q.numpy().reshape(env.n, env.bpw, 7).astype(np.float64)
    for w in range(env.n):
        d = {}
        for side in ("left", "right"):
            i = next(k for k, b in enumerate(bl) if b.endswith(f"{side}_pad"))
            R = Rot.from_quat(bq[w, i, 3:]).as_matrix()
            d[side] = (bq[w, i, :3] + R @ np.array(E.CASING_POS), R)  # envelope centre, axes
        out.append(d)
    return out


def face(fr, side, which):
    c, R = fr[side]
    off = {"in": (0, -E.CASING_HALF[1], 0), "out": (0, E.CASING_HALF[1], 0), "tip": (0, 0, E.CASING_HALF[2])}[which]
    return c + R @ np.array(off)


# ------------------------------------------------ phase A: where the casings are in each scenario's pose
t0 = time.time()
env0 = make_env(len(NAMES))
q0 = env0._start_row[env0.arm].copy()
qs = [ik_path(np.array(SCEN[k]["p"]), SCEN[k]["R"], q0) for k in NAMES]
GS = np.array([SCEN[k]["g"] for k in NAMES])
settle(env0, qs, GS)
with reading():
    _jq = env0.pipeline.state_0.joint_q.numpy().reshape(env0.n, env0.cpw)
    JQA = _jq.copy()
_sv = env0.solver
_g2s = _sv.mjc_geom_to_newton_shape.numpy()[0]
_lab = [str(x).rsplit("/", 1)[-1] for x in list(env0.model.shape_label)]
_d = _sv.mjw_data
with reading():
    _n = int(_d.nacon.numpy()[0])
    _g = _d.contact.geom.numpy()[:_n]
    _w = _d.contact.worldid.numpy()[:_n]
    _dd = _d.contact.dist.numpy()[:_n]
for i in range(_n):
    print("contact w", _w[i], _lab[_g2s[_g[i][0]]], _lab[_g2s[_g[i][1]]], round(float(_dd[i]), 4)) if _w[
        i
    ] >= 2 else None
for k, q in zip(NAMES, qs, strict=True):
    j = [NAMES.index(k)]
    qa = _jq[j[0], env0.arm]
    print(k, "q err after settle", np.abs(qa - q).round(3), "tcp world", (E.tcp_pose(qa[None])[0][0] + BASE).round(3))
fr = casing_frames(env0)
geo = {}
for k, f in zip(NAMES, fr, strict=True):
    R = SCEN[k]["R"]
    xt, zt = R[:, 0], R[:, 2]
    lt, rt = face(f, "left", "in"), face(f, "right", "in")
    geo[k] = {
        "gap": float(np.dot(lt - rt, xt)),
        "left_in": lt,
        "left_out": face(f, "left", "out"),
        "left_tip": face(f, "left", "tip"),
        "right_tip": face(f, "right", "tip"),
        "centre": f["left"][0],
    }
    print(
        k, "gap between inside faces [mm]", round(geo[k]["gap"] * 1000, 2), "left casing centre", f["left"][0].round(4)
    )
del env0
FIXTURES.clear()
start_p = {}
dirs = {}
cl = CLEAR
for k in NAMES:
    s, R, g = SCEN[k], SCEN[k]["R"], geo[k]
    xt, yt, zt = R[:, 0], R[:, 1], R[:, 2]
    p = np.array(s["p"], float)
    if s["press"] == "down":
        tipz = min(g["left_tip"][2], g["right_tip"][2]) - 0.0
        # lowest point of the envelope: the tip face centre, minus the tilt's lowest-edge drop
        low = {sd: [] for sd in ("left", "right")}
        c = fr[NAMES.index(k)]
        lowest = 1e9
        for sd in ("left", "right"):
            cc, RR = c[sd]
            for sx in (-1, 1):
                for sy in (-1, 1):
                    for sz in (-1, 1):
                        pt = cc + RR @ (np.array(E.CASING_HALF) * np.array([sx, sy, sz]))
                        lowest = min(lowest, pt[2])
        p[2] += TABLE_Z + CLEAR - lowest
        start_p[k] = p
        dirs[k] = np.array([0, 0, -1.0])
    else:
        f = fr[NAMES.index(k)]
        ctr = g["centre"]

        def put(c_w, cols):
            q = Rot.from_matrix(np.stack(cols, 1)).as_quat()
            return (c_w[0], c_w[1], c_w[2] - TABLE_Z, q[0], q[1], q[2], q[3])

        def at_x(x_t, ctr=ctr, xt=xt):  # the casing's centre moved along x_t to coordinate x_t
            return ctr + xt * (x_t - float(np.dot(ctr, xt)))

        if s["press"] == "inside":
            face_x = float(np.dot(g["left_in"], xt))  # the left finger's inside face, along x_t
            plate_hi = face_x - CLEAR
            if s["fx"] == "plate":
                half = 0.002
                FIXTURES.append(
                    rss.slab(name="fx_plate", half=(half, 0.022, 0.026), at=put(at_x(plate_hi - half), (xt, yt, zt)))
                )
            else:
                rad = E.printer_door.HANDLE_R
                FIXTURES.append(
                    rss.post(name="fx_post", radius=rad, half_height=0.03, at=put(at_x(plate_hi - rad), (xt, -zt, yt)))
                )
            dirs[k] = -xt
        else:
            half = 0.002
            wall_lo = float(np.dot(g["left_out"], xt)) + CLEAR
            c_t = at_x(wall_lo + half) + zt * WALL_Z
            FIXTURES.append(rss.slab(name="fx_wall", half=(half, 0.022, 0.011), at=put(c_t, (xt, yt, zt))))
            dirs[k] = xt
        start_p[k] = p
print("phase A", round(time.time() - t0, 1), "s")
if __import__("os").environ.get("A_ONLY"):
    sys.exit(0)

# ------------------------------------------------ phase B: the presses
env = make_env(len(NAMES))
solver = env.solver
mj = solver.mjw_model
g2s = solver.mjc_geom_to_newton_shape.numpy()[0]
labels = [str(x).rsplit("/", 1)[-1] for x in list(env.model.shape_label)]
geom_label = [labels[s] if s >= 0 else "" for s in g2s]
margin = float(mj.geom_margin.numpy().ravel()[0])
cas_names = set(E.CASING_FOAM_NAMES if casing_foam else E.CASING_NAMES)
is_cas = np.array([l in cas_names for l in geom_label])
side_of = np.array([0 if l.startswith("left") else 1 for l in geom_label])
is_core = np.array([l in ("left_casing", "right_casing") for l in geom_label])
is_fix = np.array([l.startswith("fx_") or l == "table" for l in geom_label])
print("margin", margin, "fixtures", [l for l in geom_label if l.startswith("fx_")])

qstart = [ik_path(start_p[k], SCEN[k]["R"], q0) for k in NAMES]
settle(env, qstart, GS, init=JQA)
if __import__("os").environ.get("DBG"):
    with reading():
        _n = int(solver.mjw_data.nacon.numpy()[0])
        _g = solver.mjw_data.contact.geom.numpy()[:_n]
        _w = solver.mjw_data.contact.worldid.numpy()[:_n]
        _dd = solver.mjw_data.contact.dist.numpy()[:_n]
    for i in range(_n):
        if "fx_" in geom_label[_g[i][0]] + geom_label[_g[i][1]]:
            print("DBG", NAMES[_w[i]], geom_label[_g[i][0]], geom_label[_g[i][1]], round(float(_dd[i]), 4))
fr = casing_frames(env)
for k, f in zip(NAMES, fr, strict=True):
    print(
        k,
        "post-settle left in-face",
        face(f, "left", "in").round(4),
        "lowest/gap check",
        round(float(np.dot(face(f, "left", "in") - face(f, "right", "in"), SCEN[k]["R"][:, 0])) * 1000, 2),
        "mm",
    )

DS = 0.0003
HOLD, KAVG = int(__import__("os").environ.get("HOLD", "8")), 4
NSTAGE = int(__import__("os").environ.get("NSTAGE", "90"))
rec = {k: {"s": [], "F": [[], []], "dist": [[], []], "Fcore": [[], []], "nc": [[], []]} for k in NAMES}
qc = [q.copy() for q in qstart]


def sample():
    data = solver.mjw_data
    with wp.ScopedDevice(env.device):
        env._mjw.contact_force(mj, data, env._ids, True, env._cforce)
    with reading():
        n = int(data.nacon.numpy()[0])
        geom = data.contact.geom.numpy()[:n]
        wid = data.contact.worldid.numpy()[:n]
        dist = data.contact.dist.numpy()[:n]
        f = env._cforce.numpy()[:n, :3].astype(np.float64)
    out = np.zeros((len(NAMES), 2, 4))  # F, dmin, Fcore, ncontacts
    out[:, :, 1] = 1.0
    Fv = np.zeros((len(NAMES), 2, 3))
    for i in range(n):
        a, b = geom[i]
        if is_cas[a] and is_fix[b]:
            c, sign = a, -1.0
        elif is_cas[b] and is_fix[a]:
            c, sign = b, 1.0
        else:
            continue
        w, sd = wid[i], side_of[c]
        Fv[w, sd] += sign * f[i]
        out[w, sd, 1] = min(out[w, sd, 1], float(dist[i]))
        if is_core[c]:
            out[w, sd, 2] += float(np.linalg.norm(f[i]))
        out[w, sd, 3] += 1
    out[:, :, 0] = np.linalg.norm(Fv, axis=2)
    return out


for j in range(NSTAGE):
    acc = []
    for h in range(HOLD):
        for w, k in enumerate(NAMES):
            qc[w] = ik(start_p[k] + dirs[k] * j * DS, SCEN[k]["R"], qc[w], iters=6)
        env._write_arm_targets(np.asarray(qc), GS)
        env.sim.step_teleop()
        if h >= HOLD - KAVG:
            acc.append(sample())
    m = np.mean(acc, axis=0)
    for w, k in enumerate(NAMES):
        r = rec[k]
        r["s"].append(j * DS)
        for sd in (0, 1):
            r["F"][sd].append(float(m[w, sd, 0]))
            r["dist"][sd].append(float(m[w, sd, 1]))
            r["Fcore"][sd].append(float(m[w, sd, 2]))
            r["nc"][sd].append(float(m[w, sd, 3]))

if __import__("os").environ.get("DBG"):
    with reading():
        _jq = env.pipeline.state_0.joint_q.numpy().reshape(env.n, env.cpw)
    for w, k in enumerate(NAMES):
        tgt = E.tcp_pose(np.asarray(qc[w])[None])[0][0] + BASE
        act = E.tcp_pose(_jq[w, env.arm][None])[0][0] + BASE
        print(
            "TRACK",
            k,
            "target tcp",
            tgt.round(4),
            "actual",
            act.round(4),
            "dq",
            np.abs(_jq[w, env.arm] - qc[w]).max().round(3),
            "lowest casing z",
            [round(float(c[0][2]), 4) for c in casing_frames(env)[w].values()],
        )
    for i in range(0):
        print(
            "END",
            NAMES[wid[i]],
            geom_label[geom[i][0]],
            geom_label[geom[i][1]],
            round(float(dist[i]), 4),
            np.round(f[i], 1),
        )
json.dump(
    {
        "margin": margin,
        "variant": variant,
        "tag": tag,
        "solref": E.CASING_FOAM_SOLREF if casing_foam else "0.004 1",
        "solimp": E.CASING_FOAM_SOLIMP if casing_foam else "0.95 0.99 0.001",
        "G_HOLD": list(GS),
        "rec": rec,
    },
    open(f"{__import__('os').environ.get('OUT', '.')}/press_{tag}.json", "w"),
)
# summary: sink at F = 5, 10, 20, 40, 80 N for the casing that carries the load
targets = [5, 10, 20, 40, 80]
for k in NAMES:
    r = rec[k]
    sd = int(np.argmax([max(r["F"][0]), max(r["F"][1])]))
    F = np.maximum.accumulate(np.array(r["F"][sd]))
    d = np.array(r["dist"][sd])
    row = []
    for T in targets:
        j = np.flatnonzero(F >= T)
        row.append("%.3f" % ((margin - d[j[0]]) * 1000) if len(j) else "  -  ")
    Fs = np.maximum.accumulate(F)
    sk = np.maximum.accumulate(margin - d)
    fs = []
    for T in (0.25e-3, 0.5e-3, 0.75e-3, 1.0e-3):
        j = np.flatnonzero(sk >= T)
        fs.append(f"{Fs[j[0]]:.0f}" if len(j) else " - ")
    print(f"           F[N] at sink 0.25/0.5/0.75/1.0 mm: {fs}")
    on = np.flatnonzero(F > 0.3)
    print(
        f"{k:8s} casing {'LR'[sd]} maxF {F.max():6.1f} N onset dist {1000 * d[on[0]] if len(on) else float('nan'):6.3f} mm  sink[mm] @5/10/20/40/80 N: {row}"
    )
print("done", round(time.time() - t0, 1), "s")
