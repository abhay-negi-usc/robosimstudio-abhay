"""Roll the scripted closer in the close env. usage: close_eval.py handoff|fresh|mixed WORLDS EPISODES SEED [key=value ...] (controller params)"""

import sys
import time

from close_common import E, build_close, np
from close_ctrl import ScriptedCloser

kind, worlds, n_eps, seed = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
kw = {}
for a in sys.argv[5:]:
    k, v = a.split("=")
    kw[k] = float(v) if k not in ("privileged", "y_down") else v == "1"
ring = kw.pop("ring", 1.0)
spread = kw.pop("spread", 1.0)
trace = int(kw.pop("trace", -1))
share = {"handoff": 1.0, "fresh": 0.0, "mixed": 0.5}[kind]
env = build_close(worlds, seed, handoff=share, ring=ring, spread=spread)
ctrl = ScriptedCloser(**kw)
obs, _ = env.reset()
rows = []
rt_peak = np.zeros(env.n)
rt_phase = np.zeros(env.n, dtype=int)
rt_door = np.zeros(env.n)
rf_phase = np.zeros(env.n, dtype=int)
rf_peak = np.zeros(env.n)
t0 = time.time()
tr = []
for step in range(2000):
    a = ctrl.act(env)
    if trace >= 0 and not getattr(sys.modules[__name__], "_ended", False):
        L = ctrl.last
        tr.append(
            (
                step,
                int(ctrl.phase()[trace]),
                L["a"][trace],
                L["rx"][trace],
                L["ry"][trace],
                L["z"][trace],
                L["f_door"][trace],
                env.u_period[trace].max() * 100,
                env.q_tgt[trace].copy(),
            )
        )
    ph_now = ctrl.phase().copy()
    door_now = env.door_deg.copy()
    obs, _, rew, done, trunc, info = env.step(a)
    _t = env.real_t_period if hasattr(env, "real_t_period") else None
    if trace >= 0 and (done | trunc)[trace] and not getattr(sys.modules[__name__], "_ended", False):
        _ended = True
        tr.append(
            (
                "END",
                info["failed"][trace],
                info["peak_self_n"][trace],
                info["peak_arm_n"][trace],
                info["u_peak"][trace],
                info["peak_joint_dps"][trace],
            )
        )
    for w in np.flatnonzero(done | trunc):
        rows.append(
            {
                "kind": int(info["start_kind"][w]),
                "cleared": bool(info["cleared"][w]),
                "closed": bool(info["closed"][w]),
                "failed": bool(info["failed"][w]),
                "trunc": bool(trunc[w]),
                "late": bool(info["release_timeout"][w]),
                "steps": int(info["steps"][w]),
                "u": float(info["u_peak"][w]),
                "arm": float(info["peak_arm_n"][w]),
                "self_": float(info["peak_self_n"][w]),
                "case": float(info["peak_case_n"][w]),
                "rf": float(info["real_f_peak"][w]),
                "rt": float(info["real_t_peak"][w]),
                "within": bool(info["real_true_success"][w]),
                "slam": float(info["slam_dps"][w]),
                "slam_pk": float(info["slam_peak_dps"][w]),
                "dpush": float(info["door_push_n"][w]),
                "reop": bool(info["reopened"][w]),
                "door": float(info["door_deg"][w]),
                "best": float(info["best_door_deg"][w]),
                "pf": float(info["peak_force_n"][w]),
                "pt": float(info["peak_torque_nm"][w]),
                "dps": float(info["peak_joint_dps"][w]),
                "touched": bool(info["touched"][w]),
                "hand": bool(info["hand_touch"][w]),
                "nongrip": bool(info["nongrip_touch"][w]),
                "points": float(info["points"][w]),
                "w": int(w),
                "ringr": float(info["ring_radial"][w]),
                "ringt": float(np.degrees(info["ring_turn"][w])),
            }
        )
    if len(rows) >= n_eps:
        break
rows = rows[:n_eps]


def R(f, sel=None):
    r = [x for x in rows if sel is None or sel(x)]
    return np.mean([f(x) for x in r]) if r else float("nan"), len(r)


def kinds(rs):
    c = {}
    for x in rs:
        if x["failed"]:
            for k, on in (
                ("wrist", x["u"] >= 1.0),
                ("arm", x["arm"] > E.ARM_LIMIT),
                ("self", x["self_"] > E.SELF_LIMIT),
                ("case", x["case"] > E.CASE_LIMIT),
            ):
                if on:
                    c[k] = c.get(k, 0) + 1
    return c


for name, sel in (("all", None), ("handoff", lambda x: x["kind"] == 4), ("fresh", lambda x: x["kind"] == 0)):
    r = [x for x in rows if sel is None or sel(x)]
    if not r:
        continue
    cl = [x for x in r if x["cleared"]]
    print(
        f"{name:8s} n {len(r)}: cleared {np.mean([x['cleared'] for x in r]) * 100:.1f}% within-stop {np.mean([x['within'] for x in r]) * 100:.1f}% "
        f"failed {np.mean([x['failed'] for x in r]) * 100:.1f}% {kinds(r)} timeout(40s) {np.mean([x['trunc'] and not x['closed'] for x in r]) * 100:.1f}% "
        f"late {np.mean([x['late'] for x in r]) * 100:.1f}% shut {np.mean([x['closed'] for x in r]) * 100:.1f}% reopened {np.mean([x['reop'] for x in r]) * 100:.1f}% "
        f"touched {np.mean([x['touched'] for x in r]) * 100:.0f}% nongrip {np.mean([x['nongrip'] for x in r]) * 100:.0f}%"
    )
    if cl:
        print(
            f"   cleared: time s median {np.median([x['steps'] for x in cl]) * 0.1:.1f} p90 {np.percentile([x['steps'] for x in cl], 90) * 0.1:.1f} | "
            f"peak force N med {np.median([x['pf'] for x in cl]):.1f} max {np.max([x['pf'] for x in cl]):.1f}, torque Nm med {np.median([x['pt'] for x in cl]):.2f} max {np.max([x['pt'] for x in cl]):.2f} | "
            f"real stop F med {np.median([x['rf'] for x in cl]):.1f} T med {np.median([x['rt'] for x in cl]):.2f} | slam dps med {np.nanmedian([x['slam'] for x in cl]):.1f} p90 {np.nanpercentile([x['slam'] for x in cl], 90):.1f} "
            f"(step peak med {np.nanmedian([x['slam_pk'] for x in cl]):.1f}) | door press after shut N med {np.median([x['dpush'] for x in cl]):.1f} max {np.max([x['dpush'] for x in cl]):.1f} | joint dps med {np.median([x['dps'] for x in cl]):.0f}"
        )
bad = [x for x in rows if not x["cleared"]][:12]
for x in bad:
    print(
        "  not cleared:",
        {
            k: (round(v, 2) if isinstance(v, float) else v)
            for k, v in x.items()
            if k in ("kind", "failed", "trunc", "closed", "steps", "door", "u", "arm", "touched", "w", "ringr", "ringt")
        },
    )
if trace >= 0:
    np.set_printoptions(precision=2, suppress=True, linewidth=200)
    for t in tr[:80]:
        if t[0] == "END":
            print(t)
            continue
        print(
            t[0],
            "phase",
            t[1],
            "door {:.1f} rx {:.3f} ry {:.3f} z {:.3f} Fdoor {:.1f} load {:.1f}".format(*t[2:8]),
            np.degrees(t[8]).round(0),
        )
print(f"{time.time() - t0:.0f}s, {len(rows)} episodes")
