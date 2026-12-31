# SPDX-License-Identifier: Apache-2.0
"""Our ``DoorBackend`` against ur5-VLA's offline replay baseline of the real run 20261211-220954 (its old ``door`` backend).

    uv run python examples/10_ur5_cell/door_rl/test_offline_baseline.py

The baseline (ur5-VLA ``runs/verify/20261214-door-ctx-evidence/offline_main.npz``, made by ``scripts/door_offline.py`` with the
yaml's printer, the 21900 checkpoint and ``time_scale`` 2) runs the recorded ticks and frames open loop through the old backend
every 0.1 s: frames timed by their order at 30 fps from the first tick, the newest frame at or before each step.
This test runs the same loop through ours:

  A. the old rules (wrist off-circle 0.015, the range as the ray's distance, no jump gate): ``x`` and ``a`` must equal the baseline;
  B. our defaults (off-circle 0.03, camera-frame depth, jump gate), the same timing: what changes, and why;
  C. our defaults with the frames timed by their ``index.csv`` capture times, and D. the old rules with that timing;
  E. our defaults with the start check on (the arm held at the recording's first state until the check passes: informational).
"""

from __future__ import annotations

import collections
import glob
import sys
from pathlib import Path

import backend_testlib as L
import door_backend as B
import numpy as np
import yaml
from PIL import Image
from ur5vla.policy.base import PolicyDone
from ur5vla.types import CameraIntrinsics, Frame, Observation

VLA = Path(__file__).resolve().parents[4] / "ur5-VLA"
BASE = VLA / "runs/verify/20261214-door-ctx-evidence/offline_main.npz"
RUN = Path("/data/ur5VLA-data/20261211-220954_door/ep_000")
CKPT = str(Path(__file__).parent / "runs/ppo_door_v5_half/ckpt_21900.pt")
INTR = {
    "wrist": CameraIntrinsics(607.3008, 607.1533, 324.5818, 233.7083, 640, 480),
    "base": CameraIntrinsics(515.33, 514.68, 308.67, 239.00, 640, 480),
}
DETECTOR = {
    "wrist": {"hue_deg": [185, 212], "sat_min": 0.35, "val_min": 0.20, "min_pixels": 40},
    "base": {"hue_deg": [176, 194], "sat_min": 0.40, "val_min": 0.45, "min_pixels": 15, "max_blobs": 10},
}
OLD_RULES = {
    "max_off_circle_m": 0.015,
    "jump_rate_deg_s": 1e9,
    "range_m": {"wrist": [0.2, 1.2], "base": [0.8, 2.5]},
    "confirm_sightings": 1,
    "start_check": False,
    "running_check": False,
}
NO_START = {"start_check": False}
"""The old rules' run is the old backend's: one sighting confirms, no printer-pose checks. B and C are our defaults with the start check
off, so their steps line up with the baseline's; E has it on."""


def calib(name: str, file: str) -> L.CameraPose:
    doc = yaml.safe_load((VLA / "configs/calibration" / file).read_text())
    if "T_flange_cam" in doc:
        return L.CameraPose(T_flange_cam=np.asarray(doc["T_flange_cam"]), calibrated=True, source=file)
    return L.CameraPose(
        T_base_cam=np.asarray(doc["T_base_cam"]), calibrated=bool(doc.get("calibrated", True)), source=file
    )


def make(old_rules: bool, start_check: bool = False) -> B.DoorBackend:
    params = {
        "tasks": L.tasks(CKPT),
        "printer": {"x": 0.9273, "y": -0.1937, "yaw_deg": 178.26},
        "time_scale": 2.0,
        "clearance_m": None,
        "cameras": {"wrist": {"detector": DETECTOR["wrist"]}, "base": {"fuse": False, "detector": DETECTOR["base"]}},
    }
    if old_rules:
        params.update(OLD_RULES)
    elif not start_check:
        params.update(NO_START)
    be = B.DoorBackend(**params)
    ctx = L.context()
    ctx.intrinsics = INTR
    ctx.camera_poses = {
        "wrist": calib("wrist", "wrist_handeye.yaml"),
        "base": calib("base", "base_overlay_estimate.yaml"),
    }
    be.attach(ctx)
    be.connect()
    if old_rules:  # the old range test was on the ray's distance: give the seam the ray as the optical axis
        sight = B.DoorBackend.sight
        be.sight = lambda camera, origin, direction, t, axis: sight(be, camera, origin, direction, t, direction)
    be.reset()
    return be


def replay(old_rules: bool, index_timing: bool, start_check: bool = False) -> dict:
    be = make(old_rules, start_check)
    ticks = np.load(RUN / "ticks.npz")
    t = ticks["t"] - ticks["t"][0]
    q, grip, ft = ticks["q"], ticks["gripper"], ticks["ft"]
    qd = np.gradient(q, t, axis=0)
    files, tf = {}, {}
    for name in ("wrist", "base"):
        files[name] = sorted(glob.glob(str(RUN / "cameras" / name / "rgb" / "*.jpg")))
        if index_timing:
            idx = np.genfromtxt(
                RUN / "cameras" / name / "index.csv", delimiter=",", names=True, dtype=None, encoding=None
            )
            tf[name] = idx["t_capture"] - ticks["t"][0]
        else:
            tf[name] = np.arange(len(files[name])) / 30.0
    rows = collections.defaultdict(list)
    i_prev, end, holds = 0, None, []
    for ts in np.arange(0.1, t[-1], 0.1):
        i = int(np.searchsorted(t, ts, side="right") - 1)
        images = {}
        for name in files:
            k = int(np.searchsorted(tf[name], ts, side="right") - 1)
            if k >= 0:
                images[name] = Frame(np.asarray(Image.open(files[name][k]).convert("RGB")), None, float(tf[name][k]), k)
        w = slice(i_prev + 1, i + 1)
        obs = Observation(
            images,
            q[i].copy(),
            float(grip[i]),
            None,
            be.task,
            float(t[i]),
            ft[i].copy(),
            qd=qd[i].copy(),
            ft_min=ft[w].min(axis=0),
            ft_max=ft[w].max(axis=0),
        )
        i_prev = i
        if be._fresh:
            be.begin(obs)
        try:
            c = be.infer(obs)
        except PolicyDone as e:
            end = end or (float(ts), str(e), getattr(e, "detail", {}).get("pose"))
            continue
        if c.info.get("hold"):
            holds.append(float(ts))
            continue
        rows["t"].append(t[i])
        for k in ("x", "a", "door_deg", "door_age_s", "closure", "handle_live"):
            rows[k].append(c.info[k])
        for name in files:
            lk = c.info["looks"].get(name) or {}
            rows[f"{name}_found"].append(bool(lk.get("found", False)))
            rows[f"{name}_accepted"].append(bool(lk.get("accepted", False)))
            rows[f"{name}_reason"].append(lk.get("reason") or ("" if lk.get("accepted") else "none"))
            rows[f"{name}_u"].append(lk.get("u", np.nan))
            rows[f"{name}_off"].append(lk.get("off_circle_m", np.nan) if lk.get("off_circle_m") is not None else np.nan)
    out = {k: np.asarray(v) for k, v in rows.items()}
    out["end"] = end
    out["holds"] = holds
    out["verdicts"] = dict(be.runner._counts)
    return out


def compare(name: str, mine: dict, base) -> dict:
    n = min(len(mine["t"]), len(base["t"]))
    d = {}
    d["steps"] = (len(mine["t"]), len(base["t"]))
    for k in ("x", "a", "door_deg", "handle_live", "closure", "door_age_s"):
        d[k] = float(np.abs(mine[k][:n] - base[k][:n]).max())
    dx = np.abs(mine["x"][:n] - base["x"][:n])
    d["x_rows"] = {int(j): float(dx.max(0)[j]) for j in np.argsort(-dx.max(0))[:5] if dx.max(0)[j] > 1e-6}
    d["x_median"] = float(np.median(dx.max(1)))
    d["x_p90"] = float(np.percentile(dx.max(1), 90))
    d["door_median"] = float(np.median(np.abs(mine["door_deg"][:n] - base["door_deg"][:n])))
    d["steps_x_differ"] = int((dx.max(1) > 1e-6).sum())
    wa = mine["wrist_accepted"][:n]
    ba = base["look_wrist_accepted"][:n]
    d["wrist_accepted"] = (int(wa.sum()), int(ba.sum()), int((wa & ba).sum()))
    d["wrist_found"] = (int(mine["wrist_found"][:n].sum()), int(base["look_wrist_found"][:n].sum()))
    return d


def main() -> int:
    base = np.load(BASE)
    print(f"baseline {BASE.name}: {len(base['t'])} steps")
    results = {}
    for tag, old, idx in (
        ("A old rules, 30 fps", True, False),
        ("B new defaults, 30 fps", False, False),
        ("C new defaults, index.csv timing", False, True),
        ("D old rules, index.csv timing", True, True),
    ):
        m = replay(old, idx)
        results[tag] = m
        c = compare(tag, m, base)
        print(f"\n{tag}: steps {c['steps']}, PolicyDone {m['end']}, verdicts {m['verdicts']}")
        print(
            f"  largest difference from the baseline: x {c['x']:.3g}, a {c['a']:.3g}, door_deg {c['door_deg']:.3g}, handle_live {c['handle_live']:.3g}, "
            f"door_age {c['door_age_s']:.3g}; steps where x differs {c['steps_x_differ']}/{min(c['steps'])} (per-step largest: median {c['x_median']:.3g}, p90 {c['x_p90']:.3g}; door_deg median {c['door_median']:.2f}); worst x rows {c['x_rows']}"
        )
        print(
            f"  wrist found (ours, baseline) {c['wrist_found']}; accepted (ours, baseline, both) {c['wrist_accepted']}"
        )
        if not old and not idx:
            n = min(len(m["t"]), len(base["t"]))
            new_only = np.flatnonzero(m["wrist_accepted"][:n] & ~base["look_wrist_accepted"][:n])
            old_only = np.flatnonzero(~m["wrist_accepted"][:n] & base["look_wrist_accepted"][:n])
            print(
                f"  accepted only by ours: {len(new_only)} steps (off-circle 15-30 mm: {int(((m['wrist_off'][new_only] > 0.015) & (m['wrist_off'][new_only] <= 0.03)).sum())}); "
                f"only by the baseline: {len(old_only)} steps, our reasons {dict(collections.Counter(m['wrist_reason'][old_only]))}"
            )
            dd = np.abs(m["door_deg"][:n] - base["door_deg"][:n])
            print(
                f"  door_deg: median difference {np.median(dd):.2f} deg, p95 {np.percentile(dd, 95):.2f}, max {dd.max():.2f}"
            )
            da = np.abs(m["a"][:n] - base["a"][:n]).max(1)
            print(
                f"  action difference per step: median {np.median(da):.3f}, p95 {np.percentile(da, 95):.3f}, max {da.max():.3f}"
            )
    m = replay(False, False, start_check=True)
    print(
        f"\nE new defaults with the start check on, 30 fps: the arm held for {len(m['holds'])} steps "
        f"(at {[round(h, 1) for h in m['holds']]} s of the recording), then {len(m['t'])} policy steps, PolicyDone {m['end']}"
    )
    a = compare("A", results["A old rules, 30 fps"], base)
    ok = a["steps"][0] == a["steps"][1] and a["x"] < 1e-5 and a["a"] < 1e-5
    print("\nOFFLINE BASELINE", "OK" if ok else "FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
