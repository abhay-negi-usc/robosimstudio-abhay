# SPDX-License-Identifier: Apache-2.0
"""Replays recorded real runs through ``DoorBackend``'s detector, checks and estimator, against what ur5-VLA's old ``door`` backend
logged at the time (its detections, accepted flags, door angle and inputs).

    uv run python examples/10_ur5_cell/door_rl/test_real_replay.py [run_dir ...]      # default: the 2026-12-11 door runs

Per recorded chunk: the frames it used (``chunks.jsonl`` ``frames``: camera, seq, capture time) are read from the run's jpgs and
put through ``DoorBackend.infer`` as an ``Observation`` (joints, gripper, qd, the Axia80 reading and the extremes of its window
from ``ticks.npz``). The arm followed the logged targets, so after each step the backend is given the logged action and
chain step (teacher forcing): a difference in the inputs is then from the sightings (or the wrench), not from a diverged action.
What differs from the old backend by design: the off-path tolerance (30 mm, was 15), the range as camera-frame depth (was the
distance), the jump gate (new), the base camera's range (0.30-2.50 m, was 0.8-2.5), jpg decoding (the run recorded jpgs).
"""

from __future__ import annotations

import collections
import json
import sys
from pathlib import Path

import backend_testlib as L
import cv2
import numpy as np
from ur5vla.policy.base import PolicyDone
from ur5vla.types import CameraIntrinsics, Frame, Observation

CKPT = str(Path(__file__).parent / "runs/ppo_door_v5_half/ckpt_21900.pt")
RUNS = sorted(Path("/data/ur5VLA-data").glob("20261211-*_door*"))


def load(run: Path):
    ep = run / "ep_000"
    if not ep.is_dir():
        return None
    meta = json.loads((ep / "meta.json").read_text())
    chunks = [json.loads(line) for line in (ep / "chunks.jsonl").read_text().splitlines()]
    return ep, meta, chunks, np.load(ep / "ticks.npz")


def backend_for(meta: dict, start_check: bool = False):
    md = meta["policy_info"]["metadata"]
    cams = {}
    for name, c in md["cameras"].items():
        d = c["detector"]
        cams[name] = {
            "fuse": c["fuse"],
            "detector": {
                k: d[k] for k in ("hue_deg", "sat_min", "val_min", "min_pixels", "max_blobs", "edge_margin_px")
            },
        }
    p = md["printer"]
    # the run's own calibrations, as ur5-VLA's CameraPose will serve them
    poses = {
        n: L.CameraPose(
            **({"T_flange_cam": np.asarray(c["T"])} if c["mount"] == "arm" else {"T_base_cam": np.asarray(c["T"])}),
            calibrated=c["calibrated"],
            source=c["calibration"],
        )
        for n, c in md["cameras"].items()
    }
    ctx = L.context()
    ctx.camera_poses = poses
    ctx.intrinsics = {
        n: CameraIntrinsics(i["fx"], i["fy"], i["cx"], i["cy"], i["width"], i["height"])
        for n, i in meta["camera_intrinsics"].items()
    }
    ctx.tool_mass_kg, ctx.tool_com_m = md["tool"]["mass_kg"], np.array(md["tool"]["com_m"])
    ctx.ft_tare_q = np.radians(md["tool"]["tare_q_deg"])
    import door_backend as B

    be = B.DoorBackend(
        tasks=L.tasks(CKPT),
        printer=p,
        cameras=cams,
        time_scale=float(md["time_scale"]),
        clearance_m=None,
        start_check=start_check,
    )  # by default no hold: teacher forcing replays the recorded arm (test_pose_check.py replays with the check)
    be.attach(ctx)
    be.connect()
    return be


def replay(run: Path) -> dict | None:
    got = load(run)
    if got is None:
        return None
    ep, meta, chunks, ticks = got
    be = backend_for(meta)
    be.reset()
    tt = ticks["t"]
    seen = collections.defaultdict(lambda: None)
    rows = collections.defaultdict(list)
    ev = collections.Counter()
    t_prev = -np.inf
    first_done = None
    for i, c in enumerate(chunks):
        t = c["t_obs"]
        k = int(np.searchsorted(tt, t, side="right")) - 1
        win = (tt > t_prev) & (tt <= t)
        t_prev = t
        images = {}
        for name, f in c["frames"].items():
            if f["seq"] == seen[name]:
                continue
            seen[name] = f["seq"]
            bgr = cv2.imread(str(ep / "cameras" / name / "rgb" / f"{f['seq']:08d}.jpg"))
            images[name] = Frame(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), None, f["t_capture"], f["seq"])
        lo = ticks["ft_min"][win].min(0) if win.any() else ticks["ft_min"][k]
        hi = ticks["ft_max"][win].max(0) if win.any() else ticks["ft_max"][k]
        obs = Observation(
            images=images,
            q=np.asarray(c["obs_q"]),
            gripper=c["obs_gripper"],
            wrench=None,
            prompt=be.task,
            t=t,
            ft=ticks["ft"][k],
            qd=ticks["qd"][k],
            ft_min=lo,
            ft_max=hi,
            held=bool(c["info"]["held"]),
        )
        if be._fresh:
            be.begin(obs)
        try:
            out = be.infer(obs)
        except PolicyDone as e:
            first_done = first_done or (i, str(e), be.runner.door_estimate()[0])
            be.runner.obs.last_action = np.asarray(c["info"]["a"])  # carry on, to compare the rest
            continue
        # teacher forcing: the arm ran the logged action
        be.chunk_refused()
        a = np.asarray(c["info"]["a"])
        be.runner.obs.note_action(a)
        be.runner.chain.step(np.asarray(c["obs_q"]), a)
        x_old, x_new = np.asarray(c["info"]["x"]), out.info["x"]
        rows["dx"].append(np.abs(x_old - x_new))
        rows["door_old"].append(c["info"]["door_deg"])
        rows["door_new"].append(out.info["door_deg"])
        for name, old in c["info"]["look"].items():
            new = out.info["looks"].get(name)
            if new is None:
                continue
            ev[name, "frames"] += 1
            ev[name, "old found"] += bool(old["found"])
            ev[name, "new found"] += bool(new["found"])
            if not (old["found"] and new["found"]):
                continue
            same = abs(old["u"] - new["u"]) < 1.5 and abs(old["v"] - new["v"]) < 1.5
            ev[name, "same blob"] += same
            ev[name, "old accepted"] += bool(old["accepted"])
            ev[name, "new accepted"] += bool(new["accepted"])
            if old["accepted"] and new["accepted"]:
                ev[name, "both accepted"] += 1
                rows[name + "_dpoint"].append(
                    float(np.linalg.norm(np.asarray(old["point"]) - np.asarray(new["point"])))
                )
            elif new["accepted"]:
                ev[name, "only new accepted"] += 1
                rows[name + "_only_new"].append((i, 1000 * new["off_circle_m"], old.get("why", "")))
            elif old["accepted"]:
                ev[name, "only old accepted"] += 1
                rows[name + "_only_old"].append((i, new.get("reason"), new.get("off_circle_m"), new.get("depth_m")))
    return {
        "run": run.name,
        "meta": meta,
        "n": len(chunks),
        "ev": ev,
        "rows": rows,
        "done": first_done,
        "verdicts": dict(be.runner._counts),
    }


def main(runs: list[Path]) -> None:
    for run in runs:
        r = replay(run)
        if r is None:
            print(f"{run.name}: no episode recorded")
            continue
        res = r["meta"]["outcome"]["result"]
        print(
            f"\n== {run.name}  {r['n']} chunks, ended {res['end_reason']}, time_scale {r['meta']['policy_info']['metadata']['time_scale']}"
        )
        ev, rows = r["ev"], r["rows"]
        for cam in ("wrist", "base"):
            if ev[cam, "frames"]:
                keys = [
                    "frames",
                    "old found",
                    "new found",
                    "same blob",
                    "old accepted",
                    "new accepted",
                    "both accepted",
                    "only new accepted",
                    "only old accepted",
                ]
                print(f"  {cam:5s}: " + ", ".join(f"{k} {ev[cam, k]}" for k in keys))
                dp = rows.get(cam + "_dpoint")
                if dp:
                    print(
                        f"         accepted by both: point differs median {1000 * np.median(dp):.2f} mm, max {1000 * np.max(dp):.2f} mm"
                    )
                for i, off, why in rows.get(cam + "_only_new", [])[:6]:
                    print(f"         only new accepted, chunk {i}: {off:.1f} mm off the circle; old said: {why!r}")
                for i, why, off, dep in rows.get(cam + "_only_old", [])[:6]:
                    print(
                        f"         only old accepted, chunk {i}: new says {why}, off {None if off is None else round(1000 * off, 1)} mm, depth {dep}"
                    )
        if rows["dx"]:
            dx = np.array(rows["dx"])
            dd = np.abs(np.array(rows["door_old"]) - np.array(rows["door_new"]))
            print(
                f"  door angle old vs new: median {np.median(dd):.2f} deg, p95 {np.percentile(dd, 95):.2f}, max {dd.max():.2f}; chunks with it equal (<0.01 deg): {int((dd < 0.01).sum())}/{len(dd)}"
            )
            worst = dx.max(0)
            print(
                f"  inputs, largest difference per chunk: median {np.median(dx.max(1)):.3g}, max {dx.max():.3g}; chunks within 1e-3: {int((dx.max(1) < 1e-3).sum())}/{len(dx)}"
            )
            bad = {int(j): float(worst[j]) for j in np.argsort(-worst)[:6] if worst[j] > 1e-3}
            print(f"  inputs by index where they differ most (index: max diff): {bad}")
        print(f"  verdicts (fused cameras): {r['verdicts']};  PolicyDone: {r['done']}")


if __name__ == "__main__":
    main([Path(a) for a in sys.argv[1:]] or RUNS)
