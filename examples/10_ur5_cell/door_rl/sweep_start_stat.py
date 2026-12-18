# SPDX-License-Identifier: Apache-2.0
"""What the start check measures in the simulator, for printer-pose errors of known size.

    uv run python sweep_start_stat.py <ckpt> [worlds] [seed]

At each episode's start pose the wrist camera looks for the shut handle. The configured printer pose is wrong by a set amount along
the camera's line of sight, across it, or in yaw. The start check's statistic is, per episode, the median of three frames'
:meth:`PrinterPose.shut_offset`. Prints its quartiles and the share over each threshold, per error.

Two noise models. ``training``: the training's own (the configured handle wrong by 8 mm per axis and the camera's look by 8 mm per
axis, both in 3D; the height's share is amplified along the sight line by 1 / tan(elevation), 1.5x at the start pose, so the statistic is wide at zero
error). ``clean``: the configured pose exactly the true one before the error is put in (the table's height too) and the look 3 mm
per axis (the recordings' frame-to-frame spread is 2-3 mm). Yaw is a turn about the printer's ORIGIN (the real config's
parametrisation: origin and yaw), so it moves the handle 2.6 mm per degree; in the ``training`` rows it is ``yaw_seen`` alone.
"""

from __future__ import annotations

import sys

import backend_testlib as L
import door_env_free as F
import door_policy_runtime as RT
import numpy as np
import torch

ckpt = sys.argv[1]
n = int(sys.argv[2]) if len(sys.argv) > 2 else 256
seed = int(sys.argv[3]) if len(sys.argv) > 3 else 5501
ck = torch.load(ckpt, map_location="cuda:0", weights_only=False)
env = L.free_env(ck, n, seed=seed)
rng = np.random.default_rng(seed)
THR = (0.015, 0.020, 0.025, 0.030, 0.040)
KINDS = (("along", (0, 1, 2, 3, 4, 6)), ("across", (0, 1, 2, 3, 4, 6)), ("yaw", (0, 2, 4, 6, 9)))
print(
    f"{ckpt}: statistic = median of 3 frames' horizontal offset of the shut handle from the configured pose [mm]; {2 * n} episodes per row"
)
for noise in ("training", "clean"):
    print(f"-- {noise} noise")
    print(
        f"{'kind':7s} {'err':>5s}  {'p5':>5s} {'p25':>5s} {'median':>6s} {'p75':>5s} {'p95':>5s}   share over "
        + " ".join(f"{1000 * t:.0f}mm" for t in THR)
    )
    look_sigma = env.handle_noise if noise == "training" else 0.003
    for kind, values in KINDS:
        for v in values:
            stat = []
            for _ in range(2):
                env.reset()
                cam = (F.fk_frames(env.joint_q[:, env.arm].copy())[-1] @ env.T_flange_cam)[:, :3, 3]
                truth = env.handle_pos.copy()  # the shut handle, true
                sign = rng.choice([-1.0, 1.0], n)
                poses = []
                for w in range(n):
                    true_pose = L.printer_true(env.place[w])
                    if noise == "training":
                        seen, yaw = env.handle_seen[w].copy(), float(env.yaw_seen[w])
                        if kind == "yaw":
                            yaw += sign[w] * np.radians(v)
                        else:
                            d = truth[w] - cam[w]
                            d[2] = 0.0
                            d /= np.linalg.norm(d)
                            d = d if kind == "along" else np.array([-d[1], d[0], 0.0])
                            seen += sign[w] * v / 100.0 * d
                        poses.append(L.printer_known(seen, yaw))
                    elif kind == "yaw":
                        poses.append(RT.PrinterPose(true_pose.origin, true_pose.yaw + sign[w] * np.radians(v)))
                    else:
                        d = truth[w] - cam[w]
                        d[2] = 0.0
                        d /= np.linalg.norm(d)
                        d = d if kind == "along" else np.array([-d[1], d[0], 0.0])
                        poses.append(RT.PrinterPose(true_pose.origin + sign[w] * v / 100.0 * d, true_pose.yaw))
                for w in range(n):
                    offs = []
                    for _k in range(3):
                        look = truth[w] + rng.normal(
                            0.0, look_sigma, 3
                        )  # the camera's look: the handle where it is, with noise
                        dirv = look - cam[w]
                        offs.append(poses[w].shut_offset(cam[w], dirv / np.linalg.norm(dirv)))
                    stat.append(float(np.median(offs)))
            s = np.array(stat) * 1000
            q5, q25, q50, q75, q95 = np.percentile(s, [5, 25, 50, 75, 95])
            print(
                f"{kind:7s} {v:>5g}  {q5:5.1f} {q25:5.1f} {q50:6.1f} {q75:5.1f} {q95:5.1f}   "
                + " ".join(f"{100 * float((s > 1000 * t).mean()):5.0f}%" for t in THR),
                flush=True,
            )
