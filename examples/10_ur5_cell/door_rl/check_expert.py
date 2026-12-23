"""Scratch: does the clean demo's tracker, through the free fleet's action (bounded speeds and lead), open the door?"""

import sys
import time

import door_env_free as F
import numpy as np

n = int(sys.argv[1]) if len(sys.argv) > 1 else 32
share = float(sys.argv[2]) if len(sys.argv) > 2 else 0.0
place = float(sys.argv[3]) if len(sys.argv) > 3 else 0.0
env = F.FreeDoorFleet(num_worlds=n, demo_start_share=share, place_scale=place)
obs, _ = env.reset()
tau = env.clean_t[env.start_k].copy()
rows, t0 = [], time.time()
clip = []
while len(rows) < n:
    a = env.expert(tau)
    clip.append(np.mean(np.abs(a[:, :6]) >= 0.999))
    obs, _, r, done, trunc, info = env.step(a)
    tau += 0.1
    for w in np.flatnonzero(done | trunc):
        rows.append(
            (
                bool(info["success"][w]),
                bool(info["true_success"][w]),
                float(info["best_door_deg"][w]),
                float(info["peak_force_n"][w]),
                float(info["peak_torque_nm"][w]),
                float(info["points"][w]),
                int(info["steps"][w]),
                float(info["peak_arm_n"][w]),
                float(info["peak_self_n"][w]),
                float(env.joint_q[w, env.drivers[0]]),
            )
        )
    ended = np.flatnonzero(done | trunc)
    tau[ended] = env.clean_t[env.start_k[ended]]
r = np.array(rows, dtype=float)
print(
    f"{len(r)} episodes in {time.time() - t0:.0f} s; success {r[:, 0].mean():.2f} true {r[:, 1].mean():.2f}; best door "
    f"median {np.median(r[:, 2]):.1f}; peak F median {np.median(r[:, 3]):.0f} N, tau {np.median(r[:, 4]):.2f} N m; points "
    f"{r[:, 5].mean():.0f}; steps median {np.median(r[:, 6]):.0f}; arm on printer median {np.median(r[:, 7]):.1f} N, "
    f"over {F.E.ARM_LIMIT:.0f} N {np.mean(r[:, 7] > F.E.ARM_LIMIT):.2f}; actions clipped {np.mean(clip):.3f}"
)
print(
    f"self-contact median {np.median(r[:, 8]):.2f} N, max {r[:, 8].max():.2f} N, over {F.E.SELF_LIMIT:.0f} N "
    f"{np.mean(r[:, 8] > F.E.SELF_LIMIT):.2f}; gripper driver at the end: median {np.median(r[:, 9]):.3f} rad "
    f"(closed is {env.grip_closed}); self_collide {env.self_collide}"
)
print("capture:", "graph" if env.pipeline.captured else f"eager ({env.pipeline.capture_error})")
