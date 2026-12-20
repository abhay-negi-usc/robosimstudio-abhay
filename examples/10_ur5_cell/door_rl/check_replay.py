"""The fleet against the live page's replay: zero residual, the demo's pace, no limits -- does every world
open the door as the single-world twin did, and read the same forces?"""

import sys
import time

import door_env as E
import numpy as np

n = int(sys.argv[1]) if len(sys.argv) > 1 else 16
limits = len(sys.argv) > 2 and sys.argv[2] == "limits"
if not limits:
    E.F_LIMIT, E.TAU_LIMIT = 1e9, 1e9
env = E.DoorFleet(num_worlds=n, pace_fixed=1.0)
obs, critic = env.reset()
t0 = time.time()
door, fmax, tmax, ended = [], [], [], None
for k in range(int((E.T_END - E.T_START) / (E.CTRL_DT * E.DECIMATION))):
    obs, critic, r, done, trunc, info = env.step(np.zeros((n, 5)))
    door.append(info["door_deg"].copy())
    fmax.append(env.u_period[:, 0] * E.F_LIMIT)
    tmax.append(env.u_period[:, 1] * E.TAU_LIMIT)
    if ended is None and (done | trunc).any():
        ended = (k, info["success"].sum(), info["failed"].sum(), round(float(info["door_deg"].max()), 1))
wall = time.time() - t0
door, fmax, tmax = map(np.array, (door, fmax, tmax))
t = E.T_START + (np.arange(len(door)) + 1) * E.CTRL_DT * E.DECIMATION


def at(s):
    return door[np.searchsorted(t, s)]


print(
    f"{n} worlds, {len(t)} policy steps in {wall:.1f} s wall: {n * (t[-1] - E.T_START) / wall:.0f} world-seconds per second"
)
for s in (25, 31, 36, 45, 52.4):
    d = at(s)
    print(f"door @{s}: mean {d.mean():.1f}  min {d.min():.1f}  max {d.max():.1f}")
for lo, hi in ((20, 25), (25, 31), (31, 36), (37, 50)):
    m = (t >= lo) & (t < hi)
    print(
        f"{lo}-{hi} s: peak |F_axis| world-mean {fmax[m].max(0).mean():.0f} N (min {fmax[m].max(0).min():.0f}, max {fmax[m].max(0).max():.0f}); "
        f"peak |tau_axis| {tmax[m].max(0).mean():.2f} N m"
    )
print("first end:", ended)
print("page (one world, from 0 s): door @25 3.8 @31 1.6 @36 16.7 @45 58.0 end 84.6 | peaks 73 / 119 / 51 / 61 N")
