# SPDX-License-Identifier: Apache-2.0
"""A chunk from ``DoorBackend.infer`` is due when inference ends, not when its observation was taken.

    UR5VLA_SRC=<ur5-VLA src> uv run python examples/10_ur5_cell/door_rl/test_chunk_timing.py

ur5-VLA plays a chunk's step 0 at ``ActionChunk.t_start``. Stamped with the observation's time, a chunk lands late by the
inference time; the arm then hurries to catch up and the joint-speed stop ends the run (the 2026-12-11 fix in ur5-VLA, whose
test went with its old door backend). Here inference is made to take :data:`LAG` on the backend's clock, and the chunk must
start at the clock after it, for a policy step and for a start-check hold alike. Sim-free: 26400 on the CPU, its action fixed.
"""

from __future__ import annotations

import sys
from pathlib import Path

import backend_testlib as L
import door_policy_runtime as RT
import numpy as np

HERE = Path(__file__).resolve().parent
C26400 = str(HERE / "runs/ppo_door_v9_ring/candidate_26400.pt")
Q0 = np.radians([-19.49, -42.49, -91.12, -72.28, 93.36, -3.33])
LAG = 0.25
"""How long inference takes here [s] on the backend's clock."""


def first_chunk(start_check: bool):
    be = L.make_backend(C26400, RT.PrinterPose.nominal(), start_check=start_check)
    be.runner.policy.act = lambda x: np.full(RT.ACT_DIM, 0.1)
    clock = [L.T0]
    be.now = lambda: clock[0]
    step = be.runner.step

    def slow_step(*args, **kwargs):
        clock[0] += LAG
        return step(*args, **kwargs)

    be.runner.step = slow_step
    obs = L.observation(be, Q0, 0.0, L.T0)
    be.begin(obs)
    return be.infer(obs), obs, clock[0]


def main() -> int:
    ok = True
    for start_check, kind in ((False, "policy step"), (True, "start-check hold")):
        chunk, obs, done_at = first_chunk(start_check)
        held = bool(chunk.info.get("hold"))
        good = held == start_check and chunk.t_start == done_at and chunk.t_start - obs.t == LAG
        ok &= good
        print(
            f"  {'ok  ' if good else 'FAIL'} {kind}: observation at {obs.t - L.T0:.2f} s, inference done at "
            f"{done_at - L.T0:.2f} s, chunk starts at {chunk.t_start - L.T0:.2f} s"
        )
    print("CHUNK TIMING", "OK" if ok else "FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
