# SPDX-License-Identifier: Apache-2.0
"""Episode 8 without the operator's wander: a direct approach spliced onto the rest of the demo.

    uv run python examples/10_ur5_cell/door_rl/clean_demo.py

From 4 to 13 s of the demo the operator swings the hand in to 44 cm from the handle, back out to 65 cm
and round 50 degrees of wrist, before the direct approach starts at 13.5 s. This keeps the demo's start
pose and everything from 13 s on, and puts between them one minimum-jerk move in joint space, the
gripper opened first:

* 0 to 0.5 s: the start pose held, the gripper opening;
* 0.5 to 6.5 s: the joints from the start pose to the demo's at 13.0 s;
* 6.5 s on: the demo from 13.0 s, unchanged.

Writes ``demo_clean.npz`` (``t``, ``q``, ``g`` at 50 Hz) and ``demo_clean_states.npz``: one world's whole
state (every joint coordinate and rate) every control step of the clean path played in the twin, with
the door's angle and the TCP's distance from the handle -- the states the free policy's episodes may
start from part-way.
"""

from __future__ import annotations

import door_env as E
import numpy as np
import printer_door as P

HERE = E.HERE
HOLD, MOVE, JOIN = 0.5, 6.0, 13.0


def clean_path() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    demo = E.Demo.load()
    dt = E.CTRL_DT
    q0 = demo.q[0]
    j = int(round(JOIN / dt))
    q1 = demo.q[j]
    n_hold, n_move = int(round(HOLD / dt)), int(round(MOVE / dt))
    s = np.linspace(0.0, 1.0, n_move + 1)[1:]
    blend = 10 * s**3 - 15 * s**4 + 6 * s**5  # minimum jerk
    q = np.concatenate([np.repeat(q0[None], n_hold, 0), q0 + blend[:, None] * (q1 - q0), demo.q[j + 1 :]])
    g = np.concatenate([np.zeros(n_hold + n_move), demo.g[j + 1 :]])
    t = np.arange(len(q)) * dt
    return t, q, g


def main() -> None:
    t, q, g = clean_path()
    p, _ = E.tcp_pose(q)
    v = np.linalg.norm(np.gradient(p, E.CTRL_DT, axis=0), axis=1)
    m = t <= HOLD + MOVE
    print(
        f"clean path: {t[-1]:.1f} s (the demo {E.Demo.load().t[-1]:.1f}); the move: TCP from {p[0].round(3)} to "
        f"{p[m][-1].round(3)}, peak {v[m].max():.2f} m/s, lowest TCP {p[m][:, 2].min():.3f} m in base "
        f"(table at {P.TABLE_Z_IN_BASE})"
    )
    np.savez(HERE / "demo_clean.npz", t=t, q=q, g=g, hold=HOLD, move=MOVE, join=JOIN)

    # The clean path in one world of the twin: its states, every control step.
    env = E.DoorFleet(num_worlds=1, reward="staged")
    jq = env._start_row.copy()
    jq[env.arm] = q[0]
    env._write_state(jq.astype(np.float32), np.zeros(env.dpw, dtype=np.float32))
    for _ in range(25):
        env._write_arm_targets(q[:1], g[:1])
        env.sim.step_teleop()
    rows_q, rows_qd, door, dist = [], [], [], []
    from robosimstudio.core.streams import reading

    h = P.handle_centre()
    for k in range(len(t)):
        env.t_ref[:] = t[k]
        env._write_arm_targets(q[k : k + 1], g[k : k + 1])
        env.sim.step_teleop()
        with reading():
            a = env.pipeline.state_0.joint_q.numpy().copy()
            b = env.pipeline.state_0.joint_qd.numpy().copy()
        rows_q.append(a)
        rows_qd.append(b)
        door.append(np.degrees(a[env.door]))
        dist.append(float(np.linalg.norm(E.tcp_pose(a[None, env.arm])[0][0] - h)))
    door, dist = np.array(door), np.array(dist)
    np.savez(
        HERE / "demo_clean_states.npz",
        t=t,
        joint_q=np.array(rows_q),
        joint_qd=np.array(rows_qd),
        door_deg=door,
        handle_dist=dist,
        q_cmd=q,
        g_cmd=g,
    )
    for s in (5.0, 10.0, 15.0, 20.0, 23.0, 28.0, 32.0, 37.0, t[-1]):
        i = min(int(round(s / E.CTRL_DT)), len(t) - 1)
        print(
            f"t {s:5.1f} (demo {s + JOIN - HOLD - MOVE:5.1f}): door {door[i]:5.1f} deg, TCP {dist[i]:.3f} m from the handle"
        )


if __name__ == "__main__":
    main()
