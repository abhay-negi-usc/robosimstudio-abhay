# SPDX-License-Identifier: Apache-2.0
"""Smoke checks of the plate-removal fleet (:mod:`plate_env`), each a subcommand.

    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run python examples/10_ur5_cell/door_rl/check_plate.py expert --worlds 32
    uv run python examples/10_ur5_cell/door_rl/check_plate.py random --worlds 32
    uv run python examples/10_ur5_cell/door_rl/check_plate.py terminals
    uv run python examples/10_ur5_cell/door_rl/check_plate.py timing --worlds 32 64

``expert``: the scripted removal alone, every world's first episode. ``random``: random actions (iid, then one fixed random
direction a world) for 50 steps: no non-finite state, the sheet's faults, and one episode of each way of ending. ``terminals``:
the endings random actions cannot reach (a drop, a timeout), staged from the expert. ``timing``: wall seconds a policy step.
"""

from __future__ import annotations

import argparse
import collections
import time

import numpy as np
import plate_env as P
import x1e_plate as XP
from train_plate import first_episodes, summarise


def fleet(args, worlds: int | None = None, **kw) -> P.PlateFleet:
    return P.PlateFleet(worlds or args.worlds, seed=args.seed, stop_scale=args.stop_scale, flip=args.flip, **kw)


def expert_check(args) -> None:
    env = fleet(args, max_steps=args.max_steps)
    spent = {"reset": 0.0, "measure": 0.0, "steps": 0}
    reset = env._reset_worlds

    def timed_reset(worlds):
        t0 = time.time()
        reset(worlds)
        spent["reset"] += time.time() - t0
        print(f"step {spent['steps']}: reset of {len(worlds)} worlds took {time.time() - t0:.1f} s", flush=True)

    def act(e, o):
        spent["steps"] += 1
        if spent["steps"] % 50 == 0:
            print(f"step {spent['steps']}: {time.time() - t:.0f} s", flush=True)
        return e.expert.action()

    env._reset_worlds = timed_reset
    t = time.time()
    rows = first_episodes(env, act)
    print(f"resets {spent['reset']:.0f} s")
    print(
        f"wall {time.time() - t:.0f}s; start redraws {int(env.redraws.sum())} (worlds redrawn {int((env.redraws > 0).sum())})"
    )
    print(summarise(rows))
    ends = collections.Counter(P.End(int(r["end"])).name for r in rows)
    print("ends:", dict(ends))
    won = [r for r in rows if r["success"]]
    print(
        f"steps to success: median {np.median([r['steps'] for r in won]) if won else float('nan'):.0f}, max {max([r['steps'] for r in won], default=0)}"
    )
    print(f"pinch at command 1 (N): median {np.median([r['pinch'] for r in rows]):.1f}")
    print("world p0 door end steps F_raw T_raw F_contact T_contact where")
    for i, r in enumerate(rows):
        print(
            f"{i:3d} {r['p0']:8.0f} {r['door_deg']:6.1f} {P.End(int(r['end'])).name:16s} {int(r['steps']):4d} "
            f"{r['f_peak']:6.1f} {r['t_peak']:5.2f} {r['f_peak_contact']:6.1f} {r['t_peak_contact']:5.2f} {r['end_pair']}{r['end_axis']}"
        )


def random_check(args) -> None:
    rng = np.random.default_rng(args.seed)
    for name in ("iid", "lunge"):
        env = fleet(args)
        obs, critic = env.reset()
        direction = rng.uniform(-1, 1, (env.n, 7))
        seen: dict[str, dict] = {}
        counts: collections.Counter = collections.Counter()
        faults = 0
        for _ in range(50):
            a = (
                rng.uniform(-1, 1, (env.n, 7))
                if name == "iid"
                else np.clip(direction + 0.1 * rng.normal(size=direction.shape), -1, 1)
            )
            obs, critic, rew, done, trunc, info = env.step(a)
            assert np.isfinite(obs).all() and np.isfinite(critic).all() and np.isfinite(rew).all(), "non-finite output"
            faults += int(info["plate_fault"].sum())
            for w in np.flatnonzero(done | trunc):
                end = P.End(int(info["end"][w])).name
                counts[end] += 1
                seen.setdefault(
                    end,
                    {
                        k: info[k][w]
                        for k in (
                            "steps",
                            "end_phase",
                            "end_pair",
                            "end_axis",
                            "end_hand",
                            "door_deg",
                            "f_peak",
                            "t_peak",
                        )
                    },
                )
        print(
            f"{name}: 50 steps, {env.n} worlds, no non-finite value; plate faults {faults}; episodes ended {dict(counts)}"
        )
        for end, row in seen.items():
            print(f"   {end}: step {int(row['steps'])}, phase {P.Phase(int(row['end_phase'])).name}, {row['end_pair']}{row['end_axis']}, "
                  f"hand {np.round(row['end_hand'], 3).tolist()} (printer frame), door {row['door_deg']:.0f}, |F| {row['f_peak']:.1f} N |T| {row['t_peak']:.2f} N m")  # fmt: skip


def terminals_check(args) -> None:
    """A drop (the expert's hold opened once the plate is peeled) and a timeout (a one-step cap)."""
    env = fleet(args, worlds=args.worlds, max_steps=P.MAX_STEPS)
    env.reset()
    release = np.zeros(env.n, dtype=bool)
    got: dict[int, dict] = {}
    for _ in range(env.max_steps):
        a = env.expert.action()
        release |= env.phase >= P.Phase.PEELED
        a[release, 6] = -1.0
        _, _, _, done, trunc, info = env.step(a)
        for w in np.flatnonzero(done | trunc):
            got.setdefault(int(w), {k: v[w] for k, v in info.items() if not k.startswith("final")})
        if len(got) == env.n:
            break
    print("expert, hand opened once the plate is peeled:", summarise(list(got.values())))
    for w, r in list(got.items())[:2]:
        print(
            f"   world {w}: {P.End(int(r['end'])).name} at step {int(r['steps'])}, {r['end_pair']}{r['end_axis']}, "
            f"|F| {r['f_peak']:.1f} N |T| {r['t_peak']:.2f} N m, plate lift {r['end_plate_lift']:.3f} m"
        )
    env = fleet(args, worlds=args.worlds, max_steps=3)
    env.reset()
    _, _, _, done, trunc, info = env.step(np.zeros((env.n, 7)))
    for _ in range(2):
        _, _, _, done, trunc, info = env.step(np.zeros((env.n, 7)))
    print("max_steps 3:", dict(collections.Counter(P.End(int(e)).name for e in info["end"][done | trunc])))


def clearance_check(args) -> None:
    """The device clearance against :meth:`x1e_plate.Clearance.measure` on the host, at the fleet's drawn starts."""
    env = fleet(args)
    env.reset()
    bq = env.sim.pipeline.state_0.body_q.numpy().reshape(env.n, -1, 7)
    host = XP.Clearance(env.rig)
    k = min(env.n, 4)
    t = time.time()
    flat = bq.reshape(-1, 7)
    ref = np.array([min(m[0], m[2]) for m in (host.measure(flat, w) for w in range(k))])
    t_host = (time.time() - t) / k
    t = time.time()
    dev = env._clearance_gpu.arm_distance(bq)
    t_dev = time.time() - t
    print(f"host {np.round(ref, 4).tolist()} ({t_host:.1f} s a world)")
    print(
        f"device {np.round(dev[:k], 4).tolist()} (all {env.n} worlds {t_dev:.2f} s); max error {np.abs(ref - dev[:k]).max():.2e}"
    )


PEEL_AT = 212
"""The policy step the timing check starts the peel's timing at: the first pinch's lift is under way (steps 216 to 245)."""


def timing_check(args) -> None:
    for n in args.worlds_list:
        env = P.PlateFleet(n, seed=args.seed, stop_scale=args.stop_scale, flip=args.flip)
        t = time.time()
        env.reset()
        print(f"{n} worlds: reset {time.time() - t:.1f} s")
        for _ in range(3):
            env.step(env.expert.action())
        marks = {"approach": 20, "peel": 25}
        seen = 3
        for name, steps in marks.items():
            while seen < (PEEL_AT if name == "peel" else 3):
                env.step(env.expert.action())
                seen += 1
            t = time.time()
            for _ in range(steps):
                env.step(env.expert.action())
            seen += steps
            dt = (time.time() - t) / steps
            print(
                f"{n} worlds, {name} (steps {seen - steps}-{seen}): {dt:.2f} s a policy step ({n / dt:.1f} world-steps/s), the expert running",
                flush=True,
            )
        del env


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("check", choices=("expert", "random", "terminals", "timing", "clearance"))
    ap.add_argument("--worlds", type=int, nargs="+", default=[32])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-steps", type=int, default=P.MAX_STEPS)
    ap.add_argument(
        "--stop-scale",
        type=float,
        default=1.0,
        help="the protective stop's limits as a multiple of the real ones (diagnosis)",
    )
    ap.add_argument("--flip", action="store_true", help="the expert's tool turned half a turn about its z")
    ap.add_argument("--steps", type=int, default=20)
    args = ap.parse_args()
    args.worlds_list = args.worlds
    args.worlds = args.worlds[0]
    {
        "expert": expert_check,
        "random": random_check,
        "terminals": terminals_check,
        "timing": timing_check,
        "clearance": clearance_check,
    }[args.check](args)


if __name__ == "__main__":
    main()
