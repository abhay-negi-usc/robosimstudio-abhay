# SPDX-License-Identifier: Apache-2.0
"""Holds ``door_backend.DoorBackend`` (and the runtime under it) to the training code: on simulated rollouts of a checkpoint,
the backend's inputs (69, or a closer's 75), joint targets and actions must be the training environment's and network's, from the
same state, with the camera's looks put in through the backend's seam (``sight``) and the rest as ``Observation``s. A closer
checkpoint (``args.close``) runs in its own training environment: open-door starts, the hand-over's among them.

    uv run python examples/10_ur5_cell/door_rl/test_runtime_parity.py runs/ppo_door_v5_aware/latest.pt
"""

from __future__ import annotations

import sys

import door_env as E
import door_env_free as F
import door_policy_runtime as RT
import numpy as np
import torch
from train_door import ActorCritic

ckpt = sys.argv[1] if len(sys.argv) > 1 else "runs/ppo_door_v5_aware/latest.pt"
n, steps = 16, 60
E.F_NOISE, E.TAU_NOISE = 0.0, 0.0  # the environment's sensor noise is the training's, not the cell's
ck = torch.load(ckpt, map_location="cpu", weights_only=False)
if ck["settings"]["args"].get("close"):
    import backend_testlib as L

    a_ = ck["settings"]["args"]
    env = L.free_env(
        ck, n, seed=3, close=True, abs_obs=bool(a_.get("abs_obs")), close_start_share=0.6,
        ring_scale=float(ck.get("ring_scale", 0.0)), start_spread=float(ck.get("start_spread", 0.0)),
    )  # fmt: skip
    _reset_worlds = env._reset_worlds

    def _reset_known(worlds):
        """The world's own arm speed gain and sensor bias (``rand``) are the real cell's, unknown to the runtime: off here."""
        _reset_worlds(worlds)
        env.vgain[worlds], env.ft_bias[worlds] = 1.0, 0.0

    env._reset_worlds = _reset_known
    F.BASE_HANDLE_NOISE = 0.0  # the base camera's measurement noise: a sighting on the circle is the sim's handle
else:
    env = F.FreeDoorFleet(
        num_worlds=n, seed=3, demo_start_share=0.2, scatter_share=0.3, place_scale=1.0, aware=True,
        ring_scale=float(ck.get("ring_scale", 0.0)), start_spread=float(ck.get("start_spread", 0.0)),
        wide_place=float(ck.get("wide_place", 0.0)), abs_obs=bool(ck["settings"]["args"].get("abs_obs")),
        place_up=float(ck["settings"]["args"].get("place_up", 0.0)),
        ring_radius=tuple(ck["settings"].get("RING_RADIUS", F.RING_RADIUS)),
    )  # fmt: skip
ac = ActorCritic(ck["model"]["actor.0.weight"].shape[1], ck["model"]["critic.0.weight"].shape[1], 7)
ac.load_state_dict(ck["model"])
policy = RT.Policy(ckpt)
env.upeak_cap = policy.upeak_cap  # a checkpoint trained with --upeak-cap sees the capped input

# The constants the runtime copies, against the training's.
import printer_door

origin, yaw0 = printer_door.placement()
checks = {
    "DH": np.allclose(RT.DH_D, E.DH_D) and np.allclose(RT.DH_A, E.DH_A) and np.allclose(RT.DH_ALPHA, E.DH_ALPHA),
    "TCP": RT.TCP == E.TCP,
    "limits": (RT.F_LIMIT, RT.TAU_LIMIT) == (E.F_LIMIT, E.TAU_LIMIT),
    "chain": (RT.V_MAX, RT.W_MAX, RT.LEAD_MAX, RT.ROT_LEAD_MAX, RT.Q_STEP_MAX)
    == (F.V_MAX, F.W_MAX, F.LEAD_MAX, F.ROT_LEAD_MAX, F.Q_STEP_MAX)
    and all(np.allclose(a, b) for a, b in zip(RT.WORKSPACE, F.WORKSPACE, strict=True))
    and RT.RING_RADIUS == F.RING_RADIUS,
    "obs": (RT.AGE_MAX, RT.PROX_REACH, RT.PLACE_YAW_RANGE) == (F.AGE_MAX, F.PROX_REACH, F.PLACE_RANGE[2]),
    "printer": np.allclose(RT.NOMINAL_ORIGIN, origin, atol=1e-4)
    and abs(RT.NOMINAL_YAW - yaw0) < 1e-4
    and RT.HINGE == printer_door.HINGE
    and RT.GLASS_BOX == printer_door.GLASS_BOX
    and np.allclose(RT.GLASS, printer_door.GLASS)
    and (RT.HANDLE_X, RT.HANDLE_Y, RT.HANDLE_R) == (printer_door.HANDLE_X, printer_door.HANDLE_Y, printer_door.HANDLE_R)
    and (RT.HANDLE_H, RT.HANDLE_Z0, RT.HANDLE_FOOT_Z0)
    == (printer_door.HANDLE_H, printer_door.HANDLE_Z0, printer_door.HANDLE_FOOT_Z0)
    and abs(RT.DOOR_SPAN - printer_door.DOOR_SPAN) < 1e-9
    and RT.CASE == printer_door.CASE
    and RT.AMS == printer_door.AMS
    and np.allclose(RT.HANDLE_LOCAL, F.HANDLE_LOCAL, atol=1e-6),
}
from cell import T_FLANGE_CAM

checks["camera"] = np.allclose(RT.T_FLANGE_CAM, T_FLANGE_CAM)
print("constants:", {k: bool(v) for k, v in checks.items()})

# The pipeline through the backend's seam: each world has a DoorBackend built from the printer as the inputs knew it; the camera's
# look is fed as a ray (DoorBackend.sight), the rest as an Observation. Its inputs, actions and joint targets must be the
# training's. The training's chain (no joint speed limit, no re-anchor) and no handle noise, so the same state gives the same numbers.
import backend_testlib as L

env.handle_noise = env.yaw_noise = 0.0  # the printer is known exactly, so a sighting on the circle is the sim's handle
obs, _ = env.reset()
CKPT = ckpt
dt = RT.POLICY_DT
backends, born = {}, {}


def start(w, k):
    be = L.make_backend(
        CKPT, L.printer_known(env.handle_seen[w], env.yaw_seen[w]), free_chain=True, start_check=False
    )  # no hold steps: the env has none (test_pose_check.py tests them)
    q = env.joint_q[w, env.arm]
    be.begin(L.observation(be, q, float(env.joint_q[w, env.drivers[0]] / env.grip_closed), L.T0 + k * dt))
    # the sim's episode may start with the target ahead of the hand and the gripper command set: the real start has neither
    c = be.runner.chain
    c.q_tgt, c.q_prev, c.p_tgt, c.R_tgt = (
        env.q_tgt[w].copy(),
        env.q_prev_tgt[w].copy(),
        env.p_tgt[w].copy(),
        env.R_tgt[w].copy(),
    )
    be.runner.obs.g_cmd, be.runner.obs.last_action, be.runner.obs.u_peak = (
        float(env.g_cmd[w]),
        env.last_action[w].copy(),
        float(env.u_peak[w]),
    )
    # an opener's first sighting is judged against the shut door; the sim's may start ajar
    if be.runner._ref is not None:
        be.runner._ref = (float(env.door_deg[w]), be.runner._ref[1])
    backends[w], born[w] = be, k


def sight(w, t):
    """The camera's look of this step, if it came: its handle point as a ray at the wrist camera's depth."""
    be = backends[w]
    if env.cam_age[w] <= dt + 1e-9:
        o, d, ax = L.ray_to(be, env.handle_live[w, :2])
        be.sight("wrist", o, d, t - float(env.cam_age[w]), ax)


logged = []
worst_chunk = 0.0
worst_obs, worst_q, worst_a, rejected, sights = np.zeros(env.OBS_DIM), 0.0, 0.0, 0, 0
U_COL = RT.U_PEAK_COL_ABS if policy.abs_obs else RT.U_PEAK_COL
CLOSURE_COL = U_COL + 2  # after u_peak and the gripper's command, in both layouts
step_of = np.zeros(n, dtype=int)
for w in range(n):
    start(w, 0)
for _ in range(steps):
    q_meas = env.joint_q[:, env.arm].copy()
    with torch.no_grad():
        a = ac.actor(ac.obs_norm(torch.as_tensor(obs))).numpy().astype(np.float64)
    a = np.clip(a, -1, 1)
    chunks = {}
    for w in range(n):
        be, t = backends[w], L.T0 + step_of[w] * dt
        sight(w, t)
        o = L.observation(
            be,
            q_meas[w],
            float(env.joint_q[w, env.drivers[0]] / env.grip_closed),
            t,
            env.wrench[w],
            float(env.u_period[w, 0] * RT.F_LIMIT),
            float(env.u_period[w, 1] * RT.TAU_LIMIT),
            qd=env.joint_qd[w, env.arm_dof],
        )
        c = be.infer(o)
        chunks[w] = c
        x = c.info["x"].copy()
        worst_chunk = max(worst_chunk, float(np.abs(c.q_targets[1] - env.q_tgt[w]).max()) if step_of[w] == 0 else 0.0)
        if policy.upeak_cap > 0:
            x[U_COL] = min(x[U_COL], policy.upeak_cap)
        ref = obs[w].copy()
        # the backend reads the gripper clipped to [0, 1] (DoorBackend.closure); the sim's open fingers sit a hair past open
        # (about -1e-4), which put this input on the 1e-4 limit, passing one run and failing the next
        ref[CLOSURE_COL] = np.clip(ref[CLOSURE_COL], 0.0, 1.0)
        d_ = np.abs(x - ref)
        worst_obs = np.maximum(worst_obs, d_)
        worst_a = max(worst_a, float(np.abs(c.info["a"] - a[w]).max()))
        # the backend acted on ITS action: undo that (chunk_refused) and take the training's, so both stay on one trajectory
        be.chunk_refused()
        be.runner.obs.note_action(a[w])
        chunks[w] = be.runner.chain.step(q_meas[w], a[w])[1]
    obs, _, r, done, trunc, info = env.step(a)
    live = ~(done | trunc)
    step_of += 1
    for w in range(n):
        if live[w]:
            worst_q = max(worst_q, float(np.abs(chunks[w] - env.q_tgt[w]).max()))
        else:  # the episode ended and the world was reset inside the step: a new printer estimate, a new backend
            step_of[w] = 0
            start(w, 0)
    logged.append(
        (
            env.joint_q[:, env.arm].copy(),
            env.joint_q[:, env.drivers[0]] / env.grip_closed,
            env.door_deg.copy(),
            env.place.copy(),
        )
    )
rej = {
    k: sum(b.runner._counts.get(k, 0) for b in backends.values())
    for k in ("accepted", "off_circle", "too_fast", "out_of_range", "no_hit", "stale")
}
print(
    f"{steps} steps x {n} worlds through DoorBackend: largest difference -- inputs {worst_obs.max():.2e} (at index {int(worst_obs.argmax())}), "
    f"joint targets {worst_q:.2e} rad, actions {worst_a:.2e}; verdicts of the live backends {rej}"
)
# released() against the env's clear criteria: on the rollout's states, and on the same states with the door at other
# angles, the gripper at other closures and the printer moved far enough that both outcomes come up.
rng = np.random.default_rng(0)
seen, bad = [0, 0], 0
for q_l, cl_l, deg_l, place_l in logged:
    for trial in range(4):
        deg = deg_l if trial == 0 else rng.choice([0.0, 60.0, 84.0, 85.0, 90.0, 100.0, 120.0], n)
        cl = cl_l if trial == 0 else rng.choice([0.0, 0.05, 0.2, 0.9], n)
        pl = (
            place_l
            if trial == 0
            else np.c_[rng.uniform(-0.6, 0.6, (n, 2)), rng.uniform(-0.1, 0.1, n), rng.uniform(0.0, 0.05, n)]
        )
        env.place = pl
        clear, _, _ = env.clear_criteria(q_l, cl, deg, np.arange(n))
        for w in range(n):
            pr = RT.PrinterPose(origin + pl[w, [0, 1, 3]], yaw0 + pl[w, 2])
            got = RT.released(q_l[w], float(cl[w]), pr, float(deg[w]))
            seen[int(clear[w])] += 1
            bad += got != bool(clear[w])
print(f"released(): {bad} disagreements with the env's clear criteria in {sum(seen)} states ({seen[1]} clear)")
checks["release"] = (
    bad == 0
    and seen[0] > 0
    and seen[1] > 0
    and (RT.RELEASE_CLEAR, RT.RELEASE_TIP, RT.RELEASE_OPEN, RT.RELEASE_DEG, RT.RELEASE_STOP_DEG)
    == (E.RELEASE_CLEAR, E.RELEASE_TIP, E.RELEASE_OPEN, E.RELEASE_DEG, E.RELEASE_STOP_DEG)
)
ok = all(checks.values()) and worst_obs.max() < 1e-4 and worst_q < 1e-6 and worst_a < 1e-4 and rej["accepted"] > 0
print("PARITY", "OK" if ok else "FAILED")
sys.exit(0 if ok else 1)
