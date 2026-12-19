"""Shared pieces for the close run's scratch work: the v9 env with --close, the 26400 checkpoint's flags."""

import sys

D = "/home/omey/abhay_ws/robosimstudio-abhay/examples/10_ur5_cell/door_rl"
sys.path.insert(0, D)
sys.path.insert(0, "/tmp/claude-1000/s/769839650457/scratchpad/c1")
import door_env as E  # noqa: F401
import door_env_free as F
import numpy as np
import printer_door as P  # noqa: F401
import torch
from train_door import ActorCritic  # noqa: F401

OPENER = D + "/runs/ppo_door_v9_ring/candidate_26400.pt"
BOOL_FLAGS = (
    "rand",
    "aware",
    "contact_rand",
    "actuation",
    "speed_reward",
    "jerk_penalty",
    "nongrip_half",
    "self_half",
    "over_penalty",
    "over_half",
    "case_half",
    "door_kicks",
    "joint_penalty",
    "base_cam",
    "tool_load",
    "tip_only",
    "tip_casing",
    "casing_foam",
    "grip_comp",
    "casing_starts",
    "table_press",
)


def build_close(worlds, seed, handoff=0.5, ring=1.0, spread=1.0, door_max=100.0, **over):
    """v9's flags (the opener's training worlds) with --close: the handoff share of starts, the rest fresh open-door starts."""
    ck = torch.load(OPENER, map_location="cpu", weights_only=False)
    a = ck["settings"]["args"]
    flags = {k: bool(a.get(k, False)) for k in BOOL_FLAGS}
    flags |= over
    env = F.FreeDoorFleet(
        num_worlds=worlds,
        seed=seed,
        demo_start_share=0.0,
        scatter_share=0.0,
        place_scale=1.0,
        ring_scale=ring,
        start_spread=spread,
        table_clear=2.0,
        square_table=2.0,
        upeak_cap=0.9,
        close=True,
        close_start_share=handoff,
        close_door_max=door_max,
        **flags,
    )
    env.act_blend = env.kick_blend = env.sing_blend = env.reward_blend = 1.0
    env.over_keep, env.sing_scale = 0.5, float(ck["sing_scale"])
    return env


def contact_pairs(env, w, fmin=0.5):
    """Contacts of world w at the last substep involving the robot: [(label_a, label_b, normal force N)] over fmin."""
    d = env.solver.mjw_data
    n = int(d.nacon.numpy()[0])
    g = d.contact.geom.numpy()[:n]
    wid = d.contact.worldid.numpy()[:n]
    f = env._cforce.numpy()[:n]
    g2s = env.solver.mjc_geom_to_newton_shape.numpy()[0]
    rob = env._is_robot.numpy()
    labels = [str(x).rsplit("/", 1)[-1] for x in list(env.model.shape_label)]
    body = env.model.shape_body.numpy()
    blabels = [str(x).rsplit("/", 1)[-1] for x in list(env.model.body_label)]
    out = []
    for i in np.flatnonzero(wid == w):
        a, b = int(g[i][0]), int(g[i][1])
        if not (rob[a] or rob[b]):
            continue
        fn = float(np.linalg.norm(f[i][:3]))
        if np.isfinite(fn) and fn >= fmin and fn < 1e6:
            sa, sb = int(g2s[a]), int(g2s[b])
            la = labels[sa] + "@" + blabels[int(body[sa])] if sa >= 0 else "?"
            lb = labels[sb] + "@" + blabels[int(body[sb])] if sb >= 0 else "?"
            out.append((la, lb, round(fn, 1), tuple(np.round(d.contact.pos.numpy()[i], 3))))
    return out
