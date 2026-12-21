"""Widens a close-mode checkpoint for ``train_door.py --shut-input``: the actor and the critic each take one more input (the
door switch), its weight columns zero, its normaliser statistics 0 and 1; Adam's moments for the new columns are zero and
everything else (``iter``, std, the adaptive state, the optimiser's step counts) is carried over as it is.

    uv run python widen_shut.py runs/ppo_door_c1_close/ckpt_01200.pt runs/ppo_door_c2_shut/widened_01200.pt
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch
from train_door import ActorCritic, load_grown


def widen(ck: dict) -> dict:
    sd = ck["model"]
    o_old, c_old = sd["actor.0.weight"].shape[1], sd["critic.0.weight"].shape[1]
    ac = ActorCritic(o_old + 1, c_old + 1, sd["actor.6.weight"].shape[0])
    load_grown(ac, sd)
    out = dict(ck)
    out["model"] = {k: v.clone() for k, v in ac.state_dict().items()}
    names = [n for n, _ in ac.named_parameters()]
    opt = ck["opt"]
    # the new input follows the actor's old ones; the critic's input is the actor's, then the old extras
    crit_map = torch.cat([torch.arange(o_old), torch.arange(o_old, c_old) + 1])
    new_opt = {"state": {}, "param_groups": opt["param_groups"]}
    for i, name in enumerate(names):
        st = dict(opt["state"].get(i, {}))
        if name in ("actor.0.weight", "critic.0.weight"):
            for key in ("exp_avg", "exp_avg_sq"):
                old = st[key]
                new = torch.zeros(old.shape[0], old.shape[1] + 1, dtype=old.dtype, device=old.device)
                new[:, torch.arange(o_old) if name.startswith("actor") else crit_map] = old
                st[key] = new
        new_opt["state"][i] = st
    out["opt"] = new_opt
    return out


if __name__ == "__main__":
    src, dst = sys.argv[1:3]
    ck = torch.load(src, map_location="cpu", weights_only=False)
    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    torch.save(widen(ck), dst)
    print(f"{src} -> {dst}")
