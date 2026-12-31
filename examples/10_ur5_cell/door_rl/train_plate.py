# SPDX-License-Identifier: Apache-2.0
"""PPO on the plate-removal fleet (:mod:`plate_env`), from scratch or warm-started by behaviour cloning of the scripted removal.

    uv run python examples/10_ur5_cell/door_rl/train_plate.py --name a --worlds 64 --iters 500 \
        --prefix-share 0.3 --crooked-share 0.25 --drop-share 0.15 --stop-scale 3 --over-power 1

Writes ``runs/ppo_plate_<name>/``: ``latest.pt``, ``best.pt`` and ``ckpt_<iter>.pt`` (the networks, their normalisers,
the optimiser, the settings, in :mod:`train_door`'s layout), ``progress.jsonl`` (one row per ``--log-every`` updates:
success, true success, the return, the failures by reason and phase, the contacts that ended episodes) and ``log.txt``.
``--resume <run folder>`` goes on from its ``latest.pt``.

``--bc`` first clones the expert (:mod:`plate_expert`, in the fleet): the actor's mean regressed on the expert's actions,
over every step of the expert's own episodes, run in the fleet with a little noise on what it does and none on what it
is asked to do (the failed episodes too: a clone of the successes alone, 12-26, succeeded in 1% of its episodes against
the expert's 100%). PPO then starts from that actor; ``--init-from`` starts it from a saved clone instead. The first ``prefix_steps`` of an episode are the expert's (``--prefix-share``), and the
policy's loss leaves them out (their value loss stays: the critic sees the states the policy goes on from).

``--anchor`` adds the KL from the starting actor (``--init-from``'s, frozen) to the policy, on each update's own states,
to the actor's loss: in v4 (12-26) the clone's first episodes at 0.02 of noise all succeeded (318 of the 318 that ended by
update 39), and ten actor updates later none did, most ending in protective stops at the bite.
"""

from __future__ import annotations

import argparse
import collections
import copy
import json
import math
import time
from pathlib import Path

import door_env as E
import numpy as np
import plate_env as P
import torch
from torch import nn
from train_door import ActorCritic, load_grown, save

HERE = Path(__file__).resolve().parent


def settings_of(args, env: P.PlateFleet) -> dict:
    """What a checkpoint records beside the networks: the arguments and the numbers the environment's rewards and limits use."""
    consts = {
        k: getattr(P, k)
        for k in (
            "DOOR_RANGE_DEG",
            "DOOR_LIMIT_DEG",
            "P0_RANGE",
            "START_NEED",
            "START_CLEARANCE",
            "OUT_X",
            "PRINTER_FAIL_N",
            "BED_LIMIT",
            "NONPLATE_POINTS",
            "APPROACH_POINTS",
            "GRIP_POINTS",
            "TICK_POINTS",
            "PEEL_POINTS",
            "EXTRACT_POINTS",
            "FINISH_POINTS",
            "DROP_POINTS",
            "FELL_DROP",
            "OVER_POINTS",
            "CROOKED_X",
            "CROOKED_Y",
            "CROOKED_YAW_DEG",
            "DROP_WAIT",
            "RELEASE_STEPS",
            "NEAR_RANGE",
            "PART_LATE_SHARE",
            "PULL_SHARE",
            "MARKER_XY",
            "MARKER_RANGE",
            "MARKER_FACING_DEG",
            "MARKER_NOISE",
            "MARKER_BIAS",
            "NEAR_BITE",
            "DOOR_NOISE_DEG",
            "BED_EST_NOISE",
            "GRIP_Y",
        )
    }
    consts |= {
        k: getattr(E, k)
        for k in ("CTRL_DT", "DECIMATION", "F_LIMIT", "TAU_LIMIT", "ARM_LIMIT", "SELF_LIMIT", "CASE_LIMIT", "F0")
    }
    return {
        "env": "plate",
        "args": vars(args),
        "obs_dim": env.OBS_DIM,
        "critic_dim": env.CRITIC_DIM,
        "max_steps": env.max_steps,
        "start_shares": env.start_shares.tolist(),
        "stop_scale": env.stop_scale,
        "over_points": env.over_points,
        "over_power": env.over_power,
        **consts,
    }


# ---------------------------------------------------------------- rollouts the loops share


def first_episodes(env: P.PlateFleet, act_fn, max_steps: int | None = None) -> list[dict]:
    """Every world's first episode, each run to its end with ``act_fn(env, obs) -> [n, 7]`` (a world that has ended keeps
    going, unread): the fleet's results without a bias towards the episodes that end early."""
    obs, _ = env.reset()
    got: dict[int, dict] = {}
    for _ in range(max_steps or env.max_steps + 1):
        obs, _, _, done, trunc, info = env.step(act_fn(env, obs))
        for w in np.flatnonzero((done | trunc) & ~np.isin(np.arange(env.n), list(got))):
            got[int(w)] = {k: v[w] for k, v in info.items() if not k.startswith("final")}
        if len(got) == env.n:
            break
    return [got[w] for w in sorted(got)]


def summarise(rows: list[dict]) -> str:
    """One line over episodes' ``info`` rows: successes, the failures by reason and phase."""
    if not rows:
        return "no episodes"
    ok = np.mean([bool(r["success"]) for r in rows])
    tally = collections.Counter(
        (P.End(int(r["end"])).name, P.Phase(int(r["end_phase"])).name) for r in rows if not r["success"]
    )
    parts = ", ".join(f"{a}@{b} {c}" for (a, b), c in sorted(tally.items()))
    return f"{len(rows)} episodes, success {ok:.2f}" + (f"; {parts}" if parts else "")


def policy_act(ac: ActorCritic, dev, deterministic: bool = True):
    def act(env, obs):
        with torch.no_grad():
            d = ac.dist(torch.as_tensor(obs, device=dev))
            return (d.mean if deterministic else d.sample()).cpu().numpy()

    return act


# ---------------------------------------------------------------- behaviour cloning


def collect_expert(env: P.PlateFleet, steps: int, noise: float, rng, say) -> tuple[dict, list[dict]]:
    """``steps`` policy steps of the expert in every world, ``noise`` (standard deviation, in action units) on what it does
    so the states include the ones a clone drifts to, and none on its label: the expert's action asked from where the noisy
    hand really is.

    Returns every step's observations, label and episode number (a world that ends starts the next number), and the end
    rows of the worlds' first episodes that ended.
    """
    n = env.n
    obs, critic = env.reset()
    ep = np.arange(n)
    nxt = n
    got: dict[str, list] = {"obs": [], "critic": [], "act": [], "ep": []}
    first: dict[int, dict] = {}
    for s in range(steps):
        label = env.expert.action()
        got["obs"].append(obs)
        got["critic"].append(critic)
        got["act"].append(label)
        got["ep"].append(ep.copy())
        obs, critic, _, done, trunc, info = env.step(np.clip(label + noise * rng.normal(size=label.shape), -1.0, 1.0))
        ended = np.flatnonzero(done | trunc)
        for w in ended:
            if w not in first:
                first[int(w)] = {k: v[w] for k, v in info.items() if not k.startswith("final")}
        ep[ended] = nxt + np.arange(len(ended))
        nxt += len(ended)
        if (s + 1) % 50 == 0:
            say(f"bc expert: step {s + 1}/{steps}, {len(first)} of {n} first episodes ended")
    data = {k: np.concatenate(v).astype(np.int64 if k == "ep" else np.float32) for k, v in got.items()}
    return data, [first[w] for w in sorted(first)]


def fit(ac: ActorCritic, data: dict, dev, epochs: int, batch: int, lr: float, say, tag: str) -> None:
    """Fit the actor's mean to the expert's labels (mean squared error) on nine episodes in ten; keep the epoch's weights
    that do best on the tenth, and report both losses."""
    obs = torch.as_tensor(data["obs"], device=dev)
    act = torch.as_tensor(data["act"], device=dev)
    held = torch.as_tensor(data["ep"] % 10 == 0, device=dev)
    train, val = torch.nonzero(~held).squeeze(1), torch.nonzero(held).squeeze(1)
    opt = torch.optim.Adam(ac.actor.parameters(), lr=lr)

    def val_loss() -> float:
        with torch.no_grad():
            return sum(((ac.actor(ac.obs_norm(obs[i])) - act[i]) ** 2).sum().item() for i in val.split(65536)) / max(
                len(val) * act.shape[1], 1
            )

    best = (val_loss(), {k: v.clone() for k, v in ac.actor.state_dict().items()}, -1, float("nan"))
    for epoch in range(epochs):
        perm = train[torch.randperm(len(train), device=dev)]
        total = 0.0
        for s in range(0, len(perm), batch):
            i = perm[s : s + batch]
            loss_t = ((ac.actor(ac.obs_norm(obs[i])) - act[i]) ** 2).mean()
            opt.zero_grad()
            loss_t.backward()
            nn.utils.clip_grad_norm_(ac.actor.parameters(), 1.0)
            opt.step()
            total += loss_t.item() * len(i)
        v = val_loss()
        if v < best[0]:
            best = (v, {k: t.clone() for k, t in ac.actor.state_dict().items()}, epoch, total / len(train))
        if epoch % 20 == 0 or epoch == epochs - 1:
            say(f"{tag} fit: epoch {epoch} train {total / len(train):.5f} held-out {v:.5f}")
    ac.actor.load_state_dict(best[1])
    say(
        f"{tag} fit: kept epoch {best[2]}, train {best[3]:.5f} held-out {best[0]:.5f} ({len(train)} + {len(val)} steps)"
    )


def warm_start(env: P.PlateFleet, ac: ActorCritic, dev, args, rng, say, out: Path) -> None:
    """The clone: ``--bc-steps`` steps of the expert in every world (``--bc-noise`` on what it does), every step kept,
    successes and failures alike, and the actor fitted to its labels; the data goes to ``bc_data.npz``.

    The clone is not refined by rounds of itself driving with the expert labelling (DAgger): the expert's label follows its
    clock, not the state, so where the clone lags it says catch up. Tried 12-26 on 384 worlds: the held-out loss on such a
    round rose from 0.036 to 0.052 while the training loss fell, against 0.00012 on the expert's own steps.
    """
    noise = args.bc_noise
    data, first = collect_expert(env, args.bc_steps, noise, rng, say)
    say(f"bc expert with noise {noise}, its first episodes: " + summarise(first))
    ac.obs_norm.update(torch.as_tensor(data["obs"], device=dev))
    ac.critic_norm.update(torch.as_tensor(data.pop("critic"), device=dev))
    fit(ac, data, dev, args.bc_epochs, args.bc_batch, args.bc_lr, say, "bc")
    np.savez_compressed(out / "bc_data.npz", **data)


# ---------------------------------------------------------------- the trainer


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default=time.strftime("%Y%m%d_%H%M%S"), help="the run: runs/ppo_plate_<name>/")
    ap.add_argument("--worlds", type=int, default=64)
    ap.add_argument("--iters", type=int, default=500)
    ap.add_argument("--horizon", type=int, default=32)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--minibatches", type=int, default=4)
    ap.add_argument(
        "--lr", type=float, default=3e-4, help="the first learning rate, and the largest the KL lets it grow to"
    )
    ap.add_argument("--lr-min", type=float, default=1e-5, help="the smallest learning rate the KL takes it down to")
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--lam", type=float, default=0.95)
    ap.add_argument("--clip", type=float, default=0.2)
    ap.add_argument("--kl", type=float, default=0.01)
    ap.add_argument("--entropy", type=float, default=0.0)
    ap.add_argument("--init-std", type=float, default=0.3, help="the policy's action noise to start PPO from")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resume", default="", help="a run folder to go on from (its latest.pt)")
    ap.add_argument("--init-from", default="", help="a checkpoint whose networks to start from (widened if need be)")
    ap.add_argument("--critic-warmup", type=int, default=0, help="updates at the start that train the critic alone")
    ap.add_argument(
        "--anchor",
        type=float,
        default=0.0,
        help="weight on the KL from --init-from's actor to the policy in the actor's loss (pass --init-from on --resume too)",
    )
    ap.add_argument("--snapshot-every", type=int, default=100, help="keep ckpt_<iter>.pt every this many updates")
    ap.add_argument("--log-every", type=int, default=5, help="updates per progress.jsonl row")
    ap.add_argument(
        "--prefix-share",
        type=float,
        default=0.0,
        help="the share of episodes that start part-way, the expert's first steps (states only: their actions are not learned)",
    )
    ap.add_argument(
        "--crooked-share", type=float, default=0.0, help="the share of episodes with the plate out of its seat"
    )
    ap.add_argument(
        "--drop-share", type=float, default=0.0, help="the share that start from the expert's carry, the hand opened"
    )
    ap.add_argument(
        "--near-share",
        type=float,
        default=0.0,
        help="the share that start from the expert's approach, 2-5 cm from the lip",
    )
    ap.add_argument("--stop-scale", type=float, default=1.0, help="the protective stop as a multiple of the real arm's")
    ap.add_argument(
        "--over-points",
        type=float,
        default=P.OVER_POINTS,
        help="points a step per unit of the wrench past the real stop",
    )
    ap.add_argument(
        "--over-power",
        type=float,
        default=2.0,
        help="a gain's worth past the real stop falls as (limit / load) ** this",
    )
    ap.add_argument("--max-steps", type=int, default=P.MAX_STEPS, help="an episode's cap [policy steps]")
    ap.add_argument("--bc", action="store_true", help="clone the expert first")
    ap.add_argument("--bc-steps", type=int, default=420, help="policy steps of the expert to clone, in every world")
    ap.add_argument(
        "--bc-noise",
        type=float,
        default=0.0,
        help="noise on the expert's actions while collecting (at 0.05, 0 of the first 23 episodes that ended had succeeded; the peel runs at 4.1 to 4.6 N m of the 5 allowed)",
    )
    ap.add_argument("--bc-epochs", type=int, default=200)
    ap.add_argument("--bc-batch", type=int, default=1024)
    ap.add_argument("--bc-lr", type=float, default=1e-3)
    ap.add_argument(
        "--bc-eval",
        action="store_true",
        help="before PPO, run the clone's (or --init-from's) mean action in every world once and report",
    )
    args = ap.parse_args()
    if args.anchor and not args.init_from:
        ap.error("--anchor holds the policy to --init-from's actor: give --init-from")

    out = HERE / "runs" / f"ppo_plate_{args.name}"
    if args.resume:
        out = Path(args.resume)
    out.mkdir(parents=True, exist_ok=True)
    log = open(out / "log.txt", "a", buffering=1)

    def say(msg: str) -> None:
        print(msg, flush=True)
        log.write(msg + "\n")

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed + 1)
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    env = P.PlateFleet(
        args.worlds,
        seed=args.seed,
        prefix_share=args.prefix_share,
        crooked_share=args.crooked_share,
        drop_share=args.drop_share,
        near_share=args.near_share,
        max_steps=args.max_steps,
        stop_scale=args.stop_scale,
        over_points=args.over_points,
        over_power=args.over_power,
    )
    n = env.n
    ac = ActorCritic(env.OBS_DIM, env.CRITIC_DIM, env.ACT_DIM, args.init_std).to(dev)
    opt = torch.optim.Adam(ac.parameters(), lr=args.lr)
    lr = args.lr
    start_iter = 0
    settings = settings_of(args, env)
    (out / "settings.json").write_text(json.dumps(settings, indent=1, default=str))
    if args.init_from:
        load_grown(ac, torch.load(args.init_from, map_location=dev, weights_only=False)["model"])
        with torch.no_grad():
            ac.log_std.fill_(math.log(args.init_std))
    ref = copy.deepcopy(ac).requires_grad_(False) if args.anchor else None
    if args.resume:
        ck = torch.load(out / "latest.pt", map_location=dev, weights_only=False)
        ac.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        start_iter = ck["iter"] + 1
        lr = float(ck.get("lr", args.lr))
    elif args.bc:
        say(f"run {out}: cloning the expert, {n} worlds")
        warm_start(env, ac, dev, args, rng, say, out)
        with torch.no_grad():
            ac.log_std.fill_(math.log(args.init_std))
        save(
            {"model": ac.state_dict(), "opt": opt.state_dict(), "iter": -1, "settings": settings, "lr": lr},
            out / "bc.pt",
        )
    if args.bc_eval and not args.resume:
        say("bc eval, the clone (mean action): " + summarise(first_episodes(env, policy_act(ac, dev))))
    say(
        f"run {out}: plate, {n} worlds, obs {env.OBS_DIM}, critic {env.CRITIC_DIM}, act {env.ACT_DIM}, from update {start_iter}"
    )

    # a warm-started actor keeps the normaliser it was fitted with: in v3 (12-26), 25 updates of it growing on the rollouts
    # moved the clone's actions about as much as its exploration noise, and its episodes went from no stops to stops at the bite
    grow_obs_norm = not (args.bc or args.init_from or args.resume)
    H = args.horizon
    buf = {
        k: torch.zeros((H, n, d), device=dev)
        for k, d in (("obs", env.OBS_DIM), ("critic", env.CRITIC_DIM), ("act", env.ACT_DIM))
    }
    for k in ("logp", "rew", "done", "val", "mask"):
        buf[k] = torch.zeros((H, n), device=dev)
    obs_np, critic_np = env.reset()
    ep_ret = np.zeros(n)
    window: list[dict] = []
    recent: collections.deque = collections.deque(maxlen=256)
    best_key = (-1.0, -1e9)
    t0 = time.time()
    env_steps = 0
    kl_mean = v_loss_mean = 0.0
    for it in range(start_iter, start_iter + args.iters):
        finished: list[dict] = []
        with torch.no_grad():
            for h in range(H):
                obs = torch.as_tensor(obs_np, device=dev)
                critic = torch.as_tensor(critic_np, device=dev)
                if grow_obs_norm:
                    ac.obs_norm.update(obs)
                ac.critic_norm.update(critic)
                d = ac.dist(obs)
                act = d.sample()
                scripted = env.expert_active()
                if scripted.any():
                    act = torch.where(
                        torch.as_tensor(scripted, device=dev)[:, None],
                        torch.as_tensor(env.scripted_action(), device=dev, dtype=act.dtype),
                        act,
                    )
                buf["obs"][h], buf["critic"][h], buf["act"][h] = obs, critic, act
                buf["logp"][h] = d.log_prob(act).sum(-1)
                buf["val"][h] = ac.value(critic)
                buf["mask"][h] = torch.as_tensor(~scripted, device=dev, dtype=torch.float32)
                obs_np, critic_np, rew, done, trunc, info = env.step(act.cpu().numpy())
                env_steps += n
                rew = rew.astype(np.float32)
                if trunc.any():  # a truncated world bootstraps from where it was cut
                    v_last = ac.value(torch.as_tensor(info["final_critic"], device=dev)).cpu().numpy()
                    rew = rew + args.gamma * np.where(trunc, v_last, 0.0).astype(np.float32)
                ep_ret += rew
                ended = done | trunc
                for w in np.flatnonzero(ended):
                    row = {k: v[w] for k, v in info.items() if not k.startswith("final")}
                    row["ret"] = float(ep_ret[w])
                    finished.append(row)
                ep_ret[ended] = 0.0
                buf["rew"][h] = torch.as_tensor(rew, device=dev)
                buf["done"][h] = torch.as_tensor(ended.astype(np.float32), device=dev)
            # the normalisers moved while the rollout ran: the update starts from the policy as it stands now, so the KL it
            # reads is its own (at 0.03 of noise the drift alone read 0.03 to 0.2 and took the learning rate to its floor)
            buf["logp"] = (
                ac.dist(buf["obs"].reshape(H * n, -1)).log_prob(buf["act"].reshape(H * n, -1)).sum(-1).view(H, n)
            )
            last_val = ac.value(torch.as_tensor(critic_np, device=dev))
            adv = torch.zeros_like(buf["rew"])
            gae = torch.zeros(n, device=dev)
            for h in reversed(range(H)):
                nxt = last_val if h == H - 1 else buf["val"][h + 1]
                nonterm = 1.0 - buf["done"][h]
                delta = buf["rew"][h] + args.gamma * nxt * nonterm - buf["val"][h]
                gae = delta + args.gamma * args.lam * nonterm * gae
                adv[h] = gae
            ret = adv + buf["val"]
            live_ = buf["mask"] > 0
            ev = (
                float(1.0 - (ret - buf["val"])[live_].var() / ret[live_].var().clamp(min=1e-12))
                if live_.sum() > 1
                else 0.0
            )

        b_obs, b_critic, b_act = (buf[k].reshape(H * n, -1) for k in ("obs", "critic", "act"))
        b_logp, b_adv, b_ret, b_val, b_mask = (x.reshape(-1) for x in (buf["logp"], adv, ret, buf["val"], buf["mask"]))
        live = b_mask > 0
        b_adv = (b_adv - b_adv[live].mean()) / (b_adv[live].std() + 1e-8) if live.sum() > 1 else b_adv
        mb = H * n // args.minibatches
        warming = it - start_iter < args.critic_warmup
        kl_mean = v_loss_mean = anchor_kl = 0.0
        for _ in range(args.epochs):
            perm = torch.randperm(H * n, device=dev)
            for s in range(0, H * n, mb):
                i = perm[s : s + mb]
                m = b_mask[i]
                d = ac.dist(b_obs[i])
                logp = d.log_prob(b_act[i]).sum(-1)
                ratio = torch.exp(logp - b_logp[i])
                pg = -torch.min(ratio * b_adv[i], torch.clamp(ratio, 1 - args.clip, 1 + args.clip) * b_adv[i])
                pg = (pg * m).sum() / m.sum().clamp(min=1.0)
                v = ac.value(b_critic[i])
                v_clip = b_val[i] + torch.clamp(v - b_val[i], -args.clip, args.clip)
                v_loss = torch.max((v - b_ret[i]) ** 2, (v_clip - b_ret[i]) ** 2).mean()
                ent = (d.entropy().sum(-1) * m).sum() / m.sum().clamp(min=1.0)
                loss = (0.0 if warming else pg - args.entropy * ent) + 1.0 * v_loss
                if ref is not None:
                    a_kl = torch.distributions.kl_divergence(ref.dist(b_obs[i]), d).sum(-1).mean()
                    anchor_kl += a_kl.item() / (args.epochs * args.minibatches)
                    if not warming:
                        loss = loss + args.anchor * a_kl
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(ac.parameters(), 1.0)
                opt.step()
                with torch.no_grad():
                    kl = (((b_logp[i] - logp) * m).sum() / m.sum().clamp(min=1.0)).item()
                kl_mean += kl / (args.epochs * args.minibatches)
                v_loss_mean += v_loss.item() / (args.epochs * args.minibatches)
        if warming:
            pass
        elif kl_mean > 2 * args.kl:
            lr = max(lr / 1.5, args.lr_min)
        elif kl_mean < args.kl / 2:
            lr = min(lr * 1.5, args.lr)
        for g in opt.param_groups:
            g["lr"] = lr

        window += finished
        recent.extend((bool(r["true_success"]), float(r["points"])) for r in finished)
        ck = {
            "model": ac.state_dict(),
            "opt": opt.state_dict(),
            "iter": it,
            "settings": settings,
            "lr": lr,
        }
        last = it == start_iter + args.iters - 1
        save(ck, out / "latest.pt")
        if args.snapshot_every and (it % args.snapshot_every == 0 or last):
            save(ck, out / f"ckpt_{it:05d}.pt")
        if len(recent) >= min(256, n * 2):
            key = (float(np.mean([r[0] for r in recent])), float(np.mean([r[1] for r in recent])))
            if key > best_key:
                best_key = key
                save(ck, out / "best.pt")
        if (it - start_iter + 1) % args.log_every == 0 or last:
            row = progress_row(it, window, ac, lr, kl_mean, v_loss_mean, time.time() - t0, env_steps, warming)
            row.update(value_ev=ev, anchor_kl=anchor_kl)
            with open(out / "progress.jsonl", "a") as f:
                f.write(json.dumps(row) + "\n")
            say(
                f"it {it} episodes {row['episodes']} success {row['success']:.3f} true {row['true_success']:.3f} "
                f"by start {row['by_start']} drops {row['drops']:.2f} "
                f"return {row['return']:.3f} steps {row['steps']:.0f} fails {row['fails']} pairs {row['pairs']} "
                f"kl {kl_mean:.4f} anchor {anchor_kl:.4f} ev {ev:.2f} lr {lr:.2g} std {row['std']:.3f} wall {row['wall_s']:.0f}s"
            )
            window = []
    say("done")


def progress_row(it, rows, ac, lr, kl, v_loss, wall, env_steps, warming) -> dict:
    """One ``progress.jsonl`` row from the episodes that ended since the last: rates, and the failures by reason x phase."""
    k = len(rows)

    def mean(key):
        return float(np.mean([float(r[key]) for r in rows])) if k else float("nan")

    fails = collections.Counter(
        f"{P.End(int(r['end'])).name}@{P.Phase(int(r['end_phase'])).name}" for r in rows if not r["success"]
    )
    by_start = {
        kind.name: [float(np.mean([bool(r["success"]) for r in got])), len(got)]
        for kind in P.Start
        if (got := [r for r in rows if int(r["start_kind"]) == kind])
    }
    pairs = collections.Counter(
        str(r["end_pair"]).split(" [")[0] for r in rows if int(r["end"]) in (P.End.PRINTER_CONTACT, P.End.ROBOT_CONTACT)
    )
    where = [
        {
            "end": P.End(int(r["end"])).name,
            "phase": P.Phase(int(r["end_phase"])).name,
            "step": int(r["steps"]),
            "pair": str(r["end_pair"]),
            "axis": str(r["end_axis"]),
            "hand": [round(float(x), 3) for x in r["end_hand"]],
            "plate_lift": round(float(r["end_plate_lift"]), 4),
            "door_deg": round(float(r["door_deg"]), 1),
            "start": P.Start(int(r["start_kind"])).name,
        }
        for r in rows
        if int(r["end"]) in {int(e) for e in P.FAILURES}
    ][:8]
    return {
        "iter": it,
        "wall_s": round(wall, 1),
        "env_steps": env_steps,
        "episodes": k,
        "success": mean("success"),
        "true_success": mean("true_success"),
        "return": mean("ret"),
        "points": mean("points"),
        "steps": mean("steps"),
        "f_peak": mean("f_peak"),
        "t_peak": mean("t_peak"),
        "plate_fault": mean("plate_fault"),
        "redraws": mean("redraws"),
        "drops": mean("drops"),
        "by_start": by_start,
        "fails": dict(fails),
        "pairs": dict(pairs.most_common(5)),
        "where": where,
        "std": float(ac.log_std.exp().mean()),
        "lr": lr,
        "kl": kl,
        "value_loss": v_loss,
        "critic_only": bool(warming),
    }


if __name__ == "__main__":
    main()
