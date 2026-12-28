# SPDX-License-Identifier: Apache-2.0
"""PPO on the printer-door fleet (:mod:`door_env`): a force-aware residual policy over the real demo.

    uv run python examples/10_ur5_cell/door_rl/train_door.py --worlds 256 --iters 3000

Writes ``runs/<name>/``: ``progress.csv`` (one row per update), ``latest.pt`` and ``best.pt`` (the
policy, its observation normaliser and the settings), and ``log.txt``.

The actor sees only what the real cell can give it (joints, the Axia80, the demo's clock); the
critic also sees the door's angle, its rate and the reward collected so far (asymmetric
actor-critic). Truncated episodes bootstrap from the critic.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import time
from pathlib import Path

import door_env as E
import numpy as np
import torch
from torch import nn

HERE = Path(__file__).resolve().parent


def save(obj, path: Path) -> None:
    """Write a checkpoint whole or not at all: an evaluation may be reading the last one."""
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


class Normaliser(nn.Module):
    """Running mean and variance of the observations, frozen at evaluation."""

    def __init__(self, dim: int, clip: float = 10.0) -> None:
        super().__init__()
        self.register_buffer("mean", torch.zeros(dim))
        self.register_buffer("var", torch.ones(dim))
        self.register_buffer("count", torch.tensor(1e-4))
        self.clip = clip

    def update(self, x: torch.Tensor) -> None:
        b_mean, b_var, b_n = x.mean(0), x.var(0, unbiased=False), x.shape[0]
        delta, tot = b_mean - self.mean, self.count + b_n
        self.mean += delta * b_n / tot
        self.var = (self.var * self.count + b_var * b_n + delta**2 * self.count * b_n / tot) / tot
        self.count = tot

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.clamp((x - self.mean) / torch.sqrt(self.var + 1e-8), -self.clip, self.clip)


def _rate(values: list, where: np.ndarray) -> float:
    """The mean of the booleans ``values`` where ``where`` holds (nan where it holds nowhere)."""
    sel = np.asarray(values, dtype=float)[np.asarray(where, dtype=bool)]
    return float(sel.mean()) if len(sel) else float("nan")


def mlp(i: int, o: int, hidden=(256, 256, 128)) -> nn.Sequential:
    layers, d = [], i
    for h in hidden:
        layers += [nn.Linear(d, h), nn.ELU()]
        d = h
    layers.append(nn.Linear(d, o))
    return nn.Sequential(*layers)


class ActorCritic(nn.Module):
    def __init__(self, obs_dim: int, critic_dim: int, act_dim: int, init_std: float = 0.5) -> None:
        super().__init__()
        self.obs_norm = Normaliser(obs_dim)
        self.critic_norm = Normaliser(critic_dim)
        self.actor = mlp(obs_dim, act_dim)
        self.critic = mlp(critic_dim, 1)
        self.log_std = nn.Parameter(torch.full((act_dim,), float(np.log(init_std))))
        with torch.no_grad():  # start at the demo: a zero residual, at its pace
            self.actor[-1].weight.mul_(0.01)
            self.actor[-1].bias.zero_()

    def dist(self, obs: torch.Tensor) -> torch.distributions.Normal:
        return torch.distributions.Normal(self.actor(self.obs_norm(obs)), self.log_std.exp())

    def value(self, critic_obs: torch.Tensor) -> torch.Tensor:
        return self.critic(self.critic_norm(critic_obs)).squeeze(-1)


def load_grown(ac: ActorCritic, state: dict) -> None:
    """Load a checkpoint whose networks took fewer inputs: the new ones start with no weight.

    The observation's new inputs follow its old ones; the critic's input is the observation, then the
    old extras, then new ones. A new input's normaliser starts at mean 0, variance 1.
    """
    new = ac.state_dict()
    o_old, o_new = state["actor.0.weight"].shape[1], new["actor.0.weight"].shape[1]
    c_old = state["critic.0.weight"].shape[1]
    obs_map = torch.arange(o_old)
    crit_map = torch.cat([torch.arange(o_old), torch.arange(o_old, c_old) + (o_new - o_old)])
    out = {}
    for k, v in state.items():
        t = new[k].clone()
        if k in ("actor.0.weight", "critic.0.weight"):
            t.zero_()
            t[:, obs_map if k.startswith("actor") else crit_map] = v
        elif k in ("obs_norm.mean", "obs_norm.var"):
            t[obs_map] = v
        elif k in ("critic_norm.mean", "critic_norm.var"):
            t[crit_map] = v
        else:
            t = v
        out[k] = t
    ac.load_state_dict(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--worlds", type=int, default=256)
    ap.add_argument("--iters", type=int, default=3000)
    ap.add_argument("--horizon", type=int, default=32)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--minibatches", type=int, default=4)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--lam", type=float, default=0.95)
    ap.add_argument("--clip", type=float, default=0.2)
    ap.add_argument("--kl", type=float, default=0.01)
    ap.add_argument("--entropy", type=float, default=0.0)
    ap.add_argument("--init-std", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--name", default=time.strftime("ppo_%Y%m%d_%H%M%S"))
    ap.add_argument("--resume", default="")
    ap.add_argument(
        "--env",
        default="demo",
        choices=("demo", "free"),
        help="demo: a residual on the demo's path (door_env); free: the policy drives the hand (door_env_free)",
    )
    ap.add_argument(
        "--demo-start-share", type=float, default=0.3, help="free: episodes started part-way along the demo"
    )
    ap.add_argument(
        "--demo",
        default="",
        help="free: a recorded demo (demos_1217/<name>.npz, <name>_states.npz) for the expert and the part-way starts; "
        "empty is the clean demo; a resume carries the checkpoint's",
    )
    ap.add_argument("--init-actor", default="", help="an actor (and its normaliser) to start from, e.g. bc_door.py's")
    ap.add_argument(
        "--init-from",
        default="",
        help="a whole checkpoint to start from, its networks widened if "
        "this environment has more inputs (the new ones start with no weight)",
    )
    ap.add_argument(
        "--place-scale",
        type=float,
        default=0.25,
        help="free: the share of PLACE_RANGE the printer is moved by at the start; a curriculum grows it to 1",
    )
    ap.add_argument("--place-grow-at", type=float, default=0.8, help="true success rate (last 256) that grows it")
    ap.add_argument("--place-grow-by", type=float, default=0.25)
    ap.add_argument(
        "--ring-scale",
        type=float,
        default=0.0,
        help="free: the share of RING_RADIAL (the printer nearer or "
        "further along its ray from the base), RING_YAW (turned about itself) and CAM_AZIMUTH (the base camera at a "
        "random azimuth) each episode draws, 0 to 1; above 0 the TCP's workspace is an annulus. With --ring-ramp, "
        "where it starts (a resume takes the checkpoint's)",
    )
    ap.add_argument(
        "--start-spread",
        type=float,
        default=0.0,
        help="free: the share of START_PAN_MAX and START_JOINT_MAX "
        "a fresh start's arm is offset by, 0 to 1 (invalid poses are drawn again). With --spread-ramp, where it starts",
    )
    ap.add_argument(
        "--ring-ramp",
        type=int,
        default=0,
        help="grow ring_scale by 1/this each update, to 1, while the "
        "success rate over the last 10 updates is at least --ramp-floor (0: no ramp)",
    )
    ap.add_argument("--spread-ramp", type=int, default=0, help="the same for start_spread")
    ap.add_argument(
        "--wide-place",
        type=float,
        default=0.0,
        help="free: the share of the wide range (door_env_free.WIDE_FILE: the printer's origin within its disc of the nominal "
        "and its yaw within its range, where the arm reaches) each episode's printer is drawn from, 0 to 1, in place of the "
        "ring's and PLACE_RANGE's draws. With --wide-ramp, where it starts (a resume of a wide run takes the checkpoint's)",
    )
    ap.add_argument("--wide-ramp", type=int, default=0, help="the same ramp as --ring-ramp, for wide_place")
    ap.add_argument(
        "--place-up",
        type=float,
        default=0.0,
        help="free: the most each episode's printer is raised off the table [m] (0.05 at most), uniformly; with --wide-place "
        "a placement the arm reaches at that height",
    )
    ap.add_argument(
        "--view-start-share",
        type=float,
        default=0.0,
        help="free, with --wide-place: the share of fresh starts at the real cell's start (the canonical start, not turned "
        "with the printer; no spread)",
    )
    ap.add_argument(
        "--ramp-floor",
        type=float,
        default=0.6,
        help="the success rate (last 10 updates) the ring and spread ramps need",
    )
    ap.add_argument(
        "--rand",
        action="store_true",
        help="free: each episode draws its own hinge friction, damping, "
        "magnet, Axia80 offset and speed gain, with more observation and start noise (v4)",
    )
    ap.add_argument(
        "--aware",
        action="store_true",
        help="free: v5 -- the door seen live by the wrist camera, the "
        "printer felt from the arm, an unreliable grip, a door-neutral touch and approach",
    )
    ap.add_argument(
        "--actuation",
        action="store_true",
        help="free: the real arm's response (its 40-80 ms "
        "delay and 30-80 ms smoothing, the twin's servo lag led away), a wandering execution error and pushes on the hand (no new inputs)",
    )
    ap.add_argument(
        "--act-ramp",
        type=int,
        default=0,
        help="with --actuation: updates over which the actuation model "
        "is blended in, from the bare servo to all of it (0: all of it at once)",
    )
    ap.add_argument(
        "--speed-reward",
        action="store_true",
        help="scale the points by the arm's fastest joint: all of them up to 45 deg/s, then 45 / speed",
    )
    ap.add_argument(
        "--jerk-penalty",
        action="store_true",
        help="take 0.05 points a step per unit of squared change in the motion commands",
    )
    ap.add_argument(
        "--reward-ramp",
        type=int,
        default=0,
        help="updates over which the speed factor and the jerk penalty are blended in (0: all at once)",
    )
    ap.add_argument(
        "--arm-limit-start",
        type=float,
        default=0.0,
        help="start the failing press of anything but the "
        "gripper's hand on the printer here [N] and bring it down to ARM_LIMIT over --arm-limit-ramp",
    )
    ap.add_argument("--arm-limit-ramp", type=int, default=1000)
    ap.add_argument(
        "--case-half",
        action="store_true",
        help="an episode the gripper's press on the printer's case (over 100 N) ends keeps half its points",
    )
    ap.add_argument(
        "--self-half",
        action="store_true",
        help="an episode the robot's press on itself ends keeps half its points (the failure alone kept them all)",
    )
    ap.add_argument(
        "--nongrip-half",
        action="store_true",
        help="any touch of the printer (over 0.5 N) by anything but the gripper's hand halves the episode's points",
    )
    ap.add_argument(
        "--door-kicks",
        action="store_true",
        help="kick the door now and then while it swings (calibrated off episode 8's contact losses)",
    )
    ap.add_argument("--kick-ramp", type=int, default=0, help="updates over which the kick rate is blended in")
    ap.add_argument(
        "--joint-penalty",
        action="store_true",
        help="a small cost a step near the UR5's singularities and past +-180 degrees on any joint (no clamp)",
    )
    ap.add_argument("--sing-ramp", type=int, default=0, help="updates over which that cost is blended in")
    ap.add_argument(
        "--sing-adapt",
        action="store_true",
        help="double the joint penalty every --sing-adapt-every updates "
        "while the share of episodes near a singularity or past +-180 deg has not fallen by 0.05 since the last "
        "rise and is over --sing-adapt-target (to --sing-adapt-cap at most); halved and held for good if the share of doors opened to 90 deg "
        "falls 0.10, or the share within limits 0.05, under where it was at the first check",
    )
    ap.add_argument("--sing-adapt-every", type=int, default=150)
    ap.add_argument("--sing-adapt-cap", type=float, default=16.0, help="the most the controller raises the multiple to")
    ap.add_argument(
        "--sing-adapt-target",
        type=float,
        default=0.2,
        help="the share of episodes near a singularity or past +-180 deg the controller stops raising at",
    )
    ap.add_argument(
        "--over-penalty",
        action="store_true",
        help="a cost a step on how far the real stop's reading "
        "(the raw sensor's |F| and |tau|, the tool's weight in) is over 100 N / 5 N m",
    )
    ap.add_argument(
        "--over-scale",
        type=float,
        default=0.0,
        help="on resume: that cost's multiple (0 keeps the "
        "checkpoint's); with --over-adapt the controller starts again from it",
    )
    ap.add_argument(
        "--over-adapt",
        action="store_true",
        help="double that multiple every --over-adapt-every updates "
        "while the share of episodes over the real stop has not fallen 0.05 and is over --over-adapt-target",
    )
    ap.add_argument("--over-adapt-every", type=int, default=100)
    ap.add_argument("--over-adapt-cap", type=float, default=1024.0)
    ap.add_argument("--over-adapt-target", type=float, default=0.1)
    ap.add_argument(
        "--over-half",
        action="store_true",
        help="from the first step the real stop's reading is over "
        "100 N / 5 N m, the episode's gains keep --over-keep of their value (penalties and what came before stay)",
    )
    ap.add_argument(
        "--tool-load",
        action="store_true",
        help="the Axia80 also reads the tool's inertial load (-m a of "
        "its centre of mass); its weight is read either way",
    )
    ap.add_argument(
        "--tip-only",
        action="store_true",
        help="only the fingertip pads (the casing's with --tip-casing) are "
        "the gripper: the rest of the hand counts as the arm (non-gripper touch, arm-press failure)",
    )
    ap.add_argument(
        "--tip-casing",
        action="store_true",
        help="the fingertip pads wear the 3D-printed casing: one 36 x 17 x 44.5 mm box each in place of the pad's two",
    )
    ap.add_argument(
        "--casing-foam",
        action="store_true",
        help="with --tip-casing: each casing is a rigid core under 0.75 mm of "
        "soft foam on its inside, tip, top and bottom faces (door_env.casing_gripper), not one rigid box",
    )
    ap.add_argument(
        "--release",
        action="store_true",
        help="the door at 90 degrees no longer ends the episode: it "
        "ends (and the finish is paid) when the gripper is open, the door still at 85 and the fingertip 10 cm "
        "in front of the open door along the printer's front normal; not within 15 s of the opening it ends "
        "with no finish (a terminal, not bootstrapped); after the opening the tool's press on the door costs",
    )
    ap.add_argument(
        "--close",
        action="store_true",
        help="free: the door starts open and the episode is about shutting it "
        "(a second policy, picking up where the opener leaves off): approach 10 from where the hand starts, touch 10, "
        "the door from where it started to shut 200 (best-so-far), the way out the front 20, and 200 when the door "
        "is shut (0.75 deg) and the fingertip 10 cm out in front of it, times a slam factor (30 deg/s); after the "
        "shut the tool's press on the door costs; not clear 15 s after the shut the episode ends with no finish; "
        "40 s caps one that has not shut. Not with --release",
    )
    ap.add_argument(
        "--close-after-share",
        type=float,
        default=0.0,
        help="with --close: the share of episodes that start with the door shut and the fingertip out "
        "(make_after_starts.py's starts_after.npz); --close-start-share is of the rest",
    )
    ap.add_argument(
        "--close-start-share",
        type=float,
        default=0.0,
        help="with --close: the share of episodes that start where "
        "the opener hands over (make_close_starts.py's starts_close.npz); the rest start fresh with the door open to "
        "15-100 degrees",
    )
    ap.add_argument(
        "--close-door-max",
        type=float,
        default=100.0,
        help="with --close: the most a fresh start's door is open "
        "[deg] (it is drawn from 15 to this); 100 is the whole range",
    )
    ap.add_argument(
        "--shut-input",
        action="store_true",
        help="with --close: one more actor input, 1 when the door is at or under "
        "0.75 deg and 0 when not (a wired door switch read by the controller); half the episodes read it one policy "
        "step late. The critic's input takes it too. Resume from a checkpoint widened by widen_shut.py",
    )
    ap.add_argument(
        "--closed-deg",
        type=float,
        default=0.75,
        help="with --close: the door at or under this angle [deg] is closed (the closing stage pays down to it; the way out, the "
        "press on the door and the finish start there)",
    )
    ap.add_argument(
        "--confirm-sightings",
        type=int,
        default=0,
        help="with --close: the finish also waits for this many camera sightings from separate steps, each reading the door at "
        "or under --confirm-deg, taken while the door was closed; 0 is off",
    )
    ap.add_argument(
        "--confirm-deg",
        type=float,
        default=-1.0,
        help="with --confirm-sightings: the most a sighting may read the door's angle [deg]; -1 is --closed-deg",
    )
    ap.add_argument(
        "--step-points",
        type=float,
        default=0.0,
        help="points taken every policy step (a cost on time); 0 is off",
    )
    ap.add_argument(
        "--shut-points",
        type=float,
        default=0.0,
        help="--close: points, once, for the door's closing (the sim's angle at or under --closed-deg); 0 is off",
    )
    ap.add_argument(
        "--press-free-n",
        type=float,
        default=E.DOOR_FREE_N,
        help="the tool's press on the door after it has opened (--close: shut) costs only past this [N]",
    )
    ap.add_argument(
        "--press-points",
        type=float,
        default=0.0,
        help="--close: points for a light press on the shut door (--press-pay-n, the wrist's torque under "
        "PRESS_TAU), a PRESS_HOLD_STEPS-th a step, at most this many an episode; a press up to --press-free-n does not "
        "cost the finish; 0 is off",
    )
    ap.add_argument(
        "--press-pay-n",
        type=float,
        nargs=2,
        default=list(E.PRESS_BAND_N),
        metavar=("LO", "HI"),
        help="--press-points: the press on the shut door that pays [N]; under --press-free-n leaves a gap that neither "
        "pays nor costs",
    )
    ap.add_argument(
        "--look-points",
        type=float,
        default=0.0,
        help="--close --env free --aware: points, the best so far, for how squarely the wrist camera faces the handle once "
        "the door has closed and the fingertip is out; 0 is off",
    )
    ap.add_argument(
        "--wrist-near",
        type=float,
        default=0.20,
        help="--env free: the nearest the wrist camera finds the handle [m, along its view] (the real detector: 0.17)",
    )
    ap.add_argument(
        "--finger-mask",
        action="store_true",
        help="--env free: the wrist camera misses the handle where the gripper's fingers block its image",
    )
    ap.add_argument(
        "--abs-obs",
        action="store_true",
        help="free, with --aware: the actor's input as absolute positions in the base frame (door_env_free.ABS_OBS, 75) in "
        "place of the hand-relative ones and the distances to the printer; the critic's is unchanged",
    )
    ap.add_argument(
        "--grip-comp",
        action="store_true",
        help="the gripper opens fully whatever its drawn strength "
        "(its finger springs' pull fed forward), as the real 2F-85 does",
    )
    ap.add_argument(
        "--release-decay",
        type=float,
        default=0.0,
        help="with --release: the finish bonus loses this share "
        "of itself per second of the release past 3 s (floor 0.5); 0 keeps it whole",
    )
    ap.add_argument(
        "--over-keep",
        type=float,
        default=0.0,
        help="on resume: that share (0 keeps the checkpoint's); with --half-adapt the controller starts again from it",
    )
    ap.add_argument(
        "--half-adapt",
        action="store_true",
        help="halve that share every --half-adapt-every updates while "
        "the share of episodes opened within the real stop has not risen 0.05 and is under --half-adapt-target",
    )
    ap.add_argument("--half-adapt-every", type=int, default=100)
    ap.add_argument("--half-adapt-floor", type=float, default=1.0 / 256.0)
    ap.add_argument("--half-adapt-target", type=float, default=0.9)
    ap.add_argument("--no-sing-guard", action="store_true", help="the controller never backs off for lost success")
    ap.add_argument("--sing-adapt-min", type=int, default=1024, help="episodes the check needs")
    ap.add_argument(
        "--base-cam",
        action="store_true",
        help="the base camera looks for the handle too (its overlay pose, the arm and the printer blocking it)",
    )
    ap.add_argument("--std-floor", type=float, default=0.0, help="the policy's exploration std is kept at least this")
    ap.add_argument(
        "--contact-rand",
        action="store_true",
        help="free: each episode draws its own friction on the "
        "gripper, the handle and the glass (no new inputs: a run can be resumed with it)",
    )
    ap.add_argument(
        "--release-start-share",
        type=float,
        default=0.0,
        help="free, with --release: episodes started at the "
        "moment the door has just opened (make_release_starts.py's starts_release.npz), in their release phase "
        "and paid only for the retreat and the finish; counted apart (rs_*), not in opened_rate and the rest",
    )
    ap.add_argument(
        "--scatter-share",
        type=float,
        default=0.0,
        help="free: episodes started from make_starts.py's scattered starts (the door ajar, the hand at it)",
    )
    ap.add_argument(
        "--casing-starts",
        action="store_true",
        help="free, with --tip-casing: the part-way and scattered "
        "starts made for the fingertip casings (make_casing_starts.py), not those that put it inside the glass",
    )
    ap.add_argument(
        "--table-press",
        action="store_true",
        help="any robot or tool shape but the base and shoulder pressing "
        "on the table is an arm press: it halves the points (--nongrip-half) and past 10 N fails the episode",
    )
    ap.add_argument(
        "--table-clear",
        type=float,
        default=-1.0,
        help="points a step the tool's lowest point (the D415, "
        "its mount, the fingertip casings) costs at the table's top, falling to none 3 cm over it: a warning "
        "before a table strike (--table-press). 0 is off; -1 (the default) keeps a resumed checkpoint's (else 0)",
    )
    ap.add_argument(
        "--square-table",
        type=float,
        default=0.0,
        help="the side [m] of a square table top centred on the "
        "robot base's axis, at the table's height, beside the 3 ft x 6 ft strip (so --table-press and "
        "--table-clear hold wherever the arm swings); 0 (the default) is off",
    )
    ap.add_argument("--no-place-obs", action="store_true", help="free: v3's first observation (no printer turn)")
    ap.add_argument(
        "--set-std",
        type=float,
        default=0.0,
        help="with --init-from: the policy's std to start at (0 keeps the checkpoint's)",
    )
    ap.add_argument(
        "--rot-std",
        type=float,
        default=0.0,
        help="on resume: the std of the hand's three rotation actions "
        "(3-5) alone, to explore how the hand turns (0 keeps the checkpoint's)",
    )
    ap.add_argument("--rot-std-floor", type=float, default=0.0, help="the least std of the rotation actions")
    ap.add_argument(
        "--sing-scale",
        type=float,
        default=0.0,
        help="on resume: the joint penalty's multiple (0 keeps "
        "the checkpoint's); with --sing-adapt, the controller starts again from it",
    )
    ap.add_argument(
        "--upeak-cap",
        type=float,
        default=-1.0,
        help="the most the ACTOR's u_peak input shows (the critic "
        "keeps the full value): the actor has no memory but that input, and a high one makes it give up. "
        "0 is off; -1 (the default) keeps a resumed checkpoint's (else 0)",
    )
    ap.add_argument("--critic-warmup", type=int, default=0, help="updates at the start that train the critic alone")
    ap.add_argument("--snapshot-every", type=int, default=100, help="keep ckpt_<iter>.pt every this many updates")
    ap.add_argument(
        "--reward",
        default="staged",
        choices=("staged", "strict"),
        help="staged: the points schema (door_env's staged reward); strict: fail at the limits, curriculum",
    )
    ap.add_argument("--limit-scale", type=float, default=10.0, help="the curriculum's first multiple of the limits")
    ap.add_argument("--tighten-at", type=float, default=0.6, help="success rate (last 256 episodes) that tightens it")
    ap.add_argument("--tighten-by", type=float, default=0.85)
    args = ap.parse_args()
    if args.casing_foam and not (args.tip_casing and args.env == "free"):
        ap.error("--casing-foam needs --tip-casing and --env free")
    if (args.close or args.close_start_share > 0) and not (args.close and args.env == "free"):
        ap.error("--close-start-share needs --close, and --close needs --env free")
    if args.close_door_max != 100.0 and not args.close:
        ap.error("--close-door-max needs --close")
    if args.shut_input and not args.close:
        ap.error("--shut-input needs --close")
    if args.abs_obs and not (args.env == "free" and args.aware):
        ap.error("--abs-obs needs --env free and --aware")

    out = HERE / "runs" / args.name
    out.mkdir(parents=True, exist_ok=True)
    log = open(out / "log.txt", "a", buffering=1)

    def say(msg: str) -> None:
        print(msg, flush=True)
        log.write(msg + "\n")

    torch.manual_seed(args.seed)
    dev = torch.device("cuda:0")
    if args.upeak_cap < 0:  # a resume carries the checkpoint's on
        args.upeak_cap = (
            float(
                torch.load(args.resume, map_location="cpu", weights_only=False)["settings"]["args"].get(
                    "upeak_cap", 0.0
                )
            )
            if args.resume
            else 0.0
        )
    if not args.demo and args.resume:  # a resume carries the checkpoint's demo on
        args.demo = torch.load(args.resume, map_location="cpu", weights_only=False)["settings"]["args"].get("demo", "")
    table_clear = args.table_clear
    if table_clear < 0:  # a resume carries the checkpoint's on (one saved before it was a setting has it off)
        table_clear = (
            float(torch.load(args.resume, map_location="cpu", weights_only=False).get("table_clear", 0.0))
            if args.resume
            else 0.0
        )
    if args.env == "free":
        import door_env_free as F

        env = F.FreeDoorFleet(
            num_worlds=args.worlds,
            seed=args.seed,
            demo_start_share=args.demo_start_share,
            place_scale=max(args.place_scale, 0.0),
            place_obs=not args.no_place_obs,
            rand=args.rand,
            aware=args.aware,
            scatter_share=args.scatter_share,
            contact_rand=args.contact_rand,
            actuation=args.actuation,
            speed_reward=args.speed_reward,
            jerk_penalty=args.jerk_penalty,
            nongrip_half=args.nongrip_half,
            door_kicks=args.door_kicks,
            self_half=args.self_half,
            over_penalty=args.over_penalty,
            over_half=args.over_half,
            case_half=args.case_half,
            tool_load=args.tool_load,
            tip_only=args.tip_only,
            tip_casing=args.tip_casing,
            release=args.release,
            release_decay=args.release_decay,
            release_start_share=args.release_start_share,
            grip_comp=args.grip_comp,
            joint_penalty=args.joint_penalty,
            base_cam=args.base_cam,
            ring_scale=args.ring_scale,
            start_spread=args.start_spread,
            casing_starts=args.casing_starts,
            table_press=args.table_press,
            table_clear=table_clear,
            square_table=args.square_table,
            casing_foam=args.casing_foam,
            upeak_cap=args.upeak_cap,
            wide_place=args.wide_place,
            place_up=args.place_up,
            view_start_share=args.view_start_share,
            close=args.close,
            close_start_share=args.close_start_share,
            close_after_share=args.close_after_share,
            close_door_max=args.close_door_max,
            shut_input=args.shut_input,
            abs_obs=args.abs_obs,
            closed_deg=args.closed_deg,
            confirm_sightings=args.confirm_sightings,
            confirm_deg=None if args.confirm_deg < 0 else args.confirm_deg,
            step_points=args.step_points,
            shut_points=args.shut_points,
            look_points=args.look_points,
            press_free_n=args.press_free_n,
            press_points=args.press_points,
            press_pay_n=tuple(args.press_pay_n),
            wrist_near=args.wrist_near,
            finger_mask=args.finger_mask,
            demo=args.demo or None,
        )
    else:
        env = E.DoorFleet(
            num_worlds=args.worlds,
            seed=args.seed,
            reward=args.reward,
            table_press=args.table_press,
            table_clear=table_clear,
            square_table=args.square_table,
            upeak_cap=args.upeak_cap,
        )
    n = env.n
    ac = ActorCritic(env.OBS_DIM, env.CRITIC_DIM, env.ACT_DIM, args.init_std).to(dev)
    if args.init_from:
        init_ck = torch.load(args.init_from, map_location=dev, weights_only=False)
        load_grown(ac, init_ck["model"])
        if args.place_scale < 0 and hasattr(env, "place_scale"):  # carry on from where that run had got to
            env.place_scale = float(init_ck.get("place_scale", 0.0))
        if args.set_std > 0:
            with torch.no_grad():
                ac.log_std.fill_(float(np.log(args.set_std)))
    if args.init_actor:
        init = torch.load(args.init_actor, map_location=dev, weights_only=False)["model"]
        keep = {
            k: v for k, v in init.items() if k.startswith(("actor.", "obs_norm.", "critic_norm.")) or k == "log_std"
        }
        ac.load_state_dict(keep, strict=False)
        with torch.no_grad():
            ac.log_std.fill_(float(np.log(args.init_std)))
    opt = torch.optim.Adam(ac.parameters(), lr=args.lr)
    start_iter = 0
    if args.resume:
        ck = torch.load(args.resume, map_location=dev, weights_only=False)
        ac.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        start_iter = ck["iter"] + 1
        if args.set_std > 0:  # more exploration for what has changed
            with torch.no_grad():
                ac.log_std.fill_(float(np.log(args.set_std)))
        if args.rot_std > 0:
            with torch.no_grad():
                ac.log_std[3:6] = float(np.log(args.rot_std))
    blend0 = float(ck.get("act_blend", 0.0)) if args.resume else 0.0
    rblend0 = float(ck.get("reward_blend", 0.0)) if args.resume else 0.0
    kblend0 = float(ck.get("kick_blend", 0.0)) if args.resume else 0.0
    sblend0 = float(ck.get("sing_blend", 0.0)) if args.resume else 0.0
    if args.resume and "sing_scale" in ck:
        env.sing_scale = float(ck["sing_scale"])
    if args.resume and args.sing_scale > 0:
        env.sing_scale = args.sing_scale
    adapt = dict(ck.get("sing_adapt", {})) if args.resume and not args.sing_scale > 0 else {}
    # (a multiple given starts the controller's record afresh: its ramp begins again from there)
    adapt.setdefault("last_it", None)
    adapt.setdefault("level", None)
    adapt.setdefault("base_succ", None)
    adapt.setdefault("base_true", None)
    adapt.setdefault("frozen", False)
    if args.resume and "over_scale" in ck:
        env.over_scale = float(ck["over_scale"])
    if args.resume and args.over_scale > 0:
        env.over_scale = args.over_scale
    over_adapt = dict(ck.get("over_adapt", {})) if args.resume and not args.over_scale > 0 else {}
    over_adapt.setdefault("last_it", None)
    over_adapt.setdefault("level", None)
    over_window: list[float] = []
    if args.resume and "over_keep" in ck:
        env.over_keep = float(ck["over_keep"])
    if args.resume and args.over_keep > 0:
        env.over_keep = args.over_keep
    half_adapt = dict(ck.get("half_adapt", {})) if args.resume and not args.over_keep > 0 else {}
    half_adapt.setdefault("last_it", None)
    half_adapt.setdefault("level", None)
    half_window: list[float] = []
    joint_window: list[float] = []
    succ_window: list[float] = []
    true_window: list[float] = []
    arm0 = float(ck["arm_limit"]) if args.resume and "arm_limit" in ck else max(args.arm_limit_start, E.ARM_LIMIT)
    settings = {
        k: getattr(E, k)
        for k in (
            "CTRL_DT",
            "DECIMATION",
            "T_START",
            "T_END",
            "F_LIMIT",
            "TAU_LIMIT",
            "SUCCESS_DEG",
            "PACE",
            "MAX_POLICY_STEPS",
            "SHAPING",
            "SUCCESS_REWARD",
            "T_START_STAGED",
            "STAGE_APPROACH",
            "STAGE_TOUCH",
            "STAGE_OPEN",
            "STAGE_FINISH",
            "NEAR",
            "F0",
            "TORQUE_TO_FORCE",
            "HARD_STOP",
            "POINTS_TO_REWARD",
            "ARM_LIMIT",
            "SELF_LIMIT",
            "CASE_LIMIT",
            "SPEED_OK",
            "JERK_POINTS",
            "NONGRIP_TOUCH_N",
            "NONGRIP_FACTOR",
            "SING_WRIST_DEG",
            "SING_ELBOW_DEG",
            "SING_SHOULDER_M",
            "SING_POINTS",
            "JOINT_FREE_DEG",
            "JOINT_OVER_DEG",
            "JOINT_POINTS",
        )
    }
    if args.env == "free" and env.door_kicks:
        settings |= {k: getattr(F, k) for k in ("KICK_RATE", "KICK_TAU", "KICK_STEPS", "KICK_AWAY")}
    settings |= {"self_collide": env.self_collide}
    settings |= {"OFFSET_STEP": E.OFFSET_STEP.tolist(), "OFFSET_MAX": E.OFFSET_MAX.tolist(), "args": vars(args)}
    if env.table_clear > 0:
        settings |= {
            "table_clear": env.table_clear,
            "TABLE_CLEAR_M": E.TABLE_CLEAR_M,
            "TABLE_CLEAR_SHAPES": E.TABLE_CLEAR_SHAPES,
        }
    if args.close:
        settings |= {
            k: getattr(E, k)
            for k in (
                "STAGE_SHUT",
                "STAGE_RETREAT",
                "SHUT_DEG",
                "SLAM_OK_DPS",
                "CLOSE_OUTER_X",
                "CLOSE_CLEAR",
                "CLOSE_MAX",
                "CLOSE_DOOR_POINTS",
                "DOOR_FREE_N",
                "DOOR_CAP_N",
                "SEAT_DEG",
                "SEAT_OK_DPS",
                "SEAT_POINTS",
            )
        }
        settings |= {
            k: getattr(F, k) for k in ("CLOSE_MAX_STEPS", "CLOSE_DOOR_RANGE", "CLOSE_DOOR_CLEARANCE", "KICK_TOUCH_N")
        }
        settings |= {"close_start_share": env.close_start_share, "close_door_max": env.close_door_max}
    if args.env == "free":
        settings |= {
            k: getattr(F, k)
            for k in (
                "V_MAX",
                "W_MAX",
                "LEAD_MAX",
                "ROT_LEAD_MAX",
                "MAX_STEPS",
                "START_NOISE",
                "HANDLE_NOISE",
                "D_REF",
                "Q_STEP_MAX",
                "YAW_NOISE",
            )
        }
        settings |= {
            "PLACE_RANGE": F.PLACE_RANGE.tolist(),
            "place_obs": env.place_obs,
            "rand": env.rand,
            "aware": env.aware,
            "scatter_share": env.scatter_share,
            "contact_rand": env.contact_rand,
            "actuation": env.actuation,
            "release_start_share": env.release_start_share,
        }
        if args.ring_scale > 0 or args.ring_ramp > 0 or args.start_spread > 0 or args.spread_ramp > 0:
            settings |= {
                k: getattr(F, k)
                for k in (
                    "RING_RADIAL",
                    "RING_YAW",
                    "CAM_AZIMUTH",
                    "START_PAN_MAX",
                    "START_JOINT_MAX",
                    "START_TRIES",
                    "START_CLEARANCE",
                    "SELF_PAIR_GAP",
                )
            }
        settings["RING_RADIUS"] = env.ring_radius  # a ring, spread or wide checkpoint's target annulus
        if args.wide_place > 0 or args.wide_ramp > 0:  # which reach set the run drew its printers from
            settings["WIDE_FILE"] = F.WIDE_FILE.name
            settings["WIDE_FILE_SHA256"] = hashlib.sha256(F.WIDE_FILE.read_bytes()).hexdigest()
        if env.actuation:
            settings |= {
                k: getattr(F, k)
                for k in (
                    "SERVO_SMOOTH",
                    "JOINT_V_MAX",
                    "JOINT_A_MAX",
                    "ACT_DELAY",
                    "OU_SIGMA",
                    "OU_TAU",
                    "PUSH_P",
                    "PUSH_N",
                    "PUSH_STEPS",
                )
            }
        if env.contact_rand:
            settings |= {k: getattr(F, k) for k in ("RAND_GRIP_MU", "RAND_HANDLE_MU", "RAND_GLASS_MU")}
        if env.aware:
            settings |= {
                k: getattr(F, k)
                for k in (
                    "CAM_RANGE",
                    "CAM_HALF_TAN",
                    "CAM_DROP",
                    "AGE_MAX",
                    "PROX_REACH",
                    "GRIP_RANGE",
                    "SLIP_P",
                    "SLIP_START",
                    "SLIP_LEN",
                )
            }
        if env.rand:
            settings |= {
                k: getattr(F, k)
                for k in (
                    "RAND_FRICTION",
                    "RAND_DAMPING",
                    "RAND_MAGNET",
                    "RAND_FT_BIAS",
                    "RAND_VGAIN",
                    "RAND_HANDLE_NOISE",
                    "RAND_YAW_NOISE",
                    "RAND_START_NOISE",
                )
            }
    (out / "settings.json").write_text(json.dumps(settings, indent=1, default=str))
    say(f"run {out}: {args.env}, {n} worlds, obs {env.OBS_DIM}, critic {env.CRITIC_DIM}, act {env.ACT_DIM}")

    obs_np, critic_np = env.reset()
    H = args.horizon
    buf = {
        k: torch.zeros((H, n, d), device=dev)
        for k, d in (("obs", env.OBS_DIM), ("critic", env.CRITIC_DIM), ("act", env.ACT_DIM))
    }
    for k in ("logp", "rew", "done", "val"):
        buf[k] = torch.zeros((H, n), device=dev)
    ep_ret = np.zeros(n)
    env.limit_scale = args.limit_scale if args.reward == "strict" else 1.0
    if args.resume and "limit_scale" in ck:
        env.limit_scale = ck["limit_scale"]
    if args.resume and "place_scale" in ck and hasattr(env, "place_scale"):
        env.place_scale = ck["place_scale"]
    if args.resume and args.env == "free":  # the ramps carry on from the checkpoint's; a fixed value given wins over it
        for name, ramp in (
            ("ring_scale", args.ring_ramp),
            ("start_spread", args.spread_ramp),
            ("wide_place", args.wide_ramp),
        ):
            if name in ck:
                setattr(env, name, float(ck[name]))
            if getattr(args, name) > 0 and ramp <= 0:
                setattr(env, name, getattr(args, name))
        if env.wide_place > 0:  # the wide range takes the ring's place
            env.ring_scale = 0.0
    ramp_hist: list[tuple[int, int]] = []
    """Per update: episodes finished and how many succeeded, for the ramps' success rate over the last 10 updates."""
    place_window: list[bool] = []
    window: list[bool] = []
    fields = [
        "iter",
        "wall_s",
        "env_steps",
        "episodes",
        "limit_scale",
        "place_scale",
        "act_blend",
        "reward_blend",
        "arm_limit",
        "kick_blend",
        "sing_blend",
        "sing_scale",
        "over_scale",
        "over_keep",
        "success_rate",
        "true_success_rate",
        "fail_rate",
        "timeout_rate",
        "arm_fail_rate",
        "self_fail_rate",
        "case_fail_rate",
        "nongrip_rate",
        "hand_rate",
        "opened_rate",
        "released_rate",
        "release_timeout_rate",
        "release_s_median",
        "door_push_mean",
        "kicks_mean",
        "contact_losses",
        "shut_share",
        "handle_rate",
        "edge_rate",
        "outer_rate",
        "inner_rate",
        "real_within_rate",
        "real_over_rate",
        "over_points",
        "real_f_peak",
        "real_t_peak",
        "sing_points",
        "wrist_sing_min",
        "sing_near_rate",
        "joint_over_rate",
        "cam_wrist",
        "cam_base",
        "cam_any",
        "joint_dps_peak",
        "jerk_points",
        "door_deg_end",
        "points_mean",
        "touch_rate",
        "u_peak_success",
        "return_mean",
        "lr",
        "std",
        "rot_std",
        "kl",
        "value_loss",
        "rs_episodes",
        "rs_released_rate",
        "rs_fail_rate",
        "rs_timeout_rate",
        "rs_release_s_median",
        "rs_door_push_mean",
        "ring_scale",
        "start_spread",
        "wide_place",
        "wide_far_success",
        "wide_high_success",
        "wide_turn_success",
        "view_success",
        "radial_cm_mean",
        "turn_deg_abs",
        "pan_deg_abs",
        "start_fell_back_rate",
        "success_near",
        "success_pan",
        "ramp_rate",
        "shut_rate",
        "cleared_rate",
        "slam_dps",
        "shut_press_n",
        "reopen_rate",
        "handoff_episodes",
        "handoff_cleared_rate",
        "fresh_cleared_rate",
        "after_episodes",
        "after_cleared_rate",
        "pressed_rate",
    ]
    if env.table_clear > 0:
        fields += ["table_clear_points", "table_clear_rate", "table_clear_steps", "tool_low_mm"]
    new_file = not (out / "progress.csv").exists()
    if not new_file:  # a resume that logs a column more: the old rows gain it, empty
        with open(out / "progress.csv", newline="") as f:
            old = list(csv.DictReader(f))
        if old and list(old[0].keys()) != fields:
            with open(out / "progress.csv", "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
                w.writeheader()
                w.writerows(old)
    csvf = open(out / "progress.csv", "a", newline="", buffering=1)
    writer = csv.DictWriter(csvf, fieldnames=fields)
    if new_file:
        writer.writeheader()
    t0, env_steps = time.time(), 0
    recent: list[tuple[bool, float]] = []
    best_key = (-1.0, -1.0, -1.0, -1.0, -1e9)
    lr = args.lr
    for it in range(start_iter, start_iter + args.iters):
        if getattr(env, "actuation", False):
            env.act_blend = 1.0 if args.act_ramp <= 0 else min(1.0, blend0 + (it - start_iter) / args.act_ramp)
        if args.arm_limit_start > 0:  # down from where it started (or where the resumed run had it) to ARM_LIMIT
            env.arm_limit = max(
                E.ARM_LIMIT,
                arm0 - (args.arm_limit_start - E.ARM_LIMIT) * (it - start_iter) / max(args.arm_limit_ramp, 1),
            )
        if getattr(env, "door_kicks", False):
            env.kick_blend = 1.0 if args.kick_ramp <= 0 else min(1.0, kblend0 + (it - start_iter) / args.kick_ramp)
        if env.joint_penalty:
            env.sing_blend = 1.0 if args.sing_ramp <= 0 else min(1.0, sblend0 + (it - start_iter) / args.sing_ramp)
        if env.speed_reward or env.jerk_penalty:
            env.reward_blend = (
                1.0 if args.reward_ramp <= 0 else min(1.0, rblend0 + (it - start_iter) / args.reward_ramp)
            )
        finished = {
            "points": [],
            "touched": [],
            "success": [],
            "true_success": [],
            "failed": [],
            "truncated": [],
            "door": [],
            "u": [],
            "ret": [],
            "arm": [],
            "self": [],
            "case": [],
            "dps": [],
            "jerk": [],
            "nongrip": [],
            "kicks": [],
            "losses": [],
            "shut": [],
            "parts": [],
            "sing": [],
            "wsing": [],
            "over": [],
            "cw": [],
            "cb": [],
            "ca": [],
            "radial": [],
            "turn": [],
            "wide_d": [],
            "wide_yaw": [],
            "wide_up": [],
            "view": [],
            "pan": [],
            "fell": [],
            "rts": [],
            "rov": [],
            "ops": [],
            "rfp": [],
            "rtp": [],
            "hand": [],
            "opened": [],
            "released": [],
            "rel_s": [],
            "rto": [],
            "dpush": [],
            "closed": [],
            "cleared": [],
            "slam": [],
            "reopen": [],
            "handoff": [],
            "after": [],
            "pressed": [],
        }
        rs_done = {"released": [], "failed": [], "rto": [], "rel_s": [], "dpush": []}
        tclear: dict[str, list[float]] = {"points": [], "steps": [], "low": []}
        """``table_clear``: each ended episode's cost [points], its steps with any, its tool's lowest point [m] (all starts)."""
        """Release-start episodes that ended: kept out of ``finished``, whose rates they would flatter (they are
        not fresh openings), and reported as ``rs_*``."""
        with torch.no_grad():
            for h in range(H):
                obs = torch.as_tensor(obs_np, device=dev)
                critic = torch.as_tensor(critic_np, device=dev)
                ac.obs_norm.update(obs)
                ac.critic_norm.update(critic)
                d = ac.dist(obs)
                act = d.sample()
                buf["obs"][h], buf["critic"][h], buf["act"][h] = obs, critic, act
                buf["logp"][h] = d.log_prob(act).sum(-1)
                buf["val"][h] = ac.value(critic)
                obs_np, critic_np, rew, done, trunc, info = env.step(act.cpu().numpy())
                env_steps += n
                rew = rew.astype(np.float32)
                if trunc.any():  # a truncated world bootstraps from where it was cut
                    v_last = ac.value(torch.as_tensor(info["final_critic"], device=dev)).cpu().numpy()
                    rew = rew + args.gamma * np.where(trunc, v_last, 0.0).astype(np.float32)
                ep_ret += rew
                ended = done | trunc
                for w in np.flatnonzero(ended):
                    if "table_clear_points" in info:
                        tclear["points"].append(float(info["table_clear_points"][w]))
                        tclear["steps"].append(float(info["table_clear_steps"][w]))
                        tclear["low"].append(float(info["tool_low_min"][w]))
                    if info["release_start"][w]:
                        rs_done["released"].append(bool(info["released"][w]))
                        rs_done["failed"].append(bool(info["failed"][w]))
                        rs_done["rto"].append(bool(info["release_timeout"][w]))
                        rs_done["rel_s"].append(float(info["release_s"][w]))
                        rs_done["dpush"].append(float(info["door_push_n"][w]))
                        continue
                    finished["success"].append(bool(info["success"][w]))
                    finished["true_success"].append(bool(info["true_success"][w]))
                    finished["points"].append(float(info["points"][w]))
                    finished["touched"].append(bool(info["touched"][w]))
                    finished["failed"].append(bool(info["failed"][w]))
                    finished["truncated"].append(bool(trunc[w]))
                    finished["door"].append(float(info["door_deg"][w]))
                    finished["u"].append(float(info["u_peak"][w]))
                    finished["arm"].append(float(info["peak_arm_n"][w]))
                    finished["self"].append(float(info["peak_self_n"][w]))
                    finished["case"].append(float(info["peak_case_n"][w]))
                    finished["dps"].append(float(info["peak_joint_dps"][w]))
                    finished["jerk"].append(float(info["jerk_points"][w]))
                    finished["nongrip"].append(bool(info["nongrip_touch"][w]))
                    finished["hand"].append(bool(info["hand_touch"][w]))
                    finished["opened"].append(bool(info["opened"][w]))
                    finished["released"].append(bool(info["released"][w]))
                    finished["rel_s"].append(float(info["release_s"][w]))
                    finished["rto"].append(bool(info["release_timeout"][w]))
                    finished["dpush"].append(float(info["door_push_n"][w]))
                    if args.close:
                        finished["closed"].append(bool(info["closed"][w]))
                        finished["cleared"].append(bool(info["cleared"][w]))
                        finished["slam"].append(float(info["slam_dps"][w]))
                        finished["reopen"].append(bool(info["reopened"][w]))
                        finished["handoff"].append(bool(info["close_start"][w]))
                        finished["after"].append(bool(info["after_start"][w]))
                        finished["pressed"].append(bool(info["pressed"][w]))
                    finished["kicks"].append(float(info["kicks"][w]))
                    finished["losses"].append(float(info["contact_losses"][w]))
                    finished["shut"].append(float(info["shut_share"][w]))
                    finished["parts"].append(info["parts"][w].astype(float))
                    finished["sing"].append(float(info["sing_points"][w]))
                    finished["wsing"].append(float(info["wrist_sing_min_deg"][w]))
                    finished["over"].append(float(info["joint_over_deg"][w]))
                    finished["cw"].append(float(info["cam_wrist_share"][w]))
                    if "ring_radial" in info:
                        finished["radial"].append(float(info["ring_radial"][w]))
                        finished["turn"].append(float(info["ring_turn"][w]))
                        finished["pan"].append(float(info["start_pan"][w]))
                        finished["fell"].append(bool(info["start_fell_back"][w]))
                        finished["wide_d"].append(float(np.hypot(info["world_dx"][w], info["world_dy"][w])))
                        finished["wide_yaw"].append(float(abs(info["world_dyaw"][w])))
                        finished["wide_up"].append(float(info["world_dz"][w]))
                        finished["view"].append(bool(info["view_start"][w]))
                    if "real_true_success" in info:
                        finished["rts"].append(bool(info["real_true_success"][w]))
                        finished["rov"].append(bool(info["real_over"][w]))
                        finished["ops"].append(float(info["over_points"][w]))
                        finished["rfp"].append(float(info["real_f_peak"][w]))
                        finished["rtp"].append(float(info["real_t_peak"][w]))
                    finished["cb"].append(float(info["cam_base_share"][w]))
                    finished["ca"].append(float(info["cam_any_share"][w]))
                    finished["ret"].append(float(ep_ret[w]))
                ep_ret[ended] = 0.0
                buf["rew"][h] = torch.as_tensor(rew, device=dev)
                buf["done"][h] = torch.as_tensor(ended.astype(np.float32), device=dev)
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

        b_obs, b_critic, b_act = (buf[k].reshape(H * n, -1) for k in ("obs", "critic", "act"))
        b_logp, b_adv, b_ret, b_val = (x.reshape(-1) for x in (buf["logp"], adv, ret, buf["val"]))
        b_adv = (b_adv - b_adv.mean()) / (b_adv.std() + 1e-8)
        mb = H * n // args.minibatches
        kl_mean, v_loss_mean = 0.0, 0.0
        for _ in range(args.epochs):
            perm = torch.randperm(H * n, device=dev)
            for s in range(0, H * n, mb):
                i = perm[s : s + mb]
                d = ac.dist(b_obs[i])
                logp = d.log_prob(b_act[i]).sum(-1)
                ratio = torch.exp(logp - b_logp[i])
                pg = -torch.min(ratio * b_adv[i], torch.clamp(ratio, 1 - args.clip, 1 + args.clip) * b_adv[i]).mean()
                v = ac.value(b_critic[i])
                v_clip = b_val[i] + torch.clamp(v - b_val[i], -args.clip, args.clip)
                v_loss = torch.max((v - b_ret[i]) ** 2, (v_clip - b_ret[i]) ** 2).mean()
                ent = d.entropy().sum(-1).mean()
                warming = it - start_iter < args.critic_warmup
                loss = (0.0 if warming else pg - args.entropy * ent) + 1.0 * v_loss
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(ac.parameters(), 1.0)
                opt.step()
                if args.std_floor > 0:
                    with torch.no_grad():
                        ac.log_std.clamp_(min=float(np.log(args.std_floor)))
                if args.rot_std_floor > 0:
                    with torch.no_grad():
                        ac.log_std[3:6] = ac.log_std[3:6].clamp(min=float(np.log(args.rot_std_floor)))
                with torch.no_grad():
                    kl = (b_logp[i] - logp).mean().item()
                kl_mean += kl / (args.epochs * args.minibatches)
                v_loss_mean += v_loss.item() / (args.epochs * args.minibatches)
            # an adaptive step: the KL between rollouts held near the target (not while the actor is held)
        if it - start_iter < args.critic_warmup:
            pass
        elif kl_mean > 2 * args.kl:
            lr = max(lr / 1.5, 1e-5)
        elif kl_mean < args.kl / 2:
            lr = min(lr * 1.5, 1e-3)
        for g in opt.param_groups:
            g["lr"] = lr

        k = len(finished["success"])
        ramp_hist = [*ramp_hist, (k, int(sum(finished["success"])))][-10:]
        ramp_n = sum(n_ for n_, _ in ramp_hist)
        ramp_rate = sum(s_ for _, s_ in ramp_hist) / ramp_n if len(ramp_hist) == 10 and ramp_n else float("nan")
        succ = float(np.mean(finished["success"])) if k else float("nan")
        true_succ = float(np.mean(finished["true_success"])) if k else float("nan")
        row = {
            "iter": it,
            "wall_s": round(time.time() - t0, 1),
            "env_steps": env_steps,
            "episodes": k,
            "limit_scale": env.limit_scale,
            "place_scale": getattr(env, "place_scale", 0.0),
            "act_blend": getattr(env, "act_blend", 1.0),
            "reward_blend": env.reward_blend,
            "arm_limit": env.arm_limit,
            "kick_blend": getattr(env, "kick_blend", 0.0),
            "sing_blend": env.sing_blend,
            "sing_scale": env.sing_scale,
            "over_scale": env.over_scale,
            "over_keep": env.over_keep,
            "success_rate": succ,
            "true_success_rate": true_succ,
            "fail_rate": float(np.mean(finished["failed"])) if k else float("nan"),
            "timeout_rate": float(np.mean(finished["truncated"])) if k else float("nan"),
            "arm_fail_rate": float(np.mean([a > E.ARM_LIMIT for a in finished["arm"]])) if k else float("nan"),
            "self_fail_rate": float(np.mean([a > E.SELF_LIMIT for a in finished["self"]])) if k else float("nan"),
            "case_fail_rate": float(np.mean([a > E.CASE_LIMIT for a in finished["case"]])) if k else float("nan"),
            "nongrip_rate": float(np.mean(finished["nongrip"])) if k else float("nan"),
            "hand_rate": float(np.mean(finished["hand"])) if k else float("nan"),
            "opened_rate": float(np.mean(finished["opened"])) if k else float("nan"),
            "released_rate": float(np.mean(finished["released"])) if k else float("nan"),
            "release_timeout_rate": float(np.mean(finished["rto"])) if k else float("nan"),
            "release_s_median": float(np.nanmedian(finished["rel_s"]))
            if np.isfinite(finished["rel_s"]).any()
            else float("nan"),
            "door_push_mean": float(
                np.mean([d for d, o in zip(finished["dpush"], finished["opened"], strict=True) if o])
            )
            if any(finished["opened"])
            else float("nan"),
            "kicks_mean": float(np.mean(finished["kicks"])) if k else float("nan"),
            "contact_losses": float(np.mean(finished["losses"])) if k else float("nan"),
            "sing_points": float(np.mean(finished["sing"])) if k else float("nan"),
            "wrist_sing_min": float(np.median(finished["wsing"])) if k else float("nan"),
            "joint_over_rate": float(np.mean([o > 0 for o in finished["over"]])) if k else float("nan"),
            "sing_near_rate": float(np.mean([s_ < 5.0 for s_ in finished["wsing"]])) if k else float("nan"),
            "cam_wrist": float(np.mean(finished["cw"])) if k else float("nan"),
            "cam_base": float(np.mean(finished["cb"])) if k else float("nan"),
            "cam_any": float(np.mean(finished["ca"])) if k else float("nan"),
            "real_within_rate": float(np.mean(finished["rts"])) if finished["rts"] else float("nan"),
            "real_over_rate": float(np.mean(finished["rov"])) if finished["rov"] else float("nan"),
            "over_points": float(np.mean(finished["ops"])) if finished["ops"] else float("nan"),
            "real_f_peak": float(np.median(finished["rfp"])) if finished["rfp"] else float("nan"),
            "real_t_peak": float(np.median(finished["rtp"])) if finished["rtp"] else float("nan"),
            "shut_share": float(np.nanmean(finished["shut"]))
            if k and np.isfinite(finished["shut"]).any()
            else float("nan"),
            **{
                f"{name}_rate": (float(np.mean([p[j] for p in finished["parts"]])) if k else float("nan"))
                for j, name in enumerate(("handle", "edge", "outer", "inner"))
            },
            "joint_dps_peak": float(np.median(finished["dps"])) if k else float("nan"),
            "jerk_points": float(np.mean(finished["jerk"])) if k else float("nan"),
            "door_deg_end": float(np.mean(finished["door"])) if k else float("nan"),
            "points_mean": float(np.mean(finished["points"])) if k else float("nan"),
            "touch_rate": float(np.mean(finished["touched"])) if k else float("nan"),
            "u_peak_success": float(np.mean([u for u, s in zip(finished["u"], finished["success"], strict=False) if s]))
            if any(finished["success"])
            else float("nan"),
            "return_mean": float(np.mean(finished["ret"])) if k else float("nan"),
            "rs_episodes": len(rs_done["released"]),
            "rs_released_rate": float(np.mean(rs_done["released"])) if rs_done["released"] else float("nan"),
            "rs_fail_rate": float(np.mean(rs_done["failed"])) if rs_done["released"] else float("nan"),
            "rs_timeout_rate": float(np.mean(rs_done["rto"])) if rs_done["released"] else float("nan"),
            "rs_release_s_median": float(np.nanmedian(rs_done["rel_s"]))
            if np.isfinite(rs_done["rel_s"]).any()
            else float("nan"),
            "rs_door_push_mean": float(np.mean(rs_done["dpush"])) if rs_done["released"] else float("nan"),
            "lr": lr,
            "std": float(ac.log_std.exp().mean().detach()),
            "rot_std": float(ac.log_std[3:6].exp().mean().detach()),
            "kl": kl_mean,
            "value_loss": v_loss_mean,
            "ring_scale": getattr(env, "ring_scale", 0.0),
            "start_spread": getattr(env, "start_spread", 0.0),
            "wide_place": getattr(env, "wide_place", 0.0),
            "wide_far_success": _rate(finished["success"], np.array(finished["wide_d"]) >= 0.2)
            if finished["wide_d"]
            else float("nan"),
            "wide_high_success": _rate(finished["success"], np.array(finished["wide_up"]) >= 0.035)
            if finished["wide_up"]
            else float("nan"),
            "wide_turn_success": _rate(finished["success"], np.array(finished["wide_yaw"]) >= math.radians(20))
            if finished["wide_yaw"]
            else float("nan"),
            "view_success": _rate(finished["success"], finished["view"]) if finished["view"] else float("nan"),
            "radial_cm_mean": float(np.mean(finished["radial"])) * 100 if finished["radial"] else float("nan"),
            "turn_deg_abs": float(np.degrees(np.mean(np.abs(finished["turn"])))) if finished["turn"] else float("nan"),
            "pan_deg_abs": float(np.degrees(np.mean(np.abs(finished["pan"])))) if finished["pan"] else float("nan"),
            "start_fell_back_rate": float(np.mean(finished["fell"])) if finished["fell"] else float("nan"),
            "success_near": _rate(finished["success"], np.array(finished["radial"]) <= -0.10)
            if finished["radial"]
            else float("nan"),
            "ramp_rate": ramp_rate,
            "success_pan": _rate(finished["success"], np.abs(finished["pan"]) > math.radians(45))
            if finished["pan"]
            else float("nan"),
        }
        if args.close:
            hand = np.array(finished["handoff"], dtype=bool)
            after = np.array(finished["after"], dtype=bool)
            fresh = ~hand & ~after
            row |= {
                "shut_rate": float(np.mean(finished["closed"])) if k else float("nan"),
                "cleared_rate": float(np.mean(finished["cleared"])) if k else float("nan"),
                "slam_dps": float(np.nanmedian(finished["slam"]))
                if np.isfinite(finished["slam"]).any()
                else float("nan"),
                "shut_press_n": float(
                    np.mean([d for d, c in zip(finished["dpush"], finished["closed"], strict=True) if c])
                )
                if any(finished["closed"])
                else float("nan"),
                "reopen_rate": float(np.mean(finished["reopen"])) if k else float("nan"),
                "handoff_episodes": int(hand.sum()),
                "handoff_cleared_rate": _rate(finished["cleared"], hand) if hand.any() else float("nan"),
                "fresh_cleared_rate": _rate(finished["cleared"], fresh) if fresh.any() else float("nan"),
                "after_episodes": int(after.sum()),
                "after_cleared_rate": _rate(finished["cleared"], after) if after.any() else float("nan"),
                "pressed_rate": float(np.mean(finished["pressed"])) if k else float("nan"),
            }
        if env.table_clear > 0:
            row |= {
                "table_clear_points": float(np.mean(tclear["points"])) if tclear["points"] else float("nan"),
                "table_clear_rate": float(np.mean([s_ > 0 for s_ in tclear["steps"]]))
                if tclear["steps"]
                else float("nan"),
                "table_clear_steps": float(np.mean(tclear["steps"])) if tclear["steps"] else float("nan"),
                "tool_low_mm": float(np.median(tclear["low"])) * 1000 if tclear["low"] else float("nan"),
            }
        writer.writerow(row)
        if it % 5 == 0 or k:
            say(" ".join(f"{key} {val:.3g}" if isinstance(val, float) else f"{key} {val}" for key, val in row.items()))
        ck = {
            "model": ac.state_dict(),
            "opt": opt.state_dict(),
            "iter": it,
            "settings": settings,
            "limit_scale": env.limit_scale,
            "place_scale": getattr(env, "place_scale", 0.0),
            "act_blend": getattr(env, "act_blend", 1.0),
            "reward_blend": env.reward_blend,
            "arm_limit": env.arm_limit,
            "kick_blend": getattr(env, "kick_blend", 0.0),
            "sing_blend": env.sing_blend,
            "sing_scale": env.sing_scale,
            "sing_adapt": adapt,
            "over_scale": env.over_scale,
            "over_adapt": over_adapt,
            "over_keep": env.over_keep,
            "half_adapt": half_adapt,
            "ring_scale": getattr(env, "ring_scale", 0.0),
            "start_spread": getattr(env, "start_spread", 0.0),
            "wide_place": getattr(env, "wide_place", 0.0),
            "table_clear": env.table_clear,
            "square_table": env.square_table,
        }
        last = it == start_iter + args.iters - 1  # the run's final update is always kept
        if it % 10 == 0 or last:
            save(ck, out / "latest.pt")
        if args.snapshot_every and (it % args.snapshot_every == 0 or last):
            save(ck, out / f"ckpt_{it:05d}.pt")
        # The best: the printer moved furthest and the arm model furthest in, then most true successes, then most
        # points, over the last 512 episodes (a stage of a curriculum further on is harder: its rate is not comparable).
        recent = (recent + list(zip(finished["true_success"], finished["points"] or finished["ret"], strict=False)))[
            -512:
        ]
        if it % 10 == 0 and len(recent) >= 256:
            key = (
                float(
                    getattr(env, "ring_scale", 0.0)
                    + getattr(env, "start_spread", 0.0)
                    + getattr(env, "wide_place", 0.0)
                ),
                float(getattr(env, "place_scale", 0.0)),
                round(float(getattr(env, "act_blend", 1.0)), 2),
                float(np.mean([r[0] for r in recent])),
                float(np.mean([r[1] for r in recent])),
            )
            if key > best_key:
                best_key = key
                save(ck, out / "best.pt")
                (out / "best.json").write_text(
                    json.dumps(
                        {
                            "iter": it,
                            "place_scale": key[1],
                            "act_blend": key[2],
                            "ring_scale": getattr(env, "ring_scale", 0.0),
                            "start_spread": getattr(env, "start_spread", 0.0),
                            "true_success_rate": key[3],
                            "points_mean": key[4],
                            "episodes": len(recent),
                        }
                    )
                )
        # The curriculum: past the success rate asked, the limits come down towards the true ones.
        window = (window + finished["success"])[-256:]
        if (
            args.reward == "strict"
            and env.limit_scale > 1.0
            and len(window) >= 128
            and np.mean(window) >= args.tighten_at
        ):
            env.limit_scale = max(1.0, env.limit_scale * args.tighten_by)
            window = []
            say(
                f"iter {it}: limits now {env.limit_scale:.2f} x (F {E.F_LIMIT * env.limit_scale:.0f} N, "
                f"tau {E.TAU_LIMIT * env.limit_scale:.2f} N m)"
            )
        # The joint penalty: doubled while the joints do not answer it (near a singularity or past +-180 deg).
        if args.sing_adapt and env.joint_penalty and k:
            joint_window = (
                joint_window
                + [max(o > 0, s_ < 5.0) for o, s_ in zip(finished["over"], finished["wsing"], strict=False)]
            )[-4096:]
            succ_window = (succ_window + [float(x) for x in finished["success"]])[-4096:]
            true_window = (true_window + [float(x) for x in finished["true_success"]])[-4096:]
            if adapt["last_it"] is None:
                adapt["last_it"] = it
            if it - adapt["last_it"] >= args.sing_adapt_every and len(joint_window) >= args.sing_adapt_min:
                level = float(np.mean(joint_window))
                s_now = float(np.mean(succ_window))
                t_now = float(np.mean(true_window))
                if adapt["base_succ"] is None:
                    adapt["base_succ"] = s_now
                if adapt.get("base_true") is None:
                    adapt["base_true"] = t_now
                if (
                    not args.no_sing_guard
                    and (s_now < adapt["base_succ"] - 0.10 or t_now < adapt["base_true"] - 0.05)
                    and env.sing_scale > 1.0
                ):
                    # Too much: the door stops opening, or the forces go over. Back off one step and hold there.
                    old = env.sing_scale
                    env.sing_scale = env.sing_scale / 2.0
                    adapt["frozen"] = True
                    say(
                        f"iter {it}: joint penalty x{old:g} -> x{env.sing_scale:g} and held: door to 90 deg {s_now:.3f} "
                        f"(was {adapt['base_succ']:.3f}), within limits {t_now:.3f} (was {adapt['base_true']:.3f})"
                    )
                elif adapt["frozen"]:
                    pass
                elif adapt["level"] is None or level > adapt["level"] - 0.05:
                    if level > args.sing_adapt_target and env.sing_scale < args.sing_adapt_cap:
                        old = env.sing_scale
                        env.sing_scale = min(args.sing_adapt_cap, env.sing_scale * 2.0)
                        was = "first check" if adapt["level"] is None else f"was {adapt['level']:.3f}"
                        say(
                            f"iter {it}: joint penalty x{old:g} -> x{env.sing_scale:g} (episodes near a singularity or past "
                            f"+-180 deg: {level:.3f}, {was})"
                        )
                        adapt["level"] = level
                else:
                    say(
                        f"iter {it}: joint penalty held at x{env.sing_scale:g}: episodes near a singularity or past +-180 deg "
                        f"down to {level:.3f} from {adapt['level']:.3f}"
                    )
                    adapt["level"] = level
                adapt["last_it"] = it
        # The real stop's cost: doubled while the share of episodes over 100 N / 5 N m (raw) does not fall.
        if args.over_adapt and env.over_penalty and finished["rov"]:
            over_window = (over_window + [float(x) for x in finished["rov"]])[-4096:]
            if over_adapt["last_it"] is None:
                over_adapt["last_it"] = it
            if it - over_adapt["last_it"] >= args.over_adapt_every and len(over_window) >= args.sing_adapt_min:
                level = float(np.mean(over_window))
                if over_adapt["level"] is None or level > over_adapt["level"] - 0.05:
                    if level > args.over_adapt_target and env.over_scale < args.over_adapt_cap:
                        old = env.over_scale
                        env.over_scale = min(args.over_adapt_cap, env.over_scale * 2.0)
                        was = "first check" if over_adapt["level"] is None else f"was {over_adapt['level']:.3f}"
                        say(
                            f"iter {it}: over-limit cost x{old:g} -> x{env.over_scale:g} (episodes over the real stop: "
                            f"{level:.3f}, {was})"
                        )
                        over_adapt["level"] = level
                else:
                    say(
                        f"iter {it}: over-limit cost held at x{env.over_scale:g}: episodes over the real stop down to "
                        f"{level:.3f} from {over_adapt['level']:.3f}"
                    )
                    over_adapt["level"] = level
                over_adapt["last_it"] = it
        # The over-limit share kept: halved while the openings within the real stop do not rise.
        if args.half_adapt and env.over_half and finished["rts"]:
            half_window = (half_window + [float(x) for x in finished["rts"]])[-4096:]
            if half_adapt["last_it"] is None:
                half_adapt["last_it"] = it
            if it - half_adapt["last_it"] >= args.half_adapt_every and len(half_window) >= args.sing_adapt_min:
                level = float(np.mean(half_window))
                if half_adapt["level"] is None or level < half_adapt["level"] + 0.05:
                    if level < args.half_adapt_target and env.over_keep > args.half_adapt_floor:
                        old = env.over_keep
                        env.over_keep = max(args.half_adapt_floor, env.over_keep / 2.0)
                        was = "first check" if half_adapt["level"] is None else f"was {half_adapt['level']:.3f}"
                        say(
                            f"iter {it}: over-limit share kept {old:g} -> {env.over_keep:g} (opened within the real stop: "
                            f"{level:.3f}, {was})"
                        )
                        half_adapt["level"] = level
                else:
                    say(
                        f"iter {it}: over-limit share kept held at {env.over_keep:g}: opened within the real stop up to "
                        f"{level:.3f} from {half_adapt['level']:.3f}"
                    )
                    half_adapt["level"] = level
                half_adapt["last_it"] = it
        # The ring and the spread: grown a step each update the success rate over the last 10 updates is up to the floor.
        if ramp_rate >= args.ramp_floor:
            if args.ring_ramp > 0 and hasattr(env, "ring_scale"):
                env.ring_scale = min(1.0, env.ring_scale + 1.0 / args.ring_ramp)
            if args.spread_ramp > 0 and hasattr(env, "start_spread"):
                env.start_spread = min(1.0, env.start_spread + 1.0 / args.spread_ramp)
            if args.wide_ramp > 0 and hasattr(env, "wide_place"):
                env.wide_place = min(1.0, env.wide_place + 1.0 / args.wide_ramp)
        # The printer's placement: past the true success rate asked, it is moved further each episode.
        if it - start_iter >= args.critic_warmup:
            place_window = (place_window + finished["true_success"])[-256:]
        if (
            getattr(env, "place_scale", 1.0) < 1.0
            and len(place_window) >= 256
            and np.mean(place_window) >= args.place_grow_at
        ):
            env.place_scale = min(1.0, env.place_scale + args.place_grow_by)
            place_window = []
            recent = []  # the best is judged on this stage's episodes alone
            r = F.PLACE_RANGE * env.place_scale
            say(
                f"iter {it}: the printer now moved up to {r[0] * 100:.1f} cm, {r[1] * 100:.1f} cm, "
                f"{np.degrees(r[2]):.1f} deg"
            )


if __name__ == "__main__":
    main()
