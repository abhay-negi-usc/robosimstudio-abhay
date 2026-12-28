# SPDX-License-Identifier: Apache-2.0
"""Find the printer: pan waypoints that bring the wrist camera to the handle, and the printer's azimuth from it.

The door policy needs the printer's azimuth (``door_policy_runtime.AzimuthFrame``) and a start pose turned to it (the
canonical start, the pan joint turned by theta). When the arm cannot see the printer at first there are two ways, both
plans in joint space only (the pan joint turns; the other five joints stay at :data:`HOME_Q`'s, where the D415 looks
out level at the handle's height). Nothing here talks to a robot or a simulator: ``look(q, t)`` is the camera, and the
plan comes back as waypoints for the caller to play (ur5-VLA on the cell, only with the operator's go).

* :func:`find_with_prior` -- *give it an initial position*: turn the pan to a rough prior of the azimuth
  (``theta_prior``, good to about 15 degrees, which the camera's 56 degree view takes), look, then turn to the
  canonical start turned by the azimuth the handle gives. Without a look there, it scans on from where it stands.
* :func:`find_by_scan` -- *let it look on its own*: no prior; the pan sweeps at :data:`SCAN_RATE` from home until the
  camera finds the handle, then as above.

``look(q, t)`` returns the handle's centre in base (door shut; the camera's find, ``[3]``) or None for no find. The
azimuth is ``door_policy_runtime.azimuth_of`` of the median of the finds (the handle with the door shut; at a
door angle d the handle sits further round the hinge).
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
from door_policy_runtime import azimuth_of, wrap

HOME_Q = np.radians([-19.49348625, -42.49401168, -91.11897874, -72.2839398, 93.36364527, -3.32973451])
"""The canonical start (the training's fresh start, ``demo_clean_states.npz`` row 0, arm joints) [rad]: the wrist
camera looks out at the nominal printer's handle level, 0.9 m away. The policy's frame turns its pan by theta."""
DT = 0.1
SCAN_RATE = math.radians(30.0)
TURN_RATE = math.radians(60.0)
"""The pan's top speed in the scan, and in a turn to a place already known [rad/s] (the cell's joints take 120 deg/s)."""
PAN_ACCEL = math.radians(120.0)
"""The pan's acceleration, speeding up and stopping [rad/s^2]."""
DWELL_FINDS, DWELL_MAX = 5, 1.5
"""A look stands still for this many finds or this long [s] (the camera drops about one look in ten)."""
SCAN_TURN_MAX = 2 * math.pi
PAN_LIMIT = 2 * math.pi - 0.1
"""The pan's range [rad] in either direction (the UR5's joint takes plus or minus 360 degrees)."""

Look = Callable[[np.ndarray, float], "np.ndarray | None"]


@dataclass
class FindResult:
    found: bool
    theta: float = 0.0
    """The printer's azimuth from nominal [rad], from the handle's finds (0 if none)."""
    waypoints: np.ndarray = field(default_factory=lambda: np.zeros((0, 7)))
    """``[N, 7]``: time [s] from the plan's start, then the six joints [rad], every :data:`DT`; the last row is the
    pose the policy starts from (the canonical start turned by theta, the pan to within 2 pi of it)."""
    t_first: float = math.nan
    """When the camera first found the handle [s]."""
    n_finds: int = 0
    used_scan: bool = False
    """The plan scanned (always, or after the prior's look found nothing)."""
    theta_first: float = math.nan
    """The azimuth from the first look, before the camera was turned to face it."""

    @property
    def duration(self) -> float:
        return float(self.waypoints[-1, 0]) if len(self.waypoints) else 0.0


class _Plan:
    """The pan's waypoints so far, and the camera's finds along them."""

    def __init__(self, look: Look, q_home: np.ndarray) -> None:
        self.look = look
        self.q = np.array(q_home, dtype=np.float64)
        self.rows: list[np.ndarray] = [np.r_[0.0, self.q]]
        self.finds: list[np.ndarray] = []
        self.t_first = math.nan

    @property
    def t(self) -> float:
        return float(self.rows[-1][0])

    def _step_to(self, pan: float) -> None:
        self.q = self.q.copy()
        self.q[0] = pan
        self.rows.append(np.r_[self.t + DT, self.q])

    def _look(self) -> bool:
        h = self.look(self.q.copy(), self.t)
        if h is None:
            return False
        self.finds.append(np.asarray(h, dtype=np.float64))
        if math.isnan(self.t_first):
            self.t_first = self.t
        return True

    def turn_to(self, pan: float, rate: float = TURN_RATE) -> None:
        """A trapezoid in speed from the pan now to ``pan``, looking on the way (the camera is moving)."""
        d = pan - self.q[0]
        v, sign = 0.0, math.copysign(1.0, d)
        p0 = self.q[0]
        left = abs(d)
        while left > 1e-9:
            brake = v * v / (2 * PAN_ACCEL)
            v = min(v + PAN_ACCEL * DT, rate) if left > brake else max(v - PAN_ACCEL * DT, 0.05)
            moved = min(v * DT, left)
            left -= moved
            p0 += sign * moved
            self._step_to(p0)
            self._look()

    def dwell(self, until_finds: int = DWELL_FINDS, max_s: float = DWELL_MAX) -> None:
        got, t0 = 0, self.t
        while got < until_finds and self.t - t0 < max_s:
            self._step_to(self.q[0])
            got += self._look()

    def scan(self, rate: float = SCAN_RATE, max_turn: float = SCAN_TURN_MAX) -> bool:
        """Sweep the pan up (positive) at ``rate`` until the first find, then stop (looking while it brakes)."""
        v, start = 0.0, self.q[0]
        while self.q[0] - start < max_turn and self.q[0] < PAN_LIMIT:
            v = min(v + PAN_ACCEL * DT, rate)
            self._step_to(self.q[0] + v * DT)
            if self._look():
                break
        else:
            return False
        while v > 0.0:
            v = max(v - PAN_ACCEL * DT, 0.0)
            self._step_to(self.q[0] + v * DT)
            self._look()
        return True

    def theta(self) -> float:
        return azimuth_of(np.median(np.stack(self.finds), 0))


def _pan_for(theta: float, near: float, q_home: np.ndarray) -> float:
    """The pan of the canonical start turned by ``theta``, the equivalent (2 pi apart) nearest ``near``, in range."""
    pan = q_home[0] + theta
    pan += 2 * math.pi * round((near - pan) / (2 * math.pi))
    if abs(pan) > PAN_LIMIT:
        pan -= 2 * math.pi * math.copysign(1.0, pan)
    return pan


def _finish(plan: _Plan, q_home: np.ndarray, used_scan: bool) -> FindResult:
    """Turn to face the azimuth the finds give, look again from there, and settle on the pooled finds."""
    if not plan.finds:
        return FindResult(False, waypoints=np.stack(plan.rows), used_scan=used_scan)
    theta_first = plan.theta()
    plan.turn_to(_pan_for(theta_first, plan.q[0], q_home))
    plan.dwell()
    theta = plan.theta()
    pan = _pan_for(theta, plan.q[0], q_home)
    if abs(pan - plan.q[0]) > math.radians(0.5):  # the pooled finds moved the azimuth: face it
        plan.turn_to(pan)
    return FindResult(True, theta, np.stack(plan.rows), plan.t_first, len(plan.finds), used_scan, theta_first)


def find_with_prior(look: Look, theta_prior: float, q_home: np.ndarray = HOME_Q) -> FindResult:
    """Turn to ``q_home`` with its pan moved by ``theta_prior`` [rad], look; scan on if nothing was seen; then settle."""
    plan = _Plan(look, q_home)
    plan.turn_to(_pan_for(wrap(theta_prior), q_home[0], q_home))
    plan.dwell()
    scanned = False
    if not plan.finds:
        scanned = True
        plan.scan()
    return _finish(plan, q_home, scanned)


def find_by_scan(look: Look, q_home: np.ndarray = HOME_Q) -> FindResult:
    """No prior: from home, sweep the pan at :data:`SCAN_RATE` until the camera finds the handle; then settle."""
    plan = _Plan(look, q_home)
    plan.dwell(1, DT)  # home's own look
    scanned = not plan.finds
    if scanned:
        plan.scan()
    return _finish(plan, q_home, scanned)
