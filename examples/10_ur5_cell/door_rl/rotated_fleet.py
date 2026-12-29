# SPDX-License-Identifier: Apache-2.0
"""Test-only: the door fleet with the whole world turned about the base's z by ``phi``.

``FreeDoorFleet`` trains in a canonical frame (the printer on its nominal azimuth). Here every episode's printer and
fresh start are the canonical draw turned about the base's z by ``phi`` (set ``env.phi_az`` before ``reset``; a
scalar, or one angle per world): the printer's origin and yaw, and the start's shoulder pan. The base camera stays
where it was (it is fixed in the room), so it sees the handle from some ``phi`` and not others. Nothing in
``door_env*.py`` is touched.

* the printer: ``place_printer`` is given the canonical (dx, dy, dyaw, dz); the printer's origin goes to Rz(phi) of its
  canonical origin and its yaw turns by phi (``place_map`` turns about the nominal origin, then adds (dx, dy)).
* the start: ``_spread_start`` (the ``start_spread`` machinery, which fresh starts take) adds phi to the pan.
  Part-way, scattered and release starts are not used (the IK that moves them with the printer cannot follow a
  quarter turn).
* the workspace: ``_clamp_target`` holds the TCP target to the canonical box turned by phi, as the runtime's
  ``AzimuthFrame.clamp`` does (ring_scale's annulus would also change the printer's draw and the camera's pose).
* the action: ``step`` takes the world-frame hand velocity, which can be over 1 per axis after a turn; the env
  clips each axis, so it is scaled into the box and the speed gain scaled back, which is the same move.
"""

from __future__ import annotations

import door_env_free as F
import numpy as np
import printer_door
from door_policy_runtime import rot_z


def _rz_rows(phi: np.ndarray) -> np.ndarray:
    c, s = np.cos(phi), np.sin(phi)
    R = np.zeros((len(phi), 3, 3))
    R[:, 0, 0], R[:, 0, 1], R[:, 1, 0], R[:, 1, 1], R[:, 2, 2] = c, -s, s, c, 1.0
    return R


class RotatedFleet(F.FreeDoorFleet):
    phi_az: float | np.ndarray = 0.0
    clamp_theta: float | np.ndarray | None = None
    """The workspace box is turned by this (the frame the policy is run in); None: by phi, the world's own."""
    cam_follow: bool = False
    """False: the base camera stays where the room has it. True: it is turned by phi with the printer, so the
    world is turned as a whole (the camera too) and the phi = 0 episodes are repeated exactly."""

    def _phi(self, worlds: np.ndarray) -> np.ndarray:
        return np.broadcast_to(np.asarray(self.phi_az, dtype=float), (self.n,))[worlds]

    def place_printer(self, worlds, place):
        worlds = np.asarray(worlds, dtype=int)
        place = np.asarray(place, dtype=float).reshape(len(worlds), 4).copy()
        phi = self._phi(worlds)
        org = printer_door.placement()[0][:2]
        moved = np.einsum("kij,kj->ki", _rz_rows(phi)[:, :2, :2], org + place[:, :2])  # Rz(phi)(origin + d)
        place[:, :2] = moved - org
        place[:, 2] += phi
        super().place_printer(worlds, place)

    def _spread_start(self, q, worlds):
        out = q.copy()
        pan = self._phi(worlds) if not hasattr(self, "pan_extra") else np.asarray(self.pan_extra)[worlds]
        out[:, 0] += pan
        return out, pan, np.zeros(len(worlds), dtype=bool)

    def _clamp_target(self, p):
        phi = self._phi(np.arange(self.n)) if self.clamp_theta is None else np.broadcast_to(self.clamp_theta, (self.n,))
        R = _rz_rows(phi)
        q = np.clip(np.einsum("kji,kj->ki", R, p), *F.WORKSPACE)  # R^T p, in the canonical world
        return np.einsum("kij,kj->ki", R, q)

    def _look_base(self, worlds, q, door_deg):
        if not self.cam_follow:
            return super()._look_base(worlds, q, door_deg)
        pos0, R0, ring = self.base_cam_pos, self.base_cam_R, self.ring_scale
        R = _rz_rows(self._phi(np.arange(self.n)))
        self.base_cam_pos, self.base_cam_R = np.einsum("kij,kj->ki", R, pos0), R @ F.BASE_CAM_T[:3, :3]
        self.ring_scale = 1.0  # only _look_base reads it: the camera's own axes per world, not BASE_CAM_T's
        try:
            return super()._look_base(worlds, q, door_deg)
        finally:
            self.base_cam_pos, self.base_cam_R, self.ring_scale = pos0, R0, ring

    def step(self, actions):
        a = np.array(actions, dtype=np.float64)
        m = np.maximum(1.0, np.abs(a[:, :6]).max(1))
        a[:, :6] /= m[:, None]
        v0 = self.vgain.copy()
        self.vgain = v0 * m
        try:
            return super().step(a)
        finally:
            self.vgain = v0


def rot_actions(a: np.ndarray, phi: np.ndarray) -> np.ndarray:
    """Actions ``[n, 7]`` turned by each world's ``phi``: hand velocity (0-2) and turn rate (3-5); gripper as it is."""
    out = np.array(a, dtype=np.float64)
    R = _rz_rows(np.broadcast_to(np.asarray(phi, dtype=float), (len(out),)))
    out[:, :3] = np.einsum("kij,kj->ki", R, out[:, :3])
    out[:, 3:6] = np.einsum("kij,kj->ki", R, out[:, 3:6])
    return out


__all__ = ["RotatedFleet", "rot_actions", "rot_z"]
