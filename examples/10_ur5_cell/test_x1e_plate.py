# SPDX-License-Identifier: Apache-2.0
"""The X1E plate scene's Axia80 under the routine's stiffened arm (:data:`x1e_plate.ARM_GAIN`). Needs the GPU.

* The plate carried out at the routine's pull speed rings nothing into the reading: each control step's largest
  substep value stays within a few newtons of the step's mean. With the arm's targets stepped once per control step,
  the stiffened servo jolted the hand at every step's first substep, the pads rang on the plate, and the substep
  reading ran 10 N over the step's mean in every step of the pull (and 300-680 N, for one substep, in the demo
  replays, where MuJoCo's solver stopped at its iteration cap).
* The carried plate holds in the pads through the carried hold and the pull: a 100 N pinch carries far more than the
  sheet's weight and the pull's start, so it never slips. With MuJoCo's friction on the plate's boxes as well as the
  weld's, the two held the plate from different places and it slipped in the pads six times there.
* A plate carried with its rear end on the bed pad's rim (pinched 8 mm off the middle, after the re-grip) stays put
  in the pads: it keeps its angle in the hand within a degree and the wrist's torque stays under the arm's protective
  stop. With the carried sheet's rates taken relative to P, its inertia ignored P's turn, the rim fed the turn back
  into itself through the clamp, and the 2F-85's free fingers let it swing the plate rear-down and back by over 4
  degrees, the wrist reading 8 N m.

    uv run python examples/10_ur5_cell/test_x1e_plate.py
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import x1e_plate as XP

TIER = "medium"
"""Builds and steps a scene on the GPU."""


class TestCarriedPull(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # The routine without the camera's turn or the re-grip, from 5 cm out: pinch, lift, carry, pull.
        r = XP.Routine(camera_roll_deg=0.0, start_dist=0.05, regrip=False)
        cls.o = XP.run_routine(r, n=1, verbose=False, clearance_every=0, max_extra_steps=200)

    def test_the_pull_rings_nothing_into_the_reading(self):
        o = self.o
        pull = o["phase"][:, 0] == XP.ROUTINE_PHASES.index("pull")
        carried = o["mode"][:, 0] == 4
        alone = o["press_peak"][:, 0].max(axis=1) < 5.0  # nothing outside the tool touches it
        steps = pull & carried & alone
        self.assertGreater(int(steps.sum()), 60)
        ring = (o["peak"][steps, 0, :3] - np.abs(o["wrench"][steps, 0, :3])).max(axis=1)
        self.assertLess(float(np.median(ring)), 2.0)
        self.assertLess(float((ring > 5.0).mean()), 0.1)

    def test_the_carried_plate_holds_in_the_pads(self):
        carried = np.flatnonzero(self.o["mode"][:, 0] == 4)
        self.assertGreater(len(carried), 0)
        slips = self.o["slips"][:, 0]
        self.assertEqual(int(slips[-1]), int(slips[carried[0]]))


class TestCarriedOnTheRim(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # The whole routine from 5 cm out, pinched 8 mm off the middle: after the re-grip the carried sheet's rear end
        # comes down on the bed pad's rim.
        cls.o = XP.run_routine(XP.Routine(start_dist=0.05), n=1, verbose=False, clearance_every=0, y_off=0.008)

    def test_the_plate_stays_put_in_the_pads(self):
        o = self.o
        carried = np.flatnonzero(o["mode"][:, 0] == 4)
        self.assertGreater(len(carried), 0)
        # the plate's turn in the tool's frame, from when the carry has settled; the base's axes are the world's
        tool = XP.tip_pose(o["q"][:, 0])[1]
        in_hand = [t.T @ XP._rot(q) for t, q in zip(tool, o["plate_quat"][:, 0], strict=True)]
        ref = in_hand[carried[0] + 10]
        turn = [np.degrees(np.arccos(np.clip((np.trace(ref.T @ r) - 1.0) / 2.0, -1.0, 1.0))) for r in in_hand]
        self.assertLess(max(turn[carried[0] + 10 :]), 1.0)
        self.assertLess(float(np.abs(o["wrench"][carried[0] :, 0, 3:]).max()), XP.TAU_LIMIT)


if __name__ == "__main__":
    unittest.main()
