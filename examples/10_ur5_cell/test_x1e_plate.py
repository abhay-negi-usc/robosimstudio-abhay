# SPDX-License-Identifier: Apache-2.0
"""The X1E plate scene's Axia80 under the routine's stiffened arm (:data:`x1e_plate.ARM_GAIN`). Needs the GPU.

* The plate carried out at the routine's pull speed rings nothing into the reading: each control step's largest
  substep value stays within a few newtons of the step's mean. With the arm's targets stepped once per control step,
  the stiffened servo jolted the hand at every step's first substep, the pads rang on the plate, and the substep
  reading ran 10 N over the step's mean in every step of the pull (and 300-680 N, for one substep, in the demo
  replays, where MuJoCo's solver stopped at its iteration cap).
* The carried plate holds in the pads through the carried hold and the pull: a 100 N pinch carries far more than the
  sheet's weight and the pull's start, so the sheet does not slide in the pads: its mass centre keeps its place in
  the tool's frame to a couple of millimetres.
* A plate carried with its rear end on the bed pad's rim (pinched 8 mm off the middle, after the re-grip) stays put
  in the pads: it keeps its place and angle in the hand and the wrist's torque stays under the arm's protective stop.
* The bed's posts and guides stop the sheet in every world of a build with several: a plate with its magnet off,
  pushed at its rear toward either side or pushed back whole, comes to rest against them. A build with several worlds
  puts each static on a body of its own, and the plate once read such a shape's place off the body's origin: every
  world's sheet slid through its stops.

    uv run python examples/10_ur5_cell/test_x1e_plate.py
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import x1e_cad
import x1e_plate as XP

from robosimstudio_materials.magnetic_plate import MagnetSpec
from robosimstudio_materials.magnetic_plate.grid import plate_grid

TIER = "medium"
"""Builds and steps a scene on the GPU."""

DRIFT = 0.004
"""How far the carried sheet's mass centre may move in the tool's frame [m]: a bent sheet's centre moves with its sag."""


class TestCarriedPull(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # The routine without the camera's turn or the re-grip, from 5 cm out: pinch, lift, carry, pull.
        r = XP.Routine(camera_roll_deg=0.0, start_dist=0.05, regrip=False)
        cls.o = XP.run_routine(r, n=1, verbose=False, clearance_every=0, max_extra_steps=200)

    def test_the_pull_rings_nothing_into_the_reading(self):
        o = self.o
        pull = o["phase"][:, 0] == XP.ROUTINE_PHASES.index("pull")
        carried = o["mode"][:, 0] == XP.CARRIED
        alone = o["press_peak"][:, 0].max(axis=1) < 5.0  # nothing outside the tool touches it
        steps = pull & carried & alone
        self.assertGreater(int(steps.sum()), 60)
        ring = (o["peak"][steps, 0, :3] - np.abs(o["wrench"][steps, 0, :3])).max(axis=1)
        self.assertLess(float(np.median(ring)), 2.0)
        self.assertLess(float((ring > 5.0).mean()), 0.1)

    def test_the_carried_plate_holds_in_the_pads(self):
        carried = np.flatnonzero(self.o["mode"][:, 0] == XP.CARRIED)
        self.assertGreater(len(carried), 20)
        tool_p, tool_r = XP.tip_pose(self.o["q"][:, 0])
        in_hand = np.array([r.T @ (p - t) for r, p, t in zip(tool_r, self.o["plate_pos"][:, 0], tool_p, strict=True)])
        settled = carried[0] + 10
        drift = np.linalg.norm(in_hand[settled:] - in_hand[settled], axis=1)
        self.assertLess(float(drift.max()), DRIFT)


class TestCarriedOnTheRim(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # The whole routine from 5 cm out, pinched 8 mm off the middle: after the re-grip the carried sheet's rear end
        # comes down on the bed pad's rim.
        cls.o = XP.run_routine(XP.Routine(start_dist=0.05), n=1, verbose=False, clearance_every=0, y_off=0.008)

    def test_the_plate_stays_put_in_the_pads(self):
        o = self.o
        carried = np.flatnonzero(o["mode"][:, 0] == XP.CARRIED)
        self.assertGreater(len(carried), 0)
        # the plate's turn in the tool's frame over the last carry (the re-grip's, to the end), from when it has settled;
        # the hand lets go of the plate between the carries, so a turn across them is the hand's, not the pads'
        last = int(np.flatnonzero(o["mode"][:, 0] != XP.CARRIED)[-1]) + 1
        self.assertGreater(len(o["mode"]) - last, 60)
        tool = XP.tip_pose(o["q"][:, 0])[1]
        in_hand = [t.T @ XP._rot(q) for t, q in zip(tool, o["plate_quat"][:, 0], strict=True)]
        ref = in_hand[last + 10]
        turn = [
            np.degrees(np.arccos(np.clip((np.trace(ref.T @ r) - 1.0) / 2.0, -1.0, 1.0))) for r in in_hand[last + 10 :]
        ]
        self.assertLess(max(turn), 5.0)
        self.assertLess(float(np.abs(o["wrench"][carried[0] :, 0, 3:]).max()), XP.TAU_LIMIT)


class TestStops(unittest.TestCase):
    PUSH = 5.0
    """The push [N]: past what the bed's friction holds of the sheet's weight, a few times what the stops' first
    millimetre of give is."""

    def test_a_pushed_plate_rests_against_the_guides_and_the_posts_in_every_world(self):
        sim = XP.build(num_worlds=3, plate_kwargs={"magnet": MagnetSpec(pressure=1.0)})
        plate = sim["plate"].entity
        nodes = np.flatnonzero(plate_grid(plate.spec.plate).exists.reshape(-1))
        rest = XP._to_printer(plate.sheet()[0])
        face = np.array(sorted({p for piece in x1e_cad.GUIDE_PIECES for p in piece if p[1] < 0.138}))
        beside = (rest[:, 0] > face[0, 0]) & (rest[:, 0] < face[-1, 0])  # the nodes level with the guides
        main = np.abs(rest[:, 1]) > x1e_cad.PLATE_TAB_Y[1] + 0.01  # off the tab, which stands between the posts
        load = np.zeros((3, plate.shell.nn, 3), np.float32)
        load[0, nodes[beside], 1] = -self.PUSH / beside.sum()
        load[1, nodes[beside], 1] = self.PUSH / beside.sum()
        load[2, nodes, 0] = -self.PUSH / len(nodes)
        plate.shell.load.assign(load.reshape(-1))
        for _ in range(20):
            sim.step_teleop()
        sheet = [XP._to_printer(s) for s in plate.sheet()]
        for w, sign in ((0, -1.0), (1, 1.0)):
            p = sheet[w][beside]
            gap = np.interp(p[:, 0], face[:, 0], face[:, 1]) - sign * p[:, 1]
            self.assertLess(float(gap.min()), 0.5e-3, "pushed to the guide")
            self.assertGreater(float(gap.min()), -0.5e-3, "and stopped at its face")
        post = x1e_cad.STOP_BOXES["bed_post_handle_side"][1][0]
        gap = float(sheet[2][main, 0].min()) - post
        self.assertLess(gap, 0.5e-3, "pushed to the posts")
        self.assertGreater(gap, -0.5e-3, "and stopped at their faces")


class TestOverlay(unittest.TestCase):
    def test_an_edge_behind_the_eye_is_not_drawn_and_one_across_the_near_plane_is_cut_at_it(self):
        cam = XP.default_camera(eye=(0.0, 0.0, 0.0), target=(1.0, 0.0, 0.0))
        nodes = np.array([[1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [-0.5, 0.1, 0.0], [-1.0, 0.1, 0.0], [-0.5, 0.0, 0.3]])
        px = XP._edge_pixels(cam, nodes, np.array([[0, 1], [2, 3], [0, 2], [0, 4]]))
        self.assertTrue(np.isnan(px[1]).all(), "wholly behind: nothing drawn")
        self.assertTrue(np.isfinite(px[0]).all())
        # a crossing edge ends where it meets the near plane (before the cut it ran through the node behind the eye
        # and fanned across the image)
        for k, far in ((2, nodes[2]), (3, nodes[4])):
            t = (1.0 - cam.near) / (1.0 - far[0])
            on_plane = nodes[0] + t * (far - nodes[0])
            np.testing.assert_allclose(px[k, 1], XP._project(cam, on_plane[None])[0], rtol=1.0e-6)
            np.testing.assert_allclose(px[k, 0], [0.5 * cam.width, 0.5 * cam.height], atol=1.0e-9)


class TestPlateLattice(unittest.TestCase):
    """The plate's mesh against the CAD, on the CPU. An overhang is the plate sitting further out on the bed, so the body
    moves and the mesh is the same; at the CAD's own place the mesh's edges are the CAD's."""

    NOMINAL = x1e_cad.PLATE_LIP_FRONT_X - x1e_cad.BED_FRONT_X

    def _mesh(self, overhang):
        with mock.patch.object(XP, "PLATE_OVERHANG", overhang):
            return plate_grid(XP.plate_spec()), XP.plate_origin_x()

    def test_the_mesh_is_the_same_at_every_overhang_and_the_body_moves_by_it(self):
        base, ox0 = self._mesh(self.NOMINAL)
        for overhang in (0.0062, 0.0073, 0.0095, 0.0106, 0.0117, 0.0124):
            g, ox = self._mesh(overhang)
            np.testing.assert_array_equal(g.cells, base.cells)
            np.testing.assert_allclose(g.xs, base.xs, rtol=0.0, atol=1.0e-12)
            self.assertAlmostEqual(ox - ox0, overhang - self.NOMINAL, places=12)

    def test_at_the_cads_place_the_lip_the_main_rear_and_the_tab_are_the_cads_to_a_tenth_of_a_millimetre(self):
        g, ox = self._mesh(self.NOMINAL)
        self.assertAlmostEqual(ox + float(g.xs[-1]), x1e_cad.PLATE_LIP_FRONT_X, delta=1.0e-4)
        self.assertAlmostEqual(ox + float(g.xs[0]), x1e_cad.PLATE_TAB_REAR_X, delta=1.0e-4)
        self.assertAlmostEqual(ox + float(g.xs[1]), x1e_cad.PLATE_REAR_X, delta=1.0e-4)

    def test_the_main_rear_stands_the_cads_play_off_the_posts_and_touches_them_at_that_much_less_overhang(self):
        post = max(
            hi[0] for (lo, hi) in (x1e_cad.STOP_BOXES[k] for k in x1e_cad.STOP_BOXES if k.startswith("bed_post"))
        )
        play = x1e_cad.PLATE_REAR_X - post
        for overhang, gap in ((self.NOMINAL, play), (self.NOMINAL - play, 0.0)):
            g, ox = self._mesh(overhang)
            self.assertAlmostEqual(ox + float(g.xs[1]) - post, gap, delta=1.0e-4)


if __name__ == "__main__":
    unittest.main()
