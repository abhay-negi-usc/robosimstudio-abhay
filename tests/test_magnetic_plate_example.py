# SPDX-License-Identifier: Apache-2.0
"""The magnetic plate under real pads, as ``examples/03_materials/15_magnetic_plate.py`` runs it.

* Thirty-two worlds with pads at random places and phases, 1500 physics steps at 2 ms, at the gripper's strongest and
  weakest grip: nothing goes non-finite or faults, and every world whose pads close before the lift holds the sheet at
  some point.
* Closing on the edge does not lift the sheet: the pads stand it in its own plane and the magnet keeps it on the bed.
* Every world pinches alike: the shim each world carries on its first pad is MuJoCo's stand-in for the sheet, and its
  sheet never presses on it.
* What the sensor behind the pads reads is the sheet's clamp on the pair: the middle of the edge peaks over 5 N m at the
  sensor, a corner well under it.
* A world whose sheet goes non-finite is faulted alone: nothing non-finite reaches another world's sheet or the pads, and
  resetting that world brings it back.
"""

from __future__ import annotations

import importlib.util
import unittest
from pathlib import Path

import numpy as np

TIER = "medium"
"""Builds and steps scenes on the GPU."""

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "03_materials" / "15_magnetic_plate.py"


def _example():
    spec = importlib.util.spec_from_file_location("magnetic_plate_example", EXAMPLE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _tau(ex, wrench):
    """The moment at the sensor behind the pads [N m] for each world's wrench."""
    return np.hypot(-wrench[:, 2] * ex.LEVER - wrench[:, 3], wrench[:, 4])


class TestExample(unittest.TestCase):
    def test_random_grips_stay_finite(self):
        for grip in (235.0, 20.0):
            with self.subTest(grip=grip):
                ex = _example()
                ex.GRIP_FORCE = grip
                rng = np.random.default_rng(0)
                worlds = 32
                sim = ex.build(worlds)
                drive = ex.PadDrive(sim, rng.uniform(-0.115, 0.115, worlds))
                clock = rng.uniform(0.0, 1.2, worlds).astype(np.float32)
                drive.clock.assign(clock)
                plate = sim["plate"].entity
                held = np.zeros(worlds, bool)
                for _ in range(1500 // int(sim.pipeline.substeps)):
                    sim.run(1)
                    readings = plate.readings()
                    self.assertTrue(np.isfinite(sim.pipeline.state_0.body_q.numpy()).all())
                    self.assertTrue(np.isfinite(plate.sheet()).all())
                    held |= readings["phase"] >= 1
                # pads that start closing after the lift began are held off the plate by the lift at a weak grip
                self.assertTrue(held[clock < ex.CLOSE_TIME + ex.DWELL_TIME].all())
                self.assertEqual(0, int(readings["faults"].sum()))

    def test_closing_on_the_edge_leaves_the_sheet_on_the_bed(self):
        ex = _example()
        sim = ex.build(2)
        where = np.array([0.0, -0.5 * ex.SIDE + ex.PAD_HALF[0] + 0.001])
        ex.PadDrive(sim, where)
        plate = sim["plate"].entity
        for _ in range(int((ex.CLOSE_TIME + ex.DWELL_TIME) / (int(sim.pipeline.substeps) * 2e-3)) - 5):
            sim.run(1)
        readings = plate.readings()
        np.testing.assert_array_equal(readings["phase"], [1, 1])
        self.assertTrue((readings["grip"] > 0.5 * ex.GRIP_FORCE).all(), "the pads grip")
        self.assertLess(float(np.abs(readings["lift"]).max()), 0.5e-3, "and the sheet has not left the bed")
        self.assertTrue((readings["attached_area"] > 0.9 * ex.SIDE**2).all(), "whole on the magnet")

    def test_every_world_pinches_alike_and_its_sheet_never_presses_the_shim(self):
        ex = _example()
        worlds = 3
        sim = ex.build(worlds)
        ex.PadDrive(sim, np.zeros(worlds))
        plate = sim["plate"].entity
        labels = [str(s).rsplit("/", 1)[-1] for s in sim.pipeline.model.shape_label]
        shim = np.array([label == "plate_shim" for label in labels] + [False])  # index -1: no staged shape
        # the free pads chatter on the shim while they dwell, so the grips are compared once the lift has settled them
        for _ in range(int((ex.CLOSE_TIME + ex.DWELL_TIME + 0.4) / (int(sim.pipeline.substeps) * 2e-3))):
            sim.run(1)
            contacts = plate.contacts()
            pressed = np.linalg.norm(contacts["pressed"], axis=-1)[shim[contacts["shape"]]]
            self.assertEqual(0.0, float(pressed.max(initial=0.0)), "the shim is MuJoCo's stand-in for the sheet")
        readings = plate.readings()
        np.testing.assert_array_equal(readings["phase"], [1] * worlds)
        np.testing.assert_allclose(readings["grip"], readings["grip"][0], rtol=0.05)

    def test_the_sensor_reads_what_the_sheet_puts_on_the_pads_and_the_middle_is_out_of_its_reach(self):
        ex = _example()
        sim = ex.build(2)
        where = np.array([0.0, -0.5 * ex.SIDE + ex.PAD_HALF[0] + 0.001])  # the middle of the edge, a corner
        drive = ex.PadDrive(sim, where)
        plate = sim["plate"].entity
        peak = np.zeros(2)
        total = ex.CLOSE_TIME + ex.DWELL_TIME + 0.02 / ex.LIFT_SPEED
        for _ in range(int(total / (int(sim.pipeline.substeps) * 2e-3))):
            sim.run(1)
            w = drive.wrench()
            self.assertTrue(np.isfinite(w).all())
            peak = np.maximum(peak, _tau(ex, w))
        self.assertGreater(float(peak[0]), 5.0, "lifting the middle of the edge is over the sensor's 5 N m")
        self.assertLess(float(peak[1]), 3.5, "a corner is well within it")
        self.assertLess(
            float(plate.clamp.numpy()[0, 2]),
            -1.0,
            "the sheet pulls the pads down: the clamp's force on them points down",
        )

    def test_a_world_gone_non_finite_is_faulted_and_reset_alone(self):
        ex = _example()
        worlds = 4
        sim = ex.build(worlds)
        ex.PadDrive(sim, np.full(worlds, -0.5 * ex.SIDE + ex.PAD_HALF[0] + 0.001))
        plate = sim["plate"].entity
        for _ in range(int((ex.CLOSE_TIME + ex.DWELL_TIME + 0.1) / (int(sim.pipeline.substeps) * 2e-3))):
            sim.run(1)
        np.testing.assert_array_equal(plate.readings()["phase"], [1, 1, 1, 1])
        u = plate.shell.u.numpy().reshape(worlds, -1, 3)
        u[1] = np.nan
        plate.shell.u.assign(u.ravel())
        for _ in range(5):
            sim.run(1)
            self.assertTrue(np.isfinite(sim.pipeline.state_0.body_q.numpy()).all())
        readings = plate.readings()
        self.assertGreater(int(readings["faults"][1]), 0)
        np.testing.assert_array_equal(readings["faults"][[0, 2, 3]], 0)
        self.assertTrue(np.isfinite(plate.sheet()[[0, 2, 3]]).all())
        plate.reset(sim.pipeline, None, world=1)
        for _ in range(3):
            sim.run(1)
        self.assertTrue(np.isfinite(plate.sheet()).all())
        self.assertEqual(0, int(plate.readings()["faults"][1]))


if __name__ == "__main__":
    unittest.main()
