# SPDX-License-Identifier: Apache-2.0
"""The magnetic plate under real pads, as ``examples/03_materials/15_magnetic_plate.py`` runs it.

* Sixty-four worlds with pads at random places and phases, 2000 physics steps at 2 ms: nothing goes
  non-finite and every world is gripped at some point.
* What the pads' contacts read is what the finite elements put on the plate: the force over a corner lift
  agrees within 10%.
* A world whose elements go non-finite is faulted alone: nothing non-finite reaches its proxy or any other world, and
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


class TestExample(unittest.TestCase):
    def test_random_grips_stay_finite(self):
        ex = _example()
        rng = np.random.default_rng(0)
        worlds = 64
        sim = ex.build(worlds)
        drive = ex.PadDrive(sim, rng.uniform(-0.115, 0.115, worlds))
        drive.clock.assign(rng.uniform(0.0, 1.2, worlds).astype(np.float32))
        plate = sim["plate"].entity
        substeps = int(sim.pipeline.substeps)
        gripped = np.zeros(worlds, bool)
        for _ in range(2000 // substeps):
            sim.run(1)
            drive.read(substeps)
            readings = plate.readings()
            self.assertTrue(np.isfinite(sim.pipeline.state_0.body_q.numpy()).all())
            self.assertTrue(np.isfinite(readings["force"]).all())
            gripped |= readings["mode"] == 1
        self.assertTrue(gripped.all())

    def test_the_pads_read_what_the_elements_apply(self):
        ex = _example()
        sim = ex.build(2)
        where = np.array([0.0, -0.5 * ex.SIDE + ex.PAD_HALF[0] + 0.001])
        drive = ex.PadDrive(sim, where)
        plate = sim["plate"].entity
        substeps = int(sim.pipeline.substeps)
        pads, elements = [], []
        for k in range(int((ex.CLOSE_TIME + ex.DWELL_TIME + 0.6) / (substeps * 2e-3))):
            sim.run(1)
            reading = drive.read(substeps)
            if (k + 1) * substeps * 2e-3 > ex.CLOSE_TIME + ex.DWELL_TIME + 0.1:
                pads.append(-reading[1, 2])
                elements.append(-plate.readings()["force"][1])
        self.assertAlmostEqual(1.0, float(np.mean(pads) / np.mean(elements)), delta=0.1)
        self.assertGreater(np.mean(elements), 5.0)

    def test_a_world_gone_non_finite_is_faulted_and_reset_alone(self):
        ex = _example()
        worlds = 4
        sim = ex.build(worlds)
        drive = ex.PadDrive(sim, np.full(worlds, -0.5 * ex.SIDE + ex.PAD_HALF[0] + 0.001))
        plate = sim["plate"].entity
        substeps = int(sim.pipeline.substeps)
        for _ in range(int((ex.CLOSE_TIME + ex.DWELL_TIME + 0.1) / (substeps * 2e-3))):
            sim.run(1)
        self.assertTrue((plate.readings()["mode"] == 1).all())
        w = plate.fe.w.numpy()
        w[1] = np.nan
        plate.fe.w.assign(w)
        for _ in range(5):
            sim.run(1)
            drive.read(substeps)
            readings = plate.readings()
            self.assertTrue(np.isfinite(sim.pipeline.state_0.body_q.numpy()).all())
            self.assertTrue(np.isfinite(readings["force"]).all())
        np.testing.assert_array_equal(readings["mode"], [1, 3, 1, 1])
        np.testing.assert_array_equal(readings["faults"], [0, 1, 0, 0])
        self.assertTrue((readings["force"][[0, 2, 3]] < -1.0).all())
        plate.reset(sim.pipeline, None, world=1)
        sim.run(1)
        readings = plate.readings()
        self.assertNotEqual(3, int(readings["mode"][1]))
        self.assertTrue(np.isfinite(plate.fe.w.numpy()).all())


if __name__ == "__main__":
    unittest.main()
