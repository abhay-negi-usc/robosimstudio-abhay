# SPDX-License-Identifier: Apache-2.0
"""The magnetic plate under real pads, as ``examples/03_materials/15_magnetic_plate.py`` runs it.

* Sixty-four worlds with pads at random places and phases, 2000 physics steps at 2 ms, at the gripper's strongest
  and weakest grip: nothing goes non-finite or faults, every world whose pads close before the lift is gripped at
  some point, and the weak grip lets the plate slip in the pads.
* What the pads read (their contacts and the weld, as a sensor behind them would) is what the finite elements put
  on the plate: the force and the moment at the sensor over a corner lift agree within 10%.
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
        for grip in (235.0, 20.0):
            with self.subTest(grip=grip):
                ex = _example()
                ex.GRIP_FORCE = grip
                rng = np.random.default_rng(0)
                worlds = 64
                sim = ex.build(worlds)
                drive = ex.PadDrive(sim, rng.uniform(-0.115, 0.115, worlds))
                clock = rng.uniform(0.0, 1.2, worlds).astype(np.float32)
                drive.clock.assign(clock)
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
                # pads that start closing after the lift began are held off the plate by the lift at a weak grip
                self.assertTrue(gripped[clock < ex.CLOSE_TIME + ex.DWELL_TIME].all())
                self.assertTrue(gripped.all() or grip < 60.0)
                self.assertEqual(0, int(readings["faults"].sum()))
                self.assertEqual(grip < 60.0, bool((readings["slips"] > 0).any()))

    def test_the_pads_read_what_the_elements_apply(self):
        from scipy.spatial.transform import Rotation

        ex = _example()
        sim = ex.build(2)
        where = np.array([0.0, -0.5 * ex.SIDE + ex.PAD_HALF[0] + 0.001])
        drive = ex.PadDrive(sim, where)
        plate = sim["plate"].entity
        substeps = int(sim.pipeline.substeps)

        def at_sensor(force, moment):
            return np.hypot(-force[2] * ex.LEVER - moment[0], moment[1])

        pads, elements = [], []
        for k in range(int((ex.CLOSE_TIME + ex.DWELL_TIME + 0.6) / (substeps * 2e-3))):
            sim.run(1)
            reading = drive.read(substeps)
            if (k + 1) * substeps * 2e-3 > ex.CLOSE_TIME + ex.DWELL_TIME + 0.1:
                r = plate.readings()
                q = sim.pipeline.state_0.body_q.numpy().reshape(2, -1, 7)[1]
                turn = Rotation.from_quat(q[plate.body, 3:])
                force = turn.apply([0.0, 0.0, r["force"][1]])
                centre = 0.5 * (q[drive.top, :3] + q[drive.bot, :3])
                moment = turn.apply([r["torque_x"][1], r["torque_y"][1], 0.0]) + np.cross(
                    q[plate.body, :3] - centre, force
                )
                pads.append((-reading[1, 2], at_sensor(reading[1, :3], reading[1, 3:])))
                elements.append((-force[2], at_sensor(force, moment)))
        pads, elements = np.mean(pads, axis=0), np.mean(elements, axis=0)
        np.testing.assert_allclose(pads, elements, rtol=0.1)
        self.assertGreater(elements[0], 5.0)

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

    def test_a_one_world_plate_touches_its_pads_and_never_its_bed(self):
        # One world builds the bed on the world body, where MuJoCo has no body pair to exclude; a scene past Newton's
        # exact collision-mask compile (forced here, as a 256-shape cell would) is left to masks that let the pair be.
        from unittest import mock

        import newton._src.solvers.mujoco.solver_mujoco as solver_mujoco

        ex = _example()
        with mock.patch.object(solver_mujoco, "NEWTON_COLLISION_MASK_MAX_SHAPE_COUNT", 0):
            sim = ex.build(1)
        drive = ex.PadDrive(sim, np.array([0.0]))
        plate = sim["plate"].entity
        solver = sim.scene.program.mujoco_solver
        shape_of = solver.mjc_geom_to_newton_shape.numpy()[0]
        labels = [str(s).rsplit("/", 1)[-1] for s in sim.model.shape_label]
        substeps = int(sim.pipeline.substeps)
        touched = {"bed": 0, "pad_top": 0, "pad_bottom": 0}
        for _ in range(int((ex.CLOSE_TIME + ex.DWELL_TIME + 0.2) / (substeps * 2e-3))):
            sim.run(1)
            drive.read(substeps)
            data = solver.mjw_data
            for a, b in data.contact.geom.numpy()[: int(data.nacon.numpy()[0])]:
                pair = {labels[shape_of[a]], labels[shape_of[b]]}
                if "plate" in pair and len(pair) == 2:
                    other = (pair - {"plate"}).pop()
                    touched[other] = touched.get(other, 0) + 1
        self.assertEqual(0, touched["bed"])
        self.assertGreater(touched["pad_top"], 0)
        self.assertGreater(touched["pad_bottom"], 0)
        self.assertEqual(1, int(plate.readings()["mode"][0]))


if __name__ == "__main__":
    unittest.main()
