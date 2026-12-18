# SPDX-License-Identifier: Apache-2.0
"""The magnetic plate under real pads, as ``examples/03_materials/15_magnetic_plate.py`` runs it.

* Sixty-four worlds with pads at random places and phases, 2000 physics steps at 2 ms, at the gripper's strongest
  and weakest grip: nothing goes non-finite or faults, every world whose pads close before the lift is gripped at
  some point, and the weak grip lets the plate slip in the pads.
* What the pads read (their contacts, the weld and the sheet's push on their faces, as a sensor behind them would)
  is what the finite elements put on the plate and on the pads: the force and the moment at the sensor over a lift
  of the middle of the edge and of a corner agree within 5%.
* Closed pads dragged along the edge meet the pads' give, which lets go at its slip, not the bed's friction, and
  not below the 9.5 N the X1E's recorded peels held in the plane.
* The pinch is a hinge: lifting the middle of the edge, the pads feel no moment about the line they pinch along but
  the lift force's own, at the plate's edge (the drive's reading counts the sheet's push on their faces).
* A world whose elements go non-finite is faulted alone: nothing non-finite reaches its proxy or any other world, and
  resetting that world brings it back.
"""

from __future__ import annotations

import importlib.util
import unittest
from pathlib import Path

import numpy as np
import warp as wp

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
        # The middle of the edge and a corner: in both the sheet beside the pinch rests on the bottom pad with a few
        # newtons, which the pads' reading and the elements' own must both count, in every world.
        ex = _example()
        sim = ex.build(2)
        where = np.array([0.0, -0.5 * ex.SIDE + ex.PAD_HALF[0] + 0.001])
        drive = ex.PadDrive(sim, where)
        substeps = int(sim.pipeline.substeps)

        def at_sensor(wrench):
            return np.stack([-wrench[:, 2], np.hypot(-wrench[:, 2] * ex.LEVER - wrench[:, 3], wrench[:, 4])], -1)

        pads, elements = [], []
        for k in range(int((ex.CLOSE_TIME + ex.DWELL_TIME + 0.6) / (substeps * 2e-3))):
            sim.run(1)
            reading = drive.read(substeps)
            if (k + 1) * substeps * 2e-3 > ex.CLOSE_TIME + ex.DWELL_TIME + 0.1:
                pads.append(at_sensor(reading))
                elements.append(at_sensor(drive.elements()))
        pads, elements = np.mean(pads, axis=0), np.mean(elements, axis=0)
        np.testing.assert_allclose(pads, elements, rtol=0.05)
        self.assertTrue((elements[:, 0] > 5.0).all())

    def test_pads_dragged_along_the_edge_meet_the_give_and_its_slip_not_the_bed(self):
        # Over the X1E's recorded peels the in-plane force at the wrist followed the pinch's travel to 13-39 N near the
        # bed and stopped following it at 9.5-16 N higher up: the pads' give lets go at grip_slip, within that and
        # far below the bed's friction. Here closed pads, before any lift, are dragged 12 mm along the edge.
        ex = _example()
        ex.DWELL_TIME = 1.6
        sim = ex.build(1)
        drive = ex.PadDrive(sim, np.array([0.0]))
        plate = sim["plate"].entity
        slip = plate.spec.grip_slip
        step = int(sim.pipeline.substeps) * 2e-3
        start = ex.CLOSE_TIME + 0.2
        pull = []
        for k in range(int((ex.CLOSE_TIME + ex.DWELL_TIME) / step)):
            drag = min(max((k + 1) * step - start, 0.0) * 0.01, 0.012)
            drive.where.assign(np.array([drag], dtype=np.float32))
            sim.run(1)
            reading = drive.read(int(sim.pipeline.substeps))
            if drag > 0.004:
                self.assertEqual(1, int(plate.readings()["mode"][0]))
                pull.append(reading[0, 0])
        pull = np.abs(pull)
        self.assertGreater(pull.max(), 9.5)
        self.assertLess(pull.max(), 1.25 * slip)
        self.assertGreater(pull[-20:].min(), 0.75 * slip)

    def test_the_pinch_carries_no_moment_about_its_own_line(self):
        # Over twelve peels of the X1E's plate, the wrist's moment was the lift force times its lever to 0.2 N m: the
        # sheet turns in a real pinch. Here the pads lift the middle of the edge (which runs along x) 10 mm. About the
        # line through their centre they feel the lift force at the plate's edge, half a pad's depth away, and the
        # sheet's push on their faces, which stands about the line; a clamped patch put up to 0.7 N m there at 10 N.
        ex = _example()
        sim = ex.build(1)
        drive = ex.PadDrive(sim, np.array([0.0]))
        plate = sim["plate"].entity
        substeps = int(sim.pipeline.substeps)
        lift, moment = [], []
        for _ in range(int((ex.CLOSE_TIME + ex.DWELL_TIME + 0.5) / (substeps * 2e-3))):
            sim.run(1)
            reading = drive.read(substeps)
            if int(plate.readings()["mode"][0]) == 1 and -reading[0, 2] > 5.0:
                lift.append(-reading[0, 2])
                moment.append(reading[0, 3])
        self.assertGreater(len(lift), 5)
        self.assertGreater(max(lift), 15.0)
        np.testing.assert_allclose(moment, np.array(lift) * ex.PAD_HALF[1], atol=0.05)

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

    def test_a_plate_pressed_into_its_bed_by_the_first_pad_stays_on_its_seat_through_the_grip(self):
        # A light pad that closes first presses the seated plate's edge 20 N into its bed, against the seat's spring,
        # sinking and tilting it. Started on the bed the plate was pressed off, the flat elements put the pressed
        # edge a millimetre under the bed, which throws the plate 6 mm up in the pads of a weak grip.
        from unittest import mock

        import warp as wp

        from robosimstudio.core.schedule import Stage

        ex = _example()
        edge = 0.5 * ex.SIDE

        @wp.kernel
        def press(body_f: wp.array[wp.spatial_vector], mode: wp.array[int], body: int):
            if mode[0] == 0:  # 20 N down on the front edge, y = -edge: the force and its moment about the centre
                body_f[body] = body_f[body] + wp.spatial_vector(
                    wp.vec3(0.0, 0.0, -20.0), wp.vec3(20.0 * edge, 0.0, 0.0)
                )

        with mock.patch.object(ex, "PAD_MASS", 0.3), mock.patch.object(ex, "GRIP_FORCE", 40.0):
            sim = ex.build(1)
            drive = ex.PadDrive(sim, np.array([0.0]))
            plate = sim["plate"].entity
            pipe = sim.pipeline
            stage = lambda state, dt: wp.launch(press, 1, [state.body_f, plate.mode, plate.body])  # noqa: E731
            pipe.schedule.add(Stage(name="press", fn=stage, phase="rigid_force"))
            pipe.invalidate_graph()
            substeps = int(pipe.substeps)
            seat = float(plate._seat.numpy()[0, 2])
            rise = []
            for _ in range(int((ex.CLOSE_TIME + ex.DWELL_TIME) / (substeps * 2e-3))):
                sim.run(1)
                drive.read(substeps)
                if int(plate.readings()["mode"][0]) == 1:
                    rise.append(float(pipe.state_0.body_q.numpy()[plate.body, 2]) - seat)
        self.assertGreater(len(rise), 0)
        self.assertLess(max(rise), 1.0e-3)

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
