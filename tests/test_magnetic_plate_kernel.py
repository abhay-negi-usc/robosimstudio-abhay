# SPDX-License-Identifier: Apache-2.0
"""The plate's step kernel against statics that need no reference table.

* A plate hung from a patch with the bed out of reach loads the patch with its own weight.
* A plate lying on the bed is pressed down by its weight plus the magnet's pull, and the pull is the
  pressure times the footprint when the plate lies flat on the bed.
* A reset flattens one world and leaves the others alone, and draws that world's magnet from the ranges.
* A plate peeled from the middle of its front edge comes off the bed whole by 40 mm of lift and hangs from
  its patch: its far edge does not hold it, pivoting, on the last row's magnet.
* A pinch with a give, pushed into the bed, rides up onto it and presses with the give's spring.
* A sheet clamped along its front edge, draped over a box's back edge and the box drawn on under it toward its far
  edge, rides over the edge: the box takes some of its weight, never twice the whole sheet's, and puts nothing in its
  plane on the body. With the box's nearest face's normal at every point, the points just past the edge took the back
  face's, in the sheet's plane, and the box pushed the body back by up to 10 N; with the nodes it pressed damped
  against its rate, the edge rising under them as it slid caught them, up to 19 N.
"""

from __future__ import annotations

import unittest

import numpy as np

TIER = "medium"
"""Launches kernels on the GPU."""


def _engine(nworld: int = 4, pinch_stiffness: float = 0.0, **magnet):
    import warp as wp

    from robosimstudio_materials.magnetic_plate import MagnetSpec, PlateSpec
    from robosimstudio_materials.magnetic_plate import fe as FE

    wp.init()
    fe = FE.PlateFE(PlateSpec(), MagnetSpec(**magnet), nworld=nworld, pinch_stiffness=pinch_stiffness)
    return fe, FE, wp


def _set(wp, arr, value):
    wp.copy(arr, wp.array(value, dtype=float))


class TestKernelStatics(unittest.TestCase):
    def test_a_plate_hung_from_its_patch_loads_the_patch_with_its_weight(self):
        fe, FE, wp = _engine()
        n, p = fe.n, fe.plate
        mask = np.zeros((fe.nworld, n, n), np.float32)
        mask[:, 0:2, 14:19] = 1.0
        _set(wp, fe.hold, mask)
        far = np.zeros((fe.nworld, 3), np.float32)
        far[:, 0] = -0.1
        _set(wp, fe.bed, far)
        _set(wp, fe.bed_prev, far)
        for _ in range(600):
            fe.step()
        out = fe.out.numpy()
        weight = p.side**2 * p.thickness * p.density * 9.81
        np.testing.assert_allclose(-out[:, FE.OUT_FZ], weight, rtol=0.02)
        self.assertTrue(np.all(out[:, FE.OUT_ATTACHED] == 0.0))

    def test_a_plate_on_the_bed_is_pressed_by_the_pull_and_its_weight(self):
        fe, FE, wp = _engine()
        p = fe.plate
        bed = np.zeros((fe.nworld, 3), np.float32)
        bed[:, 0] = -2.0e-3
        _set(wp, fe.bed, bed)
        _set(wp, fe.bed_prev, bed)
        for _ in range(300):
            fe.step()
        out = fe.out.numpy()
        weight = p.side**2 * p.thickness * p.density * 9.81
        pull = fe.magnet.pressure * p.side**2
        np.testing.assert_allclose(out[:, FE.OUT_PULL], pull, rtol=0.02)
        np.testing.assert_allclose(out[:, FE.OUT_BED_LOAD], pull + weight, rtol=0.02)
        np.testing.assert_allclose(out[:, FE.OUT_ATTACHED], p.side**2, rtol=0.02)

    def test_a_plate_peeled_from_its_edge_comes_off_whole(self):
        fe, FE, wp = _engine(nworld=1)
        n, p = fe.n, fe.plate
        mask = np.zeros((1, n, n), np.float32)
        mask[:, 0:2, n // 2 - 1 : n // 2 + 2] = 1.0
        _set(wp, fe.hold, mask)
        bed = np.zeros((1, 3), np.float32)
        for k in range(1500):
            bed[:, 0] = -min(0.04, k * 2e-3 * 0.02)
            _set(wp, fe.bed, bed)
            fe.step()
        out = fe.out.numpy()
        weight = p.side**2 * p.thickness * p.density * 9.81
        self.assertEqual(0.0, float(out[0, FE.OUT_ATTACHED]))
        np.testing.assert_allclose(-out[0, FE.OUT_FZ], weight, rtol=0.05)

    def test_a_pinch_with_a_give_pushed_into_the_bed_presses_with_its_spring(self):
        k, depth = 5.0e3, 2.0e-3
        fe, FE, wp = _engine(nworld=1, pinch_stiffness=k)
        n = fe.n
        mask = np.zeros((1, n, n), np.float32)
        mask[:, 1, n // 2 - 1 : n // 2 + 2] = 1.0  # a hinge: one row by the front edge's middle
        _set(wp, fe.hold, mask)
        bed = np.zeros((1, 3), np.float32)
        for s in range(400):
            bed[:, 0] = depth * min(s / 100, 1.0)
            _set(wp, fe.bed, bed)
            fe.step()
        out = fe.out.numpy()[0]
        np.testing.assert_allclose(out[FE.OUT_GIVE], depth, rtol=0.05)
        np.testing.assert_allclose(out[FE.OUT_FZ], k * depth, rtol=0.05)

    def test_a_sheet_drawn_over_a_box_edge_rides_over_it(self):
        fe, FE, wp = _engine(nworld=1)
        _, Y = fe.grid.node_coordinates()
        hold = np.zeros((1, fe.ny, fe.nx), np.float32)
        hold[:, 0:2, :] = 2.0  # clamped along the front edge, as a carried plate's pinch holds it
        _set(wp, fe.hold, hold)
        far = np.array([[-0.1, 0.0, 0.0]], np.float32)
        _set(wp, fe.bed, far)
        _set(wp, fe.bed_prev, far)
        for _ in range(1500):  # it sags as a cantilever
            fe.step()
        edge = 0.05
        sag = float(fe.w.numpy()[0, int(np.argmin(np.abs(Y[:, 0] - edge)))].mean())

        def box(edge, top, rate):
            # a 10 mm box under the sheet from the clamp's side to ``edge``, wider than it, moving at ``rate`` (y, z)
            bounds = (-0.3, 0.3, -0.06, edge, top - 0.01, top)
            o = np.zeros((1, FE.MAX_OBSTACLES, FE.OBSTACLE_STRIDE), np.float32)
            o[0, 0, :8] = (*bounds, 0, 6)
            o[0, 0, 10:12] = rate
            x0, x1, y0, y1, z0, z1 = bounds
            planes = ((1, 0, 0, x1), (0, 1, 0, y1), (0, 0, 1, z1), (-1, 0, 0, -x0), (0, -1, 0, -y0), (0, 0, -1, -z0))
            for q, plane in enumerate(planes):  # n . p <= d inside
                o[0, 0, 16 + 4 * q : 20 + 4 * q] = plane
            _set(wp, fe.obstacles, o)

        wp.copy(fe.nobs, wp.array(np.array([1], np.int32), dtype=int))
        rise, speed, top = 0.4, 0.01, sag + 1.0e-3
        pushed, pressed = [], []
        for s in range(1300):
            t = s * fe.physics_dt
            if t < rise:  # up from under the sheet to 1 mm over where its sag was at the edge
                box(edge, top - 2.0e-3 * (1.0 - t / rise), (0.0, 2.0e-3 / rise))
            elif s < 300:
                box(edge, top, (0.0, 0.0))
            else:  # then drawn on toward the far edge, 20 mm
                box(edge + speed * (t - 300 * fe.physics_dt), top, (speed, 0.0))
            fe.step()
            if s >= 300:
                pushed.append(fe.push.numpy()[0, :2].copy())
                pressed.append(-float(fe.press.numpy()[0, 0, 2]))
        weight = fe.plate.density * fe.plate.thickness * fe.plate.side**2 * 9.81
        self.assertGreater(float(np.mean(pressed)), 0.1, "the box takes some of the sheet's weight")
        self.assertLess(max(pressed), 2.0 * weight, "without a kick")
        self.assertLess(float(np.abs(pushed).max()), 0.05, "and puts nothing in its plane on the body")

    def test_a_reset_touches_only_the_flagged_worlds(self):
        fe, _, wp = _engine(pressure_range=(0.5, 2.0))
        n = fe.n
        mask = np.ones((fe.nworld, n, n), np.float32)
        _set(wp, fe.hold, mask)
        fe.reset(np.array([1, 0, 0, 1]), np.random.default_rng(3))
        hold = fe.hold.numpy().reshape(fe.nworld, -1).max(axis=1)
        np.testing.assert_array_equal(hold, [0.0, 1.0, 1.0, 0.0])
        pressure = fe.wpar.numpy()[:, 0]
        self.assertTrue(
            np.all((pressure[[0, 3]] >= 0.5 * fe.magnet.pressure) & (pressure[[0, 3]] <= 2.0 * fe.magnet.pressure))
        )
        self.assertNotEqual(pressure[0], pressure[3])
        self.assertAlmostEqual(float(pressure[1]), fe.magnet.pressure, delta=1.0)


if __name__ == "__main__":
    unittest.main()
