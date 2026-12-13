# SPDX-License-Identifier: Apache-2.0
"""The plate's step kernel against statics that need no reference table.

* A plate hung from a patch with the bed out of reach loads the patch with its own weight.
* A plate lying on the bed is pressed down by its weight plus the magnet's pull, and the pull is the
  pressure times the footprint when the plate lies flat on the bed.
* A reset flattens one world and leaves the others alone, and draws that world's magnet from the ranges.
* A plate peeled from the middle of its front edge comes off the bed whole by 40 mm of lift and hangs from
  its patch: its far edge does not hold it, pivoting, on the last row's magnet.
"""

from __future__ import annotations

import unittest

import numpy as np

TIER = "medium"
"""Launches kernels on the GPU."""


def _engine(nworld: int = 4, **magnet):
    import warp as wp

    from robosimstudio_materials.magnetic_plate import MagnetSpec, PlateSpec
    from robosimstudio_materials.magnetic_plate import fe as FE

    wp.init()
    return FE.PlateFE(PlateSpec(), MagnetSpec(**magnet), nworld=nworld), FE, wp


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
