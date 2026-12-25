# SPDX-License-Identifier: Apache-2.0
"""The plate's step kernel on the X1E's outline against the pieces ``test_magnetic_plate_outline`` checks on the CPU.

* One substep of the bending, with no magnet, weight or membrane, moves each node by what the dense stencil
  (:func:`~robosimstudio_materials.magnetic_plate.fe.bending_matrix`) says; the three rigid modes move nothing.
* A plate laid flat on the bed is pulled by the pad over its own cells, and the cut cells count by the part under the pad.
* Hung from its front patch the plate loads the patch with the weight of its outline, about the outline's centre.
* A reset on the grown grid touches only the flagged worlds.
"""

from __future__ import annotations

import unittest

import numpy as np

TIER = "medium"
"""Launches kernels on the GPU."""

SIDE = 0.258
SHIFT = 0.5 * SIDE + 0.0372
X1E = (
    (-0.2928 + SHIFT, -0.0372 + SHIFT, -0.129, 0.129),
    (-0.0372 + SHIFT, -0.0266 + SHIFT, -0.055, 0.129),
    (-0.304 + SHIFT, -0.2928 + SHIFT, -0.026, 0.026),
)
PAD = (-0.294 + SHIFT, -0.036 + SHIFT, -0.129, 0.129)


def _engine(nworld: int = 1, plate_kw=None, magnet_kw=None, **kw):
    import warp as wp

    from robosimstudio_materials.magnetic_plate import MagnetSpec, PlateSpec
    from robosimstudio_materials.magnetic_plate import fe as FE

    wp.init()
    plate = PlateSpec(side=SIDE, outline=X1E, thickness=0.5e-3, coating=0.2e-3, **(plate_kw or {}))
    magnet = MagnetSpec(rect=PAD, **(magnet_kw or {}))
    return FE.PlateFE(plate, magnet, nworld=nworld, **kw), FE, wp


def _put(wp, arr, value):
    wp.copy(arr, wp.array(np.asarray(value, np.float32), dtype=float))


def _wpar(wp, fe, pressure=None, gravity=None):
    wpar = fe.wpar.numpy()
    if pressure is not None:
        wpar[:, 0] = pressure
    if gravity is not None:
        wpar[:, 2] = gravity
    _put(wp, fe.wpar, wpar)


def _far_bed(wp, fe, depth=0.1):
    bed = np.zeros((fe.nworld, 3), np.float32)
    bed[:, 0] = -depth
    _put(wp, fe.bed, bed)
    _put(wp, fe.bed_prev, bed)


class TestBendingOnTheOutline(unittest.TestCase):
    @staticmethod
    def _substep(w0):
        """The engine after one bending-only substep from ``w0`` (the rates it starts with are zero)."""
        fe, _, wp = _engine(
            plate_kw={"membrane": False, "damping": 0.0, "mass_scale": 1.0}, physics_dt=1.0e-4, substeps=1
        )
        _wpar(wp, fe, pressure=0.0, gravity=0.0)
        _far_bed(wp, fe)
        _put(wp, fe.w, (w0 * fe.grid.exists)[None])
        fe.step()
        return fe

    def test_a_substep_of_bending_is_the_dense_stencils(self):
        from robosimstudio_materials.magnetic_plate.fe import bending_matrix

        probe = self._substep(np.zeros((25, 27)))
        g = probe.grid
        X, Y = g.node_coordinates()
        rng = np.random.default_rng(1)
        w0 = 1.0e-4 * np.cos(9.0 * X) * np.sin(6.0 * Y) + 2.0e-5 * rng.standard_normal(X.shape) + 3.0e-4 * X * X
        fe = self._substep(w0)
        K, _, index = bending_matrix(g, fe.plate.poisson_ratio)
        sel = index >= 0
        order = np.argsort(index[sel])
        force = -(fe.plate.bending_stiffness / fe.h**2) * (K @ w0[sel][order])
        expected = 1.0e-4 * force / (fe.plate.density * fe.plate.thickness * g.area[sel][order])
        v = fe.v.numpy()[0]
        self.assertGreater(np.abs(expected).max(), 1.0e-3, "the field must move the plate")
        np.testing.assert_allclose(v[sel][order], expected, atol=2.0e-3 * np.abs(expected).max())
        self.assertEqual(float(np.abs(v[~sel]).max()), 0.0, "absent nodes stay at rest")

    def test_the_three_rigid_modes_move_nothing(self):
        g = self._substep(np.zeros((25, 27))).grid
        X, Y = g.node_coordinates()
        bent = np.abs(self._substep(1.0e-4 * np.cos(9.0 * X) * np.sin(6.0 * Y)).v.numpy()).max()
        for w0 in (np.full(X.shape, 2.0e-4), 1.0e-3 * X, -1.0e-3 * Y):
            self.assertLess(float(np.abs(self._substep(w0).v.numpy()).max()), 1.0e-3 * bent)


class TestStaticsOnTheOutline(unittest.TestCase):
    def test_a_plate_on_the_bed_is_pulled_by_the_pad_over_its_cells(self):
        from robosimstudio_materials.magnetic_plate.fe import node_pull

        fe, FE, wp = _engine(nworld=2)
        g = fe.grid
        bed = np.zeros((fe.nworld, 3), np.float32)
        bed[:, 0] = -2.0e-3
        _put(wp, fe.bed, bed)
        _put(wp, fe.bed_prev, bed)
        for _ in range(300):
            fe.step()
        out = fe.out.numpy()
        X, Y = g.node_coordinates()
        pull = sum(
            node_pull(
                0.0, 0.0, 0.0, int(g.code[j, i]), g.h, (X[j, i], Y[j, i]), PAD, fe.magnet.pressure, fe.magnet.decay
            )
            for j in range(g.ny)
            for i in range(g.nx)
            if g.exists[j, i]
        )
        weight = fe.plate.mass * 9.81
        np.testing.assert_allclose(out[:, FE.OUT_PULL], pull, rtol=0.02)
        np.testing.assert_allclose(out[:, FE.OUT_BED_LOAD], pull + weight, rtol=0.03)
        np.testing.assert_allclose(out[:, FE.OUT_ATTACHED], fe.plate.area, rtol=0.02)

    def test_a_plate_hung_from_its_lip_loads_the_patch_with_its_outlines_weight(self):
        fe, FE, wp = _engine(nworld=2)
        g = fe.grid
        mask = g.patch_mask((0.1371, 0.0), (5.0e-3, 36.0e-3))
        self.assertEqual(float(mask.sum()), 8.0)
        _put(wp, fe.hold, np.stack([mask, mask]))
        _far_bed(wp, fe)
        _wpar(wp, fe)
        wpar = fe.wpar.numpy()
        wpar[:, 3] = 0.0
        _put(wp, fe.wpar, wpar)
        for _ in range(1200):
            fe.step()
        out = fe.out.numpy()
        weight = fe.plate.mass * 9.81
        np.testing.assert_allclose(-out[:, FE.OUT_FZ], weight, rtol=0.02)
        X, Y = g.node_coordinates()
        cx = float((g.area * X).sum() / g.area.sum())
        cy = float((g.area * Y).sum() / g.area.sum())
        # the patch's reaction is -weight at the centre of mass: about the origin, tau_x = F y, tau_y = -F x
        np.testing.assert_allclose(out[:, FE.OUT_TAU_X], -weight * cy, atol=0.03 * weight * 0.05)
        np.testing.assert_allclose(out[:, FE.OUT_TAU_Y], weight * cx, atol=0.03 * weight * 0.05)

    def test_a_reset_touches_only_the_flagged_worlds_on_the_grown_grid(self):
        fe, _, wp = _engine(nworld=4)
        _put(wp, fe.hold, np.ones((fe.nworld, fe.ny, fe.nx)))
        _put(wp, fe.w, np.full((fe.nworld, fe.ny, fe.nx), 1.0e-3))
        fe.reset(np.array([1, 0, 0, 1]), np.random.default_rng(3))
        hold = fe.hold.numpy().reshape(fe.nworld, -1).max(axis=1)
        w = np.abs(fe.w.numpy()).reshape(fe.nworld, -1).max(axis=1)
        np.testing.assert_array_equal(hold, [0.0, 1.0, 1.0, 0.0])
        np.testing.assert_array_equal(w > 0.0, [False, True, True, False])


if __name__ == "__main__":
    unittest.main()
