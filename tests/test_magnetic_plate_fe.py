# SPDX-License-Identifier: Apache-2.0
"""The magnetic plate's pure pieces: specs, the magnet's cell integral, the patch, the Airy operator.

Nothing here needs a GPU. The kernel itself is checked against the Foppl-von Karman reference by
``examples/03_materials/15_magnetic_plate.py`` and the medium tier.
"""

from __future__ import annotations

import dataclasses
import math
import unittest
from dataclasses import fields

import numpy as np

TIER = "fast"


class TestSpecs(unittest.TestCase):
    def test_every_field_says_what_a_change_costs(self):
        from robosimstudio.specs.params import undescribed
        from robosimstudio_materials.magnetic_plate import MagnetSpec, PlateSpec

        self.assertEqual((), undescribed(MagnetSpec))
        self.assertEqual((), undescribed(PlateSpec))

    def test_the_coating_scales_the_pressure_by_its_gap_over_the_decay(self):
        from robosimstudio_materials.magnetic_plate import MagnetSpec

        m = MagnetSpec(pressure=1.0e4, decay=3.0e-4, coating_gap=3.0e-4, temperature_factor=0.5)
        self.assertAlmostEqual(m.effective_pressure, 1.0e4 * 0.5 * math.exp(-1.0), places=6)

    def test_the_placeholder_plate_is_the_x1e_sheet(self):
        from robosimstudio_materials.magnetic_plate import PlateSpec

        p = PlateSpec()
        self.assertAlmostEqual(p.bending_stiffness, 2.289, places=3)
        self.assertAlmostEqual(p.side, 0.257)

    def test_bad_values_are_refused(self):
        from robosimstudio_materials.magnetic_plate import MagnetSpec, PlateSpec

        for bad in ({"pressure": 0.0}, {"decay": -1.0}, {"pressure_range": (2.0, 1.0)}):
            with self.assertRaises(ValueError):
                MagnetSpec(**bad)
        for bad in ({"nodes": 3}, {"poisson_ratio": 0.5}, {"mass_scale": 0.5}, {"thickness": 0.0}):
            with self.assertRaises(ValueError):
                PlateSpec(**bad)

    def test_specs_are_frozen(self):
        from robosimstudio_materials.magnetic_plate import MagnetSpec

        with self.assertRaises(dataclasses.FrozenInstanceError):
            MagnetSpec().pressure = 1.0  # type: ignore[misc]
        self.assertTrue(all(f.name for f in fields(MagnetSpec)))


class TestPressureIntegral(unittest.TestCase):
    @staticmethod
    def quad(gap, sx, sy, h, p, ell, n=200):
        u = (np.arange(n) + 0.5) / n * h - 0.5 * h
        U, V = np.meshgrid(u, u)
        g = np.maximum(gap + sx * U + sy * V, 0.0)
        return float((p * np.exp(-g / ell)).sum() * (h / n) ** 2)

    def test_matches_quadrature_where_the_gap_stays_open(self):
        from robosimstudio_materials.magnetic_plate.fe import pressure_integral

        h, p, ell = 0.008, 1.0e4, 3.0e-4
        for gap, sx, sy in [(3e-4, 0.0, 0.0), (1e-3, 0.02, -0.01), (2e-3, 0.05, 0.05), (5e-4, -0.03, 0.0)]:
            exact = self.quad(gap, sx, sy, h, p, ell)
            self.assertAlmostEqual(pressure_integral(gap, sx, sy, h, p, ell) / exact, 1.0, places=3)

    def test_a_node_on_the_bed_carries_the_full_pressure_over_its_cell(self):
        from robosimstudio_materials.magnetic_plate.fe import pressure_integral

        self.assertAlmostEqual(pressure_integral(0.0, 0.0, 0.0, 0.01, 5.0e3, 3e-4), 5.0e3 * 1e-4, places=9)
        self.assertAlmostEqual(pressure_integral(-1e-3, 0.0, 0.0, 0.01, 5.0e3, 3e-4), 5.0e3 * 1e-4, places=9)

    def test_it_never_exceeds_the_contact_pressure(self):
        from robosimstudio_materials.magnetic_plate.fe import pressure_integral

        for sx in (0.0, 0.1, 1.0, 10.0):
            self.assertLessEqual(pressure_integral(1e-4, sx, 0.0, 0.01, 5.0e3, 3e-4), 5.0e3 * 1e-4 + 1e-12)


class TestPatch(unittest.TestCase):
    def test_a_patch_holds_k_plus_one_nodes_an_axis_and_snaps_to_the_grid(self):
        from robosimstudio_materials.magnetic_plate.fe import node_coordinates, patch_mask

        nodes, side = 65, 0.257
        h = side / (nodes - 1)
        m = patch_mask(nodes, side, (0.0, 0.0), (19.77e-3, 7.91e-3))
        self.assertEqual(int(m.sum()), (round(19.77e-3 / h) + 1) * (round(7.91e-3 / h) + 1))
        X, Y, _ = node_coordinates(nodes, side)
        self.assertLess(abs(X[m > 0].mean()), h)
        self.assertLess(abs(Y[m > 0].mean()), h)

    def test_a_patch_in_the_corner_is_clipped_by_the_plate(self):
        from robosimstudio_materials.magnetic_plate.fe import patch_mask

        m = patch_mask(34, 0.257, (-0.1285 + 0.0117, -0.1285 + 0.004), (23.4e-3, 7.8e-3))
        self.assertEqual(m.shape, (34, 34))
        self.assertTrue(m[0, 0] == 1.0 and m[-1, -1] == 0.0)

    def test_yaw_turns_the_patch_about_its_centre(self):
        from robosimstudio_materials.magnetic_plate.fe import patch_mask

        a = patch_mask(65, 0.257, (0.0, 0.0), (40e-3, 8e-3))
        b = patch_mask(65, 0.257, (0.0, 0.0), (40e-3, 8e-3), yaw=math.pi / 2)
        self.assertTrue(np.array_equal(a, b.T))


class TestAiryOperator(unittest.TestCase):
    @staticmethod
    def clamped_biharmonic(nodes, h):
        """The 13-point biharmonic on the interior nodes, ghosts mirrored across the clamped edge, dense."""
        n, m = nodes, nodes - 2
        A = np.zeros((m * m, m * m))
        stencil = [(0, 0, 20.0)]
        stencil += [(dx, dy, -8.0) for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1))]
        stencil += [(dx, dy, 2.0) for dx, dy in ((1, 1), (1, -1), (-1, 1), (-1, -1))]
        stencil += [(dx, dy, 1.0) for dx, dy in ((2, 0), (-2, 0), (0, 2), (0, -2))]
        for j in range(1, n - 1):
            for i in range(1, n - 1):
                for dx, dy, coef in stencil:
                    a, b = abs(i + dx), abs(j + dy)
                    a, b = min(a, 2 * (n - 1) - a), min(b, 2 * (n - 1) - b)
                    if 1 <= a <= n - 2 and 1 <= b <= n - 2:
                        A[(j - 1) * m + i - 1, (b - 1) * m + a - 1] += coef
        return A / h**4

    def test_the_fast_solve_is_the_clamped_biharmonic_solve(self):
        from robosimstudio_materials.magnetic_plate.fe import airy_solve

        rng = np.random.default_rng(0)
        for nodes, h in ((9, 0.03), (25, 0.257 / 24)):
            rhs = rng.normal(size=(nodes, nodes))
            dense = np.linalg.solve(self.clamped_biharmonic(nodes, h), rhs[1:-1, 1:-1].ravel())
            phi = airy_solve(rhs, h)
            self.assertLess(np.abs(phi[1:-1, 1:-1].ravel() - dense).max(), 1e-5 * np.abs(dense).max())
            self.assertEqual(0.0, float(np.abs(np.concatenate([phi[0], phi[-1], phi[:, 0], phi[:, -1]])).max()))

    def test_inverts_the_clamped_biharmonic_on_a_manufactured_solution(self):
        from robosimstudio_materials.magnetic_plate.fe import airy_solve, node_coordinates

        side = 1.0
        errs = []
        for nodes in (17, 33):
            X, Y, h = node_coordinates(nodes, side)
            x, y = X + 0.5, Y + 0.5
            f = (x * (1 - x) * y * (1 - y)) ** 2  # phi = dphi/dn = 0 on the boundary
            # biharmonic of f, analytic: f = a(x) a(y), a = (x(1-x))^2
            a, a2, a4 = (x * (1 - x)) ** 2, 2 - 12 * x + 12 * x**2, np.full_like(x, 24.0)
            b, b2, b4 = (y * (1 - y)) ** 2, 2 - 12 * y + 12 * y**2, np.full_like(y, 24.0)
            rhs = a4 * b + 2 * a2 * b2 + a * b4
            phi = airy_solve(rhs, h)
            errs.append(np.abs(phi - f).max() / np.abs(f).max())
        self.assertLess(errs[1], 0.05)
        self.assertLess(errs[1], 0.5 * errs[0])


class TestSubsteps(unittest.TestCase):
    def test_a_heavier_fe_needs_fewer_substeps_and_a_finer_grid_more(self):
        from dataclasses import replace

        from robosimstudio_materials.magnetic_plate import MagnetSpec, PlateSpec
        from robosimstudio_materials.magnetic_plate.fe import stable_substeps

        base = PlateSpec(nodes=33, mass_scale=30.0)
        m = MagnetSpec()
        self.assertGreater(stable_substeps(replace(base, mass_scale=3.0), m, 2e-3), stable_substeps(base, m, 2e-3))
        self.assertGreater(stable_substeps(replace(base, nodes=65), m, 2e-3), stable_substeps(base, m, 2e-3))


if __name__ == "__main__":
    unittest.main()
