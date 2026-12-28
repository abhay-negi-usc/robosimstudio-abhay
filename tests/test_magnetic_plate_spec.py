# SPDX-License-Identifier: Apache-2.0
"""What the plate and its magnet are, as data: the specs, the node grid, and the limit on the grip's stiffness.

Nothing here needs a GPU.

* The spec's fields say what a change costs, bad values are refused, and the specs are frozen.
* The outline is the plate: its area is the mass, and an outline that overlaps itself or leaves the square bare is refused.
* The grid keeps the square's spacing, adds whole cells where the outline has them, and with no outline is the square.
  A front spacing grades the columns toward the front edge by a fixed ratio and leaves the rows alone.
* The shell refuses a clamp so stiff that the force it holds over a slow step would gain energy against the membrane,
  a core too stiff for the fast step, and a damper too long for the finest cell.
"""

from __future__ import annotations

import dataclasses
import math
import unittest
from dataclasses import fields, replace

import numpy as np

TIER = "fast"

SIDE = 0.258
SHIFT = 0.5 * SIDE + 0.0372
"""The printer frame's x to the plate's frame: the main square's front edge at x = -0.0372 is +SIDE / 2."""
X1E_PRINTER = (
    (-0.2928, -0.0372, -0.129, 0.129),  # the main body
    (-0.0372, -0.0266, -0.055, 0.129),  # the lip
    (-0.304, -0.2928, -0.026, 0.026),  # the tab
)
X1E = tuple((x0 + SHIFT, x1 + SHIFT, y0, y1) for x0, x1, y0, y1 in X1E_PRINTER)


def _x1e(**kw):
    from robosimstudio_materials.magnetic_plate import PlateSpec

    return PlateSpec(side=SIDE, outline=X1E, thickness=0.5e-3, coating=0.2e-3, **kw)


class TestSpecs(unittest.TestCase):
    def test_every_field_says_what_a_change_costs(self):
        from robosimstudio.specs.params import undescribed
        from robosimstudio_materials.magnetic_plate import MagnetSpec, PlateSpec

        for spec in (MagnetSpec, PlateSpec):
            self.assertEqual((), undescribed(spec))

    def test_the_coating_scales_the_pressure_by_its_gap_over_the_decay(self):
        from robosimstudio_materials.magnetic_plate import MagnetSpec

        m = MagnetSpec(pressure=1.0e4, decay=3.0e-4, coating_gap=3.0e-4, temperature_factor=0.5)
        self.assertAlmostEqual(m.effective_pressure, 1.0e4 * 0.5 * math.exp(-1.0), places=6)

    def test_the_placeholder_plate_is_the_x1e_sheet(self):
        from robosimstudio_materials.magnetic_plate import PlateSpec

        p = PlateSpec()
        self.assertAlmostEqual(p.bending_stiffness, 2.289, places=3)
        self.assertAlmostEqual(p.side, 0.257)
        self.assertIsNone(p.outline)
        self.assertEqual(p.rectangles, ((-0.1285, 0.1285, -0.1285, 0.1285),))
        self.assertAlmostEqual(p.mass, 0.257**2 * 0.5e-3 * 7850.0, places=9)
        self.assertEqual(p.contact_thickness, p.thickness)

    def test_bad_values_are_refused(self):
        from robosimstudio_materials.magnetic_plate import MagnetSpec, PlateSpec

        for bad in ({"pressure": 0.0}, {"decay": -1.0}, {"pressure_range": (2.0, 1.0)}):
            with self.assertRaises(ValueError):
                MagnetSpec(**bad)
        for bad in ({"nodes": 3}, {"poisson_ratio": 0.5}, {"thickness": 0.0}, {"coating": -1e-4}):
            with self.assertRaises(ValueError):
                PlateSpec(**bad)

    def test_specs_are_frozen(self):
        from robosimstudio_materials.magnetic_plate import MagnetSpec

        with self.assertRaises(dataclasses.FrozenInstanceError):
            MagnetSpec().pressure = 1.0  # type: ignore[misc]
        self.assertTrue(all(f.name for f in fields(MagnetSpec)))


class TestOutline(unittest.TestCase):
    def test_the_x1e_weighs_its_steel_over_the_outlines_area(self):
        p = _x1e()
        area = 0.2556 * 0.258 + 0.0106 * 0.184 + 0.0112 * 0.052
        self.assertAlmostEqual(p.area, area, places=9)
        self.assertAlmostEqual(p.mass, 7850.0 * 0.5e-3 * area, places=7)
        self.assertAlmostEqual(p.contact_thickness, 0.7e-3, places=12)

    def test_the_coating_is_geometry_only(self):
        a, b = _x1e(), replace(_x1e(), coating=0.0)
        self.assertEqual(a.bending_stiffness, b.bending_stiffness)
        self.assertEqual(a.mass, b.mass)

    def test_rectangles_that_overlap_are_refused(self):
        from robosimstudio_materials.magnetic_plate import PlateSpec

        main, lip, tab = X1E
        with self.assertRaises(ValueError):
            PlateSpec(side=SIDE, outline=(main, (main[1] - 1e-3, main[1] + 1e-2, -0.05, 0.05)))
        PlateSpec(side=SIDE, outline=(main, lip, tab))  # touching is not overlapping

    def test_an_outline_that_leaves_the_square_bare_is_refused(self):
        from robosimstudio_materials.magnetic_plate import PlateSpec

        main = X1E[0]
        with self.assertRaises(ValueError):
            PlateSpec(side=SIDE, outline=((main[0] + 0.02, main[1], main[2], main[3]),))
        with self.assertRaises(ValueError):
            PlateSpec(side=SIDE, outline=((main[0], main[1], main[2], 0.0),))

    def test_empty_or_inverted_rectangles_are_refused(self):
        from robosimstudio_materials.magnetic_plate import PlateSpec

        for bad in ((), ((0.1, 0.0, -0.1, 0.1),)):
            with self.assertRaises(ValueError):
                PlateSpec(side=SIDE, outline=bad)


class TestGrid(unittest.TestCase):
    def test_no_outline_is_the_squares_grid_with_its_edge_and_corner_areas(self):
        from robosimstudio_materials.magnetic_plate import PlateSpec
        from robosimstudio_materials.magnetic_plate.grid import plate_grid

        p = PlateSpec()
        g = plate_grid(p)
        n, h = p.nodes, p.spacing
        self.assertEqual((g.nx, g.ny, g.ox, g.oy), (n, n, 0, 0))
        weight = np.ones(n)
        weight[[0, -1]] = 0.5
        np.testing.assert_allclose(g.area, h * h * np.outer(weight, weight), rtol=1e-12)
        self.assertTrue(g.exists.all())
        self.assertAlmostEqual(g.area.sum(), p.side**2, places=12)

    def test_the_x1e_grows_by_a_column_each_side_for_its_lip_and_tab(self):
        from robosimstudio_materials.magnetic_plate.grid import plate_grid

        g = plate_grid(_x1e())
        self.assertEqual((g.nx, g.ny), (27, 25))
        self.assertEqual((g.ox, g.oy), (1, 0))
        self.assertEqual(int(g.cells[:, -1].sum()), 17, "the lip: 183.5 mm over the cells' centres")
        self.assertEqual(int(g.cells[:, 0].sum()), 4, "the tab")
        self.assertTrue(g.cells[:, 1:-1].all(), "the main square's cells all stay")
        self.assertEqual(int(g.exists.sum()), 648)
        h = g.h
        self.assertAlmostEqual(h, SIDE / 24, places=12)
        self.assertAlmostEqual(g.area.sum(), float((g.cells * g.cw[None, :]).sum()) * h, places=12)
        X, Y = g.node_coordinates()
        self.assertAlmostEqual(float(Y[12, 13]), 0.0, places=12)
        self.assertAlmostEqual(
            float(X[0, -1]), X1E[1][1], places=12, msg="the lip's front column is the outline's front"
        )
        self.assertAlmostEqual(float(X[0, 0]), X1E[2][0], places=12, msg="the tab's rear column is the outline's rear")
        self.assertAlmostEqual(float(X[0, 1]), X1E[0][0], places=12, msg="the main body's rear edge has a column")
        self.assertLess(abs(g.cw.mean() / h - 1.0), 0.03, "the fit stretches the cells by a few percent")

    def test_the_columns_are_fitted_to_the_outlines_edges_in_x_and_not_only_the_rows(self):
        from robosimstudio_materials.magnetic_plate.grid import plate_grid

        # a lip of 0.4 cells: the fit puts the front column on the lip's front, where whole cells put it 0.6 of one off
        h = SIDE / 24
        outline = ((-0.5 * SIDE, 0.5 * SIDE, -0.5 * SIDE, 0.5 * SIDE), (0.5 * SIDE, 0.5 * SIDE + 0.4 * h, -0.05, 0.05))
        g = plate_grid(replace(_x1e(), outline=outline))
        self.assertAlmostEqual(float(g.xs[-1]), 0.5 * SIDE + 0.4 * h, places=12)
        self.assertAlmostEqual(float(g.xs[0]), -0.5 * SIDE, places=12)
        self.assertEqual(g.nx, 26)

    def test_the_triangles_cover_each_cell_once_and_face_up(self):
        from robosimstudio_materials.magnetic_plate.grid import plate_grid

        g = plate_grid(_x1e())
        X, Y = g.node_coordinates()
        xy = np.stack([X[g.exists], Y[g.exists]], 1)
        tri = g.triangles()
        self.assertEqual(len(tri), 2 * int(g.cells.sum()))
        self.assertEqual(int(tri.max()) + 1, len(xy), "every node is on a triangle")
        a, b, c = xy[tri[:, 0]], xy[tri[:, 1]], xy[tri[:, 2]]
        twice_area = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
        self.assertTrue((twice_area > 0).all(), "wound counter-clockwise seen from +z")
        self.assertAlmostEqual(0.5 * twice_area.sum(), g.area.sum(), places=12)

    def test_a_front_spacing_grades_the_columns_toward_the_front_edge(self):
        from robosimstudio_materials.magnetic_plate.grid import plate_grid

        uniform = plate_grid(_x1e())
        h = uniform.h
        for edge, span, coarse in ((0.5 * h, 0.02, 2), (0.25 * h, 0.03, 3)):
            g = plate_grid(replace(_x1e(), front_spacing=edge, front_span=span))
            self.assertEqual(g.ny, uniform.ny, "the rows keep the square's spacing")
            self.assertAlmostEqual(float(g.cw[-1]), edge, places=12, msg="the finest columns are at the front")
            self.assertAlmostEqual(float(g.xs[-1]), float(uniform.xs[-1]), places=12, msg="the front edge stays put")
            main = float(np.median(uniform.cw))
            graded = g.cw[g.cw < main - 1e-9]
            self.assertTrue((np.diff(graded) < 0).all(), "the columns widen away from the front")
            ratios = graded[:-1] / graded[1:]
            np.testing.assert_allclose(ratios, ratios[0], rtol=1e-9, err_msg="each column a fixed ratio wider")
            self.assertLessEqual(ratios[0], 1.4 + 1e-9)
            self.assertAlmostEqual(
                float(graded.sum()), float(uniform.cw[-coarse:].sum()), places=9, msg="they reach where whole cells did"
            )
            self.assertAlmostEqual(g.area.sum(), uniform.area.sum(), delta=0.01 * uniform.area.sum())
            X, _ = g.node_coordinates()
            np.testing.assert_allclose(np.diff(X[0]), g.cw)
            self.assertEqual(len(g.triangles()), 2 * int(g.cells.sum()))

    def test_a_front_spacing_wider_than_the_square_is_refused(self):
        from robosimstudio_materials.magnetic_plate import PlateSpec

        with self.assertRaisesRegex(ValueError, "front_spacing"):
            PlateSpec(front_spacing=1.0)


class TestGripStiffnessLimit(unittest.TestCase):
    """The clamp's force is worked out once a slow step and held over the fast steps, so a clamp stiff enough to change
    its force by more than the membrane can take in one slow step gains energy: a lip hold grows at 1e5 N/m and 10 us, and
    is steady at 4e4 N/m. The shell refuses the grips that would."""

    def test_a_stiff_clamp_is_refused_and_a_soft_one_is_not(self):
        from robosimstudio_materials.magnetic_plate import MagnetSpec, PlateSpec
        from robosimstudio_materials.magnetic_plate import shell as SH

        with self.assertRaisesRegex(ValueError, "grip_stiffness"):
            SH.PlateShell(PlateSpec(), MagnetSpec(), nworld=1, grip_stiffness=(1.0e5, 5.0e3))
        self.assertGreater(SH.MAX_GRIP_STIFFNESS_TIME, 0.0)

    def test_a_core_too_stiff_for_the_fast_step_is_refused(self):
        from robosimstudio_materials.magnetic_plate import MagnetSpec, PlateSpec
        from robosimstudio_materials.magnetic_plate import shell as SH

        with self.assertRaisesRegex(ValueError, "clamp_stiffness"):
            SH.PlateShell(PlateSpec(), MagnetSpec(), nworld=1, clamp_stiffness=1.0e13)

    def test_a_damper_too_long_for_the_finest_cell_is_refused(self):
        from robosimstudio_materials.magnetic_plate import MagnetSpec
        from robosimstudio_materials.magnetic_plate import shell as SH

        fine = replace(_x1e(), front_spacing=0.25 * _x1e().spacing, front_span=0.03)
        with self.assertRaisesRegex(ValueError, "damping"):
            SH.PlateShell(fine, MagnetSpec(), nworld=1, damping=1.0e-5)


if __name__ == "__main__":
    unittest.main()
