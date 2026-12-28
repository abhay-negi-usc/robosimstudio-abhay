# SPDX-License-Identifier: Apache-2.0
"""The magnetic plate with an outline: a square with a lip and a tab, on a node grid that grows to hold them.

Nothing here needs a GPU. The kernel is checked against these same pieces by ``test_magnetic_plate_outline_kernel``.

* The outline is the plate: its area is the mass, its rectangles are the proxy body's boxes, and a bad one is refused.
* The grid keeps the square's spacing, adds whole cells where the outline has them, and with no outline is the square.
* The bending operator the kernel applies is positive semidefinite with exactly the three rigid modes, within the
  explicit step's bound, and with no outline is the square's own.
* The magnet lays down only the part of each cell that lies over the pad.
* A pinch counts the fingers' contacts only, and the elements' wrench acts about the centre of mass; the pads' give acts at
  the patch's centre and lets go at its slip.
"""

from __future__ import annotations

import math
import unittest
from dataclasses import replace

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
PAD = (-0.294 + SHIFT, -0.036 + SHIFT, -0.129, 0.129)


def _x1e(**kw):
    from robosimstudio_materials.magnetic_plate import PlateSpec

    return PlateSpec(side=SIDE, outline=X1E, thickness=0.5e-3, coating=0.2e-3, **kw)


class TestOutlineSpec(unittest.TestCase):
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
        self.assertAlmostEqual(a.bending_stiffness, 2.289, places=3)

    def test_no_outline_is_the_square(self):
        from robosimstudio_materials.magnetic_plate import PlateSpec

        p = PlateSpec()
        self.assertIsNone(p.outline)
        self.assertEqual(p.rectangles, ((-0.1285, 0.1285, -0.1285, 0.1285),))
        self.assertAlmostEqual(p.area, 0.257**2, places=12)
        self.assertAlmostEqual(p.mass, 0.257**2 * 0.5e-3 * 7850.0, places=9)
        self.assertEqual(p.contact_thickness, p.thickness)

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
        with self.assertRaises(ValueError):
            PlateSpec(coating=-1e-4)

    def test_the_fields_say_what_a_change_costs(self):
        from robosimstudio.specs.params import undescribed
        from robosimstudio_materials.magnetic_plate import PlateSpec

        self.assertEqual((), undescribed(PlateSpec))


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
        self.assertAlmostEqual(g.area.sum(), 597 * h * h, places=12)
        X, Y = g.node_coordinates()
        self.assertAlmostEqual(float(X[12, 13]), 0.0, places=12)
        self.assertAlmostEqual(float(Y[12, 13]), 0.0, places=12)
        self.assertAlmostEqual(float(X[0, -1]), 0.5 * SIDE + h, places=12)

    def test_a_nodes_boxes_cover_exactly_the_ground_its_cells_do(self):
        from robosimstudio_materials.magnetic_plate.grid import cell_boxes, plate_grid

        g = plate_grid(_x1e())
        irregular = 0
        for j in range(g.ny):
            for i in range(g.nx):
                boxes = cell_boxes(int(g.code[j, i]), g.h)
                if not g.exists[j, i]:
                    self.assertEqual(boxes, [])
                    continue
                irregular += len(boxes) > 1
                covered = sum((xr - xl) * (yu - yd) for xl, xr, yd, yu in boxes)
                self.assertAlmostEqual(covered, g.area[j, i], places=12)
        self.assertGreater(irregular, 0, "the lip and the tab meet the body at nodes with three cells")

    def test_a_patch_holds_only_nodes_the_plate_has(self):
        from robosimstudio_materials.magnetic_plate.grid import plate_grid

        g = plate_grid(_x1e())
        front = X1E[1][1]
        pinch = g.patch_mask((front - 2.5e-3, 0.0), (5e-3, 36e-3))
        j, i = np.nonzero(pinch)
        self.assertEqual(sorted(set(i.tolist())), [25, 26], "the main front edge's nodes and the lip's outer ones")
        self.assertEqual(len(j), 8)
        off_tab = g.patch_mask((-0.1344, -0.1), (10.75e-3, 10.75e-3))
        self.assertEqual(float(off_tab[:, 0].sum()), 0.0, "the tab's column has no node there")
        self.assertEqual(float(off_tab.sum()), 2.0, "the main square's two nodes beside it, the tab's two absent")
        on_tab = g.patch_mask((-0.1344, 0.0), (10.75e-3, 10.75e-3))
        self.assertEqual(float(on_tab[:, 0].sum()), 2.0)

    def test_a_square_grids_patch_is_what_the_square_functions_say(self):
        from robosimstudio_materials.magnetic_plate import PlateSpec
        from robosimstudio_materials.magnetic_plate.fe import patch_mask
        from robosimstudio_materials.magnetic_plate.grid import plate_grid

        p = PlateSpec(nodes=25)
        for centre, size in (
            ((0.0, 0.0), (19.8e-3, 7.9e-3)),
            ((-0.1, 0.1), (23.4e-3, 7.8e-3)),
            ((0.12, 0.0), (36e-3, 5e-3)),
        ):
            np.testing.assert_array_equal(
                plate_grid(p).patch_mask(centre, size), patch_mask(p.nodes, p.side, centre, size)
            )


def _index_stencil(n: int, nu: float):
    """The bending operator by the kernel's old rules, which tested the grid index against the square's ends."""
    idx = lambda j, i: j * n + i  # noqa: E731
    K = np.zeros((n * n, n * n))

    def g(points):
        v = np.zeros(n * n)
        for j, i, c in points:
            v[idx(j, i)] += c
        return v

    for j in range(n):
        for i in range(n):
            w = (0.5 if i in (0, n - 1) else 1.0) * (0.5 if j in (0, n - 1) else 1.0)
            ix, jy = 0 < i < n - 1, 0 < j < n - 1
            gx = g([(j, i - 1, 1), (j, i, -2), (j, i + 1, 1)]) if ix else None
            gy = g([(j - 1, i, 1), (j, i, -2), (j + 1, i, 1)]) if jy else None
            if ix and jy:
                K += np.outer(gx, gx) + np.outer(gy, gy) + nu * (np.outer(gx, gy) + np.outer(gy, gx))
            elif ix or jy:
                v = gx if ix else gy
                K += w * (1.0 - nu * nu) * np.outer(v, v)
            if i < n - 1 and j < n - 1:
                t = g([(j, i, 1), (j, i + 1, -1), (j + 1, i, -1), (j + 1, i + 1, 1)])
                K += 2.0 * (1.0 - nu) * np.outer(t, t)
    return K


class TestBendingOperator(unittest.TestCase):
    NU = 0.3

    @staticmethod
    def _spectrum(plate, nu):
        from scipy.linalg import eigh

        from robosimstudio_materials.magnetic_plate.fe import bending_matrix
        from robosimstudio_materials.magnetic_plate.grid import plate_grid

        grid = plate_grid(plate)
        K, area, _ = bending_matrix(grid, nu)
        return K, area, eigh(K, np.diag(area), eigvals_only=True), grid

    def test_with_no_outline_it_is_the_squares_own_operator(self):
        from robosimstudio_materials.magnetic_plate import PlateSpec
        from robosimstudio_materials.magnetic_plate.fe import bending_matrix
        from robosimstudio_materials.magnetic_plate.grid import plate_grid

        for nodes in (9, 25):
            K, _, index = bending_matrix(plate_grid(PlateSpec(nodes=nodes)), self.NU)
            np.testing.assert_allclose(K, _index_stencil(nodes, self.NU), atol=1e-12)
            self.assertEqual(index.shape, (nodes, nodes))

    def test_the_x1e_stencil_is_semidefinite_with_exactly_the_three_rigid_modes(self):
        K, area, lam, grid = self._spectrum(_x1e(), self.NU)
        self.assertGreater(lam.min(), -1e-9 * lam.max())
        self.assertEqual(int((np.abs(lam) < 1e-8 * lam.max()).sum()), 3)
        X, Y = grid.node_coordinates()
        for rigid in (np.ones(len(area)), X[grid.exists], Y[grid.exists]):
            self.assertLess(np.abs(K @ rigid).max(), 1e-9 * np.abs(K).max())

    def test_the_x1e_stencil_stays_inside_the_step_bound_the_squares_does(self):
        from robosimstudio_materials.magnetic_plate import PlateSpec

        _, _, lam, _ = self._spectrum(_x1e(), self.NU)
        _, _, square, _ = self._spectrum(PlateSpec(), self.NU)
        self.assertLess(lam.max(), 64.0, "stable_substeps assumes omega^2 <= 64 D / (h^4 m)")
        self.assertLess(abs(lam.max() - square.max()), 0.1)


class TestMagnet(unittest.TestCase):
    P, L, H = 1.0e4, 3.0e-4, 0.01075

    def _pull(self, code, centre, rect, gap=0.0, sx=0.0, sy=0.0):
        from robosimstudio_materials.magnetic_plate.fe import node_pull

        return node_pull(gap, sx, sy, code, self.H, centre, rect, self.P, self.L)

    def test_a_cell_over_the_pad_all_the_way_takes_the_whole_pressure(self):
        self.assertAlmostEqual(self._pull(15, (0.0, 0.0), (-1.0, 1.0, -1.0, 1.0)), self.P * self.H**2, places=9)

    def test_a_cell_half_over_the_pad_takes_half_the_pressure(self):
        got = self._pull(15, (0.0, 0.0), (-1.0, 0.0, -1.0, 1.0))
        self.assertAlmostEqual(got, 0.5 * self.P * self.H**2, places=9)
        self.assertEqual(self._pull(15, (0.0, 0.0), (0.2, 1.0, -1.0, 1.0)), 0.0, "a pad that stops at its edge")

    def test_a_sloped_cell_cut_at_its_middle_takes_the_analytic_integral(self):
        gap0, s = 4.0e-4, 0.05
        h, p, ell = self.H, self.P, self.L
        # the cut keeps x >= 0; the gap there is gap0 + s x
        exact = p * h * math.exp(-gap0 / ell) * (ell / s) * (1.0 - math.exp(-s * (0.5 * h) / ell))
        self.assertAlmostEqual(self._pull(15, (0.0, 0.0), (0.0, 1.0, -1.0, 1.0), gap=gap0, sx=s) / exact, 1.0, places=9)
        # a slope the other way, the same cut: the gap closes toward the bed
        exact = p * h * math.exp(-gap0 / ell) * (ell / s) * (math.exp(s * (0.5 * h) / ell) - 1.0)
        self.assertAlmostEqual(
            self._pull(15, (0.0, 0.0), (0.0, 1.0, -1.0, 1.0), gap=gap0, sx=-s) / exact, 1.0, places=9
        )

    def test_a_cell_the_pad_does_not_cut_matches_the_whole_cell_integral(self):
        from robosimstudio_materials.magnetic_plate.fe import pressure_integral

        whole = pressure_integral(6e-4, 0.03, -0.02, self.H, self.P, self.L)
        self.assertAlmostEqual(self._pull(15, (0.0, 0.0), (-1.0, 1.0, -1.0, 1.0), 6e-4, 0.03, -0.02), whole, places=9)

    def test_a_node_with_three_cells_pulls_by_the_cells_it_has(self):
        from robosimstudio_materials.magnetic_plate.grid import CELL_NE, CELL_NW, CELL_SW

        code = CELL_SW | CELL_NW | CELL_NE  # the missing cell is below-right
        full = self.P * 0.75 * self.H**2
        self.assertAlmostEqual(self._pull(code, (0.0, 0.0), (-1.0, 1.0, -1.0, 1.0)), full, places=9)
        # a pad that stops 1/4 spacing past the node keeps both left cells, and half the upper-right one
        q = 0.25 * self.H
        self.assertAlmostEqual(
            self._pull(code, (0.0, 0.0), (-1.0, q, -1.0, 1.0)), self.P * (0.5 + 0.25 * 0.5) * self.H**2, places=9
        )

    def test_a_flat_x1e_on_its_bed_is_pulled_by_the_pad_over_its_cells(self):
        from robosimstudio_materials.magnetic_plate.fe import node_pull
        from robosimstudio_materials.magnetic_plate.grid import plate_grid

        g = plate_grid(_x1e())
        X, Y = g.node_coordinates()
        pull = np.zeros(g.code.shape)
        for j in range(g.ny):
            for i in range(g.nx):
                if g.exists[j, i]:
                    pull[j, i] = node_pull(
                        0.0, 0.0, 0.0, int(g.code[j, i]), g.h, (X[j, i], Y[j, i]), PAD, self.P, self.L
                    )
        h = g.h
        overlap = 0.0
        for jc in range(g.ny - 1):
            for ic in range(g.nx - 1):
                if g.cells[jc, ic]:
                    x0, y0 = X[0, ic], Y[jc, 0]
                    ox = max(0.0, min(x0 + h, PAD[1]) - max(x0, PAD[0]))
                    oy = max(0.0, min(y0 + h, PAD[3]) - max(y0, PAD[2]))
                    overlap += ox * oy
        self.assertAlmostEqual(float(pull.sum()), self.P * overlap, places=6)
        self.assertEqual(float(pull[:, -1].sum()), 0.0, "the lip's outer nodes are past the pad")
        # a node counted whole when its centre is in the pad would pull the pad's front row with the 4 mm of cell that
        # hangs past the pad's edge (about 7.6 N here), and miss the rear row's cells, which the pad covers but for 1 mm
        front = [(j, 25) for j in range(g.ny) if g.exists[j, 25]]
        admitted = sum(self.P * g.area[j, i] for j, i in front if PAD[0] <= X[j, i] <= PAD[1])
        self.assertGreater(admitted - sum(pull[j, i] for j, i in front), 7.0)
        self.assertGreater(float(pull[:, 1].sum()), 10.0)


class TestScan(unittest.TestCase):
    """The pinch is read from the fingers' contacts alone; the posts and guides round the plate touch it too."""

    def _scan(self, contacts):
        import warp as wp

        from robosimstudio_materials.magnetic_plate import entity as E

        wp.init()
        dev = "cpu"
        n = len(contacts)
        geom = wp.array([c[0] for c in contacts], dtype=wp.vec2i, device=dev)
        pos = wp.array([c[1] for c in contacts], dtype=wp.vec3, device=dev)
        force = wp.array([(*c[2], 0.0, 0.0, 0.0) for c in contacts], dtype=wp.spatial_vector, device=dev)
        normal_up = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])  # row 0 is the contact's normal
        frame = wp.array([normal_up for _ in contacts], dtype=wp.mat33, device=dev)
        counts = wp.zeros((1, 2), dtype=int, device=dev)
        box = wp.zeros((1, 4), dtype=float, device=dev)
        face_n = wp.zeros((1, 2), dtype=float, device=dev)
        finger_n = wp.zeros((1, E.MAX_FINGERS), dtype=float, device=dev)
        wp.launch(E._scan_begin, dim=1, inputs=[counts, box, face_n, finger_n], device=dev)
        wp.launch(
            E._scan, dim=n, device=dev,
            inputs=[
                wp.array([n], dtype=int, device=dev), geom, wp.zeros(n, dtype=int, device=dev), pos, frame, force,
                wp.array([1, 0, 0], dtype=int, device=dev),  # geoms: 0 is P, 1 a finger's, 2 a post's
                wp.array([-1, 0, -1], dtype=int, device=dev),
                wp.array([(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0)], dtype=wp.transform, device=dev), 0, 1, counts, box,
                face_n, finger_n,
            ],
        )  # fmt: skip
        return counts.numpy()[0], box.numpy()[0], face_n.numpy()[0], finger_n.numpy()[0, 0]

    def test_a_post_pressing_on_the_plate_is_not_a_pinch(self):
        finger = ((0, 1), (0.05, 0.02, 0.0), (0.0, 0.0, 20.0))
        post = ((0, 2), (-0.12, 0.1, 0.0), (0.0, 0.0, 30.0))
        counts, box, face_n, finger_n = self._scan([finger, post])
        self.assertEqual(int(counts.sum()), 1)
        np.testing.assert_allclose(box, [0.05, 0.05, 0.02, 0.02])
        self.assertAlmostEqual(float(face_n.sum()), 20.0, places=5)
        self.assertAlmostEqual(float(finger_n), 20.0, places=5)

    def test_a_finger_on_each_face_is_counted_on_both(self):
        top = ((0, 1), (0.05, 0.02, 0.0), (0.0, 0.0, 20.0))
        bottom = ((1, 0), (0.04, 0.03, 0.0), (0.0, 0.0, 20.0))
        counts, box, _, _ = self._scan([top, bottom])
        np.testing.assert_array_equal(counts, [1, 1])
        np.testing.assert_allclose(box, [0.04, 0.05, 0.02, 0.03])


class TestWrench(unittest.TestCase):
    def _wrench(self, frame: tuple[float, ...], anchor=(0.0, 0.0, 0.0), patch=(0.0, 0.0, 0.0, 0.0), bed_load=0.0):
        """``_wrench`` on a gripped plate at rest 0.1 m up, its centre of mass 4 mm along +x from its origin, with 10 N
        from the elements and 5 N from the obstacles, both along the elements' normal, in the elements' ``frame``; the
        pads' give from ``anchor`` over ``patch`` (x and y bounds in the plate's frame), with ``bed_load`` on the bed.
        Returns the body's force and torque and the anchor after the step."""
        import warp as wp

        from robosimstudio_materials.magnetic_plate import entity as E
        from robosimstudio_materials.magnetic_plate import fe as FE
        from robosimstudio_materials.magnetic_plate.modes import GRIPPED

        wp.init()
        dev = "cpu"
        body_f = wp.zeros(1, dtype=wp.spatial_vector, device=dev)
        row = np.zeros((1, FE.N_OUT), np.float32)
        row[0, FE.OUT_FZ] = 10.0
        row[0, FE.OUT_BED_LOAD] = bed_load
        out = wp.array(row, dtype=float, device=dev)
        held = wp.array([anchor], dtype=float, device=dev)
        push = wp.array([[0.0, 0.0, 5.0, 0.0, 0.0, 0.0]], dtype=float, device=dev)
        wp.launch(
            E._wrench, dim=1, device=dev,
            inputs=[
                wp.array([(0.0, 0.0, 0.1, 0.0, 0.0, 0.0, 1.0)], dtype=wp.transform, device=dev),
                wp.zeros(1, dtype=wp.spatial_vector, device=dev), wp.array([self.MASS], dtype=float, device=dev),
                wp.array([np.diag([1e-3, 1e-3, 2e-3])], dtype=wp.mat33, device=dev),
                wp.array([self.COM], dtype=wp.vec3, device=dev), 0, 1,
                wp.array([frame], dtype=wp.transform, device=dev), wp.array([GRIPPED], dtype=int, device=dev),
                wp.zeros(1, dtype=int, device=dev), wp.zeros(1, dtype=int, device=dev),
                wp.array([(0.0, 0.0, 0.1, 0.0, 0.0, 0.0, 1.0)], dtype=float, device=dev),
                held, out, push, wp.array([patch], dtype=float, device=dev), 2.0e4, 2.0e4, 5.0e3, 8.0, 1.0, 0.5, 0.06,
                2.0e-3, body_f,
            ],
        )  # fmt: skip
        return body_f.numpy()[0], held.numpy()[0]

    MASS, COM = 0.27, (0.004, 0.0, 0.0)

    def test_the_elements_wrench_and_the_obstacles_share_are_moved_from_the_origin_to_the_centre_of_mass(self):
        f, _ = self._wrench((0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0))
        np.testing.assert_allclose(f[:3], [0.0, 0.0, self.MASS * 9.81 + 15.0], atol=1e-5)
        # 15 N up at the origin, 4 mm behind the centre of mass along x: a torque of 15 * 0.004 about +y
        np.testing.assert_allclose(f[3:], [0.0, 0.06, 0.0], atol=1e-6)

    def test_they_act_along_and_at_the_elements_frame_turned_about_the_pinch_line(self):
        from scipy.spatial.transform import Rotation

        # the frame turned 0.3 rad about a pinch line along y at x = 0.1 m: the line stays where it was
        turn = Rotation.from_rotvec([0.0, -0.3, 0.0])
        line = np.array([0.1, 0.0, 0.0])
        origin = line - turn.apply(line)
        f, _ = self._wrench((*origin, *turn.as_quat()))
        normal = turn.apply([0.0, 0.0, 1.0])
        np.testing.assert_allclose(f[:3], [0.0, 0.0, self.MASS * 9.81] + 15.0 * normal, atol=1e-5)
        np.testing.assert_allclose(f[3:], np.cross(origin - np.array(self.COM), 15.0 * normal), atol=1e-6)

    # a 10 by 20 mm patch at the plate's +x edge: its centre 105 mm from the origin, its pinch line along y
    PATCH = (0.10, 0.11, -0.01, 0.01)

    def test_the_pads_give_acts_at_the_patch_centre_along_the_pinch_line(self):
        # the pinch 1 mm along its line from where the grip found it: 5 N back along the line, at the patch's centre
        f, held = self._wrench((0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0), (0.105, -0.001, 0.0), self.PATCH, 1000.0)
        np.testing.assert_allclose(f[:3], [0.0, -5.0, self.MASS * 9.81 + 15.0], atol=1e-3)
        np.testing.assert_allclose(f[3:], [0.0, 0.06, -5.0 * (0.105 - self.COM[0])], atol=1e-5)
        np.testing.assert_allclose(held, [0.105, -0.001, 0.0], atol=1e-9)

    def test_the_pads_give_lets_go_at_its_slip_and_the_anchor_follows(self):
        # 3 mm along the line would take 15 N; the give lets go at 8 N and its anchor comes to 1.6 mm behind the pinch
        f, held = self._wrench((0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0), (0.105, -0.003, 0.0), self.PATCH, 1000.0)
        np.testing.assert_allclose(f[:2], [0.0, -8.0], atol=1e-3)
        np.testing.assert_allclose(f[5], -8.0 * (0.105 - self.COM[0]), atol=1e-5)
        np.testing.assert_allclose(held[:2], [0.105, -8.0 / 5.0e3], atol=1e-7)


class TestConstructor(unittest.TestCase):
    def test_the_x1e_plates_proxy_body_weighs_its_outline_and_stands_its_coating_tall(self):
        import robosimstudio as rss

        plate = _x1e()
        spec = rss.magnetic_plate(name="p", plate=plate)
        self.assertAlmostEqual(spec.mass, plate.mass, places=9)
        hx, hy, hz = spec.shape.half_extents
        self.assertAlmostEqual(hz, 0.35e-3, places=12)
        self.assertAlmostEqual(2.0 * hx, 0.304 - 0.0266, places=12, msg="from the tab's rear to the lip's front")
        self.assertAlmostEqual(2.0 * hy, 0.258, places=12)


if __name__ == "__main__":
    unittest.main()
