# SPDX-License-Identifier: Apache-2.0
"""The plate's node grid: the main square's, plus the cells of the outline that lie beyond it.

The grid has the main square's spacing ``h = side / (nodes - 1)``, its first ``nodes - 1`` cells in each direction
aligned to the square, and whole rows and columns of cells added outside it wherever a cell's centre lies in the
plate's outline. Along x the columns are then fitted to the outline (:func:`_fit_columns`): the outline's extreme edges,
and each edge between them that lies within half a cell of a column, are put on columns, and the cells between stretch
to take it, by a few percent. A node exists if any of its four cells does, and carries ``cells / 4`` of a cell's area.
The step kernel reads one byte a node, :attr:`PlateGrid.code`, and tests which cells and neighbours exist instead of
testing the grid index against its ends: with no outline the main square's own edges and corners come out of the same
tests.

With ``front_spacing`` the columns near the plate's front edge are finer: the last ``front_span`` of the grid's
columns are replaced by columns whose widths grow from ``front_spacing`` at the edge by a fixed ratio to about the main
square's spacing, and a cell is part of the plate if its centre lies in the outline, as before. The rows keep the
square's spacing.

Indices are ``[j, i]`` with ``i`` along the plate's x (toward its front) and ``j`` along y. A plate's origin is the
main square's centre, and a node's coordinates are measured from it.
"""

from __future__ import annotations

import functools
import math
from dataclasses import dataclass

import numpy as np

from robosimstudio_materials.magnetic_plate.spec import PlateSpec, inside_outline

__all__ = ["CELL_NE", "CELL_NW", "CELL_SE", "CELL_SW", "PlateGrid", "plate_grid"]

CELL_SW, CELL_SE, CELL_NW, CELL_NE = 1, 2, 4, 8
"""The bits of a node's code: its cells below-left ``(i - 1, j - 1)``, below-right ``(i, j - 1)``, above-left
``(i - 1, j)`` and above-right ``(i, j)``, where cell ``(i, j)`` has node ``(i, j)`` as its lowest corner."""


@dataclass(eq=False)
class PlateGrid:
    """Which cells the plate has.

    Attributes:
        nodes: Nodes along each side of the main square.
        side: Side of the main square [m].
        ox: Columns of cells added beyond the square's low-x edge, which is the grid column of its first node.
        oy: The same along y.
        cells: ``cells[j, i]`` is whether the cell with node ``(i, j)`` at its lowest corner is part of the plate.
    """

    nodes: int
    side: float
    ox: int
    oy: int
    cells: np.ndarray
    xs: np.ndarray | None = None
    """The columns' x [m] from the plate's origin, ``nx`` of them, or ``None`` for the main square's spacing."""

    def __post_init__(self) -> None:
        self.nx, self.ny = self.cells.shape[1] + 1, self.cells.shape[0] + 1
        self.h = self.side / (self.nodes - 1)
        if self.xs is None:
            self.xs = (np.arange(self.nx) - self.origin[0]) * self.h
        self.cw = np.diff(self.xs)
        """The width of each column of cells [m]."""
        c = np.pad(self.cells, 1).astype(np.uint8)
        # node (i, j)'s cells in the padded array, whose cell (i, j) sits at [j + 1, i + 1]
        self.code = (c[:-1, :-1] * CELL_SW + c[:-1, 1:] * CELL_SE + c[1:, :-1] * CELL_NW + c[1:, 1:] * CELL_NE).astype(
            np.uint8
        )
        self.exists = self.code > 0
        a = np.pad(self.cells * self.cw[None, :] * self.h, 1)
        self.area = 0.25 * (a[:-1, :-1] + a[:-1, 1:] + a[1:, :-1] + a[1:, 1:])
        """Each node's area [m^2]: a quarter of each of its cells."""

    @property
    def origin(self) -> tuple[float, float]:
        """The grid index ``(i, j)`` of the plate's origin, the main square's centre."""
        half = 0.5 * (self.nodes - 1)
        return self.ox + half, self.oy + half

    def node_coordinates(self) -> tuple[np.ndarray, np.ndarray]:
        """``X[j, i], Y[j, i]`` of the nodes, from the plate's origin [m]."""
        _, cj = self.origin
        X, Y = np.meshgrid(self.xs, (np.arange(self.ny) - cj) * self.h, indexing="xy")
        return X, Y

    def triangles(self) -> np.ndarray:
        """Two triangles for each cell, ``int32 [k, 3]`` into the existing nodes in the order of ``exists`` (row by
        row), wound so that their normals point along the plate's +z."""
        index = -np.ones(self.exists.shape, np.int64)
        index[self.exists] = np.arange(int(self.exists.sum()))
        c = self.cells
        a, b, d, e = index[:-1, :-1][c], index[:-1, 1:][c], index[1:, 1:][c], index[1:, :-1][c]
        return np.concatenate([np.stack([a, b, d], 1), np.stack([a, d, e], 1)]).astype(np.int32)


def _geometric_total(edge: float, k: int, r: float) -> float:
    """The sum of ``k`` widths, the first ``edge``, each ``r`` times the one before."""
    return edge * (k if abs(r - 1.0) < 1e-12 else (r**k - 1.0) / (r - 1.0))


def graded_widths(edge: float, span: float, h: float, ratio_max: float = 1.4) -> np.ndarray:
    """Cell widths from the front edge inward [m]: ``k`` of them, each ``r`` times the one before, the first ``edge``,
    adding up to ``span``. ``k`` is the fewest that keeps ``r`` at or under ``ratio_max`` (and over 1)."""
    for k in range(2, int(span / edge + 1e-9) + 1):
        total = functools.partial(_geometric_total, edge, k)
        if total(1.0) > span + 1e-12:
            break
        lo, hi = 1.0, ratio_max
        if total(hi) < span:
            continue
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            lo, hi = (mid, hi) if total(mid) < span else (lo, mid)
        return edge * (0.5 * (lo + hi)) ** np.arange(k)
    raise ValueError(f"no grading from {edge:g} m over {span:g} m keeps the ratio under {ratio_max}")


def _fit_columns(xs: np.ndarray, edges: list[float], lo: float, hi: float, h: float) -> np.ndarray:
    """The columns' x with the lattice's ends moved to ``lo`` and ``hi`` and every outline edge that lies within half a cell of
    a column moved onto it, the cells in between stretched or squeezed to take it: a lip or a tab is not a whole number of
    cells, and a front or rear edge that the lattice leaves up to a cell off is the sheet's length and the fingers' bite
    off by as much."""
    anchors = {0: lo, len(xs) - 1: hi}
    for e in sorted((e for e in set(edges) if lo < e < hi), key=lambda e: np.abs(xs - e).min()):
        i = int(np.argmin(np.abs(xs - e)))
        if np.abs(xs[i] - e) <= 0.5 * h and i not in anchors:
            anchors[i] = e
    at = sorted(anchors)
    fitted = np.interp(np.arange(len(xs)), at, [anchors[i] for i in at])
    return fitted if (np.diff(fitted) > 0.0).all() else lo + (xs - xs[0]) * ((hi - lo) / (xs[-1] - xs[0]))


@functools.cache
def plate_grid(plate: PlateSpec) -> PlateGrid:
    """The grid of a plate: its main square's cells and the cells of its outline beyond them."""
    n, h, half = plate.nodes, plate.spacing, 0.5 * plate.side
    rects = plate.rectangles
    x_lo, x_hi = min(r[0] for r in rects), max(r[1] for r in rects)
    y_lo, y_hi = min(r[2] for r in rects), max(r[3] for r in rects)
    # a margin of whole cells past the outline's box, trimmed below to the cells that are in it
    add = lambda lo, hi: (max(0, math.ceil((-half - lo) / h)), max(0, math.ceil((hi - half) / h)))  # noqa: E731
    (ex0, ex1), (ey0, ey1) = add(x_lo, x_hi), add(y_lo, y_hi)
    xs = np.arange(-ex0, n + ex1) * h - half
    xs = _fit_columns(xs, [e for r in rects for e in r[:2]], min(x_lo, -half), max(x_hi, half), h)
    if plate.front_spacing > 0.0:
        # the last whole cells are replaced by finer, graded ones that reach the same place
        coarse = max(1, round(plate.front_span / h))
        widths = graded_widths(plate.front_spacing, xs[-1] - xs[-coarse - 1], h)
        front = xs[-1]
        xs = np.concatenate([xs[:-coarse], xs[-coarse - 1] + np.cumsum(widths[::-1])])
        xs[-1] = front
    cx = 0.5 * (xs[:-1] + xs[1:])
    cy = (np.arange(-ey0, n - 1 + ey1) + 0.5) * h - half
    X, Y = np.meshgrid(cx, cy)
    cells = inside_outline(rects, X, Y)
    cols, rows = np.flatnonzero(cells.any(axis=0)), np.flatnonzero(cells.any(axis=1))
    # the main square's cells all stay, so trimming only drops added cells at the ends
    i0, i1, j0, j1 = cols[0], cols[-1] + 1, rows[0], rows[-1] + 1
    return PlateGrid(n, plate.side, ex0 - i0, ey0 - j0, cells[j0:j1, i0:i1], xs[i0 : i1 + 1])
