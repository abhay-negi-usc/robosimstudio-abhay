# SPDX-License-Identifier: Apache-2.0
"""The plate's node grid: the main square's, plus the cells of the outline that lie beyond it.

The grid has the main square's spacing ``h = side / (nodes - 1)``, its first ``nodes - 1`` cells in each direction
aligned to the square, and whole rows and columns of cells added outside it wherever a cell's centre lies in the
plate's outline. A node exists if any of its four cells does, and carries ``cells / 4`` of a cell's area. The step
kernel reads one byte a node, :attr:`PlateGrid.code`, and tests which cells and neighbours exist instead of testing
the grid index against its ends: with no outline the main square's own edges and corners come out of the same tests.

Indices are ``[j, i]`` with ``i`` along the plate's x (toward its front) and ``j`` along y. A plate's origin is the
main square's centre, and a node's coordinates are measured from it.
"""

from __future__ import annotations

import functools
import math
from dataclasses import dataclass

import numpy as np

from robosimstudio_materials.magnetic_plate.spec import PlateSpec, inside_outline

__all__ = ["CELL_NE", "CELL_NW", "CELL_SE", "CELL_SW", "PlateGrid", "cell_boxes", "plate_grid"]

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

    def __post_init__(self) -> None:
        self.nx, self.ny = self.cells.shape[1] + 1, self.cells.shape[0] + 1
        c = np.pad(self.cells, 1).astype(np.uint8)
        # node (i, j)'s cells in the padded array, whose cell (i, j) sits at [j + 1, i + 1]
        self.code = (c[:-1, :-1] * CELL_SW + c[:-1, 1:] * CELL_SE + c[1:, :-1] * CELL_NW + c[1:, 1:] * CELL_NE).astype(
            np.uint8
        )
        self.exists = self.code > 0
        self.h = self.side / (self.nodes - 1)
        self.area = np.array([bin(int(b)).count("1") for b in self.code.ravel()]).reshape(self.code.shape) * (
            0.25 * self.h * self.h
        )
        """Each node's area [m^2]: a quarter cell for each of its cells."""

    @classmethod
    def square(cls, nodes: int, side: float) -> PlateGrid:
        """The plain square: ``nodes - 1`` cells a side."""
        return cls(nodes, side, 0, 0, np.ones((nodes - 1, nodes - 1), bool))

    @property
    def origin(self) -> tuple[float, float]:
        """The grid index ``(i, j)`` of the plate's origin, the main square's centre."""
        half = 0.5 * (self.nodes - 1)
        return self.ox + half, self.oy + half

    def node_coordinates(self) -> tuple[np.ndarray, np.ndarray]:
        """``X[j, i], Y[j, i]`` of the nodes, from the plate's origin [m]."""
        ci, cj = self.origin
        X, Y = np.meshgrid((np.arange(self.nx) - ci) * self.h, (np.arange(self.ny) - cj) * self.h, indexing="xy")
        return X, Y

    def triangles(self) -> np.ndarray:
        """Two triangles for each cell, ``int32 [k, 3]`` into the existing nodes in the order of ``exists`` (row by
        row), wound so that their normals point along the plate's +z."""
        index = -np.ones(self.exists.shape, np.int64)
        index[self.exists] = np.arange(int(self.exists.sum()))
        c = self.cells
        a, b, d, e = index[:-1, :-1][c], index[:-1, 1:][c], index[1:, 1:][c], index[1:, :-1][c]
        return np.concatenate([np.stack([a, b, d], 1), np.stack([a, d, e], 1)]).astype(np.int32)

    def patch_mask(self, centre: tuple[float, float], size: tuple[float, float], yaw: float = 0.0) -> np.ndarray:
        """The nodes a rigid patch holds: 1 inside, 0 outside, shape ``(ny, nx)``.

        The patch snaps to the grid: ``k = round(size / h)`` elements a side, so ``k + 1`` nodes along an
        axis, the patch centre moved to the nearest node (even ``k``) or mid-element (odd ``k``). A turned
        patch (``yaw`` about its centre) holds the nodes inside the turned rectangle, ``k`` or ``k + 1`` along
        an axis as they fall. Only nodes the plate has are held.
        """
        X, Y = self.node_coordinates()
        h = self.h
        k = [max(1, round(size[0] / h)), max(1, round(size[1] / h))]
        m = np.zeros((self.ny, self.nx), np.float32)
        if yaw == 0.0:
            i0 = int(np.floor((centre[0] + 0.5 * self.side) / h + self.ox - 0.5 * k[0] + 0.5))
            j0 = int(np.floor((centre[1] + 0.5 * self.side) / h + self.oy - 0.5 * k[1] + 0.5))
            m[max(j0, 0) : max(j0 + k[1] + 1, 0), max(i0, 0) : max(i0 + k[0] + 1, 0)] = 1.0
        else:
            c, s = math.cos(yaw), math.sin(yaw)
            u = (X - centre[0]) * c + (Y - centre[1]) * s
            v = -(X - centre[0]) * s + (Y - centre[1]) * c
            m = ((np.abs(u) <= k[0] * h * 0.5 + 0.4995 * h) & (np.abs(v) <= k[1] * h * 0.5 + 0.4995 * h)).astype(
                np.float32
            )
        return m * self.exists


def cell_boxes(code: int, h: float) -> list[tuple[float, float, float, float]]:
    """The boxes ``(xl, xr, yd, yu)`` round a node, from it, that its cells fill [m].

    A node whose cells make a rectangle (all four; two side by side, which is a node on an edge; one, on a corner)
    has that one box: half a cell on an edge, a quarter on a corner. Any other (three cells, where a lip meets the body, or
    two that touch at a point) has a box of a quarter cell for each cell, so that the box never covers ground the
    plate lacks.
    """
    if code == 0:
        return []
    q = 0.5 * h
    quarters = [
        (-q, 0.0, -q, 0.0) if code & CELL_SW else None,
        (0.0, q, -q, 0.0) if code & CELL_SE else None,
        (-q, 0.0, 0.0, q) if code & CELL_NW else None,
        (0.0, q, 0.0, q) if code & CELL_NE else None,
    ]
    quarters = [b for b in quarters if b is not None]
    if code in (CELL_SE | CELL_NW, CELL_SW | CELL_NE) or len(quarters) == 3:
        return quarters
    return [
        (
            min(b[0] for b in quarters),
            max(b[1] for b in quarters),
            min(b[2] for b in quarters),
            max(b[3] for b in quarters),
        )
    ]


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
    cx = (np.arange(-ex0, n - 1 + ex1) + 0.5) * h - half
    cy = (np.arange(-ey0, n - 1 + ey1) + 0.5) * h - half
    X, Y = np.meshgrid(cx, cy)
    cells = inside_outline(rects, X, Y)
    cols, rows = np.flatnonzero(cells.any(axis=0)), np.flatnonzero(cells.any(axis=1))
    # the main square's cells all stay, so trimming only drops added cells at the ends
    i0, i1, j0, j1 = cols[0], cols[-1] + 1, rows[0], rows[-1] + 1
    return PlateGrid(n, plate.side, ex0 - i0, ey0 - j0, cells[j0:j1, i0:i1])
