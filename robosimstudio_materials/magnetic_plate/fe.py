# SPDX-License-Identifier: Apache-2.0
"""The plate's finite elements: Kirchhoff bending, a Foppl-von Karman membrane and the magnet, on Warp.

The plate is a node grid (:mod:`~robosimstudio_materials.magnetic_plate.grid`): the main square's, plus the whole
cells of the plate's outline beyond it, so that a lip or a tab is bent by the plate's own elements. ``w`` is the
deflection along the plate's own normal, in the plate's frame (the entity's is its proxy body's, tilted about the
pinch to follow the sheet), and ``v`` its rate relative to the bed, which does not move: a node keeps its
momentum when the frame lifts or turns, so a node lying on the bed stays there (a rate taken in the frame would be
thrown off the bed when it stops turning), and the free part feels the frame's normal and tilting acceleration
through the FE's scaled inertia. Every world has its own ``w``, ``v``, patch, bed plane and magnet constants.

A physics step is one launch, one CUDA block a world, that holds ``w`` and ``v`` in shared memory and runs
``membrane_cycles`` cycles of: the Airy stress function ``phi`` from minus E t times the Gaussian curvature of ``w``,
the membrane stress ``N`` from ``phi``, then a ``substeps`` share of the step with ``N`` frozen. A world whose plate
is idle returns at once, so the cost follows the gripped worlds.

The Airy problem is the clamped biharmonic on the main square, which is the square of the Dirichlet Laplacian
(diagonal in a sine transform) plus a diagonal on the ring of nodes next to the edge: two sine-transform solves and
a small dense correction on that ring (:func:`airy_factors`), all in the block. The cells beyond the square carry
no membrane stress.

The stress is re-solved every cycle because an explicit step with a stale ``phi`` is unstable once the
plate is curved: a solve every 1 ms at 30x mass blows up, every 0.25 ms holds to a 10 kPa magnet.

Bending is the Hessian-form finite difference of the Kirchhoff energy
``D/2 (kxx^2 + kyy^2 + 2 nu kxx kyy) + D (1 - nu) kxy^2``; the membrane is the energy
``1/2 N : (grad w - t)(grad w - t)`` at the cell centres with ``N`` and ``t``, the main square's mean slope, frozen
for the cycle. Airy's ``N`` has no divergence, so a rigid tilt carries no membrane force; ``N`` interpolated to the
cells has a little, and with the slope taken whole a peel tilted 0.4 in the plate's frame went non-finite as its last
cells left the magnet (52 of 64 X1E releases at 18 to 30 kPa; none with the mean taken out). The edges are free and
traction free (``phi = dphi/dn = 0``). A node's stencil and area follow the cells it has: a curvature needs a
neighbour on each side of the node, and a node on the plate's edge carries a free edge's moment along it
(:func:`bending_matrix` is the same operator in numpy). The magnet is the exact integral of ``P exp(-gap / l)`` over
the part of a node's cell that lies in the magnet's rectangle, for a gap that is linear across it, so the force is
smooth in the cell's slope and a cell that hangs past the pad's edge pulls with the part that is over it. An edge
node's cell lies on its inward side only: a centred one let the far edge's row hold down a plate pivoting on it
past 75 mm of lift.
The bed is a plane in the plate's frame that the nodes cannot go below (a projection), the patch a
set of nodes held on the pinch's plane ``pin`` (``w = 0`` when the plate's frame is the body's); the held nodes at its
rim also have the plane's slope, by mirroring the free neighbour's height across them, and the moment that clamp
reacts is added to the torque the plate puts on its body. A node held with ``hold = 2`` is clamped at its own height
instead. The FE's own inertia is scaled by ``mass_scale``; weight is not.

The sheet touches the rest of the world in its own shape: every substep, points at the thirds of each cell, its edges
included, at the cell's bilinear height, are tested against the obstacles staged for the world in the plate's frame
(convex polytopes as planes, spheres, capsules and cylinders, see :data:`OBSTACLE_STRIDE`). A point within half the
sheet's thickness of one's surface presses with a penalty stiffness per unit area that keeps the explicit step
stable (:data:`CONTACT_SHARE`), or a finger's pad's own, softer one (:data:`OBSTACLE_PAD`); a polytope presses along
the sheet's normal, but for a face across the sheet that its edge meets or that it went in through. The part of the force
along the plate's normal is a load on the cell's four nodes, so the sheet bends under it and its pinch carries it to
the body; the part in the plane goes onto the body rigidly, for the sheet does not stretch, capped at what the body's
mass takes in a physics step. A world whose elements hold their shape (``wpar`` slot 3 is 1) puts all of it on the
body rigidly. What each obstacle takes back, what the points pressed on it before a moving obstacle's mass capped
that, and the body's share, are outputs.
"""

from __future__ import annotations

import functools
import math
from dataclasses import dataclass

import numpy as np
import warp as wp

from robosimstudio_materials.magnetic_plate.grid import CELL_NE, PlateGrid, cell_boxes, plate_grid
from robosimstudio_materials.magnetic_plate.spec import MagnetSpec, PlateSpec

__all__ = [
    "CONTACT_SHARE",
    "MAX_OBSTACLES",
    "MAX_PLANES",
    "OBSTACLE_PAD",
    "OBSTACLE_STRIDE",
    "OUT_ATTACHED",
    "OUT_BED_LOAD",
    "OUT_CONTACT",
    "OUT_CONTACT_AT",
    "OUT_CONTACT_OBSTACLE",
    "OUT_FZ",
    "OUT_LIFT",
    "OUT_PULL",
    "OUT_SLOPE",
    "OUT_SLOPE_X",
    "OUT_SLOPE_Y",
    "OUT_TAU_X",
    "OUT_TAU_Y",
    "OUT_W_MAX",
    "OUT_W_MIN",
    "PlateFE",
    "airy_factors",
    "airy_solve",
    "bending_matrix",
    "node_coordinates",
    "node_pull",
    "patch_mask",
    "pressure_integral",
    "rect_pressure_integral",
    "stable_substeps",
]

OUT_FZ, OUT_TAU_X, OUT_TAU_Y, OUT_ATTACHED, OUT_PULL, OUT_BED_LOAD, OUT_SLOPE, OUT_GIVE = range(8)
"""Slots of the per-world output row: the force the plate puts on its body along the body's normal [N], the
torques about the plate centre [N m], the attached area [m^2], the magnet's total pull [N], the bed's normal
load on the attached nodes [N], the largest slope of the plate in its body's frame at the end of the step, and how
far the held nodes stand off where the pinch holds them along the normal, on average [m] (0 without a give)."""
OUT_CONTACT, OUT_CONTACT_AT, OUT_W_MIN, OUT_W_MAX, OUT_CONTACT_OBSTACLE = 8, 9, 11, 12, 13
"""Contact slots: the force the obstacles take from the sheet, each obstacle's net force's size summed over them
[N]; where the sheet pressed, weighted by force, in the plate's frame (``x`` and ``y`` from ``OUT_CONTACT_AT``) [m];
the lowest and highest node at the end of the step [m]; and the staged obstacle that took the most (-1 for none)."""
OUT_SLOPE_X, OUT_SLOPE_Y = 14, 16
"""The lowest and highest slope of the free nodes along ``x`` (from ``OUT_SLOPE_X``) and along ``y`` (from
``OUT_SLOPE_Y``) at the end of the step, as ``OUT_SLOPE`` measures them; 0 while the elements do not step."""
OUT_LIFT = 18
"""The highest any node stands over the bed at the end of the step [m]; 0 while the elements do not step."""
N_OUT = 19

MAX_OBSTACLES = 16
"""The most obstacles a world stages for a step (the ones whose box meets the plate's)."""

MAX_PLANES = 8
"""The most face planes a polytope obstacle keeps; a convex hull with more is staged as its bounding box."""

OBSTACLE_STRIDE = 16 + 4 * MAX_PLANES
"""Floats an obstacle takes, in the plate's frame: its bounding box ``(x0, x1, y0, y1, z0, z1)``, its kind (0 a
polytope, 1 a sphere, 2 a capsule, 3 a cylinder), its planes' count, the stiffness its body's mass caps the contact at
[N/m] (0 for a fixed body), its rate and turn relative to the plate, ``OBSTACLE_PAD``, then a polytope's
planes ``(n, d)`` with ``n . p <= d`` inside, or a round shape's centre, axis, radius and half height."""
OBSTACLE_PAD = 15
"""The slot that holds a finger's pad stiffness, the pressure per depth it presses the sheet with [Pa/m] (at most the
contact's own, :data:`CONTACT_SHARE`), and 0 for any other shape. A polytope presses the sheet along the sheet's
normal, through as much of it as stands over or under the point: a thin sheet meets it with its faces, so it slides
on the polytope's faces and rides over its edges, as a smooth sheet does on an edge. One without a pad presses along
its own nearest face's normal instead where that face stands across the sheet (closer to its plane than to its
normal) and either the plate's own edge meets it, the face standing out past that edge (a wall the plate is driven
into), or the point is in deeper than the side edges' rounding below the shape's top or above its bottom (it went in
through that face). With the nearest face's normal at every point, a carried X1E plate drawn forward with its tab
over the pad's rear edge caught on it: the points just past the edge took that face's normal, in the sheet's plane,
rigidly onto the body, 107 N in a substep. The side edges are rounded to the points' spacing, a third of a cell: the
sheet sags between its points, and an edge sharper than they resolve, sliding under it, would take the next point in
at the full depth of that sag in one step, a kick no real edge gives. A point the pinch holds (every node of its
cell's that it lies between is held) is not pressed by a pad: the pinch's own give is that pad's, where it holds the
line. The nodes a pad presses take a dashpot against its rate, and those a shape without a pad presses none: held
to the shape's rate rather than to its surface rising under them, the nodes an edge slid under were kicked up."""

CONTACT_SHARE = 0.4
"""The contact's stiffness as a share of the stiffest bending mode's, per node (``omega^2``): the explicit step's
substeps are chosen for both together. A node pressed over all its cells is held with ``CONTACT_SHARE * 64 D / h^2``,
about 0.5 MN/m on the X1E's sheet; a point inside a cell, a ninth of it, with about 56 kN/m."""


# =============================================================================
# 1. Pure numpy pieces, tested without a GPU
# =============================================================================


def node_coordinates(nodes: int, side: float) -> tuple[np.ndarray, np.ndarray, float]:
    """``X[j, i], Y[j, i]`` of a square plate's node grid, centred on the plate, and the spacing."""
    X, Y = PlateGrid.square(nodes, side).node_coordinates()
    return X, Y, side / (nodes - 1)


def patch_mask(
    nodes: int, side: float, centre: tuple[float, float], size: tuple[float, float], yaw: float = 0.0
) -> np.ndarray:
    """The nodes a rigid patch holds on a square plate: 1 inside, 0 outside, shape ``(nodes, nodes)`` as ``[j, i]``.

    See :meth:`~robosimstudio_materials.magnetic_plate.grid.PlateGrid.patch_mask` for how it snaps.
    """
    return PlateGrid.square(nodes, side).patch_mask(centre, size, yaw)


@functools.cache
def airy_factors(nodes: int, h: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """What the clamped biharmonic solve on a ``nodes``-a-side grid needs: ``(S, lam, ring, G)``.

    ``phi = 0`` and ``dphi/dn = 0`` on the edge; the 13-point stencil's ghost nodes mirror the first interior row.
    On the ``m = nodes - 2`` interior nodes the operator is ``A = K^2 + B``. ``K`` is the five-point Laplacian with
    ``phi = 0`` on the edge, which the orthonormal sine transform ``S`` (``m x m``, symmetric) diagonalises:
    ``K^-2 X = S (lam * (S X S)) S``. ``B`` is diagonal, ``2 / h^4`` on each node next to an edge and ``4 / h^4`` at
    the corners: the mirrored ghosts. ``ring`` holds those nodes' flat interior indices and ``G = (B^-1 +
    K^-2[ring, ring])^-1`` is the Woodbury capacitance, so ``A^-1 x = K^-2 (x - U G (K^-2 x)[ring])`` with ``U`` the
    ring's columns. Float32, ``ring`` int32.
    """
    m = nodes - 2
    k = np.arange(1, m + 1)
    S = np.sqrt(2.0 / (m + 1)) * np.sin(np.pi * np.outer(k, k) / (m + 1))
    mu = (2.0 - 2.0 * np.cos(np.pi * k / (m + 1))) / h**2
    lam = 1.0 / (mu[:, None] + mu[None, :]) ** 2
    edge = (k == 1) | (k == m)
    b = (2.0 / h**4) * (edge[:, None].astype(float) + edge[None, :].astype(float))
    ring = np.flatnonzero(b.ravel() > 0.0)
    unit = np.zeros((len(ring), m * m))
    unit[np.arange(len(ring)), ring] = 1.0
    k2 = np.stack([(S @ (lam * (S @ u.reshape(m, m) @ S)) @ S).ravel() for u in unit], axis=1)
    G = np.linalg.inv(np.diag(1.0 / b.ravel()[ring]) + k2[ring])
    return S.astype(np.float32), lam.astype(np.float32), ring.astype(np.int32), G.astype(np.float32)


def airy_solve(rhs: np.ndarray, h: float) -> np.ndarray:
    """``phi`` on the full ``(nodes, nodes)`` grid from ``rhs`` on it, the way the step kernel solves it, in float64.

    The edge values of ``rhs`` are not used; ``phi`` is zero there.
    """
    n = rhs.shape[0]
    m = n - 2
    S, lam, ring, G = airy_factors(n, h)
    S, lam, G = S.astype(np.float64), lam.astype(np.float64), G.astype(np.float64)

    def k2(x: np.ndarray) -> np.ndarray:
        return S @ (lam * (S @ x @ S)) @ S

    y = k2(np.asarray(rhs, np.float64)[1:-1, 1:-1])
    u = np.zeros(m * m)
    u[ring] = G @ y.ravel()[ring]
    phi = np.zeros((n, n))
    phi[1:-1, 1:-1] = y - k2(u.reshape(m, m))
    return phi


def _ln_sinhc(x: float) -> float:
    ax = abs(x)
    if ax < 1.0e-3:
        return ax * ax / 6.0
    if ax > 20.0:
        return ax - math.log(2.0 * ax)
    return math.log(math.sinh(ax) / ax)


def rect_pressure_integral(
    gap: float, slope_x: float, slope_y: float, offset: tuple[float, float], size: tuple[float, float],
    pressure: float, decay: float,
) -> float:  # fmt: skip
    """The magnet's force on a ``size`` rectangle centred ``offset`` from a node [N], for a gap linear across it.

    ``gap`` and the slopes are the node's. The exact integral of ``pressure * exp(-gap / decay)`` over the rectangle
    is ``pressure ex ey exp(-gap_c / decay) sinhc(slope_x ex / 2 decay) sinhc(slope_y ey / 2 decay)``, with ``gap_c``
    the gap at the rectangle's centre; where the gap would go negative the pressure caps at ``pressure``.
    """
    gap_c = gap + slope_x * offset[0] + slope_y * offset[1]
    e = (
        -max(gap_c, 0.0) / decay
        + _ln_sinhc(slope_x * size[0] / (2.0 * decay))
        + _ln_sinhc(slope_y * size[1] / (2.0 * decay))
    )
    return pressure * size[0] * size[1] * math.exp(min(e, 0.0))


def pressure_integral(gap: float, slope_x: float, slope_y: float, h: float, pressure: float, decay: float) -> float:
    """The magnet's force on one node's ``h`` x ``h`` cell [N] for a gap linear across the cell."""
    return rect_pressure_integral(gap, slope_x, slope_y, (0.0, 0.0), (h, h), pressure, decay)


def node_pull(
    gap: float,
    slope_x: float,
    slope_y: float,
    code: int,
    h: float,
    centre: tuple[float, float],
    rect: tuple[float, float, float, float],
    pressure: float,
    decay: float,
    reach: float = math.inf,
) -> float:
    """The magnet's force on one node, from the part of its cell that lies in ``rect`` [N].

    This is what the step kernel computes for each node. ``code`` is the node's cells
    (:data:`~robosimstudio_materials.magnetic_plate.grid.CELL_NE` and its kin), ``centre`` the node's place in
    ``rect``'s frame, and ``gap`` and the slopes the node's own. The cell is the box or the quarter boxes of
    :func:`~robosimstudio_materials.magnetic_plate.grid.cell_boxes`; each is cut to ``rect``, and what is left
    takes the exact integral for a gap linear across it.
    """
    if gap > reach:
        return 0.0
    total = 0.0
    for xl, xr, yd, yu in cell_boxes(code, h):
        lo_x, hi_x = max(centre[0] + xl, rect[0]), min(centre[0] + xr, rect[1])
        lo_y, hi_y = max(centre[1] + yd, rect[2]), min(centre[1] + yu, rect[3])
        if hi_x > lo_x and hi_y > lo_y:
            offset = (0.5 * (lo_x + hi_x) - centre[0], 0.5 * (lo_y + hi_y) - centre[1])
            total += rect_pressure_integral(gap, slope_x, slope_y, offset, (hi_x - lo_x, hi_y - lo_y), pressure, decay)
    return total


def bending_matrix(grid: PlateGrid, nu: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The bending operator the step kernel applies to a free plate, dense, in numpy: ``(K, area, index)``.

    The elastic energy of node heights ``w`` is ``D / (2 h^2) w^T K w``, with ``K`` per unit ``D`` and indexed by the
    plate's nodes in ``(j, i)`` order (``index[j, i]`` is a node's row, ``-1`` if the plate has no node there) and
    ``area`` the nodes' areas. Where a node has a neighbour on each side along an axis it takes that axis's second
    difference, weighted by the cells it has; with both axes, ``kxx^2 + kyy^2 + 2 nu kxx kyy``. A node on a free edge
    has one axis, and the edge's own moment-free condition gives it ``(1 - nu^2) k^2``. Each cell adds its twist,
    ``2 (1 - nu) kxy^2``.
    """
    ny, nx = grid.code.shape
    index = -np.ones((ny, nx), int)
    index[grid.exists] = np.arange(int(grid.exists.sum()))
    n = int(grid.exists.sum())
    has = lambda j, i: 0 <= j < ny and 0 <= i < nx and grid.exists[j, i]  # noqa: E731

    def second_difference(points: list[tuple[int, int, float]]) -> np.ndarray:
        g = np.zeros(n)
        for j, i, c in points:
            g[index[j, i]] += c
        return g

    K = np.zeros((n, n))
    for j in range(ny):
        for i in range(nx):
            if not grid.exists[j, i]:
                continue
            w = bin(int(grid.code[j, i])).count("1") * 0.25
            ix, jy = has(j, i - 1) and has(j, i + 1), has(j - 1, i) and has(j + 1, i)
            gx = second_difference([(j, i - 1, 1.0), (j, i, -2.0), (j, i + 1, 1.0)]) if ix else None
            gy = second_difference([(j - 1, i, 1.0), (j, i, -2.0), (j + 1, i, 1.0)]) if jy else None
            if ix and jy:
                K += w * (np.outer(gx, gx) + np.outer(gy, gy) + nu * (np.outer(gx, gy) + np.outer(gy, gx)))
            elif ix or jy:
                g = gx if ix else gy
                K += w * (1.0 - nu * nu) * np.outer(g, g)
            if grid.code[j, i] & CELL_NE:
                t = second_difference([(j, i, 1.0), (j, i + 1, -1.0), (j + 1, i, -1.0), (j + 1, i + 1, 1.0)])
                K += 2.0 * (1.0 - nu) * np.outer(t, t)
    return K, grid.area[grid.exists] / (grid.h * grid.h), index


def stable_substeps(plate: PlateSpec, magnet: MagnetSpec, physics_dt: float, cfl: float = 0.9) -> int:
    """Substeps per physics step for which the explicit update is stable with margin ``cfl``.

    The fastest bending mode has ``omega^2 = 64 D / (h^4 m)``, a node pressed into an obstacle adds
    :data:`CONTACT_SHARE` of it, and the magnet adds ``P / (l m)`` with ``m`` the scaled areal mass; the update is
    stable for ``omega dt < 2``.
    """
    m = plate.mass_scale * plate.density * plate.thickness
    bending = 64.0 * plate.bending_stiffness / (plate.spacing**4 * m)
    w2 = (1.0 + CONTACT_SHARE) * bending + magnet.pressure * 1.5 * magnet.pressure_range[1] / (
        magnet.decay * magnet.decay_range[0] * m
    )
    return max(1, math.ceil(physics_dt * math.sqrt(w2) / (2.0 * cfl)))


# =============================================================================
# 2. Warp kernels
# =============================================================================
# A physics step of one world runs in one CUDA block: ``w`` lives in shared memory, ``v`` in the threads'
# registers, and two ``__syncthreads`` a substep order the curvature pass before the force pass. Each cycle first
# solves the Airy problem in the block, in the same shared arrays the substeps use. Warp's tile API cannot hold
# this plate: it reserves shared memory for every tile expression, 100 KB for 34 nodes a side, and one block an
# SM. The snippet below writes against the shared arrays directly (about 22 KB at 25 nodes).

MAX_NODES = 36
"""The most nodes a side of the main square the step kernel's static shared memory holds (seven arrays of ``nodes^2``
floats and the sine transform), under the 48 KB a block may declare."""

STATIC_SHARED = 48 * 1024
"""What a block may declare of static shared memory [bytes]; a plate with an outline adds rows and columns of nodes to the
square's."""

_STEP_SNIPPET = r"""
#define MP_NX __NX__
#define MP_NY __NY__
#define MP_NN (MP_NX * MP_NY)
#define MP_N0 __N0__
#define MP_OX __OX__
#define MP_OY __OY__
#define MP_CX __CX__f
#define MP_CY __CY__f
#define MP_BD __BD__
#define MP_K ((MP_NN + MP_BD - 1) / MP_BD)
#define MP_S __S__
#define MP_NC __NC__
#define MP_M (MP_NC - 2)
#define MP_MM (MP_M * MP_M)
#define MP_R (4 * MP_M - 4)
#define MP_H __H__f
#define MP_MO __MO__
#define MP_OS __OS__
#define MP_NO __NO__
#define C_SW 1
#define C_SE 2
#define C_NW 4
#define C_NE 8
const int tid = threadIdx.x;
const int base = wid * MP_NN;
const float D = gpar.data[0], nu = gpar.data[1], rt = gpar.data[2], zeta = gpar.data[3], msc = gpar.data[4];
const float Et = gpar.data[5], reach = gpar.data[6], dt = gpar.data[11];
const int nsub = (int)gpar.data[12];
const float kp = gpar.data[13];
// the contact: stiffness per unit area, half the sheet's thickness, a pad-pressed node's damping, the body's cap
// and the body's inverse mass and inverse inertias about its axes, and the physics step. The body's share takes a
// dashpot of half the step's time on the obstacle's rate: with its stiffness capped at 1.5 m / dt^2 along it, a
// semi-implicit step of the body stays stable (stiffness and damping, k dt^2 / m + 2 c dt / m < 4) at a damping
// ratio of 0.3.
const float kap = gpar.data[14], ht = gpar.data[15], cdn = gpar.data[16];
const float im = gpar.data[17], iix = gpar.data[18], iiy = gpar.data[19], iiz = gpar.data[20];
const float pdt = gpar.data[21], tau = 0.5f * pdt;
const float peff = wpar.data[wid * 4 + 0], ell = wpar.data[wid * 4 + 1], gn = wpar.data[wid * 4 + 2];
// 0: the elements step; 1: they hold their shape and only touch; 2: off (a fault)
const float state = wpar.data[wid * 4 + 3];
const int nob = state > 1.5f ? 0 : nobs.data[wid];
const bool live = state < 0.5f;
if (!live && nob == 0) {  // nothing steps and nothing touches: the shape and its range stand
    if (tid < MP_NO && tid != 11 && tid != 12) out.data[wid * MP_NO + tid] = tid == 13 ? -1.0f : 0.0f;
    if (tid < 6) push.data[wid * 6 + tid] = 0.0f;
    return;
}
const float inv = 1.0f / (MP_H * MP_H), invh = 1.0f / MP_H, inv2h = 0.5f / MP_H, hh = 0.5f * MP_H;
const float inv_hc2 = 1.0f / (MP_H * MP_S * MP_H * MP_S);
auto lnsinhc = [](float x) -> float {
    float a = fabsf(x);
    if (a < 1.0e-3f) return a * a / 6.0f;
    if (a > 20.0f) return a - logf(2.0f * a);
    return logf(sinhf(a) / a);
};
__shared__ float sw[2][MP_NN];
__shared__ float smxx[MP_NN], smyy[MP_NN], smxy[MP_NN], sqx[MP_NN], sqy[MP_NN];
__shared__ float red[9];
__shared__ int rlo, rhi;  // the lowest and highest node, as ordered ints
__shared__ int rsl[4];  // the free nodes' lowest and highest slope along x, then along y, as ordered ints
__shared__ float snh;  // the pinch line's node count
__shared__ unsigned char shd[MP_NN];
__shared__ unsigned char shl[MP_NN];  // held by the pinch at all (hold 1 or 2)
__shared__ unsigned char scd[MP_NN];
__shared__ unsigned char sob[MP_NN];  // the obstacle that last pressed a node: a pad's damping is relative to its rate
// per staged obstacle, summed over the passes: along the normal, the force and its moment about the origin (3); the
// body's share, force and moment (6); the force-weighted place (x, y and the weight: 3); its points' stiffness, and
// the body's share of it times the body's inverse mass along it (2)
#define MP_RA 14
__shared__ float racc[MP_MO * MP_RA];
#if __MEMBRANE__
__shared__ float sS[MP_MM];
__shared__ float sz[MP_R], ss[MP_R];
__shared__ float stilt[2];  // the main square's mean slope over the cycle, summed over its cells
#endif
// scd is a node's cells (C_*): zero where the plate has no node. A neighbour is there if its node is, and a curvature
// needs one on each side.
auto lft = [&](int id, int i) -> bool { return i > 0 && scd[id - 1] != 0; };
auto rgt = [&](int id, int i) -> bool { return i < MP_NX - 1 && scd[id + 1] != 0; };
auto dwn = [&](int id, int j) -> bool { return j > 0 && scd[id - MP_NX] != 0; };
auto upp = [&](int id, int j) -> bool { return j < MP_NY - 1 && scd[id + MP_NX] != 0; };
// a held node (hold 1) with a free neighbour on one side and a held one on the other is where the plate leaves the
// clamp: its slope is the pinch plane's, so the held neighbour's height is replaced by the free one's less that slope
// over twice the spacing. +1 mirrors the high side onto the low side, -1 the other way, 0 leaves the stencil alone.
// A node clamped where it stands (hold 2) is not mirrored: its slope is the clamp's.
auto mirror_x = [&](int id, int i) -> int {
    if (!shd[id] || !lft(id, i) || !rgt(id, i)) return 0;
    if (shd[id - 1] && !shd[id + 1]) return 1;
    if (shd[id + 1] && !shd[id - 1]) return -1;
    return 0;
};
auto mirror_y = [&](int id, int j) -> int {
    if (!shd[id] || !dwn(id, j) || !upp(id, j)) return 0;
    if (shd[id - MP_NX] && !shd[id + MP_NX]) return 1;
    if (shd[id + MP_NX] && !shd[id - MP_NX]) return -1;
    return 0;
};
// how much of a neighbour's curvature moment reaches this node: 1 as a stencil end, 2 when the neighbour mirrors
// this node onto its other side, 0 when this node is the held one that was mirrored away
auto pull = [](int mirror, int side) -> float { return mirror == 0 ? 1.0f : (mirror == side ? 2.0f : 0.0f); };
float v[MP_K], hold[MP_K], cnxx[MP_K], cnyy[MP_K], cnxy[MP_K];
if (tid == 0) {
    snh = 0.0f; rlo = 0x7fffffff; rhi = -0x7fffffff;
    rsl[0] = 0x7fffffff; rsl[1] = -0x7fffffff; rsl[2] = 0x7fffffff; rsl[3] = -0x7fffffff;
}
for (int e = tid; e < MP_MO * MP_RA; e += MP_BD) racc[e] = 0.0f;
__syncthreads();
#pragma unroll
for (int k = 0; k < MP_K; ++k) {
    const int id = tid + k * MP_BD;
    v[k] = 0.0f; hold[k] = 1.0f; cnxx[k] = 0.0f; cnyy[k] = 0.0f; cnxy[k] = 0.0f;
    if (id < MP_NN) {
        scd[id] = (unsigned char)code_g.data[id];
        v[k] = v_g.data[base + id];
        hold[k] = scd[id] != 0 ? hold_g.data[base + id] : 0.0f;
        sw[0][id] = w_g.data[base + id];
        shd[id] = (hold[k] > 0.5f && hold[k] < 1.5f) ? 1 : 0;
        shl[id] = hold[k] > 0.5f ? 1 : 0;
        if (shd[id]) atomicAdd(&snh, 1.0f);
    }
}
#if __MEMBRANE__
for (int e = tid; e < MP_MM; e += MP_BD) sS[e] = dst_g.data[e];
// out = S in S, scaled elementwise by scale when it is given; tmp is clobbered. Row m-1-j of S is row j with
// the odd columns negated, so each product sums the even and odd terms once for a mirrored pair of outputs.
#define MP_HM ((MP_M + 1) / 2)
auto dst2 = [&](const float* in, float* tmp, float* outp, const float* scale) {
    for (int e = tid; e < MP_HM * MP_M; e += MP_BD) {
        const int j = e / MP_M, i = e - j * MP_M;
        float ev = 0.0f, od = 0.0f;
        for (int q = 0; q < MP_M; q += 2) ev += sS[j * MP_M + q] * in[q * MP_M + i];
        for (int q = 1; q < MP_M; q += 2) od += sS[j * MP_M + q] * in[q * MP_M + i];
        tmp[j * MP_M + i] = ev + od;
        if (MP_M - 1 - j != j) tmp[(MP_M - 1 - j) * MP_M + i] = ev - od;
    }
    __syncthreads();
    for (int e = tid; e < MP_M * MP_HM; e += MP_BD) {
        const int j = e / MP_HM, i = e - j * MP_HM;
        float ev = 0.0f, od = 0.0f;
        for (int q = 0; q < MP_M; q += 2) ev += tmp[j * MP_M + q] * sS[q * MP_M + i];
        for (int q = 1; q < MP_M; q += 2) od += tmp[j * MP_M + q] * sS[q * MP_M + i];
        const int a = j * MP_M + i, b = j * MP_M + MP_M - 1 - i;
        outp[a] = scale ? (ev + od) * scale[a] : ev + od;
        if (MP_M - 1 - i != i) outp[b] = scale ? (ev - od) * scale[b] : ev - od;
    }
    __syncthreads();
};
#endif
if (tid < 9) red[tid] = 0.0f;
__syncthreads();
// With a give (kp > 0) each held node rides an equal share of a spring of kp to where the pinch holds it, the pinch
// plane, critically damped on the node's mass, and lies on the bed like a free node: the line gives as a foam pad
// does, along and about itself. What reaches the body is the springs' force. Without a give the held nodes stay where
// they are (on the plane), as the clamped ones (hold 2) always do.
const bool give = kp > 0.0f && snh > 0.0f;
const float ks = give ? kp / snh : 0.0f;
const float p0 = pin.data[wid * 3 + 0], ppx = pin.data[wid * 3 + 1], ppy = pin.data[wid * 3 + 2];
// The obstacles' points: thirds of each cell, its edges included, weighted by the trapezoid rule, so a point on an
// edge two cells share counts half in each and the whole plate, rim and all, is covered once.
const float wq[4] = {1.0f / 6.0f, 1.0f / 3.0f, 1.0f / 3.0f, 1.0f / 6.0f};
// The signed distance from an obstacle's surface and its outward normal there, in P's frame.
auto sdf = [&](const float* o, int kind, float px, float py, float pz, float& nx, float& ny, float& nz) -> float {
    if (kind == 0) {  // a convex polytope: the planes' largest
        const int np = (int)o[7];
        float best = -1.0e30f;
        for (int q = 0; q < np; ++q) {
            const float* pl = o + 16 + 4 * q;
            const float e = pl[0] * px + pl[1] * py + pl[2] * pz - pl[3];
            if (e > best) { best = e; nx = pl[0]; ny = pl[1]; nz = pl[2]; }
        }
        return best;
    }
    const float ax = o[19], ay = o[20], az = o[21], r = o[22], hl = o[23];
    float qx = px - o[16], qy = py - o[17], qz = pz - o[18];
    const float a = qx * ax + qy * ay + qz * az;
    if (kind == 2) {  // a capsule: its segment, then a sphere's
        const float t = fminf(fmaxf(a, -hl), hl);
        qx -= t * ax; qy -= t * ay; qz -= t * az;
    }
    if (kind != 3) {
        const float l = sqrtf(qx * qx + qy * qy + qz * qz);
        if (l > 1.0e-9f) { nx = qx / l; ny = qy / l; nz = qz / l; } else { nx = 0.0f; ny = 0.0f; nz = 1.0f; }
        return l - r;
    }
    // a cylinder: off its side, off its cap, or both
    float rx = qx - a * ax, ry = qy - a * ay, rz = qz - a * az;
    const float rho = sqrtf(rx * rx + ry * ry + rz * rz);
    if (rho > 1.0e-9f) { rx /= rho; ry /= rho; rz /= rho; } else { rx = az; ry = ax; rz = ay; }
    const float dr = rho - r, da = fabsf(a) - hl, sa = a >= 0.0f ? 1.0f : -1.0f;
    if (dr > 0.0f && da > 0.0f) {
        const float l = sqrtf(dr * dr + da * da);
        nx = (dr * rx + da * sa * ax) / l; ny = (dr * ry + da * sa * ay) / l; nz = (dr * rz + da * sa * az) / l;
        return l;
    }
    if (dr > da) { nx = rx; ny = ry; nz = rz; return dr; }
    nx = sa * ax; ny = sa * ay; nz = sa * az;
    return da;
};
// One pass of the sheet ``w`` against the staged obstacles. A point within half the sheet's thickness of one presses
// with kap (a finger: its pad's stiffness, no more than kap) times its area times the depth. A polytope presses it along
// the sheet's normal, through as much of it as stands over or under the point, its side edges rounded (the sheet lies
// on its faces and rides over its edges), unless the nearest face stands across the sheet and either the plate's own
// edge meets it or the point is deeper in than that rounding: that face pushes it out. With ``load`` (the
// elements step) the part along the plate's normal is a load on the cell's nodes, by their bilinear weights; the part
// in the plane, and with no ``load`` all of it, goes onto the body: that share also takes a dashpot on the obstacle's
// rate into the point, over the physics step.
auto touch = [&](const float* w, float* load) {
    const bool split = load != nullptr;
    for (int ob = 0; ob < nob; ++ob) {
        const float* o = obs_g.data + (wid * MP_MO + ob) * MP_OS;
        const int kind = (int)o[6], np = kind == 0 ? (int)o[7] : 0;
        const float pad = kind == 0 ? fminf(o[__AN__], kap) : 0.0f;
        const bool finger = pad > 0.0f;
        const float bx0 = o[0] - ht, bx1 = o[1] + ht, by0 = o[2] - ht, by1 = o[3] + ht, bz0 = o[4] - ht, bz1 = o[5] + ht;
        float acc[MP_RA];
#pragma unroll
        for (int c = 0; c < MP_RA; ++c) acc[c] = 0.0f;
        bool any = false;
#pragma unroll
        for (int k = 0; k < MP_K; ++k) {
            const int id = tid + k * MP_BD;
            if (id >= MP_NN || !(scd[id] & C_NE)) continue;
            const int j = id / MP_NX, i = id - j * MP_NX;
            const float x0 = ((float)i - MP_CX) * MP_H, y0 = ((float)j - MP_CY) * MP_H;
            if (x0 > bx1 || x0 + MP_H < bx0 || y0 > by1 || y0 + MP_H < by0) continue;
            const float w00 = w[id], w10 = w[id + 1], w01 = w[id + MP_NX], w11 = w[id + MP_NX + 1];
            if (fminf(fminf(w00, w10), fminf(w01, w11)) > bz1 || fmaxf(fmaxf(w00, w10), fmaxf(w01, w11)) < bz0) continue;
            // the cell is a convex blend of its corners: past a plane at every corner, it is past it everywhere
            bool apart = false;
            for (int q = 0; q < np && !apart; ++q) {
                const float* pl = o + 16 + 4 * q;
                const float e0 = pl[0] * x0 + pl[1] * y0 - pl[3] - ht, ex = pl[0] * MP_H, ey = pl[1] * MP_H;
                apart = fminf(fminf(e0 + pl[2] * w00, e0 + ex + pl[2] * w10), fminf(e0 + ey + pl[2] * w01, e0 + ex + ey + pl[2] * w11)) > 0.0f;
            }
            if (apart) continue;
            // the cell's sides that are the plate's own edge: no cell beyond them
            const bool rw = !(scd[id] & C_NW), re = !(scd[id + 1] & C_NE), rs = !(scd[id] & C_SE), rn = !(scd[id + MP_NX] & C_NE);
            const float h00 = shl[id], h10 = shl[id + 1], h01 = shl[id + MP_NX], h11 = shl[id + MP_NX + 1];
            float l00 = 0.0f, l10 = 0.0f, l01 = 0.0f, l11 = 0.0f;
            for (int sv = 0; sv < 4; ++sv) {
                for (int su = 0; su < 4; ++su) {
                    const float u = (float)su * (1.0f / 3.0f), t = (float)sv * (1.0f / 3.0f);
                    const float n00 = (1.0f - u) * (1.0f - t), n10 = u * (1.0f - t), n01 = (1.0f - u) * t, n11 = u * t;
                    const float px = x0 + u * MP_H, py = y0 + t * MP_H;
                    const float pz = n00 * w00 + n10 * w10 + n01 * w01 + n11 * w11;
                    const float rr = MP_H * (1.0f / 3.0f);
                    float nx = 0.0f, ny = 0.0f, nz = 1.0f, d = 0.0f;
                    bool face = true;
                    if (kind == 0 && !finger) {
                        d = ht - sdf(o, kind, px, py, pz, nx, ny, nz);
                        if (sqrtf(nx * nx + ny * ny) > fabsf(nz)) {
                            // a face across the sheet. The plate's own edge (outward along ``(ex_, ey_)``) meets it
                            // where it stands out past that edge, turned against the edge more than along it; else
                            // the sheet meets it only at the shape's top or bottom edge, and within that edge's
                            // rounding it rides over it, along its own normal: deeper, it has gone in through the
                            // face, which pushes it back out
                            face = false;
                            const float ex_ = (su == 3 && re ? 1.0f : 0.0f) - (su == 0 && rw ? 1.0f : 0.0f);
                            const float ey_ = (sv == 3 && rn ? 1.0f : 0.0f) - (sv == 0 && rs ? 1.0f : 0.0f);
                            if (!(nx * ex_ + ny * ey_ < -fabsf(nx * ey_ - ny * ex_))) {
                                float top = 1.0e30f, bot = -1.0e30f;
                                for (int q = 0; q < np; ++q) {
                                    const float* pl = o + 16 + 4 * q;
                                    const float e = pl[3] - pl[0] * px - pl[1] * py, hz = sqrtf(pl[0] * pl[0] + pl[1] * pl[1]);
                                    if (pl[2] >= hz) top = fminf(top, e / pl[2]);
                                    else if (-pl[2] >= hz) bot = fmaxf(bot, e / pl[2]);
                                }
                                face = pz > top - rr || pz < bot + rr;
                            }
                        }
                    }
                    if (kind == 0 && face) {
                        if (finger && n00 * h00 + n10 * h10 + n01 * h01 + n11 * h11 > 0.999f) continue;  // in the pinch
                        // the shape's extent along the sheet's normal over the point; out of the sheet the near way
                        float lo = -1.0e30f, hi = 1.0e30f, side = 1.0e30f;
                        for (int q = 0; q < np; ++q) {
                            const float* pl = o + 16 + 4 * q;
                            const float e = pl[3] - pl[0] * px - pl[1] * py;
                            if (pl[2] > 1.0e-6f) hi = fminf(hi, e / pl[2]);
                            else if (pl[2] < -1.0e-6f) lo = fmaxf(lo, e / pl[2]);
                            else if (e < 0.0f) hi = -1.0e30f;
                            // how far in from a side face, across the sheet's plane
                            const float hz = sqrtf(pl[0] * pl[0] + pl[1] * pl[1]);
                            if (hz > fabsf(pl[2])) side = fminf(side, (e - pl[2] * pz) / hz);
                        }
                        // the side edges rounded to the points' spacing: the faces fall away as a quarter circle
                        if (side < rr) {
                            const float c = rr - fmaxf(side, 0.0f), drop = rr - sqrtf(fmaxf(rr * rr - c * c, 0.0f));
                            hi -= drop;
                            lo += drop;
                        }
                        if (lo >= hi) continue;
                        nx = 0.0f; ny = 0.0f;
                        if (pz >= 0.5f * (lo + hi)) { nz = 1.0f; d = hi + ht - pz; } else { nz = -1.0f; d = pz + ht - lo; }
                    } else if (kind != 0) {
                        d = ht - sdf(o, kind, px, py, pz, nx, ny, nz);
                    }
                    if (d <= 0.0f) continue;
                    any = true;
                    const float kp_ = (finger ? pad : kap) * MP_H * MP_H * wq[su] * wq[sv];
                    // the obstacle's rate at the point relative to P, along the normal: how fast it closes on the sheet
                    const float vx = o[9] + o[13] * pz - o[14] * py, vy = o[10] + o[14] * px - o[12] * pz;
                    const float vz = o[11] + o[12] * py - o[13] * px;
                    const float fr = kp_ * fmaxf(d + tau * (nx * vx + ny * vy + nz * vz), 0.0f);
                    const float uz = split ? 0.0f : nz;  // the share's direction: in the plane, or all of it
                    const float fx = fr * nx, fy = fr * ny, fz = fr * uz;
                    if (split) {
                        const float fn = kp_ * d * nz;
                        l00 += n00 * fn; l10 += n10 * fn; l01 += n01 * fn; l11 += n11 * fn;
                        acc[0] += fn; acc[1] += py * fn; acc[2] -= px * fn;
                    }
                    acc[3] += fx; acc[4] += fy; acc[5] += fz;
                    acc[6] += py * fz - pz * fy; acc[7] += pz * fx - px * fz; acc[8] += px * fy - py * fx;
                    const float fm = kp_ * d;
                    acc[9] += fm * px; acc[10] += fm * py; acc[11] += fm;
                    // the body's inverse mass along the share at the point: 1/m |u|^2 + (r x u) I^-1 (r x u)
                    const float cx_ = py * uz - pz * ny, cy_ = pz * nx - px * uz, cz_ = px * ny - py * nx;
                    acc[12] += kp_;
                    acc[13] += kp_ * (im * (nx * nx + ny * ny + uz * uz) + iix * cx_ * cx_ + iiy * cy_ * cy_ + iiz * cz_ * cz_);
                }
            }
            if (split && (l00 != 0.0f || l10 != 0.0f || l01 != 0.0f || l11 != 0.0f)) {
                atomicAdd(&load[id], l00); atomicAdd(&load[id + 1], l10);
                atomicAdd(&load[id + MP_NX], l01); atomicAdd(&load[id + MP_NX + 1], l11);
                sob[id] = sob[id + 1] = sob[id + MP_NX] = sob[id + MP_NX + 1] = (unsigned char)ob;
            }
        }
        // a warp's sum first, so the shared sums take a few atomics a pass
        if (__any_sync(0xffffffffu, any)) {
#pragma unroll
            for (int c = 0; c < MP_RA; ++c) {
                float a = acc[c];
                for (int off = 16; off > 0; off >>= 1) a += __shfl_xor_sync(0xffffffffu, a, off);
                if ((tid & 31) == 0 && a != 0.0f) atomicAdd(&racc[ob * MP_RA + c], a);
            }
        }
    }
};
float acF = 0.0f, acTx = 0.0f, acTy = 0.0f, acM = 0.0f, acB = 0.0f;
const float nall = (float)(nsub * cycles);
const float b0s = bed_prev.data[wid * 3 + 0], bxs = bed_prev.data[wid * 3 + 1], bys = bed_prev.data[wid * 3 + 2];
const float db0 = (bed.data[wid * 3 + 0] - b0s) / nall, dbx = (bed.data[wid * 3 + 1] - bxs) / nall;
const float dby = (bed.data[wid * 3 + 2] - bys) / nall;
int cur = 0;
for (int cyc = 0; cyc < (live ? cycles : 0); ++cyc) {
#if __MEMBRANE__
    {
        // the stress is frozen over the cycle, so it is solved for w at the cycle's middle, w + v tau / 2:
        // solved for its start, it lags the plate by half a cycle, and the lag feeds a bent plate's own motion
        const float half = 0.5f * (float)nsub * dt;
        if (tid < 2) stilt[tid] = 0.0f;
#pragma unroll
        for (int k = 0; k < MP_K; ++k) {
            const int id = tid + k * MP_BD;
            if (id < MP_NN) {
                const int j = id / MP_NX, i = id - j * MP_NX;
                const float x = ((float)i - MP_CX) * MP_H, y = ((float)j - MP_CY) * MP_H;
                sqy[id] = sw[cur][id] + half * (v[k] + (db0 + dbx * x + dby * y) / dt);
            }
        }
        __syncthreads();
        const float* wf = sqy;
        // the compatibility source -E t (w_xx w_yy - w_xy^2) at the main square's nodes: the added cells carry none;
        // and the slope of the main square's cells, summed
        float tx = 0.0f, ty = 0.0f;
        for (int id = tid; id < MP_NN; id += MP_BD) {
            const int j = id / MP_NX, i = id - j * MP_NX;
            const int im = i - MP_OX, jm = j - MP_OY;
            float r = 0.0f;
            if (im > 0 && im < MP_N0 - 1 && jm > 0 && jm < MP_N0 - 1) {
                float kxx = (wf[id - 1] - 2.0f * wf[id] + wf[id + 1]) * inv, kyy = (wf[id - MP_NX] - 2.0f * wf[id] + wf[id + MP_NX]) * inv;
                float kxy = (wf[id + MP_NX + 1] - wf[id + MP_NX - 1] - wf[id - MP_NX + 1] + wf[id - MP_NX - 1]) * 0.25f * inv;
                r = Et * (kxy * kxy - kxx * kyy);
            }
            smxx[id] = r;
            if (im >= 0 && im < MP_N0 - 1 && jm >= 0 && jm < MP_N0 - 1) {
                tx += (wf[id + 1] + wf[id + MP_NX + 1] - wf[id] - wf[id + MP_NX]) * inv2h;
                ty += (wf[id + MP_NX] + wf[id + MP_NX + 1] - wf[id] - wf[id + 1]) * inv2h;
            }
        }
        atomicAdd(&stilt[0], tx);
        atomicAdd(&stilt[1], ty);
        __syncthreads();
        // restricted to the Airy grid's interior
        for (int e = tid; e < MP_MM; e += MP_BD) {
            const int jc = e / MP_M + 1, ic = e - (jc - 1) * MP_M + 1;
            float acc = 0.0f;
            for (int dj = -MP_S + 1; dj < MP_S; ++dj) {
                int j = jc * MP_S + dj;
                if (j < 0 || j >= MP_N0) continue;
                for (int di = -MP_S + 1; di < MP_S; ++di) {
                    int i = ic * MP_S + di;
                    if (i < 0 || i >= MP_N0) continue;
                    acc += (float)(MP_S - abs(dj)) * (float)(MP_S - abs(di)) * smxx[(j + MP_OY) * MP_NX + i + MP_OX];
                }
            }
            smyy[e] = acc / (float)(MP_S * MP_S * MP_S * MP_S);
        }
        __syncthreads();
        // phi = K^-2 (x - U G (K^-2 x)[ring]): two sine-transform solves and the ring's correction
        dst2(smyy, smxy, sqx, lam_g.data);
        dst2(sqx, smxy, smyy, nullptr);
        for (int r = tid; r < MP_R; r += MP_BD) sz[r] = smyy[ring_g.data[r]];
        for (int e = tid; e < MP_MM; e += MP_BD) sqx[e] = 0.0f;
        __syncthreads();
        for (int r = tid; r < MP_R; r += MP_BD) {
            float acc = 0.0f;
            for (int q = 0; q < MP_R; ++q) acc += cap_g.data[r * MP_R + q] * sz[q];
            sqx[ring_g.data[r]] = acc;
        }
        __syncthreads();
        dst2(sqx, smxy, smxx, lam_g.data);
        dst2(smxx, smxy, sqx, nullptr);
        for (int e = tid; e < MP_MM; e += MP_BD) smyy[e] -= sqx[e];
        __syncthreads();
        // the membrane stress at the Airy nodes from phi, zero on the edge, ghosts mirrored across it
        auto P = [&](int j, int i) -> float {
            return (j <= 0 || j >= MP_NC - 1 || i <= 0 || i >= MP_NC - 1) ? 0.0f : smyy[(j - 1) * MP_M + (i - 1)];
        };
        for (int c = tid; c < MP_NC * MP_NC; c += MP_BD) {
            const int j = c / MP_NC, i = c - j * MP_NC;
            const int jm = abs(j - 1), jp = min(j + 1, 2 * (MP_NC - 1) - (j + 1));
            const int im = abs(i - 1), ip = min(i + 1, 2 * (MP_NC - 1) - (i + 1));
            const float p0 = P(j, i);
            smxx[c] = (P(jp, i) - 2.0f * p0 + P(jm, i)) * inv_hc2;
            smxy[c] = (P(j, ip) - 2.0f * p0 + P(j, im)) * inv_hc2;
            sqx[c] = -(P(jp, ip) - P(jp, im) - P(jm, ip) + P(jm, im)) * 0.25f * inv_hc2;
        }
        __syncthreads();
        // and at the centres of the main square's cells this thread owns
#pragma unroll
        for (int k = 0; k < MP_K; ++k) {
            const int id = tid + k * MP_BD;
            if (id < MP_NN) {
                const int j = id / MP_NX, i = id - j * MP_NX;
                const int im = i - MP_OX, jm = j - MP_OY;
                if (im >= 0 && im < MP_N0 - 1 && jm >= 0 && jm < MP_N0 - 1) {
                    float fi = ((float)im + 0.5f) / (float)MP_S, fj = ((float)jm + 0.5f) / (float)MP_S;
                    int i0 = min((int)fi, MP_NC - 2), j0 = min((int)fj, MP_NC - 2);
                    float tx = fi - (float)i0, ty = fj - (float)j0;
                    const int cb = j0 * MP_NC + i0;
                    auto bil = [&](const float* p) -> float {
                        return (1.0f - ty) * ((1.0f - tx) * p[cb] + tx * p[cb + 1]) + ty * ((1.0f - tx) * p[cb + MP_NC] + tx * p[cb + MP_NC + 1]);
                    };
                    cnxx[k] = bil(smxx); cnyy[k] = bil(smxy); cnxy[k] = bil(sqx);
                }
            }
        }
        __syncthreads();
    }
#endif
    for (int s = 0; s < nsub; ++s) {
        const float* w = sw[cur];
        float* wn = sw[1 - cur];
        // pass A: the bending moments and the membrane's cell loads from w
#pragma unroll
        for (int k = 0; k < MP_K; ++k) {
            const int id = tid + k * MP_BD;
            if (id >= MP_NN) continue;
            const int j = id / MP_NX, i = id - j * MP_NX;
            const unsigned cd = scd[id];
            smxx[id] = 0.0f; smyy[id] = 0.0f; smxy[id] = 0.0f;
#if __MEMBRANE__
            sqx[id] = 0.0f; sqy[id] = 0.0f;
#endif
            if (nob > 0) wn[id] = 0.0f;  // the obstacles' loads gather here until pass B overwrites it
            if (cd == 0) continue;
            float w0 = w[id];
            const bool ix = lft(id, i) && rgt(id, i), jy = dwn(id, j) && upp(id, j);
            const float an = 0.25f * (float)__popc(cd);
            const int mx = mirror_x(id, i), my = mirror_y(id, j);
            float kxx = ix ? (mx > 0 ? 2.0f * (w[id + 1] - w0 - ppx * MP_H) : mx < 0 ? 2.0f * (w[id - 1] - w0 + ppx * MP_H) : (w[id - 1] - 2.0f * w0 + w[id + 1])) * inv : 0.0f;
            float kyy = jy ? (my > 0 ? 2.0f * (w[id + MP_NX] - w0 - ppy * MP_H) : my < 0 ? 2.0f * (w[id - MP_NX] - w0 + ppy * MP_H) : (w[id - MP_NX] - 2.0f * w0 + w[id + MP_NX])) * inv : 0.0f;
            const float fw = ((mx != 0) ? 0.5f : 1.0f) * ((my != 0) ? 0.5f : 1.0f);
            // a free edge's node carries half a cell, and there the free edge's own moment-free condition gives
            // the curvature across it, -nu times the one along it: D (1 - nu^2) / 2 along the edge
            const bool ex = ix && !jy, ey = jy && !ix;
            smxx[id] = fw * an * (ex ? D * (1.0f - nu * nu) * kxx : D * (kxx + (ix && jy ? nu * kyy : 0.0f)));
            smyy[id] = fw * an * (ey ? D * (1.0f - nu * nu) * kyy : D * (kyy + (ix && jy ? nu * kxx : 0.0f)));
            if (cd & C_NE) {
                float w10 = w[id + 1], w01 = w[id + MP_NX], w11 = w[id + MP_NX + 1];
                smxy[id] = 2.0f * D * (1.0f - nu) * inv * (w0 - w10 - w01 + w11);
#if __MEMBRANE__
                // the slope relative to the main square's mean: a rigid tilt carries no membrane force
                const float mean = 1.0f / (float)((MP_N0 - 1) * (MP_N0 - 1));
                float wxc = (w10 + w11 - w0 - w01) * inv2h - stilt[0] * mean;
                float wyc = (w01 + w11 - w0 - w10) * inv2h - stilt[1] * mean;
                sqx[id] = (cnxx[k] * wxc + cnxy[k] * wyc) * hh;
                sqy[id] = (cnyy[k] * wyc + cnxy[k] * wxc) * hh;
#endif
            }
        }
        __syncthreads();
        if (nob > 0) {
            touch(w, wn);
            __syncthreads();
        }
        // pass B: node forces, the hold's reaction, the update and the bed
        const float sg = (float)(cyc * nsub + s);
        const float b0 = b0s + db0 * sg, bx = bxs + dbx * sg, by = bys + dby * sg;
        const float b0n = b0 + db0, bxn = bx + dbx, byn = by + dby;
#pragma unroll
        for (int k = 0; k < MP_K; ++k) {
            const int id = tid + k * MP_BD;
            if (id >= MP_NN) continue;
            const int j = id / MP_NX, i = id - j * MP_NX;
            const unsigned cd = scd[id];
            const float fc = nob > 0 ? wn[id] : 0.0f;  // what the obstacles press on the node
            if (cd == 0) { wn[id] = 0.0f; continue; }
            float x = ((float)i - MP_CX) * MP_H, y = ((float)j - MP_CY) * MP_H;
            float A = 0.25f * (float)__popc(cd) * MP_H * MP_H;
            float w0 = w[id];
            float F = 2.0f * smxx[id] + 2.0f * smyy[id];
            if (i > 0) F -= smxx[id - 1] * pull(mirror_x(id - 1, i - 1), 1);
            if (i < MP_NX - 1) F -= smxx[id + 1] * pull(mirror_x(id + 1, i + 1), -1);
            if (j > 0) F -= smyy[id - MP_NX] * pull(mirror_y(id - MP_NX, j - 1), 1);
            if (j < MP_NY - 1) F -= smyy[id + MP_NX] * pull(mirror_y(id + MP_NX, j + 1), -1);
            if (cd & C_NE) F -= smxy[id];
            if (cd & C_NW) F += smxy[id - 1];
            if (cd & C_SE) F += smxy[id - MP_NX];
            if (cd & C_SW) F -= smxy[id - MP_NX - 1];
            // the mirrored stencils drop the bending forces' torque balance by exactly the clamp's reaction moment
            acTx -= F * y; acTy += F * x;
#if __MEMBRANE__
            if (cd & C_NE) F += sqx[id] + sqy[id];
            if (cd & C_NW) F += sqy[id - 1] - sqx[id - 1];
            if (cd & C_SE) F += sqx[id - MP_NX] - sqy[id - MP_NX];
            if (cd & C_SW) F -= sqx[id - MP_NX - 1] + sqy[id - MP_NX - 1];
#endif
            float g = w0 - (b0 + bx * x + by * y);
            const bool lx = lft(id, i), rx = rgt(id, i), ly = dwn(id, j), uy = upp(id, j);
            float sx = (lx && rx) ? (w[id + 1] - w[id - 1]) * inv2h : (rx ? (w[id + 1] - w0) * invh : (lx ? (w0 - w[id - 1]) * invh : 0.0f));
            float sy = (ly && uy) ? (w[id + MP_NX] - w[id - MP_NX]) * inv2h : (uy ? (w[id + MP_NX] - w0) * invh : (ly ? (w0 - w[id - MP_NX]) * invh : 0.0f));
            // the node's cell, cut to the magnet's rectangle, takes the exact integral for a gap linear across the
            // piece: one box when the node's cells make a rectangle (an edge node's lies on its inward side only:
            // half as wide, its centre a quarter spacing in), else a quarter-cell box for each cell it has
            const float px = mpose.data[wid * 4 + 0] + mpose.data[wid * 4 + 2] * x - mpose.data[wid * 4 + 3] * y;
            const float py = mpose.data[wid * 4 + 1] + mpose.data[wid * 4 + 3] * x + mpose.data[wid * 4 + 2] * y;
            auto piece = [&](float xl, float xr, float yd, float yu) -> float {
                const float lox = fmaxf(px + xl, gpar.data[7]), hix = fminf(px + xr, gpar.data[8]);
                const float loy = fmaxf(py + yd, gpar.data[9]), hiy = fminf(py + yu, gpar.data[10]);
                if (!(hix > lox && hiy > loy)) return 0.0f;
                const float ox = 0.5f * (lox + hix) - px, oy = 0.5f * (loy + hiy) - py, ex = hix - lox, ey = hiy - loy;
                const float e = -fmaxf(g + (sx - bx) * ox + (sy - by) * oy, 0.0f) / ell + lnsinhc((sx - bx) * ex / (2.0f * ell)) + lnsinhc((sy - by) * ey / (2.0f * ell));
                return -ex * ey * peff * expf(fminf(e, 0.0f));
            };
            float fm = 0.0f;
            if (g <= reach) {
                if (__popc(cd) == 4 || (__popc(cd) < 3 && cd != (C_SE | C_NW) && cd != (C_SW | C_NE))) {
                    fm = piece((cd & (C_SW | C_NW)) ? -hh : 0.0f, (cd & (C_SE | C_NE)) ? hh : 0.0f,
                               (cd & (C_SW | C_SE)) ? -hh : 0.0f, (cd & (C_NW | C_NE)) ? hh : 0.0f);
                } else {
                    if (cd & C_SW) fm += piece(-hh, 0.0f, -hh, 0.0f);
                    if (cd & C_SE) fm += piece(0.0f, hh, -hh, 0.0f);
                    if (cd & C_NW) fm += piece(-hh, 0.0f, 0.0f, hh);
                    if (cd & C_NE) fm += piece(0.0f, hh, 0.0f, hh);
                }
            }
            F += fm - A * rt * gn + fc;
            // v is the rate relative to the bed, so the node moves by it plus the bed's own rate in P's frame; the
            // damping acts on the rate in P's frame, so a plate carried up with P is not dragged
            const float ub = (db0 + dbx * x + dby * y) / dt;
            const bool spring = give && hold[k] > 0.5f && hold[k] < 1.5f;
            const float hd = (hold[k] > 0.5f && !spring) ? 1.0f : 0.0f;
            if (hold[k] > 0.5f) {
                const float fs = spring ? ks * (w0 - p0 - ppx * x - ppy * y) + 2.0f * sqrtf(ks * msc * rt * A) * (v[k] + ub) : F;
                acF += fs; acTx += fs * y; acTy -= fs * x;
                if (spring) F -= fs;
            }
            else if (g <= 0.02f * ell) acB += fmaxf(-F, 0.0f);
            acM -= fm;
            // a node a finger's pad presses also takes the pad's damping, implicitly, on its rate relative to the pad's
            // surface there (along the normal, in P's frame), so it does not ring on the pad. A pad's alone: the dashpot
            // holds a node to the shape's own rate, not to its surface rising under the node as an edge slides by, and
            // a still shape's edge drawn under the sheet kicked it up with 19 N where the whole sheet weighs 2.5
            float zc = 0.0f, vo = 0.0f;
            if (fc != 0.0f) {
                const float* o = obs_g.data + (wid * MP_MO + sob[id]) * MP_OS;
                if (o[__AN__] > 0.0f) {
                    zc = cdn;
                    vo = o[11] + o[12] * y - o[13] * x;
                }
            }
            float vn = ((v[k] + ub + dt * F / (msc * rt * A) + zc * dt * vo) / (1.0f + (zeta + zc) * dt) - ub) * (1.0f - hd);
            float wr = w0 + dt * (vn + ub);
            float bn = b0n + bxn * x + byn * y;
            float wnew = hd > 0.5f ? w0 : fmaxf(wr, bn);
            if (hd < 0.5f && wr <= bn) vn = fmaxf(vn, 0.0f);
            v[k] = hd > 0.5f ? 0.0f : vn;
            wn[id] = wnew;
        }
        __syncthreads();
        cur = 1 - cur;
    }
}
if (!live) {  // the shape stands: one pass, all onto the body
    touch(sw[0], nullptr);
    __syncthreads();
}
const float* wf = sw[cur];
auto ordered = [](float f) -> int { const int b = __float_as_int(f); return b >= 0 ? b : b ^ 0x7fffffff; };
const float b0e = bed.data[wid * 3 + 0], bxe = bed.data[wid * 3 + 1], bye = bed.data[wid * 3 + 2];
float att = 0.0f;
#pragma unroll
for (int k = 0; k < MP_K; ++k) {
    const int id = tid + k * MP_BD;
    if (id >= MP_NN) continue;
    const int j = id / MP_NX, i = id - j * MP_NX;
    const unsigned cd = scd[id];
    float x = ((float)i - MP_CX) * MP_H, y = ((float)j - MP_CY) * MP_H;
    w_g.data[base + id] = wf[id];
    v_g.data[base + id] = v[k];
    if (cd == 0) continue;
    atomicMin(&rlo, ordered(wf[id]));
    atomicMax(&rhi, ordered(wf[id]));
    if (!live) continue;
    const float gap = wf[id] - (b0e + bxe * x + bye * y);
    atomicMax((int*)&red[8], __float_as_int(fmaxf(gap, 0.0f)));
    if (hold[k] < 0.5f && gap <= ell) att += 0.25f * (float)__popc(cd) * MP_H * MP_H;
    if (shd[id] && give) atomicAdd(&red[7], (wf[id] - p0 - ppx * x - ppy * y) / snh);
    if (hold[k] < 0.5f) {
        const bool lx = lft(id, i), rx = rgt(id, i), ly = dwn(id, j), uy = upp(id, j);
        const float sx = (lx && rx) ? (wf[id + 1] - wf[id - 1]) * inv2h : (rx ? (wf[id + 1] - wf[id]) * invh : (lx ? (wf[id] - wf[id - 1]) * invh : 0.0f));
        const float sy = (ly && uy) ? (wf[id + MP_NX] - wf[id - MP_NX]) * inv2h : (uy ? (wf[id + MP_NX] - wf[id]) * invh : (ly ? (wf[id] - wf[id - MP_NX]) * invh : 0.0f));
        atomicMax((int*)&red[6], __float_as_int(sqrtf(sx * sx + sy * sy)));
        atomicMin(&rsl[0], ordered(sx)); atomicMax(&rsl[1], ordered(sx));
        atomicMin(&rsl[2], ordered(sy)); atomicMax(&rsl[3], ordered(sy));
    }
}
atomicAdd(&red[0], acF); atomicAdd(&red[1], acTx); atomicAdd(&red[2], acTy);
atomicAdd(&red[3], att); atomicAdd(&red[4], acM); atomicAdd(&red[5], acB);
__syncthreads();
if (tid == 0) {
    const float wgt = 1.0f / nall;
    float* row = out.data + wid * MP_NO;
    row[0] = red[0] * wgt;
    row[1] = red[1] * wgt;
    row[2] = red[2] * wgt;
    row[3] = red[3];
    row[4] = red[4] * wgt;
    row[5] = red[5] * wgt;
    row[6] = red[6];
    row[7] = red[7];
    row[18] = red[8];
    row[11] = __int_as_float(ordered(__int_as_float(rlo)));
    row[12] = __int_as_float(ordered(__int_as_float(rhi)));
    for (int c = 0; c < 4; ++c) row[14 + c] = rsl[0] == 0x7fffffff ? 0.0f : __int_as_float(ordered(__int_as_float(rsl[c])));
    // The body's share is applied once a physics step, so it is capped where its points' stiffness, each over the
    // body's mass along it, summed, reaches 1.5 / dt^2 (that bounds the stiffest way the share moves the body); an
    // obstacle's share at what its own mass takes (its cap, 0 for a fixed one). Past either, it is scaled back.
    const float pw = live ? wgt : 1.0f;
    float KW = 0.0f;
    for (int ob = 0; ob < nob; ++ob) KW += racc[ob * MP_RA + 13] * pw;
    const float aP = KW * pdt * pdt > 1.5f ? 1.5f / (KW * pdt * pdt) : 1.0f;
    float P[6] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float total = 0.0f, most = 0.0f, cx = 0.0f, cy = 0.0f, cw = 0.0f;
    int best = -1;
    for (int ob = 0; ob < nob; ++ob) {
        const float* ra = racc + ob * MP_RA;
        const float kcap = obs_g.data[(wid * MP_MO + ob) * MP_OS + 8];
        const float Kk = ra[12] * pw;
        const float ak = (kcap > 0.0f && Kk > kcap) ? kcap / Kk : 1.0f, ar = fminf(aP, ak);
        float* rr = react.data + (wid * MP_MO + ob) * 6;
        float* pr = press.data + (wid * MP_MO + ob) * 6;
        float f[6];
        for (int c = 0; c < 6; ++c) { f[c] = ra[3 + c] * pw * ar; P[c] += f[c]; }
        rr[0] = -f[0]; rr[1] = -f[1]; rr[2] = -(f[2] + ra[0] * pw * ak);
        rr[3] = -(f[3] + ra[1] * pw * ak); rr[4] = -(f[4] + ra[2] * pw * ak); rr[5] = -f[5];
        // what the sheet's points pressed on it, whole: what a force sensor on its body reads
        pr[0] = -ra[3] * pw; pr[1] = -ra[4] * pw; pr[2] = -(ra[5] + ra[0]) * pw;
        pr[3] = -(ra[6] + ra[1]) * pw; pr[4] = -(ra[7] + ra[2]) * pw; pr[5] = -ra[8] * pw;
        const float mag = sqrtf(rr[0] * rr[0] + rr[1] * rr[1] + rr[2] * rr[2]);
        total += mag;
        if (mag > most) { most = mag; best = ob; }
        cx += ra[9]; cy += ra[10]; cw += ra[11];
    }
    for (int c = 0; c < 6; ++c) push.data[wid * 6 + c] = P[c];
    row[8] = total;
    row[9] = cw > 0.0f ? cx / cw : 0.0f;
    row[10] = cw > 0.0f ? cy / cw : 0.0f;
    row[13] = (float)best;
}
"""


def make_step_kernel(grid: PlateGrid, h: float, block: int, membrane: bool, stride: int):
    """The whole physics step, one block a world: ``grid``'s nodes, ``block`` threads, the Airy grid at ``stride``."""
    n, nx, ny = grid.nodes, grid.nx, grid.ny
    if n > MAX_NODES:
        raise ValueError(f"the step kernel holds at most {MAX_NODES} nodes a side, got {n}")
    nn, m = nx * ny, (n - 1) // stride - 1
    # seven float arrays of nodes, a byte each for the two holds, the cells and the pressing obstacle, the reductions,
    # the Airy grid's transform, its ring and the mean slope, and the obstacles' sums
    smem = 4 * (7 * nn + 16 + 14 * MAX_OBSTACLES + (m * m + 8 * m - 6 if membrane else 0)) + 4 * nn
    if smem > STATIC_SHARED:
        raise ValueError(
            f"the step kernel's {nx} x {ny} nodes need {smem} bytes of shared memory, over {STATIC_SHARED}"
        )
    ci, cj = grid.origin
    snippet = (
        _STEP_SNIPPET.replace("__NX__", str(nx))
        .replace("__NY__", str(ny))
        .replace("__N0__", str(n))
        .replace("__OX__", str(grid.ox))
        .replace("__OY__", str(grid.oy))
        .replace("__CX__", repr(float(ci)))
        .replace("__CY__", repr(float(cj)))
        .replace("__BD__", str(block))
        .replace("__S__", str(stride))
        .replace("__NC__", str((n - 1) // stride + 1))
        .replace("__H__", repr(float(h)))
        .replace("__MO__", str(MAX_OBSTACLES))
        .replace("__OS__", str(OBSTACLE_STRIDE))
        .replace("__AN__", str(OBSTACLE_PAD))
        .replace("__NO__", str(N_OUT))
        .replace("__MEMBRANE__", "1" if membrane else "0")
    )

    @wp.func_native(snippet)
    def step_block(
        w_g: wp.array[float],
        v_g: wp.array[float],
        hold_g: wp.array[float],
        mpose: wp.array[float],
        wpar: wp.array[float],
        bed_prev: wp.array[float],
        bed: wp.array[float],
        pin: wp.array[float],
        gpar: wp.array[float],
        dst_g: wp.array[float],
        lam_g: wp.array[float],
        ring_g: wp.array[int],
        cap_g: wp.array[float],
        code_g: wp.array[int],
        obs_g: wp.array[float],
        nobs: wp.array[int],
        out: wp.array[float],
        react: wp.array[float],
        press: wp.array[float],
        push: wp.array[float],
        wid: int,
        cycles: int,
    ): ...

    # The step is latency bound: its blocks wait on their own syncs, so it runs as fast as a multiprocessor holds
    # blocks. Shared memory caps that at 100 KB (the consumer GPUs' size) over a block's arrays; the registers are
    # capped to match, up to 4 blocks, past which they would spill.
    blocks = max(1, min(4, 100 * 1024 // (smem + 1024)))

    @wp.kernel(module="unique", enable_backward=False, launch_bounds=(block, blocks))
    def step(
        w_g: wp.array[float],
        v_g: wp.array[float],
        hold_g: wp.array[float],
        mpose: wp.array[float],
        wpar: wp.array[float],
        bed_prev: wp.array[float],
        bed: wp.array[float],
        pin: wp.array[float],
        gpar: wp.array[float],
        dst_g: wp.array[float],
        lam_g: wp.array[float],
        ring_g: wp.array[int],
        cap_g: wp.array[float],
        code_g: wp.array[int],
        obs_g: wp.array[float],
        nobs: wp.array[int],
        out: wp.array[float],
        react: wp.array[float],
        press: wp.array[float],
        push: wp.array[float],
        cycles: int,
    ):
        wid = wp.tid()
        step_block(
            w_g, v_g, hold_g, mpose, wpar, bed_prev, bed, pin, gpar, dst_g, lam_g, ring_g, cap_g, code_g, obs_g, nobs, out,
            react, press, push, wid, cycles,
        )  # fmt: skip

    return step


@wp.kernel
def reset_kernel(
    flags: wp.array[int],
    w: wp.array3d[float],
    v: wp.array3d[float],
    hold: wp.array3d[float],
    bed: wp.array2d[float],
    bed_prev: wp.array2d[float],
    pin: wp.array2d[float],
):
    wid, j, i = wp.tid()
    if flags[wid] != 0:
        w[wid, j, i] = 0.0
        v[wid, j, i] = 0.0
        hold[wid, j, i] = 0.0
        if j == 0 and i < 3:
            bed[wid, i] = 0.0
            bed_prev[wid, i] = 0.0
            pin[wid, i] = 0.0


# =============================================================================
# 3. The engine
# =============================================================================


@dataclass
class PlateFE:
    """``nworld`` plates, their state and the launch that steps them.

    Per-world inputs, written by the caller before :meth:`step`: ``hold`` (the patch nodes: 1 held on the pinch, 2
    clamped where they stand), ``bed`` (the bed plane ``(b0, bx, by)`` in the plate's frame at the end of the step;
    the plane at the start is what the last step ended at), ``pin`` (the plane the pinch holds its nodes on, the same
    way; 0 when the plate's frame is its body's), ``wpar`` (pressure, decay, normal gravity, and the
    elements' state: 0 they step, 1 they hold their shape and only touch, 2 off), ``mpose`` (the plate's place on the
    bed) and ``obstacles`` with ``nobs`` (what the sheet may touch this step, :data:`OBSTACLE_STRIDE` floats each in
    the plate's frame, at most :data:`MAX_OBSTACLES`).
    Per-world outputs: ``out``, one row of ``OUT_*`` slots; ``react``, the force and moment about the plate's origin
    each staged obstacle takes, in the plate's frame; ``press``, the same for what the sheet's points pressed on it,
    before the cap a moving obstacle's mass puts on what it takes (what a force sensor on that body reads); and
    ``push``, the obstacles' share that goes onto the body rigidly, the same way.

    ``pinch_stiffness`` [N/m] is the pinch's give along the normal: each held node rides an equal share of a spring
    of it to ``pin``, critically damped on its own mass, and the springs' force is what reaches the body. 0 holds
    the nodes where they are.
    """

    plate: PlateSpec
    magnet: MagnetSpec
    nworld: int
    physics_dt: float = 2.0e-3
    pinch_stiffness: float = 0.0
    substeps: int = 0
    block_dim: int = 128
    device: object = None

    def __post_init__(self) -> None:
        p, n = self.plate, self.plate.nodes
        self.n = n
        self.grid = plate_grid(p)
        self.nx, self.ny = self.grid.nx, self.grid.ny
        self.h = p.spacing
        stride = p.membrane_stride if p.membrane else 1
        if (n - 1) % stride:
            raise ValueError(f"membrane_stride {stride} must divide nodes - 1 = {n - 1}")
        self.nc = (n - 1) // stride + 1
        if p.membrane and self.nc < 5:
            raise ValueError(f"the Airy grid needs at least 5 nodes a side, got {self.nc}")
        self.cycles = p.membrane_cycles if p.membrane else 1
        self.substeps = self.substeps or math.ceil(stable_substeps(p, self.magnet, self.physics_dt) / self.cycles)
        dev, nw = self.device, self.nworld
        z3 = lambda: wp.zeros((nw, self.ny, self.nx), dtype=float, device=dev)  # noqa: E731
        self.w, self.v, self.hold = z3(), z3(), z3()
        self.bed, self.bed_prev = wp.zeros((nw, 3), dtype=float, device=dev), wp.zeros((nw, 3), dtype=float, device=dev)
        self.pin = wp.zeros((nw, 3), dtype=float, device=dev)
        self.wpar = wp.zeros((nw, 4), dtype=float, device=dev)
        self.mpose = wp.array(np.tile([0.0, 0.0, 1.0, 0.0], (nw, 1)).astype(np.float32), dtype=float, device=dev)
        self.out = wp.zeros((nw, N_OUT), dtype=float, device=dev)
        self.obstacles = wp.zeros((nw, MAX_OBSTACLES, OBSTACLE_STRIDE), dtype=float, device=dev)
        self.nobs = wp.zeros(nw, dtype=int, device=dev)
        self.react = wp.zeros((nw, MAX_OBSTACLES, 6), dtype=float, device=dev)
        self.press = wp.zeros((nw, MAX_OBSTACLES, 6), dtype=float, device=dev)
        self.push = wp.zeros((nw, 6), dtype=float, device=dev)
        self.gpar = wp.zeros(24, dtype=float, device=dev)
        self.flags = wp.zeros(nw, dtype=int, device=dev)
        self.write_parameters()
        S, lam, ring, cap = (
            airy_factors(self.nc, self.h * stride)
            if p.membrane
            else (np.zeros(1, np.float32), np.zeros(1, np.float32), np.zeros(1, np.int32), np.zeros(1, np.float32))
        )
        self.airy = [
            wp.array(S.ravel(), dtype=float, device=dev),
            wp.array(lam.ravel(), dtype=float, device=dev),
            wp.array(ring, dtype=int, device=dev),
            wp.array(cap.ravel(), dtype=float, device=dev),
        ]
        self.code = wp.array(self.grid.code.ravel().astype(np.int32), dtype=int, device=dev)
        state = (self.w, self.v, self.hold, self.mpose, self.wpar, self.bed_prev, self.bed, self.pin, self.gpar)
        self._inputs = [
            *(a.flatten() for a in state),
            *self.airy,
            self.code,
            self.obstacles.flatten(),
            self.nobs,
            self.out.flatten(),
            self.react.flatten(),
            self.press.flatten(),
            self.push.flatten(),
            self.cycles,
        ]
        self._step = make_step_kernel(self.grid, self.h, self.block_dim, p.membrane, stride)

    def write_parameters(self) -> None:
        """Push the specs' live fields into the arrays the kernels re-read each launch."""
        p, m = self.plate, self.magnet
        rects = p.rectangles
        box = (
            min(r[0] for r in rects) - 1e-6, max(r[1] for r in rects) + 1e-6,
            min(r[2] for r in rects) - 1e-6, max(r[3] for r in rects) + 1e-6,
        )  # fmt: skip
        x0, x1, y0, y1 = m.rect or box
        g = np.zeros(24, np.float32)
        g[:13] = [
            p.bending_stiffness,
            p.poisson_ratio,
            p.density * p.thickness,
            p.damping,
            p.mass_scale,
            p.youngs_modulus * p.thickness,
            m.reach,
            x0,
            x1,
            y0,
            y1,
            self.physics_dt / (self.substeps * self.cycles),
            self.substeps,
        ]
        g[13] = self.pinch_stiffness
        # the contact: CONTACT_SHARE of the bending's stiffest mode per unit area, half the sheet's thickness, a pressed
        # node's critical damping at that stiffness (a pad's), and the body's caps over the physics step
        m_area = p.mass_scale * p.density * p.thickness
        kap = CONTACT_SHARE * 64.0 * p.bending_stiffness / p.spacing**4
        mass, inertia = self.body_mass_properties()
        g[14:22] = [
            kap,
            0.5 * p.contact_thickness,
            2.0 * math.sqrt(kap / m_area),
            1.0 / mass,
            *(1.0 / inertia),
            self.physics_dt,
        ]
        wp.copy(self.gpar, wp.array(g, dtype=float, device=self.device))
        wpar = self.wpar.numpy()
        wpar[:, 0] = m.effective_pressure
        wpar[:, 1] = m.decay
        wpar[:, 2] = np.where(wpar[:, 2] == 0.0, 9.81, wpar[:, 2])
        wp.copy(self.wpar, wp.array(wpar, dtype=float, device=self.device))

    def body_mass_properties(self) -> tuple[float, np.ndarray]:
        """The sheet's mass [kg] and its moments of inertia about its axes through its origin [kg m^2], from its
        cells."""
        g, p = self.grid, self.plate
        X, Y = g.node_coordinates()
        m = g.area * p.density * p.thickness
        ixx, iyy = float((m * Y**2).sum()), float((m * X**2).sum())
        return float(m.sum()), np.array([ixx, iyy, ixx + iyy])

    def reset(self, worlds: np.ndarray | None = None, rng: np.random.Generator | None = None) -> None:
        """Flatten the plate, clear the patch and bed and redraw the magnet in the flagged worlds (all when ``None``)."""
        f = np.ones(self.nworld, np.int32) if worlds is None else np.asarray(worlds, np.int32)
        wp.copy(self.flags, wp.array(f, dtype=int, device=self.device))
        wp.launch(
            reset_kernel,
            dim=(self.nworld, self.ny, self.nx),
            inputs=[self.flags, self.w, self.v, self.hold, self.bed, self.bed_prev, self.pin],
            device=self.device,
        )
        self.draw_magnet(f.astype(bool), rng)

    def draw_magnet(self, worlds: np.ndarray, rng: np.random.Generator | None = None) -> None:
        """Draw the magnet's per-world pressure and decay from the spec's ranges in the flagged worlds."""
        m = self.magnet
        rng = rng or np.random.default_rng()
        draw = lambda r: rng.uniform(r[0], r[1], self.nworld)  # noqa: E731
        decay = m.decay * draw(m.decay_range)
        coating = m.coating_gap * draw(m.coating_range)
        pressure = m.pressure * draw(m.pressure_range) * m.temperature_factor * draw(m.temperature_range)
        wpar = self.wpar.numpy()
        wpar[worlds, 0] = (pressure * np.exp(-coating / decay))[worlds]
        wpar[worlds, 1] = decay[worlds]
        wp.copy(self.wpar, wp.array(wpar, dtype=float, device=self.device))

    def step(self) -> None:
        """One physics step of every world that is not idle, in one launch; ``bed`` is where the bed plane ends it.

        The stress is frozen over a cycle, so a cycle must be shorter than the membrane's own stiffness allows
        (see :attr:`PlateSpec.membrane_cycles`).
        """
        wp.launch_tiled(
            self._step, dim=[self.nworld], inputs=self._inputs, block_dim=self.block_dim, device=self.device
        )
        wp.copy(self.bed_prev, self.bed)
