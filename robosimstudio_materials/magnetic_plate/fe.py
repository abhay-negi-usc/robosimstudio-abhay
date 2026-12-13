# SPDX-License-Identifier: Apache-2.0
"""The plate's finite elements: Kirchhoff bending, a Foppl-von Karman membrane and the magnet, on Warp.

The plate is a node grid. ``w`` is the deflection along the plate's own normal, in the frame of the
proxy body the plate rides on, and ``v`` its rate relative to the bed, which does not move: a node keeps its
momentum when the body lifts or turns, so a node lying on the bed stays there (a rate taken in the body's
frame would be thrown off the bed when the body stops turning), and the free part feels the body's normal and
tilting acceleration through the FE's scaled inertia. Every world has its own ``w``, ``v``, patch, bed plane and
magnet constants.

A physics step is one launch, one CUDA block a world, that holds ``w`` and ``v`` in shared memory and runs
``membrane_cycles`` cycles of: the Airy stress function ``phi`` from minus E t times the Gaussian curvature of ``w``,
the membrane stress ``N`` from ``phi``, then a ``substeps`` share of the step with ``N`` frozen. A world whose plate
is idle returns at once, so the cost follows the gripped worlds.

The Airy problem is the clamped biharmonic, which is the square of the Dirichlet Laplacian (diagonal in a sine
transform) plus a diagonal on the ring of nodes next to the edge: two sine-transform solves and a small dense
correction on that ring (:func:`airy_factors`), all in the block.

The stress is re-solved every cycle because an explicit step with a stale ``phi`` is unstable once the
plate is curved: a solve every 1 ms at 30x mass blows up, every 0.25 ms holds to a 10 kPa magnet.

Bending is the Hessian-form finite difference of the Kirchhoff energy
``D/2 (kxx^2 + kyy^2 + 2 nu kxx kyy) + D (1 - nu) kxy^2``; the membrane is the energy
``1/2 N : grad w grad w`` at the cell centres with ``N`` frozen for the step. The edges are free and
traction free (``phi = dphi/dn = 0``). The magnet is the exact integral of ``P exp(-gap / l)`` over a
node's cell for a gap that is linear across the cell, so the force is smooth in the cell's slope. An edge node's
cell lies on its inward side only: a centred one let the far edge's row hold down a plate pivoting on it past
75 mm of lift.
The bed is a plane in the plate's frame that the nodes cannot go below (a projection), the patch a
set of nodes held at ``w = 0``; the held nodes at its rim also have zero slope, by mirroring the free
neighbour's height across them, and the moment that clamp reacts is added to the torque the plate
puts on its body. The FE's own inertia is scaled by ``mass_scale``; weight is not.
"""

from __future__ import annotations

import functools
import math
from dataclasses import dataclass

import numpy as np
import warp as wp

from robosimstudio_materials.magnetic_plate.spec import MagnetSpec, PlateSpec

__all__ = [
    "OUT_ATTACHED",
    "OUT_BED_LOAD",
    "OUT_FZ",
    "OUT_PULL",
    "OUT_SLOPE",
    "OUT_TAU_X",
    "OUT_TAU_Y",
    "PlateFE",
    "airy_factors",
    "airy_solve",
    "node_coordinates",
    "patch_mask",
    "pressure_integral",
    "stable_substeps",
]

OUT_FZ, OUT_TAU_X, OUT_TAU_Y, OUT_ATTACHED, OUT_PULL, OUT_BED_LOAD, OUT_SLOPE = range(7)
"""Slots of the per-world output row: the force the plate puts on its body along the body's normal [N], the
torques about the plate centre [N m], the attached area [m^2], the magnet's total pull [N], the bed's normal
load on the attached nodes [N] and the largest slope of the plate in its body's frame at the end of the step."""
N_OUT = 8


# =============================================================================
# 1. Pure numpy pieces, tested without a GPU
# =============================================================================


def node_coordinates(nodes: int, side: float) -> tuple[np.ndarray, np.ndarray, float]:
    """``X[j, i], Y[j, i]`` of the node grid, centred on the plate, and the spacing."""
    h = side / (nodes - 1)
    c = (np.arange(nodes) - 0.5 * (nodes - 1)) * h
    X, Y = np.meshgrid(c, c, indexing="xy")
    return X, Y, h


def patch_mask(
    nodes: int, side: float, centre: tuple[float, float], size: tuple[float, float], yaw: float = 0.0
) -> np.ndarray:
    """The nodes a rigid patch holds: 1 inside, 0 outside, shape ``(nodes, nodes)`` as ``[j, i]``.

    The patch snaps to the grid: ``k = round(size / h)`` elements a side, so ``k + 1`` nodes along an
    axis, the patch centre moved to the nearest node (even ``k``) or mid-element (odd ``k``). A turned
    patch (``yaw`` about its centre) holds the nodes inside the turned rectangle, ``k`` or ``k + 1`` along
    an axis as they fall.
    """
    X, Y, h = node_coordinates(nodes, side)
    k = [max(1, round(size[0] / h)), max(1, round(size[1] / h))]
    if yaw == 0.0:
        m = np.zeros((nodes, nodes), np.float32)
        i0 = int(np.floor((centre[0] + 0.5 * side) / h - 0.5 * k[0] + 0.5))
        j0 = int(np.floor((centre[1] + 0.5 * side) / h - 0.5 * k[1] + 0.5))
        m[max(j0, 0) : max(j0 + k[1] + 1, 0), max(i0, 0) : max(i0 + k[0] + 1, 0)] = 1.0
        return m
    c, s = math.cos(yaw), math.sin(yaw)
    u = (X - centre[0]) * c + (Y - centre[1]) * s
    v = -(X - centre[0]) * s + (Y - centre[1]) * c
    return ((np.abs(u) <= k[0] * h * 0.5 + 0.4995 * h) & (np.abs(v) <= k[1] * h * 0.5 + 0.4995 * h)).astype(np.float32)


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


def pressure_integral(gap: float, slope_x: float, slope_y: float, h: float, pressure: float, decay: float) -> float:
    """The magnet's force on one node's ``h`` x ``h`` cell [N] for a gap linear across the cell.

    The exact integral of ``pressure * exp(-gap / decay)`` over the cell is ``pressure h^2 exp(-gap0 /
    decay) sinhc(slope_x h / 2 decay) sinhc(slope_y h / 2 decay)``; where the gap would go negative
    the pressure caps at ``pressure``.
    """

    def ln_sinhc(x: float) -> float:
        ax = abs(x)
        if ax < 1.0e-3:
            return ax * ax / 6.0
        if ax > 20.0:
            return ax - math.log(2.0 * ax)
        return math.log(math.sinh(ax) / ax)

    e = -max(gap, 0.0) / decay + ln_sinhc(slope_x * h / (2.0 * decay)) + ln_sinhc(slope_y * h / (2.0 * decay))
    return pressure * h * h * math.exp(min(e, 0.0))


def stable_substeps(plate: PlateSpec, magnet: MagnetSpec, physics_dt: float, cfl: float = 0.9) -> int:
    """Substeps per physics step for which the explicit update is stable with margin ``cfl``.

    The fastest bending mode has ``omega^2 = 64 D / (h^4 m)`` and the magnet adds ``P / (l m)`` with
    ``m`` the scaled areal mass; the update is stable for ``omega dt < 2``.
    """
    m = plate.mass_scale * plate.density * plate.thickness
    w2 = 64.0 * plate.bending_stiffness / (plate.spacing**4 * m) + magnet.pressure * 1.5 * magnet.pressure_range[1] / (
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
"""The most nodes a side the step kernel's static shared memory holds (seven arrays of ``nodes^2`` floats and the
sine transform), under the 48 KB a block may declare."""

_STEP_SNIPPET = r"""
#define MP_N __N__
#define MP_NN (__N__ * __N__)
#define MP_BD __BD__
#define MP_K ((MP_NN + MP_BD - 1) / MP_BD)
#define MP_S __S__
#define MP_NC __NC__
#define MP_M (MP_NC - 2)
#define MP_MM (MP_M * MP_M)
#define MP_R (4 * MP_M - 4)
#define MP_H __H__f
const int tid = threadIdx.x;
const int base = wid * MP_NN;
const float D = gpar.data[0], nu = gpar.data[1], rt = gpar.data[2], zeta = gpar.data[3], msc = gpar.data[4];
const float Et = gpar.data[5], reach = gpar.data[6], dt = gpar.data[11];
const int nsub = (int)gpar.data[12];
const float peff = wpar.data[wid * 4 + 0], ell = wpar.data[wid * 4 + 1], gn = wpar.data[wid * 4 + 2];
if (wpar.data[wid * 4 + 3] > 0.5f) {  // this world's plate is idle: nothing to step, nothing to report
    if (tid < 8) out.data[wid * 8 + tid] = 0.0f;
    return;
}
const float inv = 1.0f / (MP_H * MP_H), invh = 1.0f / MP_H, inv2h = 0.5f / MP_H, hh = 0.5f * MP_H;
const float inv_hc2 = 1.0f / (MP_H * MP_S * MP_H * MP_S);
const float halfn = 0.5f * (float)(MP_N - 1);
auto lnsinhc = [](float x) -> float {
    float a = fabsf(x);
    if (a < 1.0e-3f) return a * a / 6.0f;
    if (a > 20.0f) return a - logf(2.0f * a);
    return logf(sinhf(a) / a);
};
auto area_of = [&](int i, int j) -> float {
    return MP_H * MP_H * ((i == 0 || i == MP_N - 1) ? 0.5f : 1.0f) * ((j == 0 || j == MP_N - 1) ? 0.5f : 1.0f);
};
__shared__ float sw[2][MP_NN];
__shared__ float smxx[MP_NN], smyy[MP_NN], smxy[MP_NN], sqx[MP_NN], sqy[MP_NN];
__shared__ float red[8];
__shared__ unsigned char shd[MP_NN];
#if __MEMBRANE__
__shared__ float sS[MP_MM];
__shared__ float sz[MP_R], ss[MP_R];
#endif
// a held node with a free neighbour on one side and a held one on the other is where the plate leaves the clamp:
// its slope is zero, so the held neighbour's height is replaced by the free one's. +1 mirrors the high side
// onto the low side, -1 the other way, 0 leaves the stencil alone.
auto mirror_x = [&](int id, int i) -> int {
    if (!shd[id] || i == 0 || i == MP_N - 1) return 0;
    if (shd[id - 1] && !shd[id + 1]) return 1;
    if (shd[id + 1] && !shd[id - 1]) return -1;
    return 0;
};
auto mirror_y = [&](int id, int j) -> int {
    if (!shd[id] || j == 0 || j == MP_N - 1) return 0;
    if (shd[id - MP_N] && !shd[id + MP_N]) return 1;
    if (shd[id + MP_N] && !shd[id - MP_N]) return -1;
    return 0;
};
// how much of a neighbour's curvature moment reaches this node: 1 as a stencil end, 2 when the neighbour mirrors
// this node onto its other side, 0 when this node is the held one that was mirrored away
auto pull = [](int mirror, int side) -> float { return mirror == 0 ? 1.0f : (mirror == side ? 2.0f : 0.0f); };
float v[MP_K], hold[MP_K], mg[MP_K], cnxx[MP_K], cnyy[MP_K], cnxy[MP_K];
#pragma unroll
for (int k = 0; k < MP_K; ++k) {
    const int id = tid + k * MP_BD;
    v[k] = 0.0f; hold[k] = 1.0f; mg[k] = 0.0f; cnxx[k] = 0.0f; cnyy[k] = 0.0f; cnxy[k] = 0.0f;
    if (id < MP_NN) {
        int j = id / MP_N, i = id - j * MP_N;
        v[k] = v_g.data[base + id];
        hold[k] = hold_g.data[base + id];
        float x = ((float)i - halfn) * MP_H, y = ((float)j - halfn) * MP_H;
        float bx = mpose.data[wid * 4 + 0] + mpose.data[wid * 4 + 2] * x - mpose.data[wid * 4 + 3] * y;
        float by = mpose.data[wid * 4 + 1] + mpose.data[wid * 4 + 3] * x + mpose.data[wid * 4 + 2] * y;
        mg[k] = (bx >= gpar.data[7] && bx <= gpar.data[8] && by >= gpar.data[9] && by <= gpar.data[10]) ? 1.0f : 0.0f;
        sw[0][id] = w_g.data[base + id];
        shd[id] = hold[k] > 0.5f ? 1 : 0;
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
if (tid < 8) red[tid] = 0.0f;
__syncthreads();
float acF = 0.0f, acTx = 0.0f, acTy = 0.0f, acM = 0.0f, acB = 0.0f;
const float nall = (float)(nsub * cycles);
const float b0s = bed_prev.data[wid * 3 + 0], bxs = bed_prev.data[wid * 3 + 1], bys = bed_prev.data[wid * 3 + 2];
const float db0 = (bed.data[wid * 3 + 0] - b0s) / nall, dbx = (bed.data[wid * 3 + 1] - bxs) / nall;
const float dby = (bed.data[wid * 3 + 2] - bys) / nall;
int cur = 0;
for (int cyc = 0; cyc < cycles; ++cyc) {
#if __MEMBRANE__
    {
        // the stress is frozen over the cycle, so it is solved for w at the cycle's middle, w + v tau / 2:
        // solved for its start, it lags the plate by half a cycle, and the lag feeds a bent plate's own motion
        const float half = 0.5f * (float)nsub * dt;
#pragma unroll
        for (int k = 0; k < MP_K; ++k) {
            const int id = tid + k * MP_BD;
            if (id < MP_NN) {
                const int j = id / MP_N, i = id - j * MP_N;
                const float x = ((float)i - halfn) * MP_H, y = ((float)j - halfn) * MP_H;
                sqy[id] = sw[cur][id] + half * (v[k] + (db0 + dbx * x + dby * y) / dt);
            }
        }
        __syncthreads();
        const float* wf = sqy;
        // the compatibility source -E t (w_xx w_yy - w_xy^2) at the nodes
        for (int id = tid; id < MP_NN; id += MP_BD) {
            int j = id / MP_N, i = id - j * MP_N;
            float r = 0.0f;
            if (i > 0 && i < MP_N - 1 && j > 0 && j < MP_N - 1) {
                float kxx = (wf[id - 1] - 2.0f * wf[id] + wf[id + 1]) * inv, kyy = (wf[id - MP_N] - 2.0f * wf[id] + wf[id + MP_N]) * inv;
                float kxy = (wf[id + MP_N + 1] - wf[id + MP_N - 1] - wf[id - MP_N + 1] + wf[id - MP_N - 1]) * 0.25f * inv;
                r = Et * (kxy * kxy - kxx * kyy);
            }
            smxx[id] = r;
        }
        __syncthreads();
        // restricted to the Airy grid's interior
        for (int e = tid; e < MP_MM; e += MP_BD) {
            const int jc = e / MP_M + 1, ic = e - (jc - 1) * MP_M + 1;
            float acc = 0.0f;
            for (int dj = -MP_S + 1; dj < MP_S; ++dj) {
                int j = jc * MP_S + dj;
                if (j < 0 || j >= MP_N) continue;
                for (int di = -MP_S + 1; di < MP_S; ++di) {
                    int i = ic * MP_S + di;
                    if (i < 0 || i >= MP_N) continue;
                    acc += (float)(MP_S - abs(dj)) * (float)(MP_S - abs(di)) * smxx[j * MP_N + i];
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
        // and at the centres of the cells this thread owns
#pragma unroll
        for (int k = 0; k < MP_K; ++k) {
            const int id = tid + k * MP_BD;
            if (id < MP_NN) {
                int j = id / MP_N, i = id - j * MP_N;
                if (i < MP_N - 1 && j < MP_N - 1) {
                    float fi = ((float)i + 0.5f) / (float)MP_S, fj = ((float)j + 0.5f) / (float)MP_S;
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
            int j = id / MP_N, i = id - j * MP_N;
            float w0 = w[id];
            bool ix = i > 0 && i < MP_N - 1, jy = j > 0 && j < MP_N - 1;
            const int mx = mirror_x(id, i), my = mirror_y(id, j);
            float kxx = ix ? (mx > 0 ? 2.0f * (w[id + 1] - w0) : mx < 0 ? 2.0f * (w[id - 1] - w0) : (w[id - 1] - 2.0f * w0 + w[id + 1])) * inv : 0.0f;
            float kyy = jy ? (my > 0 ? 2.0f * (w[id + MP_N] - w0) : my < 0 ? 2.0f * (w[id - MP_N] - w0) : (w[id - MP_N] - 2.0f * w0 + w[id + MP_N])) * inv : 0.0f;
            const float fw = ((mx != 0) ? 0.5f : 1.0f) * ((my != 0) ? 0.5f : 1.0f);
            // a free edge's node carries half a cell, and there the free edge's own moment-free condition gives
            // the curvature across it, -nu times the one along it: D (1 - nu^2) / 2 along the edge
            const bool ex = ix && !jy, ey = jy && !ix;
            smxx[id] = fw * (ex ? 0.5f * D * (1.0f - nu * nu) * kxx : D * (kxx + (ix && jy ? nu * kyy : 0.0f)));
            smyy[id] = fw * (ey ? 0.5f * D * (1.0f - nu * nu) * kyy : D * (kyy + (ix && jy ? nu * kxx : 0.0f)));
            if (i < MP_N - 1 && j < MP_N - 1) {
                float w10 = w[id + 1], w01 = w[id + MP_N], w11 = w[id + MP_N + 1];
                smxy[id] = 2.0f * D * (1.0f - nu) * inv * (w0 - w10 - w01 + w11);
#if __MEMBRANE__
                float wxc = (w10 + w11 - w0 - w01) * inv2h, wyc = (w01 + w11 - w0 - w10) * inv2h;
                sqx[id] = (cnxx[k] * wxc + cnxy[k] * wyc) * hh;
                sqy[id] = (cnyy[k] * wyc + cnxy[k] * wxc) * hh;
#endif
            }
        }
        __syncthreads();
        // pass B: node forces, the hold's reaction, the update and the bed
        const float sg = (float)(cyc * nsub + s);
        const float b0 = b0s + db0 * sg, bx = bxs + dbx * sg, by = bys + dby * sg;
        const float b0n = b0 + db0, bxn = bx + dbx, byn = by + dby;
#pragma unroll
        for (int k = 0; k < MP_K; ++k) {
            const int id = tid + k * MP_BD;
            if (id >= MP_NN) continue;
            int j = id / MP_N, i = id - j * MP_N;
            float x = ((float)i - halfn) * MP_H, y = ((float)j - halfn) * MP_H;
            float A = area_of(i, j);
            float w0 = w[id];
            float F = 2.0f * smxx[id] + 2.0f * smyy[id];
            if (i > 0) F -= smxx[id - 1] * pull(mirror_x(id - 1, i - 1), 1);
            if (i < MP_N - 1) F -= smxx[id + 1] * pull(mirror_x(id + 1, i + 1), -1);
            if (j > 0) F -= smyy[id - MP_N] * pull(mirror_y(id - MP_N, j - 1), 1);
            if (j < MP_N - 1) F -= smyy[id + MP_N] * pull(mirror_y(id + MP_N, j + 1), -1);
            if (i < MP_N - 1 && j < MP_N - 1) F -= smxy[id];
            if (i > 0 && j < MP_N - 1) F += smxy[id - 1];
            if (i < MP_N - 1 && j > 0) F += smxy[id - MP_N];
            if (i > 0 && j > 0) F -= smxy[id - MP_N - 1];
            // the mirrored stencils drop the bending forces' torque balance by exactly the clamp's reaction moment
            acTx -= F * y; acTy += F * x;
#if __MEMBRANE__
            if (i < MP_N - 1 && j < MP_N - 1) F += sqx[id] + sqy[id];
            if (i > 0 && j < MP_N - 1) F += sqy[id - 1] - sqx[id - 1];
            if (i < MP_N - 1 && j > 0) F += sqx[id - MP_N] - sqy[id - MP_N];
            if (i > 0 && j > 0) F -= sqx[id - MP_N - 1] + sqy[id - MP_N - 1];
#endif
            float g = w0 - (b0 + bx * x + by * y);
            float sx = (i > 0 && i < MP_N - 1) ? (w[id + 1] - w[id - 1]) * inv2h : (i == 0 ? (w[id + 1] - w0) * invh : (w0 - w[id - 1]) * invh);
            float sy = (j > 0 && j < MP_N - 1) ? (w[id + MP_N] - w[id - MP_N]) * inv2h : (j == 0 ? (w[id + MP_N] - w0) * invh : (w0 - w[id - MP_N]) * invh);
            // an edge node's cell lies on its inward side only: half as wide, its centre a quarter spacing in
            const float ox = i == 0 ? 0.25f * MP_H : (i == MP_N - 1 ? -0.25f * MP_H : 0.0f);
            const float oy = j == 0 ? 0.25f * MP_H : (j == MP_N - 1 ? -0.25f * MP_H : 0.0f);
            const float ex = (ox != 0.0f ? 0.5f : 1.0f) * MP_H, ey = (oy != 0.0f ? 0.5f : 1.0f) * MP_H;
            float e = -fmaxf(g + (sx - bx) * ox + (sy - by) * oy, 0.0f) / ell + lnsinhc((sx - bx) * ex / (2.0f * ell)) + lnsinhc((sy - by) * ey / (2.0f * ell));
            float fm = (g > reach) ? 0.0f : -A * mg[k] * peff * expf(fminf(e, 0.0f));
            F += fm - A * rt * gn;
            float hd = hold[k];
            if (hd > 0.5f) { acF += F; acTx += F * y; acTy -= F * x; }
            else if (g <= 0.02f * ell) acB += fmaxf(-F, 0.0f);
            acM -= fm;
            // v is the rate relative to the bed, so the node moves by it plus the bed's own rate in P's frame; the
            // damping acts on the rate in P's frame, so a plate carried up with P is not dragged
            const float ub = (db0 + dbx * x + dby * y) / dt;
            float vn = ((v[k] + ub + dt * F / (msc * rt * A)) / (1.0f + zeta * dt) - ub) * (1.0f - hd);
            float wr = w0 + dt * (vn + ub);
            float bn = b0n + bxn * x + byn * y;
            float wnew = hd > 0.5f ? 0.0f : fmaxf(wr, bn);
            if (hd < 0.5f && wr <= bn) vn = fmaxf(vn, 0.0f);
            v[k] = hd > 0.5f ? 0.0f : vn;
            wn[id] = wnew;
        }
        __syncthreads();
        cur = 1 - cur;
    }
}
const float* wf = sw[cur];
const float b0e = bed.data[wid * 3 + 0], bxe = bed.data[wid * 3 + 1], bye = bed.data[wid * 3 + 2];
float att = 0.0f;
#pragma unroll
for (int k = 0; k < MP_K; ++k) {
    const int id = tid + k * MP_BD;
    if (id >= MP_NN) continue;
    int j = id / MP_N, i = id - j * MP_N;
    float x = ((float)i - halfn) * MP_H, y = ((float)j - halfn) * MP_H;
    w_g.data[base + id] = wf[id];
    v_g.data[base + id] = v[k];
    if (hold[k] < 0.5f && wf[id] - (b0e + bxe * x + bye * y) <= ell) att += area_of(i, j);
    if (hold[k] < 0.5f) {
        const float sx = (i > 0 && i < MP_N - 1) ? (wf[id + 1] - wf[id - 1]) * inv2h : (i == 0 ? (wf[id + 1] - wf[id]) * invh : (wf[id] - wf[id - 1]) * invh);
        const float sy = (j > 0 && j < MP_N - 1) ? (wf[id + MP_N] - wf[id - MP_N]) * inv2h : (j == 0 ? (wf[id + MP_N] - wf[id]) * invh : (wf[id] - wf[id - MP_N]) * invh);
        atomicMax((int*)&red[6], __float_as_int(sqrtf(sx * sx + sy * sy)));
    }
}
atomicAdd(&red[0], acF); atomicAdd(&red[1], acTx); atomicAdd(&red[2], acTy);
atomicAdd(&red[3], att); atomicAdd(&red[4], acM); atomicAdd(&red[5], acB);
__syncthreads();
if (tid == 0) {
    const float wgt = 1.0f / nall;
    out.data[wid * 8 + 0] = red[0] * wgt;
    out.data[wid * 8 + 1] = red[1] * wgt;
    out.data[wid * 8 + 2] = red[2] * wgt;
    out.data[wid * 8 + 3] = red[3];
    out.data[wid * 8 + 4] = red[4] * wgt;
    out.data[wid * 8 + 5] = red[5] * wgt;
    out.data[wid * 8 + 6] = red[6];
}
"""


def make_step_kernel(n: int, h: float, block: int, membrane: bool, stride: int):
    """The whole physics step, one block a world: ``n`` nodes a side, ``block`` threads, the Airy grid at ``stride``."""
    if n > MAX_NODES:
        raise ValueError(f"the step kernel holds at most {MAX_NODES} nodes a side, got {n}")
    snippet = (
        _STEP_SNIPPET.replace("__N__", str(n))
        .replace("__BD__", str(block))
        .replace("__S__", str(stride))
        .replace("__NC__", str((n - 1) // stride + 1))
        .replace("__H__", repr(float(h)))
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
        gpar: wp.array[float],
        dst_g: wp.array[float],
        lam_g: wp.array[float],
        ring_g: wp.array[int],
        cap_g: wp.array[float],
        out: wp.array[float],
        wid: int,
        cycles: int,
    ): ...

    # The step is latency bound: its blocks wait on their own syncs, so it runs as fast as a multiprocessor holds
    # blocks. Shared memory caps that at 100 KB (the consumer GPUs' size) over a block's arrays; the registers are
    # capped to match, up to 4 blocks, past which they would spill.
    nn, m = n * n, (n - 1) // stride - 1
    smem = 4 * (7 * nn + 8 + (m * m + 8 * m - 8 if membrane else 0)) + nn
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
        gpar: wp.array[float],
        dst_g: wp.array[float],
        lam_g: wp.array[float],
        ring_g: wp.array[int],
        cap_g: wp.array[float],
        out: wp.array[float],
        cycles: int,
    ):
        wid = wp.tid()
        step_block(w_g, v_g, hold_g, mpose, wpar, bed_prev, bed, gpar, dst_g, lam_g, ring_g, cap_g, out, wid, cycles)

    return step


@wp.kernel
def reset_kernel(
    flags: wp.array[int],
    w: wp.array3d[float],
    v: wp.array3d[float],
    hold: wp.array3d[float],
    bed: wp.array2d[float],
    bed_prev: wp.array2d[float],
):
    wid, j, i = wp.tid()
    if flags[wid] != 0:
        w[wid, j, i] = 0.0
        v[wid, j, i] = 0.0
        hold[wid, j, i] = 0.0
        if j == 0 and i < 3:
            bed[wid, i] = 0.0
            bed_prev[wid, i] = 0.0


# =============================================================================
# 3. The engine
# =============================================================================


@dataclass
class PlateFE:
    """``nworld`` plates, their state and the launch that steps them.

    Per-world inputs, written by the caller before :meth:`step`: ``hold`` (the patch nodes), ``bed`` (the bed
    plane ``(b0, bx, by)`` in the plate's frame at the end of the step; the plane at the start is what the last
    step ended at), ``wpar`` (pressure, decay, normal gravity, and 1 for a world whose plate is idle, which the step skips)
    and ``mpose`` (the plate's place on the bed).
    Per-world outputs: ``out``, one row of ``OUT_*`` slots.
    """

    plate: PlateSpec
    magnet: MagnetSpec
    nworld: int
    physics_dt: float = 2.0e-3
    substeps: int = 0
    block_dim: int = 128
    device: object = None

    def __post_init__(self) -> None:
        p, n = self.plate, self.plate.nodes
        self.n = n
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
        z3 = lambda m: wp.zeros((nw, m, m), dtype=float, device=dev)  # noqa: E731
        self.w, self.v, self.hold = z3(n), z3(n), z3(n)
        self.bed, self.bed_prev = wp.zeros((nw, 3), dtype=float, device=dev), wp.zeros((nw, 3), dtype=float, device=dev)
        self.wpar = wp.zeros((nw, 4), dtype=float, device=dev)
        self.mpose = wp.array(np.tile([0.0, 0.0, 1.0, 0.0], (nw, 1)).astype(np.float32), dtype=float, device=dev)
        self.out = wp.zeros((nw, N_OUT), dtype=float, device=dev)
        self.gpar = wp.zeros(16, dtype=float, device=dev)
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
        self._inputs = [
            *(
                a.flatten()
                for a in (self.w, self.v, self.hold, self.mpose, self.wpar, self.bed_prev, self.bed, self.gpar)
            ),
            *self.airy,
            self.out.flatten(),
            self.cycles,
        ]
        self._step = make_step_kernel(n, self.h, self.block_dim, p.membrane, stride)

    def write_parameters(self) -> None:
        """Push the specs' live fields into the arrays the kernels re-read each launch."""
        p, m = self.plate, self.magnet
        x0, x1, y0, y1 = m.rect or ((-0.5 * p.side - 1e-6, 0.5 * p.side + 1e-6) * 2)
        g = np.zeros(16, np.float32)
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
        wp.copy(self.gpar, wp.array(g, dtype=float, device=self.device))
        wpar = self.wpar.numpy()
        wpar[:, 0] = m.effective_pressure
        wpar[:, 1] = m.decay
        wpar[:, 2] = np.where(wpar[:, 2] == 0.0, 9.81, wpar[:, 2])
        wp.copy(self.wpar, wp.array(wpar, dtype=float, device=self.device))

    def reset(self, worlds: np.ndarray | None = None, rng: np.random.Generator | None = None) -> None:
        """Flatten the plate, clear the patch and bed and redraw the magnet in the flagged worlds (all when ``None``)."""
        f = np.ones(self.nworld, np.int32) if worlds is None else np.asarray(worlds, np.int32)
        wp.copy(self.flags, wp.array(f, dtype=int, device=self.device))
        n = self.n
        wp.launch(
            reset_kernel,
            dim=(self.nworld, n, n),
            inputs=[self.flags, self.w, self.v, self.hold, self.bed, self.bed_prev],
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
