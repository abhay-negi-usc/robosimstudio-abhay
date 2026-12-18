# SPDX-License-Identifier: Apache-2.0
"""The plate as its mesh: every node a free point mass in 3D at the steel's real mass, stepped on the GPU.

The mechanics of the plate live entirely in this mesh: its rigid motion, its bending, the magnet's hold, the grip's
stick and slip and the loads on the arm all come out of the nodes' own dynamics. There is no rigid body standing in
for the plate, no weld, no seat spring and no mode machine. Whatever the scene gives the sheet to touch (a shim that
stops the pads at the sheet's thickness, in MuJoCo) carries no mass and has no motion of its own.

State, per world: ``u`` (float64, each node's displacement from the lattice it was laid on) and ``v`` (float32).
Positions are float64 because the membrane's force is E t times a strain of 1e-5 to 1e-4: a float32 position at 0.3 m
cannot say a 10 mm edge's length to better than 3e-6. Edge vectors are differenced in float64 and cast; everything
else is float32.

One physics step is one launch, one CUDA block a world, ``nslow`` slow steps of ``nfast`` fast steps.

* The fast step is the membrane (the steel's in-plane stiffness, E t / (1 - nu^2) at real value), bilinear cells with
  2 x 2 Gauss points and the Green strain of the cell's 3D corners: it needs a step of about a microsecond, the
  steel's wave speed over the node spacing. Capping E t looked like the way to a cheaper step and is not one: the
  Foppl-von Karman reference's pinch force moves 5 to 30 percent with it.
* The slow step applies the forces that are soft by comparison as one impulse at its head: bending (the plate
  theory's Hessian-form finite difference on each Cartesian coordinate of the nodes, projected on the sheet's normal),
  the magnet (the exact integral of P exp(-gap / l) over a node's cell where it lies in the magnet's rectangle),
  gravity, the bed, an applied load, and a damping that is the bending operator applied to the nodes' velocities
  (it takes short waves out and leaves rigid motion alone). An impulse, not a force held over the fast steps: a held
  force is not symplectic against the membrane and grows.
* The grip's clamp is the exception, and holds its force through the fast steps. A node the pads hold is balanced by
  the stiff, undamped membrane; an impulse on it would ring the membrane's fast modes with the kick's own kinetic
  energy once per slow step, and a held pendulum of the sheet would gain energy without bound. The clamp is soft
  (``grip_stiffness`` of 4e4 N/m or less, checked) so a force that changes only once per slow step is stable.

The pads (``pair``): the sheet nodes of every cell the pad faces cover by a set share (``bite_share``) are held. Their
height is the pair's mid-plane, kinematically, and the reaction goes to the pair; in the plane they hang on bristle
springs to anchors in the pair's frame, capped at 2 mu N (the two faces' friction on the grip force N) and dragged when
the load passes it. Whole cells are held so the clamp has the slope it needs to carry a moment when the pads bite
less than a cell.

Nodes may also be *driven*: a driven node follows a prescribed track over the step and its reaction (what the rest of
the sheet puts on it) is read out. That is the kinematic pinch of the reference.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import warp as wp

from robosimstudio_materials.magnetic_plate.grid import PlateGrid, plate_grid
from robosimstudio_materials.magnetic_plate.spec import MagnetSpec, PlateSpec

__all__ = [
    "MAX_GRIP_STIFFNESS",
    "N_OUT",
    "OUT_ATTACHED",
    "OUT_BED_LOAD",
    "OUT_FOOTPRINT",
    "OUT_FORCE",
    "OUT_GRIP",
    "OUT_HELD_AREA",
    "OUT_KINETIC",
    "OUT_MOMENT",
    "OUT_NONFINITE",
    "OUT_PULL",
    "OUT_VMAX",
    "OUT_ZMAX",
    "OUT_ZMIN",
    "PlateShell",
    "membrane_frequency",
]

OUT_FORCE, OUT_MOMENT, OUT_ZMAX, OUT_ZMIN, OUT_ATTACHED, OUT_PULL, OUT_BED_LOAD = 0, 3, 6, 7, 8, 9, 10
OUT_NONFINITE, OUT_VMAX, OUT_KINETIC = 11, 12, 13
OUT_FOOTPRINT, OUT_HELD_AREA, OUT_GRIP = 16, 21, 22
N_OUT = 24
MAX_GRIP_STIFFNESS = 4.0e4
"""Per-world output row: the driven nodes' reaction force [N] and its moment about the world's reference point
[N m] (what the rest of the sheet puts on them, mean over the step), the highest and lowest node in B [m], the area
within one decay length of the bed [m^2], the magnet's total pull [N], the bed's load [N], the count of non-finite
nodes, the fastest node [m/s] and the kinetic energy [J]."""

_SNIPPET = r"""
#define NX __NX__
#define NY __NY__
#define NN (NX * NY)
#define BD __BD__
#define KK ((NN + BD - 1) / BD)
#define H __H__f
#define NO __NO__
#define C_SW 1
#define C_SE 2
#define C_NW 4
#define C_NE 8
const int tid = threadIdx.x;
const int base = wid * NN;
const float D = gpar.data[0], nu = gpar.data[1], rt = gpar.data[2], c11 = gpar.data[3], dtf = gpar.data[4];
const int nfast = (int)gpar.data[5], nslow = (int)gpar.data[6];
const float eta = gpar.data[7], drag = gpar.data[8];
const float gx = gpar.data[9], gy = gpar.data[10], gz = gpar.data[11];
const float kcA = gpar.data[12], ccA = gpar.data[13], reach = gpar.data[14];
const float mx0 = gpar.data[15], mx1 = gpar.data[16], my0 = gpar.data[17], my1 = gpar.data[18];
const int dbg = (int)gpar.data[19];
const float X0 = gpar.data[20], Y0 = gpar.data[21];
const int id0 = (int)gpar.data[22];
const float kn_tot = gpar.data[23], kt1_tot = gpar.data[24], kt2_tot = gpar.data[25], zeta = gpar.data[26];
const float msheet = gpar.data[27];
const float bite_min = gpar.data[28];
const float* pr = pair_g.data + wid * 32;
const float cx0 = pr[0], cy0 = pr[1], cz0 = pr[2];
const float nx0 = pr[3], ny0 = pr[4], nz0 = pr[5];
const float e1x0 = pr[6], e1y0 = pr[7], e1z0 = pr[8];
const float e2x0 = pr[9], e2y0 = pr[10], e2z0 = pr[11];
const float vcx = pr[12], vcy = pr[13], vcz = pr[14];
const float wx = pr[15], wy = pr[16], wz = pr[17];
const float padhx = pr[18], padhy = pr[19], gapn = pr[20], Ngrip = pr[21], fmu = pr[22];
const bool engage = pr[23] > 0.5f;
const float peff = wpar.data[wid * 8 + 0], ell = wpar.data[wid * 8 + 1];
const float refx = wpar.data[wid * 8 + 2], refy = wpar.data[wid * 8 + 3], refz = wpar.data[wid * 8 + 4];
const float dts = dtf * (float)nfast;
const float inv = 1.0f / (H * H), invh = 1.0f / H, inv2h = 0.5f / H, hh = 0.5f * H;
const float h4 = 0.25f * H;

// sf: the membrane's force on each node. b: in the slow phase the sheet's displacement from the lattice less its
// reference node's (3 NN), the same moved by the damping (3 NN) and the bending moments (3 NN); in the fast phase the
// nodes' displacement since the slow step began (3 NN) and the two edges at each node as they stood then (6 NN)
__shared__ float pool[12 * NN];
float* const sf = pool;
float* const b = pool + 3 * NN;
__shared__ unsigned char scd[NN];
__shared__ float red[NO];
__shared__ int rzmax, rzmin;
__shared__ float cl[8];
__shared__ float vfs[4];

float v[KK][3], fs[KK][3], dA[KK][3], dS[KK][3], nv[KK][3], cf[KK][3];
float drv[KK], attk[KK];
auto lft = [&](int id, int i) -> bool { return i > 0 && scd[id - 1] != 0; };
auto rgt = [&](int id, int i) -> bool { return i < NX - 1 && scd[id + 1] != 0; };
auto dwn = [&](int id, int j) -> bool { return j > 0 && scd[id - NX] != 0; };
auto upp = [&](int id, int j) -> bool { return j < NY - 1 && scd[id + NX] != 0; };
auto lnsinhc = [](float x) -> float {
    float a = fabsf(x);
    if (a < 1.0e-3f) return a * a / 6.0f;
    if (a > 20.0f) return a - logf(2.0f * a);
    return logf(sinhf(a) / a);
};
auto pair_frame = [&](float t, float* n_, float* e1_, float* e2_) {
    // the pad pair's axes t seconds after the head of the step, turned by its spin, kept unit
    const float ax[3] = {nx0, ny0, nz0}, b1[3] = {e1x0, e1y0, e1z0}, b2[3] = {e2x0, e2y0, e2z0};
    const float* in[3] = {ax, b1, b2};
    float* out_[3] = {n_, e1_, e2_};
    for (int q = 0; q < 3; ++q) {
        const float* e = in[q];
        float r0 = e[0] + (wy * e[2] - wz * e[1]) * t, r1 = e[1] + (wz * e[0] - wx * e[2]) * t, r2 = e[2] + (wx * e[1] - wy * e[0]) * t;
        const float l = sqrtf(r0 * r0 + r1 * r1 + r2 * r2);
        out_[q][0] = r0 / l; out_[q][1] = r1 / l; out_[q][2] = r2 / l;
    }
};
auto ordered = [](float f) -> int { const int bits = __float_as_int(f); return bits >= 0 ? bits : bits ^ 0x7fffffff; };

for (int e = tid; e < NO; e += BD) red[e] = 0.0f;
if (tid == 0) { rzmax = (int)0x80800000; rzmin = 0x7f7fffff; }
#pragma unroll
for (int k = 0; k < KK; ++k) {
    const int id = tid + k * BD;
    for (int c = 0; c < 3; ++c) { v[k][c] = 0.0f; fs[k][c] = 0.0f; dA[k][c] = 0.0f; dS[k][c] = 0.0f; }
    drv[k] = 0.0f;
    attk[k] = 0.0f;
    for (int c = 0; c < 3; ++c) nv[k][c] = 0.0f;
    if (id < NN) {
        scd[id] = (unsigned char)code_g.data[id];
        drv[k] = scd[id] != 0 ? drive_g.data[base + id] : 0.0f;
        for (int c = 0; c < 3; ++c) {
            v[k][c] = v_g.data[3 * (base + id) + c];
            sf[3 * id + c] = 0.0f;
        }
    }
}
__syncthreads();

float acF[3] = {0.0f, 0.0f, 0.0f}, acM[3] = {0.0f, 0.0f, 0.0f};
float pull = 0.0f, bedl = 0.0f;

// ---------------------------------------------------------------- the pads: which nodes stand between them
// a node is held by the pair while it lies over the pad faces and between them; the pair's footprint on the sheet is
// the box of the cells that do
__shared__ int bx0, bx1, by0, by1;
if (tid == 0) { bx0 = 0x7f7fffff; bx1 = (int)0x80800000; by0 = 0x7f7fffff; by1 = (int)0x80800000; }
__syncthreads();
float held_area = 0.0f;
float un1[KK], un2[KK], unp[KK];
bool undr[KK];
for (int id = tid; id < NN; id += BD) b[id] = 0.0f;
__syncthreads();
#pragma unroll
for (int k = 0; k < KK; ++k) {
    const int id = tid + k * BD;
    undr[k] = false; un1[k] = 0.0f; un2[k] = 0.0f; unp[k] = 0.0f;
    if (id >= NN) continue;
    const int j = id / NX, i = id - j * NX;
    const unsigned cd = scd[id];
    if (cd != 0) {
        const float rx = X0 + (float)i * H + (float)u_g.data[3 * (base + id) + 0] - cx0;
        const float ry = Y0 + (float)j * H + (float)u_g.data[3 * (base + id) + 1] - cy0;
        const float rz = (float)u_g.data[3 * (base + id) + 2] - cz0;
        un1[k] = rx * e1x0 + ry * e1y0 + rz * e1z0; un2[k] = rx * e2x0 + ry * e2y0 + rz * e2z0;
        unp[k] = rx * nx0 + ry * ny0 + rz * nz0;
        undr[k] = engage && fabsf(un1[k]) <= padhx && fabsf(un2[k]) <= padhy && fabsf(unp[k]) <= gapn;
        // a cell the pad faces cover by at least a set share of its area is the pair's: its four nodes are held, so the
        // clamp has a slope to carry the moment with even when the bite is shallower than a cell. The box of the cells
        // over the pad, in the pair's frame and clipped to the faces, is the footprint the shim takes.
        if (cd & C_NE) {
            float lo1 = 1.0e30f, hi1 = -1.0e30f, lo2 = 1.0e30f, hi2 = -1.0e30f;
            bool near = false;
            for (int q = 0; q < 4; ++q) {
                const int nid = id + (q & 1) + (q >> 1) * NX;
                const int nj = nid / NX, ni = nid - nj * NX;
                const float qx = X0 + (float)ni * H + (float)u_g.data[3 * (base + nid) + 0] - cx0;
                const float qy = Y0 + (float)nj * H + (float)u_g.data[3 * (base + nid) + 1] - cy0;
                const float qz = (float)u_g.data[3 * (base + nid) + 2] - cz0;
                const float q1 = qx * e1x0 + qy * e1y0 + qz * e1z0, q2 = qx * e2x0 + qy * e2y0 + qz * e2z0;
                near = near || fabsf(qx * nx0 + qy * ny0 + qz * nz0) <= gapn;
                lo1 = fminf(lo1, q1); hi1 = fmaxf(hi1, q1); lo2 = fminf(lo2, q2); hi2 = fmaxf(hi2, q2);
            }
            const float full = fmaxf((hi1 - lo1) * (hi2 - lo2), 1.0e-12f);
            lo1 = fmaxf(lo1, -padhx); hi1 = fminf(hi1, padhx); lo2 = fmaxf(lo2, -padhy); hi2 = fminf(hi2, padhy);
            if (near && hi1 > lo1 && hi2 > lo2) {
                atomicMin(&bx0, ordered(lo1)); atomicMax(&bx1, ordered(hi1));
                atomicMin(&by0, ordered(lo2)); atomicMax(&by1, ordered(hi2));
                if (engage && (hi1 - lo1) * (hi2 - lo2) >= bite_min * full) {
                    b[id] = 1.0f; b[id + 1] = 1.0f; b[id + NX] = 1.0f; b[id + NX + 1] = 1.0f;
                }
            }
        }
    }
}
__syncthreads();
#pragma unroll
for (int k = 0; k < KK; ++k) {
    const int id = tid + k * BD;
    if (id >= NN) { attk[k] = 0.0f; continue; }
    const unsigned cd = scd[id];
    float att = 0.0f, a1 = 0.0f, a2 = 0.0f;
    if (cd != 0) {
        att = cst_g.data[4 * (base + id) + 0];
        a1 = cst_g.data[4 * (base + id) + 1];
        a2 = cst_g.data[4 * (base + id) + 2];
        const bool hold = engage && (undr[k] || b[id] > 0.5f);
        if (hold && att < 0.5f) { att = 1.0f; a1 = un1[k]; a2 = un2[k]; }
        if (!hold) att = 0.0f;
        if (att > 0.5f) held_area += 0.25f * (float)__popc(cd) * H * H;
    }
    attk[k] = att;
    cst_g.data[4 * (base + id) + 0] = att;
    cst_g.data[4 * (base + id) + 1] = a1;
    cst_g.data[4 * (base + id) + 2] = a2;
}
atomicAdd(&red[21], held_area);
__syncthreads();
if (tid == 0) {
    if (bx1 != (int)0x80800000) {
        red[16] = __int_as_float(ordered(__int_as_float(bx0))); red[17] = __int_as_float(ordered(__int_as_float(bx1)));
        red[18] = __int_as_float(ordered(__int_as_float(by0))); red[19] = __int_as_float(ordered(__int_as_float(by1)));
    }
}
const float held_total = fmaxf(red[21], 1.0e-12f);
const bool held_any = red[21] > 1.0e-9f;

if (tid < 4) vfs[tid] = engage ? pair_g.data[wid * 32 + (tid < 3 ? 24 + tid : 27)] : 0.0f;
__syncthreads();
for (int ps = 0; ps < nslow; ++ps) {
    // ---------------------------------------------------------------- the slow forces, one kick at the head of the step
    const double ur0 = u_g.data[3 * (base + id0) + 0], ur1 = u_g.data[3 * (base + id0) + 1], ur2 = u_g.data[3 * (base + id0) + 2];
#pragma unroll
    for (int k = 0; k < KK; ++k) {
        const int id = tid + k * BD;
        if (id >= NN) continue;
        fs[k][0] = fs[k][1] = fs[k][2] = 0.0f;
        cf[k][0] = cf[k][1] = cf[k][2] = 0.0f;
        const float uf0 = (float)(u_g.data[3 * (base + id) + 0] - ur0);
        const float uf1 = (float)(u_g.data[3 * (base + id) + 1] - ur1);
        const float uf2 = (float)(u_g.data[3 * (base + id) + 2] - ur2);
        b[3 * id + 0] = uf0; b[3 * id + 1] = uf1; b[3 * id + 2] = uf2;
        b[3 * NN + 3 * id + 0] = uf0 + eta * v[k][0];
        b[3 * NN + 3 * id + 1] = uf1 + eta * v[k][1];
        b[3 * NN + 3 * id + 2] = uf2 + eta * v[k][2];
    }
    __syncthreads();
    // bending, one Cartesian coordinate at a time: moments, then their gather. The damping is the same operator on
    // the velocities, F(x + eta v) = F(x) + eta F(v): it takes the short waves out and a rigid motion has no curvature.
    float* const sm = b + 6 * NN;
    for (int c = 0; c < ((dbg & 2) ? 0 : 3); ++c) {
#pragma unroll
        for (int k = 0; k < KK; ++k) {
            const int id = tid + k * BD;
            if (id >= NN) continue;
            const int j = id / NX, i = id - j * NX;
            const unsigned cd = scd[id];
            float mxx = 0.0f, myy = 0.0f, mxy = 0.0f;
            if (cd != 0) {
                const float* w = b + 3 * NN + c;
                const float w0 = w[3 * id];
                const bool ix = lft(id, i) && rgt(id, i), jy = dwn(id, j) && upp(id, j);
                const float an = 0.25f * (float)__popc(cd);
                const float kxx = ix ? ((w[3 * (id - 1)] - w0) + (w[3 * (id + 1)] - w0)) * inv : 0.0f;
                const float kyy = jy ? ((w[3 * (id - NX)] - w0) + (w[3 * (id + NX)] - w0)) * inv : 0.0f;
                const bool ex = ix && !jy, ey = jy && !ix;
                mxx = an * (ex ? D * (1.0f - nu * nu) * kxx : D * (kxx + (ix && jy ? nu * kyy : 0.0f)));
                myy = an * (ey ? D * (1.0f - nu * nu) * kyy : D * (kyy + (ix && jy ? nu * kxx : 0.0f)));
                if (cd & C_NE)
                    mxy = 2.0f * D * (1.0f - nu) * inv *
                          ((w0 - w[3 * (id + 1)]) - (w[3 * (id + NX)] - w[3 * (id + NX + 1)]));
            }
            sm[id] = mxx;
            sm[NN + id] = myy;
            sm[2 * NN + id] = mxy;
        }
        __syncthreads();
#pragma unroll
        for (int k = 0; k < KK; ++k) {
            const int id = tid + k * BD;
            if (id >= NN) continue;
            const int j = id / NX, i = id - j * NX;
            const unsigned cd = scd[id];
            if (cd == 0) continue;
            float F = 2.0f * sm[id] + 2.0f * sm[NN + id];
            if (i > 0) F -= sm[id - 1];
            if (i < NX - 1) F -= sm[id + 1];
            if (j > 0) F -= sm[NN + id - NX];
            if (j < NY - 1) F -= sm[NN + id + NX];
            if (cd & C_NE) F -= sm[2 * NN + id];
            if (cd & C_NW) F += sm[2 * NN + id - 1];
            if (cd & C_SE) F += sm[2 * NN + id - NX];
            if (cd & C_SW) F -= sm[2 * NN + id - NX - 1];
            fs[k][c] += F;
        }
        __syncthreads();
    }
    // the bending force acts along the sheet's normal only: the part of it along the sheet is the operator's error on
    // a curved sheet, and a slow force that reaches the membrane's fast in-plane modes pumps them
#pragma unroll
    for (int k = 0; k < KK; ++k) {
        const int id = tid + k * BD;
        if (id >= NN || scd[id] == 0 || (dbg & 2)) continue;
        const int j = id / NX, i = id - j * NX;
        const int ia = lft(id, i) ? id - 1 : id, ib = rgt(id, i) ? id + 1 : id;
        const int ja = dwn(id, j) ? id - NX : id, jb = upp(id, j) ? id + NX : id;
        float tx[3], ty[3];
        for (int c = 0; c < 3; ++c) {
            tx[c] = b[3 * ib + c] - b[3 * ia + c] + (c == 0 ? (float)(ib - ia) * H : 0.0f);
            ty[c] = b[3 * jb + c] - b[3 * ja + c] + (c == 1 ? (float)((jb - ja) / NX) * H : 0.0f);
        }
        float n0 = tx[1] * ty[2] - tx[2] * ty[1], n1 = tx[2] * ty[0] - tx[0] * ty[2], n2 = tx[0] * ty[1] - tx[1] * ty[0];
        const float nl = sqrtf(n0 * n0 + n1 * n1 + n2 * n2);
        if (nl > 0.0f) {
            n0 /= nl; n1 /= nl; n2 /= nl;
            const float fn = fs[k][0] * n0 + fs[k][1] * n1 + fs[k][2] * n2;
            fs[k][0] = fn * n0; fs[k][1] = fn * n1; fs[k][2] = fn * n2;
        }
    }
    // the pair's damping acts on the held nodes' mean velocity: a slow force that reads each node's own velocity reaches
    // the membrane's fast modes and pumps them
    float vbx = 0.0f, vby = 0.0f, vbz = 0.0f, pbx = 0.0f, pby = 0.0f, pbz = 0.0f, vfx = 0.0f, vfy = 0.0f, vfz = 0.0f;
    if (held_any) {
    if (tid < 8) cl[tid] = 0.0f;
    __syncthreads();
#pragma unroll
    for (int k = 0; k < KK; ++k) {
        const int id = tid + k * BD;
        if (id >= NN || attk[k] < 0.5f) continue;
        const int j = id / NX, i = id - j * NX;
        const float A = 0.25f * (float)__popc(scd[id]) * H * H;
        atomicAdd(&cl[0], A * v[k][0]); atomicAdd(&cl[1], A * v[k][1]); atomicAdd(&cl[2], A * v[k][2]);
        atomicAdd(&cl[4], A * (X0 + (float)i * H + (float)u_g.data[3 * (base + id) + 0] - cx0));
        atomicAdd(&cl[5], A * (Y0 + (float)j * H + (float)u_g.data[3 * (base + id) + 1] - cy0));
        atomicAdd(&cl[6], A * ((float)u_g.data[3 * (base + id) + 2] - cz0));
    }
    __syncthreads();
    vbx = cl[0] / held_total; vby = cl[1] / held_total; vbz = cl[2] / held_total;
    const float rbx = cl[4] / held_total, rby = cl[5] / held_total, rbz = cl[6] / held_total;
    // the pad's velocity at the held nodes' centre
    pbx = vcx + wy * rbz - wz * rby; pby = vcy + wz * rbx - wx * rbz; pbz = vcz + wx * rby - wy * rbx;
    // the mean is sampled once per slow step, so it is low-passed: the membrane's fast modes alias into a sample of it, and
    // a damper that read them would feed them back
    if (tid == 0) {
        if (vfs[3] < 0.5f) {
            vfs[0] = vbx; vfs[1] = vby; vfs[2] = vbz; vfs[3] = 1.0f;
        } else {
            const float al = fminf(1.0f, dts / (20.0f * dts));
            vfs[0] += al * (vbx - vfs[0]); vfs[1] += al * (vby - vfs[1]); vfs[2] += al * (vbz - vfs[2]);
        }
    }
    __syncthreads();
    vfx = vfs[0]; vfy = vfs[1]; vfz = vfs[2];
    }
    // gravity, the magnet, the bed
    float pull_s = 0.0f, bed_s = 0.0f;
#pragma unroll
    for (int k = 0; k < KK; ++k) {
        const int id = tid + k * BD;
        if (id >= NN) continue;
        const int j = id / NX, i = id - j * NX;
        const unsigned cd = scd[id];
        if (cd == 0) continue;
        const float A = 0.25f * (float)__popc(cd) * H * H;
        fs[k][0] += rt * A * gx;
        fs[k][1] += rt * A * gy;
        fs[k][2] += rt * A * gz;
        fs[k][0] += load_g.data[3 * (base + id) + 0]; fs[k][1] += load_g.data[3 * (base + id) + 1]; fs[k][2] += load_g.data[3 * (base + id) + 2];
        const float z = (float)u_g.data[3 * (base + id) + 2];
        const bool lx = lft(id, i), rx = rgt(id, i), ly = dwn(id, j), uy = upp(id, j);
        const float slx = (lx && rx) ? (b[3 * (id + 1) + 2] - b[3 * (id - 1) + 2]) * inv2h
                          : (rx ? (b[3 * (id + 1) + 2] - b[3 * id + 2]) * invh
                                : (lx ? (b[3 * id + 2] - b[3 * (id - 1) + 2]) * invh : 0.0f));
        const float sly = (ly && uy) ? (b[3 * (id + NX) + 2] - b[3 * (id - NX) + 2]) * inv2h
                          : (uy ? (b[3 * (id + NX) + 2] - b[3 * id + 2]) * invh
                                : (ly ? (b[3 * id + 2] - b[3 * (id - NX) + 2]) * invh : 0.0f));
        const float px = X0 + (float)i * H + (float)u_g.data[3 * (base + id) + 0];
        const float py = Y0 + (float)j * H + (float)u_g.data[3 * (base + id) + 1];
        auto piece = [&](float xl, float xr, float yd, float yu) -> float {
            const float lox = fmaxf(px + xl, mx0), hix = fminf(px + xr, mx1);
            const float loy = fmaxf(py + yd, my0), hiy = fminf(py + yu, my1);
            if (!(hix > lox && hiy > loy)) return 0.0f;
            const float ox = 0.5f * (lox + hix) - px, oy = 0.5f * (loy + hiy) - py, ex = hix - lox, ey = hiy - loy;
            const float e = -fmaxf(z + slx * ox + sly * oy, 0.0f) / ell + lnsinhc(slx * ex / (2.0f * ell)) +
                            lnsinhc(sly * ey / (2.0f * ell));
            return ex * ey * peff * expf(fminf(e, 0.0f));
        };
        float fm = 0.0f;
        if (z <= reach && !(dbg & 4)) {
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
        fs[k][2] -= fm;
        pull_s += fm;
        // the bed: z = 0 is where the plate's own bottom rests on it
        if (z < 0.0f) {
            const float fc = fmaxf(kcA * A * (-z) - ccA * A * v[k][2], 0.0f);
            fs[k][2] += fc;
            bed_s += fc;
        }

        if ((dbg & 8) && attk[k] > 0.5f) { fs[k][0] = 0.0f; fs[k][1] = 0.0f; fs[k][2] = 0.0f; }
        // the pair's hold on a node standing between the pads: a spring to the pad's normal plane and a bristle spring to
        // its anchor in the pad's plane with a damper to the pad's motion; the tangential part is held to what the
        // pads' friction on the node's share of the grip can carry, and an anchor that is pulled past it is dragged
        if (attk[k] > 0.5f && !(dbg & 32)) {
            const float t = (float)ps * dts;
            // the pad's frame t seconds on: its centre and its axes carried by the pair's velocity and spin
            const float cx = cx0 + vcx * t, cy = cy0 + vcy * t, cz = cz0 + vcz * t;
            float n_[3], e1_[3], e2_[3];
            pair_frame(t, n_, e1_, e2_);
            const float rx = X0 + (float)i * H + (float)u_g.data[3 * (base + id) + 0] - cx;
            const float ry = Y0 + (float)j * H + (float)u_g.data[3 * (base + id) + 1] - cy;
            const float rz = (float)u_g.data[3 * (base + id) + 2] - cz;
            const float p1 = rx * e1_[0] + ry * e1_[1] + rz * e1_[2], p2 = rx * e2_[0] + ry * e2_[1] + rz * e2_[2];
            // the pad's point velocity under the node
            const float pvx = vcx + wy * rz - wz * ry, pvy = vcy + wz * rx - wx * rz, pvz = vcz + wx * ry - wy * rx;
            (void)pvx; (void)pvy; (void)pvz;
            const float wrx = vfx - pbx, wry = vfy - pby, wrz = vfz - pbz;
            const float v1 = wrx * e1_[0] + wry * e1_[1] + wrz * e1_[2], v2 = wrx * e2_[0] + wry * e2_[1] + wrz * e2_[2];
            const float share = A / held_total;
            // the damper is critical for the whole sheet hanging on the pads, and no stronger than a tenth of what the held patch's own mass can
            // take in one kick
            const float dmax = 0.1f * rt * held_total / dts;
            const float d1_ = fminf(2.0f * zeta * sqrtf(kt1_tot * msheet), dmax), d2_ = fminf(2.0f * zeta * sqrtf(kt2_tot * msheet), dmax);
            const float s1 = cst_g.data[4 * (base + id) + 1], s2 = cst_g.data[4 * (base + id) + 2];
            float F1 = -kt1_tot * share * (p1 - s1) - d1_ * share * v1;
            float F2 = -kt2_tot * share * (p2 - s2) - d2_ * share * v2;
            const float cap = fmu * Ngrip * share;
            const float mag = sqrtf(F1 * F1 + F2 * F2);
            if (mag > cap) {
                const float sc = cap / mag;
                F1 *= sc; F2 *= sc;
                // the anchor is dragged to where the spring alone would give the force held
                cst_g.data[4 * (base + id) + 1] = p1 + (F1 + d1_ * share * v1) / (kt1_tot * share);
                cst_g.data[4 * (base + id) + 2] = p2 + (F2 + d2_ * share * v2) / (kt2_tot * share);
            }
            const float fxn = F1 * e1_[0] + F2 * e2_[0];
            const float fyn = F1 * e1_[1] + F2 * e2_[1];
            const float fzn = F1 * e1_[2] + F2 * e2_[2];
            // held through the fast steps, not kicked: the stiff membrane balances it, and an impulse of it would ring the
            // membrane's fast modes with the kick's own kinetic energy, once per slow step
            cf[k][0] = fxn; cf[k][1] = fyn; cf[k][2] = fzn;
            // what the node gives the pair: the reaction, about the pair's centre at the head of the step
            const float qx = rx + (cx - cx0), qy = ry + (cy - cy0), qz = rz + (cz - cz0);
            const float nf = (float)nfast;
            acF[0] -= nf * fxn; acF[1] -= nf * fyn; acF[2] -= nf * fzn;
            acM[0] -= nf * (qy * fzn - qz * fyn);
            acM[1] -= nf * (qz * fxn - qx * fzn);
            acM[2] -= nf * (qx * fyn - qy * fxn);
        }
    }
    pull = pull_s;
    bedl = bed_s;
    // the slow forces act as one impulse at the head of the slow step: held constant over the fast steps they would be
    // a force integrated in a non-symplectic way, which grows without bound for the stiffest bending modes
#pragma unroll
    for (int k = 0; k < KK; ++k) {
        const int id = tid + k * BD;
        if (id >= NN || scd[id] == 0) continue;
        if (drv[k] > 0.5f) {
            const int j = id / NX, i = id - j * NX;
            const float rx = X0 + (float)i * H - refx + (float)u_g.data[3 * (base + id) + 0];
            const float ry = Y0 + (float)j * H - refy + (float)u_g.data[3 * (base + id) + 1];
            const float rz = (float)u_g.data[3 * (base + id) + 2] - refz;
            const float nf = (float)nfast;
            acF[0] += nf * fs[k][0]; acF[1] += nf * fs[k][1]; acF[2] += nf * fs[k][2];
            acM[0] += nf * (ry * fs[k][2] - rz * fs[k][1]);
            acM[1] += nf * (rz * fs[k][0] - rx * fs[k][2]);
            acM[2] += nf * (rx * fs[k][1] - ry * fs[k][0]);
        } else if (attk[k] > 0.5f) {
            // between the pads the sheet's normal is theirs: the force along it is the pair's to carry, the rest moves the node
            const int j = id / NX, i = id - j * NX;
            const float t = (float)ps * dts;
            float n_[3], e1_[3], e2_[3];
            pair_frame(t, n_, e1_, e2_);
            const float fn = fs[k][0] * n_[0] + fs[k][1] * n_[1] + fs[k][2] * n_[2];
            const float rx = X0 + (float)i * H + (float)u_g.data[3 * (base + id) + 0] - cx0;
            const float ry = Y0 + (float)j * H + (float)u_g.data[3 * (base + id) + 1] - cy0;
            const float rz = (float)u_g.data[3 * (base + id) + 2] - cz0;
            const float nf = (float)nfast;
            const float fxn = fn * n_[0], fyn = fn * n_[1], fzn = fn * n_[2];
            acF[0] += nf * fxn; acF[1] += nf * fyn; acF[2] += nf * fzn;
            acM[0] += nf * (ry * fzn - rz * fyn);
            acM[1] += nf * (rz * fxn - rx * fzn);
            acM[2] += nf * (rx * fyn - ry * fxn);
            const float s = dts / (rt * 0.25f * (float)__popc(scd[id]) * H * H);
            for (int c = 0; c < 3; ++c) v[k][c] += s * (fs[k][c] - fn * n_[c]);
            nv[k][0] = n_[0]; nv[k][1] = n_[1]; nv[k][2] = n_[2];
        } else {
            const float s = dts / (rt * 0.25f * (float)__popc(scd[id]) * H * H);
            for (int c = 0; c < 3; ++c) v[k][c] += s * fs[k][c];
        }
    }
    __syncthreads();
    // the fast phase's data: no displacement yet, the edges as they stand, the driven nodes' tracks over this step
#pragma unroll
    for (int k = 0; k < KK; ++k) {
        const int id = tid + k * BD;
        if (id >= NN) continue;
        const unsigned cd = scd[id];
        for (int c = 0; c < 3; ++c) {
            b[3 * id + c] = 0.0f;
            const double u0 = u_g.data[3 * (base + id) + c];
            b[3 * NN + 6 * id + c] = (cd & (C_NE | C_SE)) ? (float)(u_g.data[3 * (base + id + 1) + c] - u0) : 0.0f;
            b[3 * NN + 6 * id + 3 + c] = (cd & (C_NE | C_NW)) ? (float)(u_g.data[3 * (base + id + NX) + c] - u0) : 0.0f;
            if (drv[k] > 0.5f) {
                const double t0 = tg0.data[3 * (base + id) + c], d1 = tg1.data[3 * (base + id) + c] - t0;
                dA[k][c] = (float)(t0 + d1 * ((double)ps / (double)nslow) - u0);
                dS[k][c] = (float)(d1 / (double)nslow);
                v[k][c] = dS[k][c] / dts;
            }
        }
        if (attk[k] > 0.5f && drv[k] <= 0.5f && cd != 0) {
            // the node is drawn to the pair's mid-plane at a limited pace, and rides it along the normal
            const int j = id / NX, i = id - j * NX;
            const float t = (float)ps * dts;
            const float cx = cx0 + vcx * t, cy = cy0 + vcy * t, cz = cz0 + vcz * t;
            const float rx = X0 + (float)i * H + (float)u_g.data[3 * (base + id) + 0] - cx;
            const float ry = Y0 + (float)j * H + (float)u_g.data[3 * (base + id) + 1] - cy;
            const float rz = (float)u_g.data[3 * (base + id) + 2] - cz;
            const float pn = rx * nv[k][0] + ry * nv[k][1] + rz * nv[k][2];
            const float pvn = (vcx + wy * rz - wz * ry) * nv[k][0] + (vcy + wz * rx - wx * rz) * nv[k][1] + (vcz + wx * ry - wy * rx) * nv[k][2];
            const float lim = 0.1f * dts;
            dA[k][0] = fminf(fmaxf(-pn, -lim), lim);
            dS[k][0] = pvn * dts;
            const float vn = v[k][0] * nv[k][0] + v[k][1] * nv[k][1] + v[k][2] * nv[k][2];
            for (int c = 0; c < 3; ++c) v[k][c] += (pvn + dA[k][0] / dts - vn) * nv[k][c];
        }
    }
    __syncthreads();
    // ---------------------------------------------------------------- the fast steps: the membrane
    for (int fk = 0; fk < nfast; ++fk) {
        const float theta = (float)(fk + 1) / (float)nfast;
#pragma unroll
        for (int k = 0; k < KK; ++k) {
            const int id = tid + k * BD;
            if (id >= NN || !(scd[id] & C_NE) || (dbg & 1)) continue;
            const int a = id, bb = id + 1, cc = id + NX + 1, dd = id + NX;
            float dxA[3], dxB[3], dyA[3], dyB[3];
#pragma unroll
            for (int c = 0; c < 3; ++c) {
                const float xa = b[3 * a + c], xb = b[3 * bb + c], xc = b[3 * cc + c], xd = b[3 * dd + c];
                dxA[c] = (b[3 * NN + 6 * a + c] + (xb - xa)) * invh;
                dxB[c] = (b[3 * NN + 6 * dd + c] + (xc - xd)) * invh;
                dyA[c] = (b[3 * NN + 6 * a + 3 + c] + (xd - xa)) * invh;
                dyB[c] = (b[3 * NN + 6 * bb + 3 + c] + (xc - xb)) * invh;
            }
            float fa[3] = {0, 0, 0}, fb[3] = {0, 0, 0}, fc3[3] = {0, 0, 0}, fd[3] = {0, 0, 0};
#pragma unroll
            for (int gs = 0; gs < 2; ++gs) {
#pragma unroll
                for (int gt = 0; gt < 2; ++gt) {
                    const float s = gs ? 0.7886751345948129f : 0.2113248654051871f;
                    const float t = gt ? 0.7886751345948129f : 0.2113248654051871f;
                    float G1[3], G2[3], F1[3], F2[3];
#pragma unroll
                    for (int c = 0; c < 3; ++c) {
                        G1[c] = (1.0f - t) * dxA[c] + t * dxB[c];
                        G2[c] = (1.0f - s) * dyA[c] + s * dyB[c];
                        F1[c] = G1[c] + (c == 0 ? 1.0f : 0.0f);
                        F2[c] = G2[c] + (c == 1 ? 1.0f : 0.0f);
                    }
                    const float E11 = G1[0] + 0.5f * (G1[0] * G1[0] + G1[1] * G1[1] + G1[2] * G1[2]);
                    const float E22 = G2[1] + 0.5f * (G2[0] * G2[0] + G2[1] * G2[1] + G2[2] * G2[2]);
                    const float E12 = 0.5f * (G1[1] + G2[0] + G1[0] * G2[0] + G1[1] * G2[1] + G1[2] * G2[2]);
                    const float S11 = c11 * (E11 + nu * E22), S22 = c11 * (E22 + nu * E11), S12 = c11 * (1.0f - nu) * E12;
                    float P1[3], P2[3];
#pragma unroll
                    for (int c = 0; c < 3; ++c) {
                        P1[c] = F1[c] * S11 + F2[c] * S12;
                        P2[c] = F1[c] * S12 + F2[c] * S22;
                    }
                    // shape-function slopes: a (1-s)(1-t), b s(1-t), c s t, d (1-s) t
                    const float das = -(1.0f - t), dat = -(1.0f - s), dbs = (1.0f - t), dbt = -s;
                    const float dcs = t, dct = s, dds = -t, ddt = (1.0f - s);
#pragma unroll
                    for (int c = 0; c < 3; ++c) {
                        fa[c] -= h4 * (P1[c] * das + P2[c] * dat);
                        fb[c] -= h4 * (P1[c] * dbs + P2[c] * dbt);
                        fc3[c] -= h4 * (P1[c] * dcs + P2[c] * dct);
                        fd[c] -= h4 * (P1[c] * dds + P2[c] * ddt);
                    }
                }
            }
#pragma unroll
            for (int c = 0; c < 3; ++c) {
                atomicAdd(&sf[3 * a + c], fa[c]);
                atomicAdd(&sf[3 * bb + c], fb[c]);
                atomicAdd(&sf[3 * cc + c], fc3[c]);
                atomicAdd(&sf[3 * dd + c], fd[c]);
            }
        }
        __syncthreads();
        // the nodes: free ones step, driven ones follow their track and report what the sheet puts on them
#pragma unroll
        for (int k = 0; k < KK; ++k) {
            const int id = tid + k * BD;
            if (id >= NN) continue;
            const unsigned cd = scd[id];
            if (cd == 0) continue;
            const float m = rt * 0.25f * (float)__popc(cd) * H * H;
            float f[3];
            for (int c = 0; c < 3; ++c) { f[c] = sf[3 * id + c]; sf[3 * id + c] = 0.0f; }
            if (drv[k] > 0.5f) {
                const int j = id / NX, i = id - j * NX;
                for (int c = 0; c < 3; ++c) b[3 * id + c] = dA[k][c] + theta * dS[k][c];
                const float rx = X0 + (float)i * H - refx + (float)u_g.data[3 * (base + id) + 0] + b[3 * id + 0];
                const float ry = Y0 + (float)j * H - refy + (float)u_g.data[3 * (base + id) + 1] + b[3 * id + 1];
                const float rz = (float)u_g.data[3 * (base + id) + 2] + b[3 * id + 2] - refz;
                acF[0] += f[0]; acF[1] += f[1]; acF[2] += f[2];
                acM[0] += ry * f[2] - rz * f[1];
                acM[1] += rz * f[0] - rx * f[2];
                acM[2] += rx * f[1] - ry * f[0];
            } else if (attk[k] > 0.5f) {
                // the pair holds the node's normal: it moves in the plane and keeps the mid-plane's height
                const int j = id / NX, i = id - j * NX;
                if (dbg & 16) { f[0] = 0.0f; f[1] = 0.0f; f[2] = 0.0f; }
                const float fn = f[0] * nv[k][0] + f[1] * nv[k][1] + f[2] * nv[k][2];
                const float s = dtf / m;
                const float damp = 1.0f - drag * dtf;
                const float vt = dS[k][0] / dts + dA[k][0] / dts;
                for (int c = 0; c < 3; ++c) {
                    v[k][c] = (v[k][c] + s * (f[c] - fn * nv[k][c] + cf[k][c])) * damp;
                    b[3 * id + c] += v[k][c] * dtf;
                }
                const float vnn = v[k][0] * nv[k][0] + v[k][1] * nv[k][1] + v[k][2] * nv[k][2];
                const float xn = b[3 * id] * nv[k][0] + b[3 * id + 1] * nv[k][1] + b[3 * id + 2] * nv[k][2];
                const float want = dA[k][0] + theta * dS[k][0];
                for (int c = 0; c < 3; ++c) { v[k][c] += (vt - vnn) * nv[k][c]; b[3 * id + c] += (want - xn) * nv[k][c]; }
                const float rx = X0 + (float)i * H + (float)u_g.data[3 * (base + id) + 0] + b[3 * id + 0] - cx0;
                const float ry = Y0 + (float)j * H + (float)u_g.data[3 * (base + id) + 1] + b[3 * id + 1] - cy0;
                const float rz = (float)u_g.data[3 * (base + id) + 2] + b[3 * id + 2] - cz0;
                const float fxn = fn * nv[k][0], fyn = fn * nv[k][1], fzn = fn * nv[k][2];
                acF[0] += fxn; acF[1] += fyn; acF[2] += fzn;
                acM[0] += ry * fzn - rz * fyn;
                acM[1] += rz * fxn - rx * fzn;
                acM[2] += rx * fyn - ry * fxn;
            } else {
                const float s = dtf / m;
                const float damp = 1.0f - drag * dtf;
                for (int c = 0; c < 3; ++c) {
                    v[k][c] = (v[k][c] + s * f[c]) * damp;
                    b[3 * id + c] += v[k][c] * dtf;
                }
            }
        }
        __syncthreads();
    }
    // the displacement of this slow step goes into the float64 positions
#pragma unroll
    for (int k = 0; k < KK; ++k) {
        const int id = tid + k * BD;
        if (id >= NN || scd[id] == 0) continue;
        for (int c = 0; c < 3; ++c) u_g.data[3 * (base + id) + c] += (double)b[3 * id + c];
    }
    __syncthreads();
}
// ------------------------------------------------------------------ the end of the step: outputs and state
float vmax = 0.0f, ke = 0.0f, zmax = -1.0e30f, zmin = 1.0e30f, att = 0.0f;
int bad = 0;
#pragma unroll
for (int k = 0; k < KK; ++k) {
    const int id = tid + k * BD;
    if (id >= NN) continue;
    const unsigned cd = scd[id];
    for (int c = 0; c < 3; ++c) v_g.data[3 * (base + id) + c] = v[k][c];
    if (cd == 0) continue;
    const float A = 0.25f * (float)__popc(cd) * H * H;
    const float z = (float)u_g.data[3 * (base + id) + 2];
    const float sp = sqrtf(v[k][0] * v[k][0] + v[k][1] * v[k][1] + v[k][2] * v[k][2]);
    if (!isfinite(z) || !isfinite(sp) || !isfinite((float)u_g.data[3 * (base + id)])) { bad++; continue; }
    vmax = fmaxf(vmax, sp);
    ke += 0.5f * rt * A * sp * sp;
    zmax = fmaxf(zmax, z);
    zmin = fminf(zmin, z);
    if (z <= ell) att += A;
}
const float inv_n = 1.0f / (float)(nfast * nslow);
atomicAdd(&red[0], acF[0] * inv_n); atomicAdd(&red[1], acF[1] * inv_n); atomicAdd(&red[2], acF[2] * inv_n);
atomicAdd(&red[3], acM[0] * inv_n); atomicAdd(&red[4], acM[1] * inv_n); atomicAdd(&red[5], acM[2] * inv_n);
atomicAdd(&red[8], att);
if (tid == 0) {
    red[20] = 0.0f; red[22] = Ngrip;
    const bool held = engage && red[21] > 1.0e-9f;
    for (int c = 0; c < 3; ++c) pair_g.data[wid * 32 + 24 + c] = held ? vfs[c] : 0.0f;
    pair_g.data[wid * 32 + 27] = held ? vfs[3] : 0.0f;
}
atomicAdd(&red[9], pull);
atomicAdd(&red[10], bedl);
atomicAdd(&red[11], (float)bad);
atomicAdd(&red[13], ke);
atomicMax((int*)&red[12], __float_as_int(vmax));
atomicMax(&rzmax, ordered(zmax));
atomicMin(&rzmin, ordered(zmin));
__syncthreads();
if (tid == 0) { red[6] = __int_as_float(ordered(__int_as_float(rzmax))); red[7] = __int_as_float(ordered(__int_as_float(rzmin))); }
__syncthreads();
if (tid < NO) out.data[wid * NO + tid] = red[tid];
"""


def membrane_frequency(grid: PlateGrid, plate: PlateSpec) -> float:
    """The largest angular frequency of the in-plane membrane on ``grid`` with lumped mass [rad/s], from its stiffness
    matrix at rest (2 x 2 Gauss bilinear cells, the kernel's), by a dense eigenvalue solve."""
    h = grid.h
    idx = -np.ones(grid.exists.shape, int)
    idx[grid.exists] = np.arange(int(grid.exists.sum()))
    n = int(grid.exists.sum())
    nu = plate.poisson_ratio
    c11 = plate.youngs_modulus * plate.thickness / (1.0 - nu * nu)
    C = c11 * np.array([[1.0, nu, 0.0], [nu, 1.0, 0.0], [0.0, 0.0, 0.5 * (1.0 - nu)]])
    g = 0.5 - 0.5 / math.sqrt(3.0), 0.5 + 0.5 / math.sqrt(3.0)
    K = np.zeros((2 * n, 2 * n))
    ys, xs = np.nonzero(grid.cells)
    for j, i in zip(ys, xs, strict=True):
        ids = [idx[j, i], idx[j, i + 1], idx[j + 1, i + 1], idx[j + 1, i]]
        ke = np.zeros((8, 8))
        for s in g:
            for t in g:
                dN = np.array([[-(1 - t), -(1 - s)], [(1 - t), -s], [t, s], [-t, (1 - s)]]) / h
                B = np.zeros((3, 8))
                for a in range(4):
                    B[0, 2 * a], B[1, 2 * a + 1] = dN[a, 0], dN[a, 1]
                    B[2, 2 * a], B[2, 2 * a + 1] = dN[a, 1], dN[a, 0]
                ke += B.T @ C @ B * (h * h / 4.0)
        dof = np.array([[2 * a, 2 * a + 1] for a in ids]).ravel()
        K[np.ix_(dof, dof)] += ke
    m = np.repeat(grid.area[grid.exists] * plate.density * plate.thickness, 2)
    Ms = 1.0 / np.sqrt(m)
    w2 = np.linalg.eigvalsh(K * Ms[:, None] * Ms[None, :])
    return float(math.sqrt(w2.max()))


@dataclass
class PlateShell:
    """``nworld`` sheets and the launch that steps them.

    The state is ``u``, each node's displacement from the lattice it was laid on [m, float64] and ``v``. Per-world
    inputs, written before :meth:`step`: ``drive`` (1 for a node that follows ``track0`` to ``track1`` over the step, 0
    for a free one), ``track0`` and ``track1`` (the driven nodes' displacements at the step's start and end, float64),
    ``wpar`` (pressure, decay, the moment reference point). Per-world outputs: ``out``, one row of ``OUT_*`` slots.
    """

    plate: PlateSpec
    magnet: MagnetSpec
    nworld: int
    physics_dt: float = 2.0e-3
    gravity: tuple[float, float, float] = (0.0, 0.0, -9.81)
    damping: float = 1.0e-5
    drag: float = 0.0
    debug: int = 0
    fast_safety: float = 1.5
    bed_stiffness: float = 2.0e6
    block_dim: int = 256
    slow_dt: float = 1.0e-5
    grip_stiffness: tuple[float, float, float] = (1.0e4, 2.0e4, 5.0e3)
    grip_damping_ratio: float = 0.7
    bite_share: float = 0.1
    device: object = None

    def __post_init__(self) -> None:
        p, m = self.plate, self.magnet
        self.grid = plate_grid(p)
        self.nx, self.ny = self.grid.nx, self.grid.ny
        self.nn = self.nx * self.ny
        self.h = p.spacing
        if max(self.grip_stiffness) > MAX_GRIP_STIFFNESS:
            raise ValueError(
                f"grip_stiffness {self.grip_stiffness} N/m is over {MAX_GRIP_STIFFNESS:g}: the clamp's force changes once per "
                "slow step, and a stiffer one gains energy against the membrane (a lip hold blows up at 1e5)"
            )
        omega = membrane_frequency(self.grid, p)
        self.membrane_omega = omega
        dtf_max = self.fast_safety / omega
        a_area = p.density * p.thickness
        bend = 64.0 * p.bending_stiffness / (self.h**4 * a_area)
        slow_w2 = (bend + self.bed_stiffness / a_area + 1.5 * m.pressure * 1.0 / (m.decay * a_area)) * 1.2
        slow_max = min(self.slow_dt, 1.0 / math.sqrt(slow_w2))
        self.nslow = max(1, math.ceil(self.physics_dt / slow_max))
        per_slow = self.physics_dt / self.nslow
        self.nfast = max(1, math.ceil(per_slow / dtf_max))
        self.dtf = self.physics_dt / (self.nslow * self.nfast)
        dev, nw, nn = self.device, self.nworld, self.nn
        self.code = wp.array(self.grid.code.ravel().astype(np.int32), dtype=int, device=dev)
        self.u = wp.zeros(nw * nn * 3, dtype=wp.float64, device=dev)
        self.v = wp.zeros(nw * nn * 3, dtype=float, device=dev)
        self.drive = wp.zeros(nw * nn, dtype=float, device=dev)
        self.track0 = wp.zeros(nw * nn * 3, dtype=wp.float64, device=dev)
        self.track1 = wp.zeros(nw * nn * 3, dtype=wp.float64, device=dev)
        self.wpar = wp.zeros(nw * 8, dtype=float, device=dev)
        self.gpar = wp.zeros(32, dtype=float, device=dev)
        self.out = wp.zeros(nw * N_OUT, dtype=float, device=dev)
        self.pair = wp.zeros(nw * 32, dtype=float, device=dev)
        self.clamp = wp.zeros(nw * nn * 4, dtype=float, device=dev)
        self.load = wp.zeros(nw * nn * 3, dtype=float, device=dev)
        self.write_parameters()
        self._kernel = _make_kernel(self.grid, self.h, self.block_dim)
        self.rest = self._rest()
        self.reset()

    def _rest(self) -> np.ndarray:
        X, Y = self.grid.node_coordinates()
        return np.stack([X, Y, np.zeros_like(X)], -1).reshape(-1, 3)

    def write_parameters(self) -> None:
        """Push the specs' live fields into the arrays the kernel re-reads each launch."""
        p, m = self.plate, self.magnet
        rects = p.rectangles
        box = (
            min(r[0] for r in rects) - 1e-6, max(r[1] for r in rects) + 1e-6,
            min(r[2] for r in rects) - 1e-6, max(r[3] for r in rects) + 1e-6,
        )  # fmt: skip
        x0, x1, y0, y1 = m.rect or box
        nu = p.poisson_ratio
        a_area = p.density * p.thickness
        crit = 2.0 * math.sqrt(self.bed_stiffness * a_area)
        X, Y = self.grid.node_coordinates()
        g = np.zeros(32, np.float32)
        g[:29] = [
            p.bending_stiffness, nu, a_area, p.youngs_modulus * p.thickness / (1.0 - nu * nu), self.dtf, self.nfast,
            self.nslow, self.damping, self.drag, *self.gravity, self.bed_stiffness, 0.5 * crit, m.reach, x0, x1, y0, y1,
            self.debug, X[0, 0], Y[0, 0], int(np.argmax(self.grid.code.ravel() > 0)), *self.grip_stiffness,
            self.grip_damping_ratio, p.mass, self.bite_share,
        ]  # fmt: skip
        wp.copy(self.gpar, wp.array(g, dtype=float, device=self.device))
        wpar = self.wpar.numpy().reshape(self.nworld, 8)
        wpar[:, 0] = m.effective_pressure
        wpar[:, 1] = m.decay
        wp.copy(self.wpar, wp.array(wpar.ravel(), dtype=float, device=self.device))

    def set_reference(self, point: np.ndarray) -> None:
        """The point the driven nodes' moment is taken about, in B: one for all worlds or ``(nworld, 3)``."""
        wpar = self.wpar.numpy().reshape(self.nworld, 8)
        wpar[:, 2:5] = np.broadcast_to(np.asarray(point, np.float32), (self.nworld, 3))
        wp.copy(self.wpar, wp.array(wpar.ravel(), dtype=float, device=self.device))

    def reset(self, worlds: np.ndarray | None = None) -> None:
        """Lay every node of the flagged worlds (all by default) flat at the seat, at rest, none driven."""
        u = self.u.numpy().reshape(self.nworld, self.nn, 3)
        v = self.v.numpy().reshape(self.nworld, self.nn, 3)
        d = self.drive.numpy().reshape(self.nworld, self.nn)
        sel = np.ones(self.nworld, bool) if worlds is None else np.asarray(worlds, bool)
        u[sel] = 0.0
        v[sel] = 0.0
        d[sel] = 0.0
        wp.copy(self.u, wp.array(u.ravel(), dtype=wp.float64, device=self.device))
        wp.copy(self.v, wp.array(v.ravel(), dtype=float, device=self.device))
        wp.copy(self.drive, wp.array(d.ravel(), dtype=float, device=self.device))
        for arr, width in ((self.clamp, 4), (self.load, 3)):
            a = arr.numpy().reshape(self.nworld, self.nn * width)
            a[sel] = 0.0
            wp.copy(arr, wp.array(a.ravel(), dtype=float, device=self.device))

    def positions(self) -> np.ndarray:
        """``(nworld, ny, nx, 3)`` node positions in B [m] (nodes the plate lacks stay where they were laid)."""
        u = self.u.numpy().reshape(self.nworld, self.ny, self.nx, 3)
        return u + self.rest.reshape(1, self.ny, self.nx, 3)

    def step(self) -> None:
        """One physics step of every world, one launch."""
        wp.launch_tiled(
            self._kernel,
            dim=[self.nworld],
            inputs=[
                self.u, self.v, self.drive, self.track0, self.track1, self.wpar, self.gpar, self.code, self.pair,
                self.clamp, self.load, self.out,
            ],
            block_dim=self.block_dim,
            device=self.device,
        )


def _make_kernel(grid: PlateGrid, h: float, block: int):
    nx, ny = grid.nx, grid.ny
    nn = nx * ny
    smem = 4 * 12 * nn + nn + 4 * N_OUT + 24
    if smem > 48 * 1024:
        raise ValueError(f"the shell kernel's {nx} x {ny} nodes need {smem} bytes of shared memory, over 48 KB")
    snippet = (
        _SNIPPET.replace("__NX__", str(nx))
        .replace("__NY__", str(ny))
        .replace("__BD__", str(block))
        .replace("__H__", repr(float(h)))
        .replace("__NO__", str(N_OUT))
    )

    @wp.func_native(snippet)
    def step_block(
        u_g: wp.array[wp.float64],
        v_g: wp.array[float],
        drive_g: wp.array[float],
        tg0: wp.array[wp.float64],
        tg1: wp.array[wp.float64],
        wpar: wp.array[float],
        gpar: wp.array[float],
        code_g: wp.array[int],
        pair_g: wp.array[float],
        cst_g: wp.array[float],
        load_g: wp.array[float],
        out: wp.array[float],
        wid: int,
    ): ...

    blocks = max(1, min(4, 100 * 1024 // (smem + 1024)))

    @wp.kernel(module="unique", enable_backward=False, launch_bounds=(block, blocks))
    def step(
        u_g: wp.array[wp.float64],
        v_g: wp.array[float],
        drive_g: wp.array[float],
        tg0: wp.array[wp.float64],
        tg1: wp.array[wp.float64],
        wpar: wp.array[float],
        gpar: wp.array[float],
        code_g: wp.array[int],
        pair_g: wp.array[float],
        cst_g: wp.array[float],
        load_g: wp.array[float],
        out: wp.array[float],
    ):
        wid = wp.tid()
        step_block(u_g, v_g, drive_g, tg0, tg1, wpar, gpar, code_g, pair_g, cst_g, load_g, out, wid)

    return step
