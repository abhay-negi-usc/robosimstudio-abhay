# SPDX-License-Identifier: Apache-2.0
"""The plate as its mesh: every node a free point mass in 3D at the steel's real mass, stepped on the GPU.

The mechanics of the plate live entirely in this mesh: its rigid motion, its bending, the magnet's hold, the grip's
stick and slip and the loads on the arm all come out of the nodes' own dynamics. There is no rigid body standing in
for the plate, no weld, no seat spring and no mode machine. Whatever the scene gives the sheet to touch (a shim that
stops the pads at the sheet's thickness, in MuJoCo) carries no mass and has no motion of its own.

State, per world: ``u`` (float64, each node's displacement from the lattice it was laid on) and ``v`` (float32).
Positions are float64 because the membrane's force is E t times a strain of 1e-5 to 1e-4: a float32 position at 0.3 m
cannot say a 10 mm edge's length to better than 3e-6. Each substep differences the float64 positions into its edges
and moves the nodes by a float32 displacement from there.

The forces:

* the membrane (the steel's in-plane stiffness, E t / (1 - nu^2) at real value), bilinear cells with 2 x 2 Gauss
  points and the Green strain of the cell's 3D corners, St Venant-Kirchhoff. Capping E t looked like the way to a
  cheaper step and is not one: the Foppl-von Karman reference's pinch force moves 5 to 30 percent with it;
* the bending, the plate theory's Hessian-form finite difference on each Cartesian coordinate of the nodes, with a
  damper that is the same operator on the velocities (``damping`` seconds of them: it takes short waves out and leaves
  rigid motion alone);
* the magnet (the exact integral of P exp(-gap / l) over a node's cell where it lies in the magnet's rectangle),
  gravity, and the bed's normal reaction over the magnet's rectangle, the pad: the trapezoid rule over each cell's part
  on the pad, at that part's corners, so where the pad's edge cuts a cell the cell rests on the edge (a tab or a lip
  past the pad cannot sink into it and pull at no gap), and past the edge the sheet rests on nothing;
* the bed's friction: each node on the bed has a bristle, a spring to an anchor in the bed's plane with a damper
  critical for the node's mass, held to ``bed_friction`` times the bed's elastic reaction there, its share of the pad's
  edge included; an anchor pulled past the limit is dragged to where the spring alone gives the force held;
* the pads and the obstacles below, and held loads.

The time step is implicit: ``substeps`` of BDF2 (backward Euler after anything wrote the state from outside), each
solved by Newton on ``M (x - y) / h^2 - f(x, (x - xhat) / h) = 0`` with preconditioned conjugate gradients. The
product with the Hessian is matrix-free and exact up to a PSD projection (the membrane's compressive stress and the
magnet's negative stiffness past what the node's inertia carries are left out); the preconditioner is a banded
Cholesky factor of the Hessian at the head of a physics step, kept over the steps after it until the iterations it
fails to save pass what a new one costs (``REFACTOR_CG``): the preconditioner sets how fast the solve converges, not
what it converges to. Three launches a step: the head Hessian into the band and its factor (one CUDA block a world, its
diagonal blocks inverted, stored in float16 with its rows scaled by the diagonal's root), each only where the factor is
due, then the substeps.

The pads (``pair``): two faces, each a foam over a rigid core, press the sheet and neither pulls. The cells they
overlap are sampled over the part the faces cover (NSM x NSM points laid evenly over it, so the samples follow the
faces' edge), the sample's offset from the pair's mid-plane taken from its cell's corners with the shape functions, and
what it presses distributed back to them with the same weights. A sample at offset d is c + d deep into face A's foam
and c - d into face B's; a face's pressure is the foam's spring (``foam_stiffness``) over ``foam_thickness`` of depth, then
the core's (``clamp_stiffness``), with a damper on the rate. The compression c is solved in each substep's first Newton
iterations so the two faces' mean load is the grip force N MuJoCo reads between the shim and the second finger: at
100 N over a few mm of bite the foam is bottomed out and the core holds. A bite then carries a moment of at most about
N times its length, the faces' load going to the two ends of it, and the sheet turns in the pads past it. In the plane
the covered nodes hang on bristle springs to anchors in the pair's frame, shared by their covered area, damped on each
node's velocity against the pads' and capped at 2 mu N (the two faces' friction on the grip force N), dragged when the
load passes it.

A bilinear cell cannot be flat over part of itself and free over the rest, so a bite shorter than the mesh's cell
(10.75 mm on the X1E) is held by the cell's nodes through the shape functions, not by the samples. Against the
Foppl-von Karman reference with an ideal clamp (refined mesh, 2.7 mm elements) the pull and the wrist torque of a lift
agree to 4 percent at bites of 5 mm and more, and fall short by 12 to 16 percent at a 2.7 mm bite. That is the reference's
limit, not the shell's: its ideal clamp also pulls, so it carries a moment of 0.46 N m where faces that only push carry
0.27 N m at 100 N.

The obstacles: sixteen points to a cell against each shape, pressed out along the surface's normal with a spring per
area, a dashpot critical for the point's mass and Coulomb friction regularized below ``OBSTACLE_SLIP_TIME``.

The columns of the mesh may differ in width (``PlateSpec.front_spacing``): along x each column of cells has its own width,
the bending's second difference, the cells' areas and masses, the magnet's cells, the slopes and the membrane's shape
gradients take it, and the rows keep one spacing. The uniform sheet is the case of equal widths.

Nodes may also be *driven*: a driven node follows a prescribed track over the step and its reaction (what the rest of
the sheet puts on it) is read out. That is the kinematic pinch of the reference.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import warp as wp

from robosimstudio_materials.magnetic_plate.grid import CELL_NE, CELL_NW, CELL_SE, CELL_SW, PlateGrid, plate_grid
from robosimstudio_materials.magnetic_plate.spec import MagnetSpec, PlateSpec

__all__ = [
    "MAX_OBSTACLES",
    "MAX_PLANES",
    "N_OUT",
    "OBSTACLE_SLIP_TIME",
    "OBSTACLE_STRIDE",
    "OUT_ATTACHED",
    "OUT_BED_LOAD",
    "OUT_CONTACT",
    "OUT_DEPTH",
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
]

OUT_FORCE, OUT_MOMENT, OUT_ZMAX, OUT_ZMIN, OUT_ATTACHED, OUT_PULL, OUT_BED_LOAD = 0, 3, 6, 7, 8, 9, 10
OUT_NONFINITE, OUT_VMAX, OUT_KINETIC = 11, 12, 13
OUT_FOOTPRINT, OUT_HELD_AREA, OUT_GRIP = 16, 21, 22
OUT_CONTACT, OUT_DEPTH = 14, 15
N_OUT = 24
"""Per-world output row: the driven nodes' reaction force [N] and its moment about the world's reference point
[N m] (what the rest of the sheet puts on them, mean over the step), the highest and lowest node in B [m], the area
within one decay length of the bed [m^2], the magnet's total pull [N], the bed's load [N], the count of non-finite
nodes, the fastest node [m/s], the kinetic energy [J], the shapes' contact force [N], the deepest a point of the
sheet stood in a shape's surface this step [m]."""
MAX_OBSTACLES, MAX_PLANES = 16, 8
"""The most shapes a world stages for the sheet in a step, and the most faces a polytope among them keeps. A plate on
the X1E's bed has its two fingers, six stops (two posts, two guides of two pieces each) and the case's inner back panel
(two halves and a block) near it at once, and more of the case once it is lifted: 12 dropped shapes on most steps of a
lift. At most 32 (the step's block of 256 threads clears ``MO * 8`` reaction slots)."""
MAXC = 48
"""The most cells a pad pair presses at once."""
GPAR_SCALARS = 36
"""The scalars at the head of the shared parameter array ``gpar``; the columns' x (high part, low part) and widths follow."""
NODE_STATE = 6
"""Floats of per-node state a world keeps between steps: the pad bristle's held flag and its two anchors, the node's
offset from the pads' mid-plane at the last substep (1e30 for none), the bed bristle's two anchors."""
OBSTACLE_STRIDE = 16 + 4 * MAX_PLANES
OBSTACLE_SLIP_TIME = 7.0e-6
"""The obstacles' friction is ``min(mu fn, 0.3 m |v_t| / OBSTACLE_SLIP_TIME)`` at a point of mass m: Coulomb's law,
and below a slip that small a viscous one."""
NEWTON_FORCE_TOL = 1.0e-5
"""Newton stops when no node's residual is over this [N] ..."""
NEWTON_STEP_TOL = 1.0e-9
"""... or its update moves no node by more than this [m]: float32 rounds a turned sheet's membrane force to about
1e-3 N, out of the force test's reach, and 1e-9 m is what 1e-5 N moves the lightest node's inertia by."""
MAX_NEWTON, MAX_CG, CG_RTOL = 30, 100, 1.0e-3
C_ITERS = 2
"""Newton iterations of a substep that re-solve the pads' compression c; it is held after them."""
REFACTOR_CG = 8
"""A world keeps its factor while the conjugate-gradient iterations past one a Newton iteration, summed over the steps
since the factor and counted from the fewest any of them took, stay under this: what the head Hessian and its factor
cost, in iterations (2.8 ms against 0.32 ms at one world, 10 ms against 1.2 ms at 64)."""
STENCIL = ((0, 0), (-1, 0), (1, 0), (-2, 0), (2, 0), (0, -1), (0, 1), (0, -2), (0, 2), (-1, -1), (1, -1), (-1, 1), (1, 1))  # fmt: skip
"""The bending operator's couplings of a node (i, j) to (i + di, j + dj)."""
RECORD = 80
"""Floats per cell Hessian record (the obstacles' points and the pad's edge points on a cell): the cell, a spare, the
packed lower triangle of its corners' 12 x 12."""
SMEM_OPTIN = 101376
"""Shared memory a block may opt into on the GPUs this runs on (compute 8.6) [bytes]."""

_COMMON = r"""
#define NX __NX__
#define NY __NY__
#define NN (NX * NY)
#define NV (3 * NN)
#define BW __BW__
#define B1 (BW + 1)
#define NPAN __NPAN__
#define NVP (NPAN * 32)
#define BYCOL __BYCOL__
"""

_STEP = r"""
#define BD __BD__
#define NWP (BD / 32)
#define KK ((NN + BD - 1) / BD)
#define H __H__f
#define NO __NO__
#define MO __MO__
#define OS __OS__
#define MAXC __MAXC__
#define GC __GC__
#define CS __CS__
#define REFAC __REFAC__
#define NS __NS__
#define NVA __NVA__
#define RVN __RVN__
#define PAN (32 * B1)
#define RS __RS__
#define NK 13
#define CIT __CIT__
#define NSM 8
#define C_SW 1
#define C_SE 2
#define C_NW 4
#define C_NE 8
typedef float row3[3];
const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
const int base = wid * NN;
const float D = gpar.data[0], nu = gpar.data[1], rt = gpar.data[2], c11 = gpar.data[3], dt = gpar.data[4];
const float tolf = gpar.data[5], tols = gpar.data[6], eta = gpar.data[7];
const float gx = gpar.data[8], gy = gpar.data[9], gz = gpar.data[10];
const float kcA = gpar.data[11], ccA = gpar.data[12], reach = gpar.data[13];
const float mx0 = gpar.data[14], mx1 = gpar.data[15], my0 = gpar.data[16], my1 = gpar.data[17];
const float Y0 = gpar.data[18], cgtol = gpar.data[19];
const float kcl = gpar.data[20], kt1_tot = gpar.data[21], kt2_tot = gpar.data[22], zeta = gpar.data[23];
const float msheet = gpar.data[24], zcl = gpar.data[25];
const float ccl = 2.0f * zcl * sqrtf(kcl * rt);
// the obstacles: stiffness per unit area, half the sheet's thickness, Coulomb friction and its slip time
const float kobs = gpar.data[26], ht = gpar.data[27], muo = gpar.data[28];
// a point inside a shape is pressed out of the face the sheet lies on only if that face is within ``dalign`` of it, and the
// penalty stops growing ``dcap`` in: a pane three millimetres thick and a third of a metre tall is left by its side, and a
// hand driven far into the sheet takes a bounded force, not one that throws the sheet
const float dalign = 0.005f, dcap = 0.004f;
// the pads' foam: stiffness per depth for its first ``tfoam`` of compression, then the rigid core behind it
const float kfoam = gpar.data[29], tfoam = gpar.data[30];
const float bmu = gpar.data[31], kbed = gpar.data[32], tslip = gpar.data[33];
const int maxnewton = (int)gpar.data[34], maxcg = (int)gpar.data[35];
(void)D;
const int nob = nobs_g.data[wid];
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
const float invh = 1.0f / H, hh = 0.5f * H;
const float* eg = edge_g.data + (size_t)wid * 6 * NN;
float* const bw = band_g.data + (size_t)wid * NVP * B1;
const unsigned short* const bhw = (const unsigned short*)bandh_g.data + (size_t)wid * NVP * B1;
const float* const rsw = rsc_g.data + (size_t)wid * NVP;
int* const fac = fac_g.data + 4 * wid;
float* const rec = rec_g.data + (size_t)wid * NN * RS;
float* const hist = hist_g.data + (size_t)wid * 6 * NN;

// shared memory: the iterate's displacement from the substep's head, then either the force pass's velocities and
// forces or the conjugate gradients' direction, its product, the solve's vector and two panels of the factor
extern __shared__ __align__(16) float dyn_[];
float* const sdx = dyn_;
float* const sv = dyn_ + NVA;
float* const sf = dyn_ + 2 * NVA;
float* const sp = dyn_ + NVA;
float* const sAp = dyn_ + 2 * NVA;
float* const rv = dyn_ + 3 * NVA;
unsigned short* const pan = (unsigned short*)(rv + RVN);
__shared__ float xcol[NX], cwd[NX];
__shared__ unsigned char scd[NN], hc[NN];
__shared__ float bsh[NN];
__shared__ float red[NO];
__shared__ int rzmax, rzmin, flag_hist, nrec;
__shared__ float racc[MO * 8], racce[MO * 8];
__shared__ float wred[2][2 * NWP];
__shared__ float ytmp[32], stmp[32];
__shared__ int bx0, bx1, by0, by1, ncl;
__shared__ int cl_id[MAXC];
__shared__ unsigned char cl_st[MAXC * NSM * NSM * 2];
__shared__ float cl_w[MAXC], cl_d0[MAXC * 4], cl_dp[MAXC * 4], cl_d[MAXC * 4], cl_r[MAXC * 4], cl_f[MAXC * 4], cl_K[MAXC * 10], cl_s[4];
__shared__ float cl_c;

for (int e = tid; e < NX; e += BD) { xcol[e] = gpar.data[GC + e]; cwd[e] = gpar.data[GC + 2 * NX + e]; }
for (int e = tid; e < NN; e += BD) scd[e] = (unsigned char)code_g.data[e];
__syncthreads();
// a node's area: a quarter of each of its cells
auto narea = [&](unsigned cd, int i) -> float {
    const float wl = i > 0 ? cwd[i - 1] : 0.0f, wr = cwd[i];
    return 0.25f * H * (wl * (float)(((cd & C_SW) ? 1 : 0) + ((cd & C_NW) ? 1 : 0)) + wr * (float)(((cd & C_SE) ? 1 : 0) + ((cd & C_NE) ? 1 : 0)));
};
auto lft = [&](int id, int i) -> bool { return i > 0 && scd[id - 1] != 0; };
auto rgt = [&](int id, int i) -> bool { return i < NX - 1 && scd[id + 1] != 0; };
auto dwn = [&](int id, int j) -> bool { return j > 0 && scd[id - NX] != 0; };
auto upp = [&](int id, int j) -> bool { return j < NY - 1 && scd[id + NX] != 0; };
// a node's place in the factor's band: down the shorter side first
auto bnode = [&](int id) -> int { const int j = id / NX, i = id - j * NX; return BYCOL ? i * NY + j : id; };
auto is_free = [&](int id) -> bool { return scd[id] != 0 && drive_g.data[base + id] < 0.5f; };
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
// a max that keeps a NaN, so a step that went non-finite stops its Newton loop
auto nmax = [](float a, float b) -> float { return (a > b || a != a) ? a : b; };
// a pad face's pressure at a depth d into its foam surface: the foam's spring over its thickness, then the core's (stiffer) spring
auto face_p = [&](float d) -> float { return d <= 0.0f ? 0.0f : (d <= tfoam ? kfoam * d : kfoam * tfoam + kcl * (d - tfoam)); };
auto face_k = [&](float d) -> float { return d <= 0.0f ? 0.0f : (d <= tfoam ? kfoam : kcl); };

// the signed distance from an obstacle's surface and its outward normal there, in the frame B
auto sdf = [&](const float* o, int kind, float px, float py, float pz, float& nx_, float& ny_, float& nz_) -> float {
    if (kind == 0) {  // a convex polytope: the planes' largest
        const int np = (int)o[7];
        float best = -1.0e30f;
        for (int q = 0; q < np; ++q) {
            const float* pl = o + 16 + 4 * q;
            const float e = pl[0] * px + pl[1] * py + pl[2] * pz - pl[3];
            if (e > best) { best = e; nx_ = pl[0]; ny_ = pl[1]; nz_ = pl[2]; }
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
        if (l > 1.0e-9f) { nx_ = qx / l; ny_ = qy / l; nz_ = qz / l; } else { nx_ = 0.0f; ny_ = 0.0f; nz_ = 1.0f; }
        return l - r;
    }
    float rx = qx - a * ax, ry = qy - a * ay, rz = qz - a * az;  // a cylinder: off its side, off its cap, or both
    const float rho = sqrtf(rx * rx + ry * ry + rz * rz);
    if (rho > 1.0e-9f) { rx /= rho; ry /= rho; rz /= rho; } else { rx = az; ry = ax; rz = ay; }
    const float dr = rho - r, da = fabsf(a) - hl, sa = a >= 0.0f ? 1.0f : -1.0f;
    if (dr > 0.0f && da > 0.0f) {
        const float l = sqrtf(dr * dr + da * da);
        nx_ = (dr * rx + da * sa * ax) / l; ny_ = (dr * ry + da * sa * ay) / l; nz_ = (dr * rz + da * sa * az) / l;
        return l;
    }
    if (dr > da) { nx_ = rx; ny_ = ry; nz_ = rz; return dr; }
    nx_ = sa * ax; ny_ = sa * ay; nz_ = sa * az;
    return da;
};
// the head of the substep's edges: ex(n) runs from node n to n + 1, ey(n) from n to n + NX (float64 differenced)
auto ex = [&](int n, int c) -> float { return eg[6 * n + c]; };
auto ey = [&](int n, int c) -> float { return eg[6 * n + 3 + c]; };
// w_q - w_p at the head of the substep, for the stencil's coupling o of node p, along the edges between them
auto rel = [&](int o, int p, int c) -> float {
    switch (o) {
        case 1: return -ex(p - 1, c);
        case 2: return ex(p, c);
        case 3: return -ex(p - 1, c) - ex(p - 2, c);
        case 4: return ex(p, c) + ex(p + 1, c);
        case 5: return -ey(p - NX, c);
        case 6: return ey(p, c);
        case 7: return -ey(p - NX, c) - ey(p - 2 * NX, c);
        case 8: return ey(p, c) + ey(p + NX, c);
        case 9: return -ex(p - 1, c) - ey(p - 1 - NX, c);
        case 10: return ex(p, c) - ey(p + 1 - NX, c);
        case 11: return -ex(p - 1, c) + ey(p - 1, c);
        default: return ex(p, c) + ey(p + 1, c);
    }
};
auto nbr = [](int o) -> int {
    switch (o) {
        case 1: return -1;
        case 2: return 1;
        case 3: return -2;
        case 4: return 2;
        case 5: return -NX;
        case 6: return NX;
        case 7: return -2 * NX;
        case 8: return 2 * NX;
        case 9: return -1 - NX;
        case 10: return 1 - NX;
        case 11: return -1 + NX;
        case 12: return 1 + NX;
        default: return 0;
    }
};
// block reductions of two values (sum, or max where asked), double-buffered so one barrier does
int wsel = 0;
auto bred2 = [&](float a, float b, bool maxa, bool maxb, float& ra, float& rb) {
    for (int o = 16; o > 0; o >>= 1) {
        const float oa = __shfl_xor_sync(0xffffffffu, a, o), ob = __shfl_xor_sync(0xffffffffu, b, o);
        a = maxa ? nmax(a, oa) : a + oa;
        b = maxb ? nmax(b, ob) : b + ob;
    }
    float* w_ = wred[wsel];
    wsel ^= 1;
    if (lane == 0) { w_[warp] = a; w_[NWP + warp] = b; }
    __syncthreads();
    ra = w_[0]; rb = w_[NWP];
    for (int q = 1; q < NWP; ++q) {
        ra = maxa ? nmax(ra, w_[q]) : ra + w_[q];
        rb = maxb ? nmax(rb, w_[NWP + q]) : rb + w_[NWP + q];
    }
};

for (int e = tid; e < NO; e += BD) red[e] = 0.0f;
for (int e = tid; e < MO * 8; e += BD) racc[e] = 0.0f;
if (tid == 0) { rzmax = (int)0x80800000; rzmin = 0x7f7fffff; flag_hist = 1; }

float vn[KK][3], xo[KK][3], yo[KK][3], dx[KK][3], fr[KK][3], hd[KK][6], cxs[KK][3], crr[KK][3];
float drv[KK], attk[KK], wk[KK], ms[KK], as1[KK], as2[KK], bs1[KK], bs2[KK], nas1[KK], nas2[KK], nbs1[KK], nbs2[KK];
#pragma unroll
for (int k = 0; k < KK; ++k) {
    const int id = tid + k * BD;
    for (int c = 0; c < 3; ++c) { vn[k][c] = 0.0f; xo[k][c] = 0.0f; yo[k][c] = 0.0f; dx[k][c] = 0.0f; fr[k][c] = 0.0f; cxs[k][c] = 0.0f; crr[k][c] = 0.0f; }
    for (int c = 0; c < 6; ++c) hd[k][c] = 0.0f;
    drv[k] = attk[k] = wk[k] = ms[k] = 0.0f;
    as1[k] = as2[k] = bs1[k] = bs2[k] = nas1[k] = nas2[k] = nbs1[k] = nbs2[k] = 0.0f;
    if (id < NN) {
        const unsigned cd = scd[id];
        drv[k] = cd != 0 ? drive_g.data[base + id] : 0.0f;
        ms[k] = cd != 0 ? rt * narea(cd, id % NX) : 0.0f;
        for (int c = 0; c < 3; ++c) vn[k][c] = v_g.data[3 * (base + id) + c];
        bs1[k] = cst_g.data[CS * (base + id) + 4]; bs2[k] = cst_g.data[CS * (base + id) + 5];
    }
}
__syncthreads();
// BDF2 needs the substep before: anything written into the state since this world's last step restarts it with Euler
#pragma unroll
for (int k = 0; k < KK; ++k) {
    const int id = tid + k * BD;
    if (id >= NN) continue;
    for (int c = 0; c < 3; ++c)
        if (u_g.data[3 * (base + id) + c] != uend_g.data[3 * (base + id) + c] || vn[k][c] != vend_g.data[3 * (base + id) + c]) flag_hist = 0;
}
__syncthreads();
// the head Hessian and its factor only where the factor is due: asked for by the last step, or BDF2 restarting
if (mode == 0) {
    const int refac = fac[1] != 0 || flag_hist == 0;
    if (tid == 0) fac[0] = refac;
    if (!refac) return;
}

// ---------------------------------------------------------------- the pads: the cells they cover
// Every cell the pad faces overlap is sampled at NSM x NSM points laid evenly over the part of it the faces cover (the
// cell's box in the pair's frame cut to the faces), so the samples follow the faces' edge: the arm of the couple the
// faces can hold, the distance between the outermost points they press, grows with the bite continuously, not in steps
// of the points' spacing in the cell. A point is kept if it lies in the cell, at its place ``(s, t)`` in it (a byte
// each, 255 for none), and has the area ``cl_w`` of the cell's list entry (``cl_id``). ``wnode`` (in sf) is each node's
// covered area: the integral of its shape function over what the faces cover.
float* const wnode = sf;
if (tid == 0) { bx0 = 0x7f7fffff; bx1 = (int)0x80800000; by0 = 0x7f7fffff; by1 = (int)0x80800000; ncl = 0; }
for (int id = tid; id < NN; id += BD) { wnode[id] = 0.0f; hc[id] = 0; }
__syncthreads();
float held_area = 0.0f;
for (int k = 0; k < KK; ++k) {
    const int id = tid + k * BD;
    if (id >= NN || !(scd[id] & C_NE)) continue;
    float q1c[4], q2c[4];
    float lo1 = 1.0e30f, hi1 = -1.0e30f, lo2 = 1.0e30f, hi2 = -1.0e30f;
    bool near = false;
    for (int q = 0; q < 4; ++q) {
        const int nid = id + (q & 1) + (q >> 1) * NX;
        const int nj = nid / NX, ni = nid - nj * NX;
        const float qx = xcol[ni] + (float)u_g.data[3 * (base + nid) + 0] - cx0;
        const float qy = Y0 + (float)nj * H + (float)u_g.data[3 * (base + nid) + 1] - cy0;
        const float qz = (float)u_g.data[3 * (base + nid) + 2] - cz0;
        q1c[q] = qx * e1x0 + qy * e1y0 + qz * e1z0; q2c[q] = qx * e2x0 + qy * e2y0 + qz * e2z0;
        near = near || fabsf(qx * nx0 + qy * ny0 + qz * nz0) <= gapn;
        lo1 = fminf(lo1, q1c[q]); hi1 = fmaxf(hi1, q1c[q]); lo2 = fminf(lo2, q2c[q]); hi2 = fmaxf(hi2, q2c[q]);
    }
    lo1 = fmaxf(lo1, -padhx); hi1 = fminf(hi1, padhx); lo2 = fmaxf(lo2, -padhy); hi2 = fminf(hi2, padhy);
    if (!(near && hi1 > lo1 && hi2 > lo2)) continue;
    // the box of the cells over the pad, in the pair's frame and clipped to the faces, is the footprint the shim takes
    atomicMin(&bx0, ordered(lo1)); atomicMax(&bx1, ordered(hi1));
    atomicMin(&by0, ordered(lo2)); atomicMax(&by1, ordered(hi2));
    if (!engage) continue;
    float wn_[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    unsigned char sq[NSM * NSM * 2];
    int cnt = 0;
    const float d1 = (hi1 - lo1) / (float)NSM, d2 = (hi2 - lo2) / (float)NSM;
    const float dA = d1 * d2;
    for (int sa = 0; sa < NSM; ++sa) {
        const float Q1 = lo1 + ((float)sa + 0.5f) * d1;
        for (int sb = 0; sb < NSM; ++sb) {
            const float Q2 = lo2 + ((float)sb + 0.5f) * d2;
            // the point's place in the cell: Newton on the cell's bilinear map from (s, t) to the pair's frame
            float s_ = 0.5f, t_ = 0.5f;
            for (int it = 0; it < 4; ++it) {
                const float n0 = (1.0f - s_) * (1.0f - t_), n1 = s_ * (1.0f - t_), n2 = (1.0f - s_) * t_, n3 = s_ * t_;
                const float r1 = n0 * q1c[0] + n1 * q1c[1] + n2 * q1c[2] + n3 * q1c[3] - Q1;
                const float r2 = n0 * q2c[0] + n1 * q2c[1] + n2 * q2c[2] + n3 * q2c[3] - Q2;
                const float a11 = (1.0f - t_) * (q1c[1] - q1c[0]) + t_ * (q1c[3] - q1c[2]), a12 = (1.0f - s_) * (q1c[2] - q1c[0]) + s_ * (q1c[3] - q1c[1]);
                const float a21 = (1.0f - t_) * (q2c[1] - q2c[0]) + t_ * (q2c[3] - q2c[2]), a22 = (1.0f - s_) * (q2c[2] - q2c[0]) + s_ * (q2c[3] - q2c[1]);
                const float det = a11 * a22 - a12 * a21;
                if (fabsf(det) < 1.0e-12f) break;
                s_ -= (a22 * r1 - a12 * r2) / det;
                t_ -= (a11 * r2 - a21 * r1) / det;
            }
            const bool in = s_ >= 0.0f && s_ <= 1.0f && t_ >= 0.0f && t_ <= 1.0f;
            sq[(sa * NSM + sb) * 2 + 0] = in ? (unsigned char)(s_ * 254.0f + 0.5f) : (unsigned char)255;
            sq[(sa * NSM + sb) * 2 + 1] = in ? (unsigned char)(t_ * 254.0f + 0.5f) : (unsigned char)255;
            if (!in) continue;
            ++cnt;
            wn_[0] += (1.0f - s_) * (1.0f - t_); wn_[1] += s_ * (1.0f - t_); wn_[2] += (1.0f - s_) * t_; wn_[3] += s_ * t_;
        }
    }
    if (cnt == 0 || (float)cnt * dA < 1.0e-6f * H * H) continue;
    const int slot = atomicAdd(&ncl, 1);
    if (slot >= MAXC) continue;
    cl_id[slot] = id;
    cl_w[slot] = dA;
    hc[id] = 1;
    for (int e = 0; e < NSM * NSM * 2; ++e) cl_st[slot * NSM * NSM * 2 + e] = sq[e];
    for (int q = 0; q < 4; ++q) atomicAdd(&wnode[id + (q & 1) + (q >> 1) * NX], wn_[q] * dA);
}
__syncthreads();
const int ncl_ = min(ncl, MAXC);
#pragma unroll
for (int k = 0; k < KK; ++k) {
    const int id = tid + k * BD;
    if (id >= NN) continue;
    const unsigned cd = scd[id];
    float att = 0.0f, a1 = 0.0f, a2 = 0.0f;
    if (cd != 0) {
        const float w = wnode[id];
        wk[k] = w;
        att = cst_g.data[CS * (base + id) + 0];
        a1 = cst_g.data[CS * (base + id) + 1];
        a2 = cst_g.data[CS * (base + id) + 2];
        const bool hold = engage && w > 1.0e-4f * H * H;
        if (hold && att < 0.5f) {
            // a node that has come under the pads: its bristle's anchor is where it is
            const int j = id / NX, i = id - j * NX;
            const float rx = xcol[i] + (float)u_g.data[3 * (base + id) + 0] - cx0;
            const float ry = Y0 + (float)j * H + (float)u_g.data[3 * (base + id) + 1] - cy0;
            const float rz = (float)u_g.data[3 * (base + id) + 2] - cz0;
            att = 1.0f; a1 = rx * e1x0 + ry * e1y0 + rz * e1z0; a2 = rx * e2x0 + ry * e2y0 + rz * e2z0;
        }
        if (!hold) att = 0.0f;
        if (att > 0.5f) held_area += w;
    }
    attk[k] = att; as1[k] = a1; as2[k] = a2;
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
const bool hist_ok = flag_hist != 0;
const float d1g = 2.0f * zeta * sqrtf(kt1_tot * msheet), d2g = 2.0f * zeta * sqrtf(kt2_tot * msheet);

// ---------------------------------------------------------------- the membrane's cell
// The cell's corners a (sw), b (se), c (ne), d (nw); its edges from the substep's head plus the iterate's displacement.
// Without ``pc`` its force on the corners goes to ``o``; with it, the product of its PSD Hessian with ``pc``.
auto mem_cell = [&](int id, const float* pc, float* o) {
    const int a = id, bb = id + 1, cc = id + NX + 1, dd = id + NX;
    const float cwc = cwd[id % NX], invcx = 1.0f / cwc, hx4 = 0.25f * H, hy4 = 0.25f * cwc;
    float dxA[3], dxB[3], dyA[3], dyB[3], pxA[3], pxB[3], pyA[3], pyB[3];
#pragma unroll
    for (int c = 0; c < 3; ++c) {
        dxA[c] = (ex(a, c) + (sdx[3 * bb + c] - sdx[3 * a + c])) * invcx;
        dxB[c] = (ex(dd, c) + (sdx[3 * cc + c] - sdx[3 * dd + c])) * invcx;
        dyA[c] = (ey(a, c) + (sdx[3 * dd + c] - sdx[3 * a + c])) * invh;
        dyB[c] = (ey(bb, c) + (sdx[3 * cc + c] - sdx[3 * bb + c])) * invh;
        if (pc) {
            pxA[c] = (pc[3 + c] - pc[c]) * invcx; pxB[c] = (pc[6 + c] - pc[9 + c]) * invcx;
            pyA[c] = (pc[9 + c] - pc[c]) * invh; pyB[c] = (pc[6 + c] - pc[3 + c]) * invh;
        }
    }
    for (int e = 0; e < 12; ++e) o[e] = 0.0f;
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
            if (!pc) {
#pragma unroll
                for (int c = 0; c < 3; ++c) {
                    P1[c] = F1[c] * S11 + F2[c] * S12;
                    P2[c] = F1[c] * S12 + F2[c] * S22;
                }
            } else {
                // the material part, and the geometric part on the stress's tensile part only
                float q1[3], q2[3];
#pragma unroll
                for (int c = 0; c < 3; ++c) { q1[c] = (1.0f - t) * pxA[c] + t * pxB[c]; q2[c] = (1.0f - s) * pyA[c] + s * pyB[c]; }
                const float a1 = F1[0] * q1[0] + F1[1] * q1[1] + F1[2] * q1[2];
                const float a2 = F2[0] * q2[0] + F2[1] * q2[1] + F2[2] * q2[2];
                const float a3 = F2[0] * q1[0] + F2[1] * q1[1] + F2[2] * q1[2] + F1[0] * q2[0] + F1[1] * q2[1] + F1[2] * q2[2];
                const float dS11 = c11 * (a1 + nu * a2), dS22 = c11 * (nu * a1 + a2), dS12 = 0.5f * c11 * (1.0f - nu) * a3;
                const float mm = 0.5f * (S11 + S22), dd_ = sqrtf(0.25f * (S11 - S22) * (S11 - S22) + S12 * S12);
                const float l1 = mm + dd_, l2 = mm - dd_;
                float p11 = S11, p12 = S12, p22 = S22;
                if (l1 <= 0.0f) { p11 = p12 = p22 = 0.0f; }
                else if (l2 < 0.0f) {
                    const float sc = l1 / (l1 - l2);
                    p11 = sc * (S11 - l2); p12 = sc * S12; p22 = sc * (S22 - l2);
                }
#pragma unroll
                for (int c = 0; c < 3; ++c) {
                    P1[c] = F1[c] * dS11 + F2[c] * dS12 + p11 * q1[c] + p12 * q2[c];
                    P2[c] = F1[c] * dS12 + F2[c] * dS22 + p12 * q1[c] + p22 * q2[c];
                }
            }
            const float sg = pc ? 1.0f : -1.0f;
            // shape-function slopes: a (1-s)(1-t), b s(1-t), c s t, d (1-s) t
            const float das = -(1.0f - t), dat = -(1.0f - s), dbs = (1.0f - t), dbt = -s;
            const float dcs = t, dct = s, dds = -t, ddt = (1.0f - s);
#pragma unroll
            for (int c = 0; c < 3; ++c) {
                o[c] += sg * (hx4 * P1[c] * das + hy4 * P2[c] * dat);
                o[3 + c] += sg * (hx4 * P1[c] * dbs + hy4 * P2[c] * dbt);
                o[6 + c] += sg * (hx4 * P1[c] * dcs + hy4 * P2[c] * dct);
                o[9 + c] += sg * (hx4 * P1[c] * dds + hy4 * P2[c] * ddt);
            }
        }
    }
};

// ---------------------------------------------------------------- the bed's contact: the part of a cell over the pad
// The bed's contact is the trapezoid rule over each cell's part on the pad: a quarter of that part's area at each of its
// corners. The part is the pad's rectangle cut from the cell's box (its corners' mean sides), in the cell's own coordinates
// s along x and t along y; an end is exactly 0 or 1 where the pad does not cut that side, so a corner of the part is one
// of the cell's nodes exactly when both of its coordinates are. The rest lie on the pad's edge.
auto corner_xy = [&](int n, float& x, float& y) {
    const int nj = n / NX, ni = n - nj * NX;
    x = xcol[ni] + (float)u_g.data[3 * (base + n) + 0] + sdx[3 * n + 0];
    y = Y0 + (float)nj * H + (float)u_g.data[3 * (base + n) + 1] + sdx[3 * n + 1];
};
auto pad_part = [&](const float* X, const float* Yc, float& s0, float& s1, float& t0, float& t1) {
    const float xa = 0.5f * (X[0] + X[2]), xb = 0.5f * (X[1] + X[3]), ya = 0.5f * (Yc[0] + Yc[1]), yb = 0.5f * (Yc[2] + Yc[3]);
    const float iw = 1.0f / fmaxf(xb - xa, 1.0e-9f), ih = 1.0f / fmaxf(yb - ya, 1.0e-9f);
    s0 = xa >= mx0 ? 0.0f : (mx0 - xa) * iw; s1 = xb <= mx1 ? 1.0f : (mx1 - xa) * iw;
    t0 = ya >= my0 ? 0.0f : (my0 - ya) * ih; t1 = yb <= my1 ? 1.0f : (my1 - ya) * ih;
};

// ---------------------------------------------------------------- the forces at the iterate
// sdx holds the iterate's displacement from the substep's head and sv its velocity. Every node's force goes to fr, the
// Hessian's node-local 3 x 3 to hd (xx yy zz xy xz yz), the pads' faces' to cl_K, the cells' points (the pad's edge, obstacles) to records
float tn[3] = {0.0f, 0.0f, 1.0f}, te1[3] = {1.0f, 0.0f, 0.0f}, te2[3] = {0.0f, 1.0f, 0.0f}, tcx = cx0, tcy = cy0, tcz = cz0;
float hstep = dt, tnow = 0.0f;
float acFe[3], acMe[3], pull_e = 0.0f, bed_e = 0.0f, dep_e = 0.0f;
auto eval = [&](bool hess, bool solve_c) {
    for (int e = tid; e < NV; e += BD) sf[e] = 0.0f;
    for (int e = tid; e < NN; e += BD) bsh[e] = 0.0f;
    if (tid < MO * 8) racce[tid] = 0.0f;
    if (tid == 0) nrec = 0;
    for (int c = 0; c < 3; ++c) { acFe[c] = 0.0f; acMe[c] = 0.0f; }
    pull_e = 0.0f; bed_e = 0.0f; dep_e = 0.0f;
    if (engage && tid < ncl_) {
        const int cid = cl_id[tid];
        for (int q = 0; q < 4; ++q) {
            const int nq = cid + (q & 1) + (q >> 1) * NX;
            const float dl = cl_d0[tid * 4 + q] + sdx[3 * nq] * tn[0] + sdx[3 * nq + 1] * tn[1] + sdx[3 * nq + 2] * tn[2];
            const float dp = cl_dp[tid * 4 + q];
            cl_d[tid * 4 + q] = dl;
            cl_r[tid * 4 + q] = dp < 1.0e29f ? (dl - dp) / dt : 0.0f;
            cl_f[tid * 4 + q] = 0.0f;
        }
        for (int e = 0; e < 10; ++e) cl_K[tid * 10 + e] = 0.0f;
    }
    __syncthreads();
    // the membrane
    for (int k = 0; k < KK; ++k) {
        const int id = tid + k * BD;
        if (id >= NN || !(scd[id] & C_NE)) continue;
        float o[12];
        mem_cell(id, nullptr, o);
        const int nd_[4] = {id, id + 1, id + NX + 1, id + NX};
        for (int q = 0; q < 4; ++q)
            for (int c = 0; c < 3; ++c) atomicAdd(&sf[3 * nd_[q] + c], o[3 * q + c]);
    }
    // the clamp: each covered cell's samples press the sheet out of the two faces. A sample at offset delta from the
    // mid-plane is at depth c + delta into face A's foam and c - delta into face B's; each pushes back with the foam's then
    // the core's spring and a damper on the rate, and neither pulls. The compression c is solved first, in a substep's
    // first Newton iterations, so the two faces' mean load is the grip force N.
    if (engage && ncl_ > 0) {
        if (solve_c) {
            for (int it = 0; it < 4; ++it) {
                if (tid == 0) { cl_s[0] = 0.0f; cl_s[1] = 0.0f; }
                __syncthreads();
                float s0 = 0.0f, s1 = 0.0f;
                for (int item = tid; item < ncl_ * NSM; item += BD) {
                    const int slot = item / NSM, sb = item - slot * NSM;
                    const float* dq = cl_d + slot * 4;
                    const float w = cl_w[slot];
                    for (int sa = 0; sa < NSM; ++sa) {
                        const unsigned char* st = cl_st + ((slot * NSM + sa) * NSM + sb) * 2;
                        if (st[0] == 255) continue;
                        const float s_ = (float)st[0] * (1.0f / 254.0f), t_ = (float)st[1] * (1.0f / 254.0f);
                        const float dl = (1.0f - s_) * (1.0f - t_) * dq[0] + s_ * (1.0f - t_) * dq[1] + (1.0f - s_) * t_ * dq[2] + s_ * t_ * dq[3];
                        s0 += 0.5f * w * (face_p(cl_c + dl) + face_p(cl_c - dl));
                        s1 += 0.5f * w * (face_k(cl_c + dl) + face_k(cl_c - dl));
                    }
                }
                atomicAdd(&cl_s[0], s0); atomicAdd(&cl_s[1], s1);
                __syncthreads();
                if (tid == 0) cl_c = fminf(fmaxf(cl_c + (Ngrip - cl_s[0]) / fmaxf(cl_s[1], 1.0e-3f * kfoam * held_total), 0.0f), 0.05f);
                __syncthreads();
            }
        }
        for (int item = tid; item < ncl_ * NSM; item += BD) {
            const int slot = item / NSM, sb = item - slot * NSM;
            const float* dq = cl_d + slot * 4;
            const float* rq = cl_r + slot * 4;
            const float w = cl_w[slot];
            float F4[4] = {0.0f, 0.0f, 0.0f, 0.0f}, K10[10] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            for (int sa = 0; sa < NSM; ++sa) {
                const unsigned char* st = cl_st + ((slot * NSM + sa) * NSM + sb) * 2;
                if (st[0] == 255) continue;
                const float s_ = (float)st[0] * (1.0f / 254.0f), t_ = (float)st[1] * (1.0f / 254.0f);
                const float n4[4] = {(1.0f - s_) * (1.0f - t_), s_ * (1.0f - t_), (1.0f - s_) * t_, s_ * t_};
                const float dl = n4[0] * dq[0] + n4[1] * dq[1] + n4[2] * dq[2] + n4[3] * dq[3];
                const float rate = n4[0] * rq[0] + n4[1] * rq[1] + n4[2] * rq[2] + n4[3] * rq[3];
                float pa = face_p(cl_c + dl), pb = face_p(cl_c - dl);
                if (pa > 0.0f) pa = fmaxf(pa + ccl * rate, 0.0f);
                if (pb > 0.0f) pb = fmaxf(pb - ccl * rate, 0.0f);
                const float fq = (pb - pa) * w;
                for (int q = 0; q < 4; ++q) F4[q] += n4[q] * fq;
                if (hess) {
                    const float kw = ((pa > 0.0f ? face_k(cl_c + dl) + ccl / dt : 0.0f) + (pb > 0.0f ? face_k(cl_c - dl) + ccl / dt : 0.0f)) * w;
                    int e = 0;
                    for (int q = 0; q < 4; ++q)
                        for (int r = q; r < 4; ++r) K10[e++] += n4[q] * n4[r] * kw;
                }
            }
            for (int q = 0; q < 4; ++q) atomicAdd(&cl_f[slot * 4 + q], F4[q]);
            if (hess) for (int e = 0; e < 10; ++e) atomicAdd(&cl_K[slot * 10 + e], K10[e]);
        }
        __syncthreads();
        if (tid < ncl_) {
            const int cid = cl_id[tid];
            for (int q = 0; q < 4; ++q) {
                const int nq = cid + (q & 1) + (q >> 1) * NX;
                const float fq = cl_f[tid * 4 + q];
                const float fx = fq * tn[0], fy = fq * tn[1], fz = fq * tn[2];
                atomicAdd(&sf[3 * nq + 0], fx); atomicAdd(&sf[3 * nq + 1], fy); atomicAdd(&sf[3 * nq + 2], fz);
                // the pair takes the opposite of what the node was given, about its centre at the head of the physics step
                const int nj = nq / NX, ni = nq - nj * NX;
                const float rx = xcol[ni] + (float)u_g.data[3 * (base + nq) + 0] + sdx[3 * nq + 0] - cx0;
                const float ry = Y0 + (float)nj * H + (float)u_g.data[3 * (base + nq) + 1] + sdx[3 * nq + 1] - cy0;
                const float rz = (float)u_g.data[3 * (base + nq) + 2] + sdx[3 * nq + 2] - cz0;
                acFe[0] -= fx; acFe[1] -= fy; acFe[2] -= fz;
                acMe[0] -= ry * fz - rz * fy;
                acMe[1] -= rz * fx - rx * fz;
                acMe[2] -= rx * fy - ry * fx;
            }
        }
    }
    // ---------------------------------------------------------------- points on the cells: the pad's edge and the obstacles
    // The corners of a cell's part over the pad that lie on the pad's edge press up out of the bed as a node does, at the
    // cell's bilinear blend of its corners' heights and velocities: a spring and a damper of the bed's per area times the
    // corner's quarter of the part, the push to the cell's corners by the blend's weights, and the friction that the push
    // can hold added to theirs (``bsh``). A bilinear cell is lowest over a rectangle at one of its corners, so no part of the
    // sheet sinks into the pad: a tab or a lip that stands past the pad's edge rests on that edge.
    // The obstacles: sixteen points to a cell (thirds, its edges included, the trapezoid rule's weights), at the cell's
    // bilinear blend of its corners in 3D. A point within half the sheet's thickness of a face the sheet lies on (one turned
    // within 45 degrees of its own normal), or at a side wall's surface, presses out along the surface's normal with a
    // spring of ``kobs`` per area, a dashpot critical for its mass share and Coulomb friction. A finger's face (``o[15]``,
    // its own softer stiffness) does not press the cells the pair holds. What the points press goes to the cell's corners by
    // their weights, and the opposite to the obstacle; the cell's Hessian (corners sw, se, nw, ne) to a record.
    {
        const float wq[4] = {1.0f / 6.0f, 1.0f / 3.0f, 1.0f / 3.0f, 1.0f / 6.0f};
        for (int k = 0; k < KK; ++k) {
            const int id = tid + k * BD;
            if (id >= NN || !(scd[id] & C_NE)) continue;
            int nid[4];
            float P[4][3];
            float lo[3] = {1.0e30f, 1.0e30f, 1.0e30f}, hi[3] = {-1.0e30f, -1.0e30f, -1.0e30f};
            const bool heldc = hc[id] != 0;
            const float cell_w = cwd[id % NX];
            for (int q = 0; q < 4; ++q) {
                nid[q] = id + (q & 1) + (q >> 1) * NX;
                const int nj = nid[q] / NX, ni = nid[q] - nj * NX;
                P[q][0] = xcol[ni] + (float)u_g.data[3 * (base + nid[q]) + 0] + sdx[3 * nid[q] + 0];
                P[q][1] = Y0 + (float)nj * H + (float)u_g.data[3 * (base + nid[q]) + 1] + sdx[3 * nid[q] + 1];
                P[q][2] = (float)u_g.data[3 * (base + nid[q]) + 2] + sdx[3 * nid[q] + 2];
                for (int c = 0; c < 3; ++c) { lo[c] = fminf(lo[c], P[q][c]); hi[c] = fmaxf(hi[c], P[q][c]); }
            }
            const float t1x = P[1][0] - P[0][0] + P[3][0] - P[2][0], t1y = P[1][1] - P[0][1] + P[3][1] - P[2][1], t1z = P[1][2] - P[0][2] + P[3][2] - P[2][2];
            const float t2x = P[2][0] - P[0][0] + P[3][0] - P[1][0], t2y = P[2][1] - P[0][1] + P[3][1] - P[1][1], t2z = P[2][2] - P[0][2] + P[3][2] - P[1][2];
            float sx = t1y * t2z - t1z * t2y, sy = t1z * t2x - t1x * t2z, sz = t1x * t2y - t1y * t2x;
            const float sl = sqrtf(sx * sx + sy * sy + sz * sz) + 1.0e-30f;
            sx /= sl; sy /= sl; sz /= sl;
            // which of the cell's sides are the sheet's edge (no cell beyond them), and the cell's unit tangents
            const bool bw_ = !(scd[id] & C_NW), bs = !(scd[id] & C_SE), be = !(scd[id + 1] & C_NE), bn = !(scd[id + NX] & C_NE);
            const float lu = sqrtf(t1x * t1x + t1y * t1y + t1z * t1z) + 1.0e-30f, lv = sqrtf(t2x * t2x + t2y * t2y + t2z * t2z) + 1.0e-30f;
            float Kc[78];
            bool anyk = false;
#pragma unroll
            for (int e = 0; e < 78; ++e) Kc[e] = 0.0f;
            if (lo[2] < 0.0f) {
                const float X[4] = {P[0][0], P[1][0], P[2][0], P[3][0]}, Yc[4] = {P[0][1], P[1][1], P[2][1], P[3][1]};
                float s0, s1, t0, t1;
                pad_part(X, Yc, s0, s1, t0, t1);
                const float w = 0.25f * (s1 - s0) * (t1 - t0) * cell_w * H;
                for (int q = 0; q < 4 && s1 > s0 && t1 > t0; ++q) {
                    const float s_ = (q & 1) ? s1 : s0, t_ = (q & 2) ? t1 : t0;
                    if ((s_ == 0.0f || s_ == 1.0f) && (t_ == 0.0f || t_ == 1.0f)) continue;
                    const float wn[4] = {(1.0f - s_) * (1.0f - t_), s_ * (1.0f - t_), (1.0f - s_) * t_, s_ * t_};
                    float zp = 0.0f, vz = 0.0f;
                    for (int r = 0; r < 4; ++r) { zp += wn[r] * P[r][2]; vz += wn[r] * sv[3 * nid[r] + 2]; }
                    if (zp >= 0.0f) continue;
                    const float fe = kcA * w * (-zp), fn = fe - ccA * w * vz;
                    if (fn <= 0.0f) continue;
                    for (int r = 0; r < 4; ++r) { atomicAdd(&sf[3 * nid[r] + 2], wn[r] * fn); atomicAdd(&bsh[nid[r]], wn[r] * fe); }
                    bed_e += fn;
                    if (hess) {
                        const float kn = (kcA + ccA / hstep) * w;
                        anyk = true;
#pragma unroll
                        for (int a = 0; a < 4; ++a)
#pragma unroll
                            for (int b = 0; b <= a; ++b) Kc[(3 * a + 2) * (3 * a + 3) / 2 + 3 * b + 2] += wn[a] * wn[b] * kn;
                    }
                }
            }
            for (int ob = 0; ob < nob; ++ob) {
                const float* o = obs_g.data + (wid * MO + ob) * OS;
                const int kind = (int)o[6], np = kind == 0 ? (int)o[7] : 0;
                const bool finger = o[15] > 0.0f;
                const float kar = finger ? fminf(o[15], kobs) : kobs;
                const float mg = ht + (finger ? tfoam : 0.0f);  // a finger's foam stands out of its core by tfoam
                if (finger && heldc) continue;
                if (lo[0] > o[1] + mg || hi[0] < o[0] - mg || lo[1] > o[3] + mg || hi[1] < o[2] - mg || lo[2] > o[5] + mg || hi[2] < o[4] - mg) continue;
                bool apart = false;
                for (int q = 0; q < np && !apart; ++q) {
                    const float* pl = o + 16 + 4 * q;
                    float mn = 1.0e30f;
                    for (int c = 0; c < 4; ++c) mn = fminf(mn, pl[0] * P[c][0] + pl[1] * P[c][1] + pl[2] * P[c][2] - pl[3] - mg);
                    apart = mn > 0.0f;
                }
                if (apart) continue;
                for (int sv_ = 0; sv_ < 4; ++sv_) {
                    for (int su = 0; su < 4; ++su) {
                        const float uu = (float)su * (1.0f / 3.0f), tt = (float)sv_ * (1.0f / 3.0f);
                        const float wn[4] = {(1.0f - uu) * (1.0f - tt), uu * (1.0f - tt), (1.0f - uu) * tt, uu * tt};
                        float p[3] = {0.0f, 0.0f, 0.0f}, vs[3] = {0.0f, 0.0f, 0.0f};
                        for (int q = 0; q < 4; ++q)
                            for (int c = 0; c < 3; ++c) { p[c] += wn[q] * P[q][c]; vs[c] += wn[q] * sv[3 * nid[q] + c]; }
                        float nx_ = 0.0f, ny_ = 0.0f, nz_ = 1.0f;
                        float sd = sdf(o, kind, p[0], p[1], p[2], nx_, ny_, nz_);
                        if (sd < 0.0f && kind == 0) {
                            // a point inside a polytope is pressed out of the face the sheet lies on (one turned within 45 degrees of
                            // its normal), not the nearest: a lip sunk into the edge of a shelf would otherwise be pushed along the
                            // shelf's end face, off it
                            float ba = -1.0e30f, ax_ = 0.0f, ay_ = 0.0f, az_ = 0.0f;
                            for (int q = 0; q < np; ++q) {
                                const float* pl = o + 16 + 4 * q;
                                const float e = pl[0] * p[0] + pl[1] * p[1] + pl[2] * p[2] - pl[3];
                                if (fabsf(pl[0] * sx + pl[1] * sy + pl[2] * sz) > 0.7071f && e > ba) { ba = e; ax_ = pl[0]; ay_ = pl[1]; az_ = pl[2]; }
                            }
                            if (ba >= -dalign) { sd = ba; nx_ = ax_; ny_ = ay_; nz_ = az_; }
                            // a point on the sheet's edge can also leave backwards, out of a side face its edge runs into (one
                            // turned more than 135 degrees from the edge's outward direction), and takes the shorter way out: a
                            // post standing a millimetre over the bed stops the edge that meets it instead of lifting it onto its top
                            const float wu = su == 0 && bw_ ? -1.0f / lu : su == 3 && be ? 1.0f / lu : 0.0f;
                            const float wv = sv_ == 0 && bs ? -1.0f / lv : sv_ == 3 && bn ? 1.0f / lv : 0.0f;
                            const float ox_ = wu * t1x + wv * t2x, oy_ = wu * t1y + wv * t2y, oz_ = wu * t1z + wv * t2z;
                            float eb = -1.0e30f, kx_ = 0.0f, ky_ = 0.0f, kz_ = 0.0f;
                            for (int q = 0; q < np; ++q) {
                                const float* pl = o + 16 + 4 * q;
                                const float e = pl[0] * p[0] + pl[1] * p[1] + pl[2] * p[2] - pl[3];
                                if (pl[0] * ox_ + pl[1] * oy_ + pl[2] * oz_ < -0.7071f && fabsf(pl[0] * sx + pl[1] * sy + pl[2] * sz) <= 0.7071f && e > eb) { eb = e; kx_ = pl[0]; ky_ = pl[1]; kz_ = pl[2]; }
                            }
                            if (-eb < (fabsf(nx_ * sx + ny_ * sy + nz_ * sz) > 0.7071f ? ht : 0.0f) - sd) { sd = eb; nx_ = kx_; ny_ = ky_; nz_ = kz_; }
                        }
                        const float eo = fabsf(nx_ * sx + ny_ * sy + nz_ * sz) > 0.7071f ? ht : 0.0f;
                        // the depth into the surface the sheet meets: a finger's foam, its core tfoam behind
                        float d = eo - sd + (finger ? tfoam : 0.0f);
                        if (d <= 0.0f) continue;
                        dep_e = fmaxf(dep_e, d - (finger ? tfoam : 0.0f));
                        d = fminf(d, dcap + (finger ? tfoam : 0.0f));
                        const float vx = vs[0] - (o[9] + o[13] * p[2] - o[14] * p[1]);
                        const float vy = vs[1] - (o[10] + o[14] * p[0] - o[12] * p[2]);
                        const float vz = vs[2] - (o[11] + o[12] * p[1] - o[13] * p[0]);
                        const float vnn = vx * nx_ + vy * ny_ + vz * nz_;
                        const float area = H * cell_w * wq[su] * wq[sv_], mpt = rt * area;
                        // a finger: the foam's spring over its thickness, then the core's; the damper on the spring in force
                        const bool coreh = finger && d > tfoam;
                        const float kp_ = (coreh ? kobs : kar) * area;
                        const float pd = coreh ? kar * tfoam + kobs * (d - tfoam) : kar * d;
                        const float dmp = sqrtf(kp_ * mpt);
                        const float fn = fmaxf(pd * area - dmp * vnn, 0.0f);
                        float tx = vx - vnn * nx_, ty = vy - vnn * ny_, tz = vz - vnn * nz_;
                        const float tl = sqrtf(tx * tx + ty * ty + tz * tz) + 1.0e-12f;
                        const float ft = fminf(muo * fn, 0.3f * mpt / tslip * tl);
                        const float F[3] = {fn * nx_ - ft * tx / tl, fn * ny_ - ft * ty / tl, fn * nz_ - ft * tz / tl};
                        for (int q = 0; q < 4; ++q)
                            for (int c = 0; c < 3; ++c) atomicAdd(&sf[3 * nid[q] + c], wn[q] * F[c]);
                        float* ra = racce + ob * 8;
                        atomicAdd(&ra[0], -F[0]); atomicAdd(&ra[1], -F[1]); atomicAdd(&ra[2], -F[2]);
                        atomicAdd(&ra[3], -(p[1] * F[2] - p[2] * F[1])); atomicAdd(&ra[4], -(p[2] * F[0] - p[0] * F[2]));
                        atomicAdd(&ra[5], -(p[0] * F[1] - p[1] * F[0])); atomicAdd(&ra[6], fn);
                        if (hess && fn > 0.0f) {
                            // the point's 3 x 3: its spring and dashpot along the normal, the friction's viscous slope across it
                            const float kn = kp_ + dmp / hstep, kt = ft / tl / hstep, nv3[3] = {nx_, ny_, nz_};
                            anyk = true;
#pragma unroll
                            for (int a = 0; a < 12; ++a)
#pragma unroll
                                for (int b = 0; b <= a; ++b)
                                    Kc[a * (a + 1) / 2 + b] += wn[a / 3] * wn[b / 3] * ((a % 3 == b % 3 ? kt : 0.0f) + (kn - kt) * nv3[a % 3] * nv3[b % 3]);
                        }
                    }
                }
            }
            if (anyk) {
                const int slot = atomicAdd(&nrec, 1);
                float* rr = rec + (size_t)slot * RS;
                rr[0] = __int_as_float(id);
#pragma unroll
                for (int e = 0; e < 78; ++e) rr[2 + e] = Kc[e];
            }
        }
    }
    __syncthreads();
    // ---------------------------------------------------------------- each node's own forces
#pragma unroll
    for (int k = 0; k < KK; ++k) {
        const int id = tid + k * BD;
        for (int c = 0; c < 6; ++c) hd[k][c] = 0.0f;
        for (int c = 0; c < 3; ++c) fr[k][c] = 0.0f;
        if (id >= NN || scd[id] == 0) continue;
        const int j = id / NX, i = id - j * NX;
        const unsigned cd = scd[id];
        const float A = narea(cd, i);
        float f[3] = {sf[3 * id], sf[3 * id + 1], sf[3 * id + 2]};
        // the bending and its damper, the operator on w = u + eta v, differenced along the edges to the node's neighbours
        const float* kb = kb_g.data + id * NK;
#pragma unroll
        for (int o = 1; o < NK; ++o) {
            const float K = kb[o];
            if (K == 0.0f) continue;
            const int q = id + nbr(o);
            for (int c = 0; c < 3; ++c)
                f[c] -= K * (rel(o, id, c) + (sdx[3 * q + c] - sdx[3 * id + c]) + eta * (sv[3 * q + c] - sv[3 * id + c]));
        }
        // gravity and the held loads
        f[0] += ms[k] * gx + load_g.data[3 * (base + id) + 0];
        f[1] += ms[k] * gy + load_g.data[3 * (base + id) + 1];
        f[2] += ms[k] * gz + load_g.data[3 * (base + id) + 2];
        // the magnet: the slopes of the node's cell from the edges to its neighbours
        const float z = (float)u_g.data[3 * (base + id) + 2] + dx[k][2];
        auto dzx = [&](int n) -> float { return ex(n, 2) + sdx[3 * (n + 1) + 2] - sdx[3 * n + 2]; };
        auto dzy = [&](int n) -> float { return ey(n, 2) + sdx[3 * (n + NX) + 2] - sdx[3 * n + 2]; };
        const bool lx = lft(id, i), rx = rgt(id, i), ly = dwn(id, j), uy = upp(id, j);
        const float cwl = i > 0 ? cwd[i - 1] : cwd[i], cwr = cwd[i];
        const float slx = (lx && rx) ? (dzx(id) * cwl * cwl + dzx(id - 1) * cwr * cwr) / (cwl * cwr * (cwl + cwr))
                          : (rx ? dzx(id) / cwr : (lx ? dzx(id - 1) / cwl : 0.0f));
        const float sly = (ly && uy) ? (dzy(id) + dzy(id - NX)) * (0.5f * invh)
                          : (uy ? dzy(id) * invh : (ly ? dzy(id - NX) * invh : 0.0f));
        const float px = xcol[i] + (float)u_g.data[3 * (base + id) + 0] + dx[k][0];
        const float py = Y0 + (float)j * H + (float)u_g.data[3 * (base + id) + 1] + dx[k][1];
        // the node's cell: half of each column of cells beside it
        const float hxl = i > 0 ? 0.5f * cwd[i - 1] : 0.0f, hxr = 0.5f * cwd[i];
        float kmv = 0.0f;
        auto piece = [&](float xlo, float xhi, float yd, float yu) -> float {
            const float lox = fmaxf(px + xlo, mx0), hix = fminf(px + xhi, mx1);
            const float loy = fmaxf(py + yd, my0), hiy = fminf(py + yu, my1);
            if (!(hix > lox && hiy > loy)) return 0.0f;
            const float ox = 0.5f * (lox + hix) - px, oy = 0.5f * (loy + hiy) - py, exx = hix - lox, eyy = hiy - loy;
            const float gap = z + slx * ox + sly * oy;
            const float e = -fmaxf(gap, 0.0f) / ell + lnsinhc(slx * exx / (2.0f * ell)) + lnsinhc(sly * eyy / (2.0f * ell));
            const float val = exx * eyy * peff * expf(fminf(e, 0.0f));
            if (gap > 0.0f && e < 0.0f) kmv += val / ell;
            return val;
        };
        float fm = 0.0f;
        if (z <= reach) {
            if (__popc(cd) == 4 || (__popc(cd) < 3 && cd != (C_SE | C_NW) && cd != (C_SW | C_NE))) {
                fm = piece((cd & (C_SW | C_NW)) ? -hxl : 0.0f, (cd & (C_SE | C_NE)) ? hxr : 0.0f,
                           (cd & (C_SW | C_SE)) ? -hh : 0.0f, (cd & (C_NW | C_NE)) ? hh : 0.0f);
            } else {
                if (cd & C_SW) fm += piece(-hxl, 0.0f, -hh, 0.0f);
                if (cd & C_SE) fm += piece(0.0f, hxr, -hh, 0.0f);
                if (cd & C_NW) fm += piece(-hxl, 0.0f, 0.0f, hh);
                if (cd & C_NE) fm += piece(0.0f, hxr, 0.0f, hh);
            }
        }
        f[2] -= fm;
        pull_e += fm;
        // the magnet's own (negative) stiffness, kept only where the node's inertia and the bed outweigh it
        hd[k][2] -= fminf(kmv, 0.5f * ms[k] / (hstep * hstep));
        // the bed: z = 0 is where the plate's own bottom rests on it, over the magnet's rectangle (the pad) only. The node
        // takes a quarter of each of its cells' part over the pad where it is a corner of that part (pad_part); a cell well
        // inside the pad is all on it and one well outside has none
        float Ab = 0.0f;
        if (z < 0.0f) {
            const float m_ = 1.0e-3f, cwl0 = i > 0 ? cwd[i - 1] : 0.0f;
            if (px - cwl0 - m_ >= mx0 && px + cwr + m_ <= mx1 && py - H - m_ >= my0 && py + H + m_ <= my1) Ab = A;
            else if (px - cwl0 - m_ < mx1 && px + cwr + m_ > mx0 && py - H - m_ < my1 && py + H + m_ > my0) {
                // the cells SW, SE, NW, NE of the node, by their own SW node, and the node's corner in each
                const int cells[4] = {id - 1 - NX, id - NX, id - 1, id};
                const unsigned bits[4] = {C_SW, C_SE, C_NW, C_NE};
                for (int q = 0; q < 4; ++q) {
                    if (!(cd & bits[q])) continue;
                    const int c = cells[q];
                    float X[4], Yc[4], s0, s1, t0, t1;
                    for (int r = 0; r < 4; ++r) corner_xy(c + (r & 1) + (r >> 1) * NX, X[r], Yc[r]);
                    pad_part(X, Yc, s0, s1, t0, t1);
                    const bool at_s = (q & 1) ? s0 == 0.0f : s1 == 1.0f, at_t = (q & 2) ? t0 == 0.0f : t1 == 1.0f;
                    if (s1 > s0 && t1 > t0 && at_s && at_t) Ab += 0.25f * (s1 - s0) * (t1 - t0) * cwd[c % NX] * H;
                }
            }
        }
        const float fcr = kcA * Ab * (-z) - ccA * Ab * sv[3 * id + 2];
        if (Ab > 0.0f && fcr > 0.0f) {
            f[2] += fcr;
            bed_e += fcr;
            hd[k][2] += kcA * Ab + ccA * Ab / hstep;
        }
        // the bed's bristle: a spring to its anchor and a damper critical for the node, held to mu times the bed's elastic
        // reaction, the node's own and its share of the pad's edge points'; an anchor pulled past it is dragged to where the
        // spring alone gives the force held
        nbs1[k] = 0.0f; nbs2[k] = 0.0f;
        const float held_bed = kcA * Ab * (-z) + bsh[id];
        if (held_bed > 0.0f && bmu > 0.0f) {
            const float kbn = kbed * A, cbn = 2.0f * sqrtf(kbed * rt) * A;
            const float b1 = bs1[k] + dx[k][0], b2 = bs2[k] + dx[k][1];
            float F1 = -kbn * b1 - cbn * sv[3 * id], F2 = -kbn * b2 - cbn * sv[3 * id + 1];
            const float cap = bmu * held_bed, mag = sqrtf(F1 * F1 + F2 * F2);
            const float sc = mag > cap ? cap / fmaxf(mag, 1.0e-30f) : 1.0f;
            F1 *= sc; F2 *= sc;
            nbs1[k] = mag > cap ? -F1 / kbn : b1;
            nbs2[k] = mag > cap ? -F2 / kbn : b2;
            f[0] += F1; f[1] += F2;
            hd[k][0] += (kbn + cbn / hstep) * sc;
            hd[k][1] += (kbn + cbn / hstep) * sc;
        }
        // the pair's hold on a node standing between the pads: a bristle spring to its anchor in the pad's plane with a
        // damper on the node's velocity against the pad's, held to what the pads' friction on the node's share of the grip
        // can carry; an anchor that is pulled past it is dragged
        nas1[k] = as1[k]; nas2[k] = as2[k];
        if (attk[k] > 0.5f) {
            const double X = (double)gpar.data[GC + i] + (double)gpar.data[GC + NX + i] + u_g.data[3 * (base + id) + 0];
            const double Yd = (double)Y0 + (double)j * (double)H + u_g.data[3 * (base + id) + 1];
            const double Z = u_g.data[3 * (base + id) + 2];
            const float rx_ = (float)(X - (double)tcx) + dx[k][0], ry_ = (float)(Yd - (double)tcy) + dx[k][1], rz_ = (float)(Z - (double)tcz) + dx[k][2];
            const float p1 = rx_ * te1[0] + ry_ * te1[1] + rz_ * te1[2], p2 = rx_ * te2[0] + ry_ * te2[1] + rz_ * te2[2];
            const float wrx = sv[3 * id] - (vcx + wy * rz_ - wz * ry_);
            const float wry = sv[3 * id + 1] - (vcy + wz * rx_ - wx * rz_);
            const float wrz = sv[3 * id + 2] - (vcz + wx * ry_ - wy * rx_);
            const float v1 = wrx * te1[0] + wry * te1[1] + wrz * te1[2], v2 = wrx * te2[0] + wry * te2[1] + wrz * te2[2];
            const float share = wk[k] / held_total;
            float F1 = -kt1_tot * share * (p1 - as1[k]) - d1g * share * v1;
            float F2 = -kt2_tot * share * (p2 - as2[k]) - d2g * share * v2;
            const float cap = fmu * Ngrip * share, mag = sqrtf(F1 * F1 + F2 * F2);
            const float sc = mag > cap ? cap / fmaxf(mag, 1.0e-30f) : 1.0f;
            F1 *= sc; F2 *= sc;
            if (mag > cap) {
                // the anchor is dragged to where the spring alone would give the force held
                nas1[k] = p1 + (F1 + d1g * share * v1) / (kt1_tot * share);
                nas2[k] = p2 + (F2 + d2g * share * v2) / (kt2_tot * share);
            }
            const float fxn = F1 * te1[0] + F2 * te2[0], fyn = F1 * te1[1] + F2 * te2[1], fzn = F1 * te1[2] + F2 * te2[2];
            f[0] += fxn; f[1] += fyn; f[2] += fzn;
            // what the node gives the pair: the reaction, about the pair's centre at the head of the step
            const float qx = rx_ + (tcx - cx0), qy = ry_ + (tcy - cy0), qz = rz_ + (tcz - cz0);
            acFe[0] -= fxn; acFe[1] -= fyn; acFe[2] -= fzn;
            acMe[0] -= qy * fzn - qz * fyn;
            acMe[1] -= qz * fxn - qx * fzn;
            acMe[2] -= qx * fyn - qy * fxn;
            const float k1 = (kt1_tot * share + d1g * share / hstep) * sc, k2 = (kt2_tot * share + d2g * share / hstep) * sc;
            hd[k][0] += k1 * te1[0] * te1[0] + k2 * te2[0] * te2[0];
            hd[k][1] += k1 * te1[1] * te1[1] + k2 * te2[1] * te2[1];
            hd[k][2] += k1 * te1[2] * te1[2] + k2 * te2[2] * te2[2];
            hd[k][3] += k1 * te1[0] * te1[1] + k2 * te2[0] * te2[1];
            hd[k][4] += k1 * te1[0] * te1[2] + k2 * te2[0] * te2[2];
            hd[k][5] += k1 * te1[1] * te1[2] + k2 * te2[1] * te2[2];
        }
        if (drv[k] > 0.5f) {
            // a driven node reports what the sheet puts on it
            const float rx_ = xcol[i] - refx + (float)u_g.data[3 * (base + id) + 0] + dx[k][0];
            const float ry_ = Y0 + (float)j * H - refy + (float)u_g.data[3 * (base + id) + 1] + dx[k][1];
            const float rz_ = (float)u_g.data[3 * (base + id) + 2] + dx[k][2] - refz;
            acFe[0] += f[0]; acFe[1] += f[1]; acFe[2] += f[2];
            acMe[0] += ry_ * f[2] - rz_ * f[1];
            acMe[1] += rz_ * f[0] - rx_ * f[2];
            acMe[2] += rx_ * f[1] - ry_ * f[0];
        }
        for (int c = 0; c < 3; ++c) fr[k][c] = f[c];
    }
};

// ---------------------------------------------------------------- the Hessian's product and its preconditioner
// A p = M p / h^2 + node-local 3 x 3 + bending (1 + eta / h) + the cells' (membrane, pads' faces, points),
// on the free nodes: a driven node and a node the plate lacks are held where they are
auto apply = [&](row3* ap) {
    for (int e = tid; e < NV; e += BD) sAp[e] = 0.0f;
    __syncthreads();
    for (int k = 0; k < KK; ++k) {
        const int id = tid + k * BD;
        if (id >= NN || !(scd[id] & C_NE)) continue;
        const int nd_[4] = {id, id + 1, id + NX + 1, id + NX};
        float pc[12], o[12];
        for (int q = 0; q < 4; ++q)
            for (int c = 0; c < 3; ++c) pc[3 * q + c] = sp[3 * nd_[q] + c];
        mem_cell(id, pc, o);
        for (int q = 0; q < 4; ++q)
            for (int c = 0; c < 3; ++c) atomicAdd(&sAp[3 * nd_[q] + c], o[3 * q + c]);
    }
    if (engage && tid < ncl_) {
        const int cid = cl_id[tid];
        float pn[4];
        for (int q = 0; q < 4; ++q) {
            const int nq = cid + (q & 1) + (q >> 1) * NX;
            pn[q] = sp[3 * nq] * tn[0] + sp[3 * nq + 1] * tn[1] + sp[3 * nq + 2] * tn[2];
        }
        const float* K = cl_K + tid * 10;
        const float o4[4] = {K[0] * pn[0] + K[1] * pn[1] + K[2] * pn[2] + K[3] * pn[3], K[1] * pn[0] + K[4] * pn[1] + K[5] * pn[2] + K[6] * pn[3],
                             K[2] * pn[0] + K[5] * pn[1] + K[7] * pn[2] + K[8] * pn[3], K[3] * pn[0] + K[6] * pn[1] + K[8] * pn[2] + K[9] * pn[3]};
        for (int q = 0; q < 4; ++q) {
            const int nq = cid + (q & 1) + (q >> 1) * NX;
            for (int c = 0; c < 3; ++c) atomicAdd(&sAp[3 * nq + c], o4[q] * tn[c]);
        }
    }
    for (int r = tid; r < nrec; r += BD) {
        const float* rr = rec + (size_t)r * RS;
        const int id = __float_as_int(rr[0]);
        float pc[12], o[12];
        for (int q = 0; q < 4; ++q)
            for (int c = 0; c < 3; ++c) { pc[3 * q + c] = sp[3 * (id + (q & 1) + (q >> 1) * NX) + c]; o[3 * q + c] = 0.0f; }
#pragma unroll
        for (int a = 0; a < 12; ++a)
#pragma unroll
            for (int b = 0; b <= a; ++b) {
                const float K = rr[2 + a * (a + 1) / 2 + b];
                o[a] += K * pc[b];
                if (b < a) o[b] += K * pc[a];
            }
        for (int q = 0; q < 4; ++q)
            for (int c = 0; c < 3; ++c) atomicAdd(&sAp[3 * (id + (q & 1) + (q >> 1) * NX) + c], o[3 * q + c]);
    }
    __syncthreads();
    const float bf = 1.0f + eta / hstep;
#pragma unroll
    for (int k = 0; k < KK; ++k) {
        const int id = tid + k * BD;
        for (int c = 0; c < 3; ++c) ap[k][c] = 0.0f;
        if (id >= NN || scd[id] == 0 || drv[k] > 0.5f) continue;
        const float md = ms[k] / (hstep * hstep);
        const float p0 = sp[3 * id], p1 = sp[3 * id + 1], p2 = sp[3 * id + 2];
        ap[k][0] = sAp[3 * id] + md * p0 + hd[k][0] * p0 + hd[k][3] * p1 + hd[k][4] * p2;
        ap[k][1] = sAp[3 * id + 1] + md * p1 + hd[k][3] * p0 + hd[k][1] * p1 + hd[k][5] * p2;
        ap[k][2] = sAp[3 * id + 2] + md * p2 + hd[k][4] * p0 + hd[k][5] * p1 + hd[k][2] * p2;
        const float* kb = kb_g.data + id * NK;
#pragma unroll
        for (int o = 1; o < NK; ++o) {
            const float K = kb[o];
            if (K == 0.0f) continue;
            const int q = id + nbr(o);
            for (int c = 0; c < 3; ++c) ap[k][c] += bf * K * (sp[3 * q + c] - sp[3 * id + c]);
        }
    }
};

// the factor's panels, 32 columns of the band, into shared memory with cp.async
auto cp16 = [](void* s, const void* g) {
    unsigned sa;
    asm volatile("{ .reg .u64 t; cvta.to.shared.u64 t, %1; cvt.u32.u64 %0, t; }" : "=r"(sa) : "l"(s));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(sa), "l"(g));
};
auto fetch = [&](int P) {
    unsigned short* dst = pan + (P & 1) * PAN;
    const unsigned short* src = bhw + (size_t)P * PAN;
    for (int e = tid; e < PAN / 8; e += BD) cp16(dst + 8 * e, src + 8 * e);
    asm volatile("cp.async.commit_group;" ::);
};
auto h2f = [](unsigned short u) -> float { float f; asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(u)); return f; };
auto landed = [&]() { asm volatile("cp.async.wait_group 0;" ::); __syncthreads(); };
// z = S (L' L'^T)^-1 S r with L' = S L in float16, S = diag(A)^-1/2: the factor's diagonal blocks are stored inverted,
// so a panel's own solve is a product
auto precond = [&](row3* z) {
    fetch(0);
    for (int e = NV + tid; e < RVN; e += BD) rv[e] = 0.0f;
#pragma unroll
    for (int k = 0; k < KK; ++k) {
        const int id = tid + k * BD;
        if (id >= NN) continue;
        const int d0 = 3 * bnode(id);
        for (int c = 0; c < 3; ++c) rv[d0 + c] = crr[k][c] * rsw[d0 + c];
    }
    const int row = tid >> 3, grp = tid & 7;
    for (int P = 0; P < NPAN; ++P) {
        landed();
        if (P + 1 < NPAN) fetch(P + 1);
        const unsigned short* Lb = pan + (P & 1) * PAN;
        const int J = P * 32;
        if (tid < 256) {
            float s = 0.0f;
#pragma unroll
            for (int a = 0; a < 4; ++a) {
                const int p = 4 * grp + a;
                if (p <= row) s += h2f(Lb[p * B1 + (row - p)]) * rv[J + p];
            }
            s += __shfl_xor_sync(0xffffffffu, s, 4);
            s += __shfl_xor_sync(0xffffffffu, s, 2);
            s += __shfl_xor_sync(0xffffffffu, s, 1);
            if (grp == 0) ytmp[row] = s;
        }
        __syncthreads();
        if (tid < 32) rv[J + tid] = ytmp[tid];
        for (int i = tid; i < BW; i += BD) {
            float s = 0.0f;
            const int p0 = max(0, 32 + i - BW);
#pragma unroll 8
            for (int p = p0; p < 32; ++p) s += h2f(Lb[p * B1 + 32 + i - p]) * ytmp[p];
            rv[J + 32 + i] -= s;
        }
    }
    for (int P = NPAN - 1; P >= 0; --P) {
        landed();
        if (P > 0) fetch(P - 1);
        const unsigned short* Lb = pan + (P & 1) * PAN;
        const int J = P * 32;
        if (tid < 256) {
            float s = 0.0f;
            for (int kk = 32 - row + grp; kk <= BW; kk += 8) s += h2f(Lb[row * B1 + kk]) * rv[J + row + kk];
            s += __shfl_xor_sync(0xffffffffu, s, 4);
            s += __shfl_xor_sync(0xffffffffu, s, 2);
            s += __shfl_xor_sync(0xffffffffu, s, 1);
            if (grp == 0) stmp[row] = s;
        }
        __syncthreads();
        float x = 0.0f;
        if (tid < 256) {
#pragma unroll
            for (int a = 0; a < 4; ++a) {
                const int kk = grp + 8 * a;
                if (kk < 32 - row) x += h2f(Lb[row * B1 + kk]) * (rv[J + row + kk] - stmp[row + kk]);
            }
            x += __shfl_xor_sync(0xffffffffu, x, 4);
            x += __shfl_xor_sync(0xffffffffu, x, 2);
            x += __shfl_xor_sync(0xffffffffu, x, 1);
        }
        __syncthreads();
        if (tid < 256 && grp == 0) rv[J + row] = x;
    }
    __syncthreads();
#pragma unroll
    for (int k = 0; k < KK; ++k) {
        const int id = tid + k * BD;
        const bool fr_ = id < NN && scd[id] != 0 && drv[k] < 0.5f;
        const int d0 = id < NN ? 3 * bnode(id) : 0;
        for (int c = 0; c < 3; ++c) z[k][c] = fr_ ? rv[d0 + c] * rsw[d0 + c] : 0.0f;
    }
};

// ---------------------------------------------------------------- the substeps
float acF[3] = {0.0f, 0.0f, 0.0f}, acM[3] = {0.0f, 0.0f, 0.0f};
float pull = 0.0f, bedl = 0.0f, maxdep = 0.0f;
int newton_total = 0, cg_total = 0;
const int nsub = mode == 0 ? 1 : NS;
for (int s = 0; s < nsub; ++s) {
    const bool bdf = hist_ok || s > 0;
    hstep = bdf ? (2.0f / 3.0f) * dt : dt;
    tnow = (float)(s + 1) * dt;
    pair_frame(tnow, tn, te1, te2);
    tcx = cx0 + vcx * tnow; tcy = cy0 + vcy * tnow; tcz = cz0 + vcz * tnow;
    const float ih2 = 1.0f / (hstep * hstep);
    // the head of the substep: its edges, the history's offsets, the predictor
#pragma unroll
    for (int k = 0; k < KK; ++k) {
        const int id = tid + k * BD;
        if (id >= NN) continue;
        const int j = id / NX, i = id - j * NX;
        for (int c = 0; c < 3; ++c) {
            const double u0 = u_g.data[3 * (base + id) + c];
            edge_g.data[(size_t)wid * 6 * NN + 6 * id + c] = i < NX - 1 ? (float)(u_g.data[3 * (base + id + 1) + c] - u0) : 0.0f;
            edge_g.data[(size_t)wid * 6 * NN + 6 * id + 3 + c] = j < NY - 1 ? (float)(u_g.data[3 * (base + id + NX) + c] - u0) : 0.0f;
            const float hdu = bdf ? hist[3 * id + c] : 0.0f, hv = bdf ? hist[3 * NN + 3 * id + c] : 0.0f;
            const float vh = bdf ? (4.0f * vn[k][c] - hv) * (1.0f / 3.0f) : vn[k][c];
            xo[k][c] = bdf ? hdu * (1.0f / 3.0f) : 0.0f;
            yo[k][c] = xo[k][c] + hstep * vh;
            if (scd[id] == 0) dx[k][c] = 0.0f;
            else if (drv[k] > 0.5f) {
                const double t0 = tg0.data[3 * (base + id) + c], t1 = tg1.data[3 * (base + id) + c];
                dx[k][c] = (float)(t0 + (t1 - t0) * ((double)(s + 1) / (double)NS) - u0);
            } else dx[k][c] = dt * vn[k][c];
            sdx[3 * id + c] = dx[k][c];
        }
    }
    // the pads' covered cells: their corners' offsets from the pair's mid-plane at the end of the substep, in float64 (the
    // offsets are 1e-4 m of a position of 0.1 m, and 1e-8 m of a stiff clamp is a force), and at the substep before
    if (engage && tid < ncl_) {
        const int cid = cl_id[tid];
        for (int q = 0; q < 4; ++q) {
            const int nid = cid + (q & 1) + (q >> 1) * NX;
            const int nj = nid / NX, ni = nid - nj * NX;
            const double px = (double)gpar.data[GC + ni] + (double)gpar.data[GC + NX + ni] + u_g.data[3 * (base + nid) + 0];
            const double py = (double)Y0 + (double)nj * (double)H + u_g.data[3 * (base + nid) + 1];
            const double pz = u_g.data[3 * (base + nid) + 2];
            const double cxd = (double)cx0 + (double)vcx * (double)tnow, cyd = (double)cy0 + (double)vcy * (double)tnow, czd = (double)cz0 + (double)vcz * (double)tnow;
            cl_d0[tid * 4 + q] = (float)((px - cxd) * (double)tn[0] + (py - cyd) * (double)tn[1] + (pz - czd) * (double)tn[2]);
            cl_dp[tid * 4 + q] = cst_g.data[CS * (base + nid) + 3];
        }
    }
    if (s == 0 && tid == 0) {
        // the faces' compression to start from: the flat sheet's
        const float pm = Ngrip / held_total;
        cl_c = (kfoam > 0.0f && pm <= kfoam * tfoam) ? pm / kfoam : tfoam + (pm - kfoam * tfoam) / kcl;
    }
    __syncthreads();
    auto velocities = [&]() {
#pragma unroll
        for (int k = 0; k < KK; ++k) {
            const int id = tid + k * BD;
            if (id < NN) for (int c = 0; c < 3; ++c) sv[3 * id + c] = (dx[k][c] - xo[k][c]) / hstep;
        }
        __syncthreads();
    };
    if (mode == 0) {
        // ------------------------------------------------------------ the head Hessian into the band
        velocities();
        eval(true, true);
        for (int e = tid; e < NVP * B1; e += BD) bw[e] = 0.0f;
        __syncthreads();
        auto badd = [&](int ga, int gb, float val) {
            if (ga < gb) { const int t_ = ga; ga = gb; gb = t_; }
            atomicAdd(&bw[(size_t)gb * B1 + (ga - gb)], val);
        };
        const float bf = 1.0f + eta / hstep;
#pragma unroll
        for (int k = 0; k < KK; ++k) {
            const int id = tid + k * BD;
            if (id >= NN) continue;
            const int d0 = 3 * bnode(id);
            if (scd[id] == 0) { for (int c = 0; c < 3; ++c) badd(d0 + c, d0 + c, 1.0f); continue; }
            if (drv[k] > 0.5f) { for (int c = 0; c < 3; ++c) badd(d0 + c, d0 + c, ms[k] * ih2); continue; }
            const float* kb = kb_g.data + id * NK;
            const float md = ms[k] * ih2 + bf * kb[0];
            for (int c = 0; c < 3; ++c) badd(d0 + c, d0 + c, md + hd[k][c]);
            badd(d0 + 1, d0, hd[k][3]); badd(d0 + 2, d0, hd[k][4]); badd(d0 + 2, d0 + 1, hd[k][5]);
    #pragma unroll
        for (int o = 1; o < NK; ++o) {
                const float K = kb[o];
                if (K == 0.0f) continue;
                const int q = id + nbr(o);
                if (!is_free(q) || bnode(q) < bnode(id)) continue;
                for (int c = 0; c < 3; ++c) badd(3 * bnode(q) + c, d0 + c, bf * K);
            }
        }
        for (int d = NV + tid; d < NVP; d += BD) bw[(size_t)d * B1] = 1.0f;
        // the membrane's cells, column by column of their 12 x 12
        for (int k = 0; k < KK; ++k) {
            const int id = tid + k * BD;
            if (id >= NN || !(scd[id] & C_NE)) continue;
            const int nd_[4] = {id, id + 1, id + NX + 1, id + NX};
            bool fq[4];
            for (int q = 0; q < 4; ++q) fq[q] = is_free(nd_[q]);
            for (int b = 0; b < 12; ++b) {
                if (!fq[b / 3]) continue;
                float pc[12], o[12];
                for (int e = 0; e < 12; ++e) pc[e] = e == b ? 1.0f : 0.0f;
                mem_cell(id, pc, o);
                const int gb = 3 * bnode(nd_[b / 3]) + b % 3;
                for (int a = 0; a < 12; ++a) {
                    if (!fq[a / 3]) continue;
                    const int ga = 3 * bnode(nd_[a / 3]) + a % 3;
                    if (ga >= gb) atomicAdd(&bw[(size_t)gb * B1 + (ga - gb)], o[a]);
                }
            }
        }
        // the pads' faces: K_n (4 x 4 over the corners) on the pair's normal
        if (engage && tid < ncl_) {
            const int cid = cl_id[tid];
            const float* K = cl_K + tid * 10;
            const int ix[4][4] = {{0, 1, 2, 3}, {1, 4, 5, 6}, {2, 5, 7, 8}, {3, 6, 8, 9}};
            for (int a = 0; a < 12; ++a) {
                const int na = cid + ((a / 3) & 1) + ((a / 3) >> 1) * NX;
                if (!is_free(na)) continue;
                const int ga = 3 * bnode(na) + a % 3;
                for (int b = 0; b < 12; ++b) {
                    const int nb = cid + ((b / 3) & 1) + ((b / 3) >> 1) * NX;
                    if (!is_free(nb)) continue;
                    const int gb = 3 * bnode(nb) + b % 3;
                    if (ga >= gb) atomicAdd(&bw[(size_t)gb * B1 + (ga - gb)], K[ix[a / 3][b / 3]] * tn[a % 3] * tn[b % 3]);
                }
            }
        }
        // the cells' points
        for (int r = tid; r < nrec; r += BD) {
            const float* rr = rec + (size_t)r * RS;
            const int id = __float_as_int(rr[0]);
            for (int a = 0; a < 12; ++a) {
                const int na = id + ((a / 3) & 1) + ((a / 3) >> 1) * NX;
                if (!is_free(na)) continue;
                for (int b = 0; b <= a; ++b) {
                    const int nb = id + ((b / 3) & 1) + ((b / 3) >> 1) * NX;
                    if (!is_free(nb)) continue;
                    badd(3 * bnode(na) + a % 3, 3 * bnode(nb) + b % 3, rr[2 + a * (a + 1) / 2 + b]);
                }
            }
        }
        break;
    }
    // ---------------------------------------------------------------- Newton
    bool done = false;
    int it = 0;
    for (; it < maxnewton; ++it) {
        velocities();
        eval(true, it < CIT);
        float rl = 0.0f, dum;
#pragma unroll
        for (int k = 0; k < KK; ++k) {
            const int id = tid + k * BD;
            const bool fr_ = id < NN && scd[id] != 0 && drv[k] < 0.5f;
            for (int c = 0; c < 3; ++c) {
                const float R = fr_ ? ms[k] * (dx[k][c] - yo[k][c]) * ih2 - fr[k][c] : 0.0f;
                crr[k][c] = -R;
                cxs[k][c] = 0.0f;
                rl = nmax(rl, fabsf(R));
            }
        }
        float rmax;
        bred2(rl, 0.0f, true, false, rmax, dum);
        if (rmax != rmax) break;
        if (it > 0 && rmax < tolf) { done = true; break; }
        // conjugate gradients on A d = -R from d = 0
        float z[KK][3], ap[KK][3];
        precond(z);
        float rzl = 0.0f;
#pragma unroll
        for (int k = 0; k < KK; ++k) {
            const int id = tid + k * BD;
            if (id >= NN) continue;
            for (int c = 0; c < 3; ++c) { sp[3 * id + c] = z[k][c]; rzl += crr[k][c] * z[k][c]; }
        }
        float rz;
        bred2(rzl, 0.0f, false, false, rz, dum);
        const float r0 = sqrtf(fmaxf(rz, 0.0f));
        int ncg = 0;
        for (int cg = 1; cg <= maxcg && r0 > 0.0f; ++cg) {
            ncg = cg;
            apply(ap);
            float pl = 0.0f;
#pragma unroll
            for (int k = 0; k < KK; ++k) {
                const int id = tid + k * BD;
                if (id < NN) for (int c = 0; c < 3; ++c) pl += sp[3 * id + c] * ap[k][c];
            }
            float pAp;
            bred2(pl, 0.0f, false, false, pAp, dum);
            if (!(pAp > 0.0f)) break;
            const float al = rz / pAp;
#pragma unroll
            for (int k = 0; k < KK; ++k) {
                const int id = tid + k * BD;
                if (id < NN) for (int c = 0; c < 3; ++c) { cxs[k][c] += al * sp[3 * id + c]; crr[k][c] -= al * ap[k][c]; }
            }
            precond(z);
            float rzn = 0.0f;
#pragma unroll
            for (int k = 0; k < KK; ++k) for (int c = 0; c < 3; ++c) rzn += crr[k][c] * z[k][c];
            float rzs;
            bred2(rzn, 0.0f, false, false, rzs, dum);
            if (sqrtf(fmaxf(rzs, 0.0f)) < cgtol * r0) break;
            const float be = rzs / rz;
            rz = rzs;
#pragma unroll
            for (int k = 0; k < KK; ++k) {
                const int id = tid + k * BD;
                if (id < NN) for (int c = 0; c < 3; ++c) sp[3 * id + c] = z[k][c] + be * sp[3 * id + c];
            }
        }
        cg_total += ncg;
        float dl = 0.0f;
#pragma unroll
        for (int k = 0; k < KK; ++k) {
            const int id = tid + k * BD;
            if (id >= NN) continue;
            for (int c = 0; c < 3; ++c) { dx[k][c] += cxs[k][c]; sdx[3 * id + c] = dx[k][c]; dl = nmax(dl, fabsf(cxs[k][c])); }
        }
        float dmax;
        bred2(dl, 0.0f, true, false, dmax, dum);
        if (dmax < tols) break;
    }
    if (!done) {
        // the forces at the final iterate, for what the substep reports and commits
        velocities();
        eval(false, false);
    }
    newton_total += min(it + 1, maxnewton);
    // ---------------------------------------------------------------- commit
#pragma unroll
    for (int k = 0; k < KK; ++k) {
        const int id = tid + k * BD;
        if (id >= NN) continue;
        for (int c = 0; c < 3; ++c) {
            hist[3 * id + c] = dx[k][c];
            hist[3 * NN + 3 * id + c] = vn[k][c];
            u_g.data[3 * (base + id) + c] += (double)dx[k][c];
            vn[k][c] = (dx[k][c] - xo[k][c]) / hstep;
        }
        as1[k] = nas1[k]; as2[k] = nas2[k];
        bs1[k] = nbs1[k]; bs2[k] = nbs2[k];
        cst_g.data[CS * (base + id) + 3] = 1.0e30f;
    }
    for (int c = 0; c < 3; ++c) { acF[c] += acFe[c]; acM[c] += acMe[c]; }
    pull = pull_e; bedl = bed_e; maxdep = fmaxf(maxdep, dep_e);
    if (tid < MO * 8) racc[tid] += racce[tid];
    __syncthreads();
    if (engage && tid < ncl_) {
        const int cid = cl_id[tid];
        for (int q = 0; q < 4; ++q) cst_g.data[CS * (base + cid + (q & 1) + (q >> 1) * NX) + 3] = cl_d[tid * 4 + q];
    }
    __syncthreads();
}
if (mode == 0) return;
// ------------------------------------------------------------------ the end of the step: outputs and state
float vmax = 0.0f, ke = 0.0f, zmax = -1.0e30f, zmin = 1.0e30f, att = 0.0f;
int bad = 0;
#pragma unroll
for (int k = 0; k < KK; ++k) {
    const int id = tid + k * BD;
    if (id >= NN) continue;
    const unsigned cd = scd[id];
    for (int c = 0; c < 3; ++c) {
        v_g.data[3 * (base + id) + c] = vn[k][c];
        vend_g.data[3 * (base + id) + c] = vn[k][c];
        uend_g.data[3 * (base + id) + c] = u_g.data[3 * (base + id) + c];
    }
    cst_g.data[CS * (base + id) + 0] = attk[k];
    cst_g.data[CS * (base + id) + 1] = as1[k];
    cst_g.data[CS * (base + id) + 2] = as2[k];
    cst_g.data[CS * (base + id) + 4] = bs1[k]; cst_g.data[CS * (base + id) + 5] = bs2[k];
    if (cd == 0) continue;
    const float A = narea(cd, id % NX);
    const float z = (float)u_g.data[3 * (base + id) + 2];
    const float sp_ = sqrtf(vn[k][0] * vn[k][0] + vn[k][1] * vn[k][1] + vn[k][2] * vn[k][2]);
    if (!isfinite(z) || !isfinite(sp_) || !isfinite((float)u_g.data[3 * (base + id)])) { bad++; continue; }
    vmax = fmaxf(vmax, sp_);
    ke += 0.5f * rt * A * sp_ * sp_;
    zmax = fmaxf(zmax, z);
    zmin = fminf(zmin, z);
    if (z <= ell) att += A;
}
const float inv_n = 1.0f / (float)NS;
atomicAdd(&red[0], acF[0] * inv_n); atomicAdd(&red[1], acF[1] * inv_n); atomicAdd(&red[2], acF[2] * inv_n);
atomicAdd(&red[3], acM[0] * inv_n); atomicAdd(&red[4], acM[1] * inv_n); atomicAdd(&red[5], acM[2] * inv_n);
atomicAdd(&red[8], att);
if (tid == 0) {
    red[22] = Ngrip;
    iters_g.data[2 * wid] = newton_total;
    iters_g.data[2 * wid + 1] = cg_total;
    // the iterations the factor failed to save: past one a Newton iteration, over the fewest since it was taken
    const int e = cg_total - newton_total, emin = fac[0] ? e : min(fac[2], e), acc = fac[0] ? 0 : fac[3] + e - emin;
    fac[2] = emin;
    fac[3] = acc;
    fac[1] = acc > REFAC || !hist_ok;
}
atomicAdd(&red[9], pull);
atomicAdd(&red[10], bedl);
atomicMax((int*)&red[15], __float_as_int(maxdep));
atomicAdd(&red[11], (float)bad);
atomicAdd(&red[13], ke);
atomicMax((int*)&red[12], __float_as_int(vmax));
atomicMax(&rzmax, ordered(zmax));
atomicMin(&rzmin, ordered(zmin));
__syncthreads();
if (tid == 0) { red[6] = __int_as_float(ordered(__int_as_float(rzmax))); red[7] = __int_as_float(ordered(__int_as_float(rzmin))); }
__syncthreads();
if (tid < MO * 6) react_g.data[wid * MO * 6 + tid] = racc[(tid / 6) * 8 + tid % 6] * inv_n;
if (tid == 0) {
    float cs = 0.0f;
    for (int ob = 0; ob < nob; ++ob) cs += racc[ob * 8 + 6];
    out.data[wid * NO + 14] = cs * inv_n;
}
if (tid < NO && tid != 14) out.data[wid * NO + tid] = red[tid];
"""

_FACTOR = r"""
#define NB 8
#define FT 1024
#define CB ((BW + 15) / 16)
#define NWB __NWB__
#define PQ ((NB * B1 + FT - 1) / FT)
// Banded Cholesky in place, one block a world: the band is column-major, band[j][k] = A[j + k][j]. Panels of NB columns
// are factored in a circular window of B + 1 columns held in shared memory (LDL form, then scaled), the trailing
// triangle updated with 4 x 4 register tiles. Then each 32 x 32 diagonal block of L is inverted in place.
extern __shared__ __align__(16) float dyn_[];
float* const win = dyn_;
float* const dsc = win + B1 * B1;
if (fac_g.data[4 * wid] == 0) return;
float* const Aw = band_g.data + (size_t)wid * NVP * B1;
float* const rs = rsc_g.data + (size_t)wid * NVP;
unsigned short* const Hw = (unsigned short*)bandh_g.data + (size_t)wid * NVP * B1;
for (int c = threadIdx.x; c < NVP; c += FT) rs[c] = rsqrtf(Aw[(size_t)c * B1]);
const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
auto load_a = [&](int c, int k) -> float { return c < NVP ? Aw[(size_t)c * B1 + k] : (k == 0 ? 1.0f : 0.0f); };
auto ncols = [](int R) -> int { return (2 * R + 2) < CB ? (2 * R + 2) : CB; };
for (int f = t; f < B1 * B1; f += FT) { const int c = f / B1, k = f - c * B1; win[f] = load_a(c, k); }
__syncthreads();
int sJ = 0;
for (int P = 0; P < NVP / NB; ++P) {
    const int J = P * NB;
    float pre[PQ];
#pragma unroll
    for (int q = 0; q < PQ; ++q) {
        const int f = t + q * FT;
        const int m = f / B1, k = f - (f / B1) * B1;
        pre[q] = f < NB * B1 ? load_a(J + BW + 1 + m, k) : 0.0f;
    }
    // the panel, unscaled
    for (int m = 0; m < NB; ++m) {
        int sp = sJ + m;
        if (sp >= B1) sp -= B1;
        const float* a = win + sp * B1;
        const float d = a[0], inv = 1.0f / d;
        if (t == 0) dsc[m] = rsqrtf(d);
        const int cnt = (NB - 1 - m) * B1;
        for (int f = t; f < cnt; f += FT) {
            const int i = 1 + f / B1, k = f - (f / B1) * B1;
            if (k <= BW - i) {
                int s = sp + i;
                if (s >= B1) s -= B1;
                win[s * B1 + k] -= a[i + k] * (a[i] * inv);
            }
        }
        __syncthreads();
    }
    // scaled; its diagonal block out; the columns entering the window in
#pragma unroll
    for (int q = 0; q < PQ; ++q) {
        const int f = t + q * FT;
        if (f >= NB * B1) break;
        const int m = f / B1, k = f - (f / B1) * B1;
        int s = sJ + m;
        if (s >= B1) s -= B1;
        const int p = J + m;
        const float v = win[s * B1 + k] * dsc[m];
        if (k < NB - m) {
            if (p < NVP) Aw[(size_t)p * B1 + k] = v;
            if (k <= NB - 2 - m) win[s * B1 + k] = pre[q];
        } else {
            win[s * B1 + k] = v;
        }
    }
    __syncthreads();
    // the trailing update, 32 rows by 16 columns a warp
    for (int wb = warp; wb < NWB; wb += FT / 32) {
        int R = 0, C = wb;
        while (C >= ncols(R)) { C -= ncols(R); ++R; }
        const int u0 = 32 * R + (lane & 7), v0 = 16 * C + 4 * (lane >> 3);
        if (v0 > u0 + 24 || u0 >= BW) continue;
        float acc[4][4];
#pragma unroll
        for (int a = 0; a < 4; ++a)
#pragma unroll
            for (int c = 0; c < 4; ++c) acc[a][c] = 0.0f;
#pragma unroll
        for (int m = 0; m < NB; ++m) {
            int sm = sJ + m;
            if (sm >= B1) sm -= B1;
            const float* col = win + sm * B1 + NB - m;
            const int lim = BW - NB + m;
            float lr[4], lc[4];
#pragma unroll
            for (int a = 0; a < 4; ++a) lr[a] = (u0 + 8 * a <= lim) ? col[u0 + 8 * a] : 0.0f;
#pragma unroll
            for (int c = 0; c < 4; ++c) lc[c] = (v0 + c <= lim) ? col[v0 + c] : 0.0f;
#pragma unroll
            for (int a = 0; a < 4; ++a)
#pragma unroll
                for (int c = 0; c < 4; ++c) acc[a][c] = fmaf(lr[a], lc[c], acc[a][c]);
        }
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const int v = v0 + c;
            int sc = sJ + NB + v;
            while (sc >= B1) sc -= B1;
#pragma unroll
            for (int a = 0; a < 4; ++a) {
                const int u = u0 + 8 * a;
                if (u >= v && u < BW) win[sc * B1 + u - v] -= acc[a][c];
            }
        }
    }
    __syncthreads();
    // the rest of the panel out; the entering columns completed
#pragma unroll
    for (int q = 0; q < PQ; ++q) {
        const int f = t + q * FT;
        if (f >= NB * B1) break;
        const int m = f / B1, k = f - (f / B1) * B1;
        int s = sJ + m;
        if (s >= B1) s -= B1;
        const int p = J + m;
        if (k >= NB - m && p < NVP) Aw[(size_t)p * B1 + k] = win[s * B1 + k];
        if (k >= NB - 1 - m) win[s * B1 + k] = pre[q];
    }
    __syncthreads();
    sJ += NB;
    while (sJ >= B1) sJ -= B1;
}
// each 32 x 32 diagonal block inverted in place (lower triangular): a lane a column, by forward substitution
if (warp < 16) {
    float* tile = win + warp * (32 * 33);
    for (int P = warp; P < NPAN; P += 16) {
        const int J = 32 * P;
        for (int q = 0; q < 32; ++q) tile[q * 33 + lane] = q >= lane ? Aw[(size_t)(J + lane) * B1 + (q - lane)] : 0.0f;
        __syncwarp();
        float z[32];
#pragma unroll
        for (int q = 0; q < 32; ++q) {
            float s = q == lane ? 1.0f : 0.0f;
#pragma unroll
            for (int p = 0; p < q; ++p) s -= tile[q * 33 + p] * z[p];
            z[q] = s / tile[q * 33 + q];
        }
#pragma unroll
        for (int q = 0; q < 32; ++q)
            if (q >= lane) Aw[(size_t)(J + lane) * B1 + (q - lane)] = z[q];
        __syncwarp();
    }
}
__syncthreads();
// the factor in float16 for the solves, rows scaled by diag(A)^-1/2: L' = S L, its diagonal blocks' inverses L^-1 S^-1
for (int f = t; f < NVP * B1; f += FT) {
    const int c = f / B1, k = f - c * B1, r = c + k;
    float v = Aw[f];
    v = k < 32 - (c & 31) ? v / rs[c] : (r < NVP ? v * rs[r] : 0.0f);
    unsigned short h;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(v));
    Hw[f] = h;
}
"""


def _bending_stiffness(grid: PlateGrid, plate: PlateSpec) -> np.ndarray:
    """The bending operator as a stiffness table ``(nn, 13)``: node p's coupling to its ``STENCIL`` neighbours, the
    plate theory's Hessian-form finite difference on one coordinate (moments at the nodes, then their gather), made
    symmetric. A node's force is ``-sum_q K_pq (w_q - w_p)``: its rows sum to zero, a rigid motion bends nothing."""
    nx, ny = grid.nx, grid.ny
    nn = nx * ny
    code = grid.code.ravel().astype(np.int64)
    ex = code > 0
    i, j = np.tile(np.arange(nx), ny), np.repeat(np.arange(ny), nx)
    cwd = np.append(grid.cw, grid.cw[-1]).astype(float)
    H, D, nu = plate.spacing, plate.bending_stiffness, plate.poisson_ratio
    area = grid.area.ravel().astype(float)
    exn = np.pad(ex, (nx + 1, nx + 1))

    def has(d):
        return exn[nx + 1 + d : nx + 1 + d + nn]

    lft, rgt = (i > 0) & has(-1), (i < nx - 1) & has(1)
    dwn, upp = (j > 0) & has(-nx), (j < ny - 1) & has(nx)
    invhh = 1.0 / (H * H)
    hl = np.where(i > 0, cwd[np.maximum(i - 1, 0)], 1.0)
    hr = cwd[i]
    bcl, bcr = 2.0 / (hl * (hl + hr)), 2.0 / (hr * (hl + hr))
    ix, jy = lft & rgt, dwn & upp
    w = np.eye(nn)
    wpad = np.zeros((nn + 2 * nx + 2, nn))
    wpad[nx + 1 : nx + 1 + nn] = w

    def sh(d):
        return wpad[nx + 1 + d : nx + 1 + d + nn]

    kxx = np.where(ix[:, None], (sh(-1) - w) * bcl[:, None] + (sh(1) - w) * bcr[:, None], 0.0)
    kyy = np.where(jy[:, None], ((sh(-nx) - w) + (sh(nx) - w)) * invhh, 0.0)
    exx, eyy, both = (ix & ~jy)[:, None], (jy & ~ix)[:, None], (ix & jy)[:, None]
    an = area[:, None]
    mxx = an * np.where(exx, D * (1 - nu * nu) * kxx, D * (kxx + np.where(both, nu * kyy, 0.0)))
    myy = an * np.where(eyy, D * (1 - nu * nu) * kyy, D * (kyy + np.where(both, nu * kxx, 0.0)))
    ne = ((code & CELL_NE) > 0)[:, None]
    mxy = np.where(ne, 2.0 * D * (1 - nu) / (cwd[i] * H)[:, None] * ((w - sh(1)) - (sh(nx) - sh(nx + 1))), 0.0)
    mxx, myy, mxy = (np.where(ex[:, None], m, 0.0) for m in (mxx, myy, mxy))

    def pad(a):
        return np.concatenate([np.zeros((nx + 1, nn)), a, np.zeros((nx + 1, nn))])

    Mx, My, Mxy = pad(mxx), pad(myy), pad(mxy)

    def g(A, d):
        return A[nx + 1 + d : nx + 1 + d + nn]

    F = np.where(((i > 0) & (i < nx - 1))[:, None], (bcl + bcr)[:, None] * mxx, 0.0) + 2.0 * invhh * myy
    bcr_l = np.where(
        i > 1, 2.0 / (cwd[np.maximum(i - 1, 0)] * (cwd[np.maximum(i - 2, 0)] + cwd[np.maximum(i - 1, 0)])), 0.0
    )
    bcl_r = np.where(i < nx - 2, 2.0 / (cwd[i] * (cwd[i] + cwd[np.minimum(i + 1, nx - 1)])), 0.0)
    F -= np.where((i > 1)[:, None], bcr_l[:, None] * g(Mx, -1), 0.0)
    F -= np.where((i < nx - 2)[:, None], bcl_r[:, None] * g(Mx, 1), 0.0)
    F -= np.where((j > 0)[:, None], invhh * g(My, -nx), 0.0)
    F -= np.where((j < ny - 1)[:, None], invhh * g(My, nx), 0.0)
    F -= np.where(ne, mxy, 0.0)
    F += np.where(((code & CELL_NW) > 0)[:, None], g(Mxy, -1), 0.0)
    F += np.where(((code & CELL_SE) > 0)[:, None], g(Mxy, -nx), 0.0)
    F -= np.where(((code & CELL_SW) > 0)[:, None], g(Mxy, -nx - 1), 0.0)
    F = np.where(ex[:, None], F, 0.0)
    K = -0.5 * (F + F.T)
    table = np.zeros((nn, len(STENCIL)), np.float32)
    for o, (di, dj) in enumerate(STENCIL):
        ok = (i + di >= 0) & (i + di < nx) & (j + dj >= 0) & (j + dj < ny)
        p = np.flatnonzero(ok)
        table[p, o] = K[p, p + di + dj * nx]
    P, Q = np.nonzero(np.abs(K) > 1.0e-12 * np.abs(K).max())
    dq = np.stack([Q % nx - P % nx, Q // nx - P // nx], 1)
    if not set(map(tuple, dq.tolist())) <= set(STENCIL):
        raise AssertionError("the bending operator reaches past its stencil")
    return table


@dataclass
class PlateShell:
    """``nworld`` sheets and the launches that step them.

    The state is ``u``, each node's displacement from the lattice it was laid on [m, float64] and ``v``. Per-world
    inputs, written before :meth:`step`: ``drive`` (1 for a node that follows ``track0`` to ``track1`` over the step, 0
    for a free one), ``track0`` and ``track1`` (the driven nodes' displacements at the step's start and end, float64),
    ``wpar`` (pressure, decay, the moment reference point). Per-world outputs: ``out``, one row of ``OUT_*`` slots.

    The pads' faces are a foam (``foam_stiffness`` per depth over ``foam_thickness``) over a rigid core of
    ``clamp_stiffness``, with ``clamp_damping_ratio`` of the core's critical damping on the rate. ``grip_stiffness`` is
    the in-plane give of the held patch, across and along the pinch.

    ``bed_friction`` is the Coulomb coefficient between the sheet and the bed (0 for none) and ``bed_bristle_stiffness``
    the bristle's spring per area [N/m^3]: a node holds its limit after ``limit / (bristle * area)`` of travel, a
    fraction of a millimetre at the default.

    ``damping`` [s] is the bending damper's time, ``eta``: the bending moments are those of ``u + eta v``, a damping
    ratio of ``eta omega / 2`` on a bending mode of angular frequency ``omega`` and none on a rigid motion. The default
    is the real X1E sheet's ring as it hangs from the pads, 0.0124 of critical at 4.76 Hz; it gives 0.015 at 5.6 Hz and
    0.027 at 10.3 Hz, where the real release ring reads 0.014 to 0.074.

    The factor's band is ``6 n + 2`` wide for ``n`` nodes on the mesh's shorter side, and its window of that squared
    must fit a block's shared memory: up to 25 nodes.
    """

    plate: PlateSpec
    magnet: MagnetSpec
    nworld: int
    physics_dt: float = 2.0e-3
    gravity: tuple[float, float, float] = (0.0, 0.0, -9.81)
    damping: float = 8.3e-4
    bed_stiffness: float = 2.0e6
    block_dim: int = 256
    grip_stiffness: tuple[float, float] = (2.0e4, 5.0e3)
    grip_damping_ratio: float = 0.7
    clamp_stiffness: float = 4.0e11
    clamp_damping_ratio: float = 0.5
    foam_stiffness: float = 2.5e7
    foam_thickness: float = 0.75e-3
    obstacle_stiffness: float = 0.0
    obstacle_friction: float = 0.5
    bed_friction: float = 0.35
    bed_bristle_stiffness: float = 2.0e7
    substeps: int = 8
    device: object = None

    def __post_init__(self) -> None:
        self.grid = plate_grid(self.plate)
        self.nx, self.ny = self.grid.nx, self.grid.ny
        self.nn = self.nx * self.ny
        self.h = self.plate.spacing
        self.dt = self.physics_dt / self.substeps
        self.by_column = self.ny <= self.nx
        self.band = 6 * min(self.nx, self.ny) + 2
        if 4 * ((self.band + 1) ** 2 + 8) + 4 * 1024 > SMEM_OPTIN:
            raise ValueError(
                f"the plate's {self.nx} x {self.ny} nodes give the implicit step's factor a band of {self.band}, and its "
                f"window of {self.band + 1}^2 floats does not fit a block's shared memory: at most 25 nodes on the shorter side"
            )
        nv = 3 * self.nn
        self.npan = -(-nv // 32)
        dev, nw, nn = self.device, self.nworld, self.nn
        self.code = wp.array(self.grid.code.ravel().astype(np.int32), dtype=int, device=dev)
        self.u = wp.zeros(nw * nn * 3, dtype=wp.float64, device=dev)
        self.v = wp.zeros(nw * nn * 3, dtype=float, device=dev)
        self.drive = wp.zeros(nw * nn, dtype=float, device=dev)
        self.track0 = wp.zeros(nw * nn * 3, dtype=wp.float64, device=dev)
        self.track1 = wp.zeros(nw * nn * 3, dtype=wp.float64, device=dev)
        self.wpar = wp.zeros(nw * 8, dtype=float, device=dev)
        self.gpar = wp.zeros(GPAR_SCALARS + 3 * self.nx, dtype=float, device=dev)
        self.out = wp.zeros(nw * N_OUT, dtype=float, device=dev)
        self.pair = wp.zeros(nw * 32, dtype=float, device=dev)
        self.obstacles = wp.zeros(nw * MAX_OBSTACLES * OBSTACLE_STRIDE, dtype=float, device=dev)
        self.nobs = wp.zeros(nw, dtype=int, device=dev)
        self.react = wp.zeros(nw * MAX_OBSTACLES * 6, dtype=float, device=dev)
        self.clamp = wp.zeros(nw * nn * NODE_STATE, dtype=float, device=dev)
        self.load = wp.zeros(nw * nn * 3, dtype=float, device=dev)
        # the substeps' history and the state they last left (BDF2 restarts when something else wrote it), the head
        # edges, the factor's band, the cells' Hessian records, the bending's stiffness table
        self.hist = wp.zeros(nw * nn * 6, dtype=float, device=dev)
        self.uend = wp.zeros(nw * nn * 3, dtype=wp.float64, device=dev)
        self.vend = wp.zeros(nw * nn * 3, dtype=float, device=dev)
        self.edge = wp.zeros(nw * nn * 6, dtype=float, device=dev)
        self.bandm = wp.zeros(nw * 32 * self.npan * (self.band + 1), dtype=float, device=dev)
        self.bandh = wp.zeros(nw * 32 * self.npan * (self.band + 1), dtype=wp.float16, device=dev)
        self.rsc = wp.zeros(nw * 32 * self.npan, dtype=float, device=dev)
        self.fac = wp.ones(nw * 4, dtype=int, device=dev)
        self.rec = wp.zeros(nw * nn * RECORD, dtype=float, device=dev)
        self.kb = wp.zeros(nn * len(STENCIL), dtype=float, device=dev)
        self.iters = wp.zeros(nw * 2, dtype=int, device=dev)
        self.write_parameters()
        self._step, self._factor = _make_kernels(self)
        self.rest = self._rest()
        self.reset()

    def _rest(self) -> np.ndarray:
        X, Y = self.grid.node_coordinates()
        return np.stack([X, Y, np.zeros_like(X)], -1).reshape(-1, 3)

    def write_parameters(self) -> None:
        """Push the specs' live fields into the arrays the kernels re-read each launch."""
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
        _, Y = self.grid.node_coordinates()
        g = np.zeros(GPAR_SCALARS + 3 * self.nx, np.float32)
        g[:GPAR_SCALARS] = [
            p.bending_stiffness, nu, a_area, p.youngs_modulus * p.thickness / (1.0 - nu * nu), self.dt, NEWTON_FORCE_TOL,
            NEWTON_STEP_TOL, self.damping, *self.gravity, self.bed_stiffness, 0.5 * crit, m.reach, x0, x1, y0,
            y1, Y[0, 0], CG_RTOL, self.clamp_stiffness, *self.grip_stiffness, self.grip_damping_ratio, p.mass,
            self.clamp_damping_ratio, self.obstacle_stiffness or self.bed_stiffness, 0.5 * p.contact_thickness,
            self.obstacle_friction, self.foam_stiffness, self.foam_thickness, self.bed_friction,
            self.bed_bristle_stiffness, OBSTACLE_SLIP_TIME, MAX_NEWTON, MAX_CG,
        ]  # fmt: skip
        # the columns: each node's x as two floats (the lattice's place is needed to better than a float32 gives at 0.14 m),
        # and the width of the column of cells to its right
        xs = self.grid.xs
        hi = xs.astype(np.float32)
        g[GPAR_SCALARS : GPAR_SCALARS + self.nx] = hi
        g[GPAR_SCALARS + self.nx : GPAR_SCALARS + 2 * self.nx] = (xs - hi.astype(np.float64)).astype(np.float32)
        g[GPAR_SCALARS + 2 * self.nx : GPAR_SCALARS + 3 * self.nx] = np.append(self.grid.cw, self.grid.cw[-1]).astype(
            np.float32
        )
        wp.copy(self.gpar, wp.array(g, dtype=float, device=self.device))
        kb = _bending_stiffness(self.grid, p)
        wp.copy(self.kb, wp.array(kb.ravel(), dtype=float, device=self.device))
        self.fac.fill_(1)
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
        sel = np.ones(self.nworld, bool) if worlds is None else np.asarray(worlds, bool)
        for arr, dtype, value in (
            (self.u, wp.float64, 0.0),
            (self.v, float, 0.0),
            (self.drive, float, 0.0),
            (self.clamp, float, 0.0),
            (self.load, float, 0.0),
            (self.uend, wp.float64, np.nan),
            (self.fac, int, 1),
        ):
            a = arr.numpy().reshape(self.nworld, -1)
            a[sel] = value
            wp.copy(arr, wp.array(a.ravel(), dtype=dtype, device=self.device))

    def positions(self) -> np.ndarray:
        """``(nworld, ny, nx, 3)`` node positions in B [m] (nodes the plate lacks stay where they were laid)."""
        u = self.u.numpy().reshape(self.nworld, self.ny, self.nx, 3)
        return u + self.rest.reshape(1, self.ny, self.nx, 3)

    def step(self) -> None:
        """One physics step of every world: the head Hessian into the band and its factor where they are due, the substeps."""
        inputs = [
            self.u, self.v, self.drive, self.track0, self.track1, self.wpar, self.gpar, self.code, self.pair,
            self.clamp, self.load, self.obstacles, self.nobs, self.react, self.out, self.hist, self.uend, self.vend,
            self.edge, self.bandm, self.bandh, self.rsc, self.fac, self.rec, self.kb, self.iters,
        ]  # fmt: skip
        dim, dev = [self.nworld], self.device
        wp.launch_tiled(self._step, dim=dim, inputs=[*inputs, 0], block_dim=self.block_dim, device=dev)
        wp.launch_tiled(
            self._factor, dim=dim, inputs=[self.bandm, self.bandh, self.rsc, self.fac], block_dim=1024, device=dev
        )
        wp.launch_tiled(self._step, dim=dim, inputs=[*inputs, 1], block_dim=self.block_dim, device=dev)


def _make_kernels(sh: PlateShell):
    nx, ny, nn, block, b1 = sh.nx, sh.ny, sh.nn, sh.block_dim, sh.band + 1
    if block % 32 or block < 256:
        raise ValueError(f"the shell's block_dim must be a multiple of 32 and at least 256, got {block}")
    nv = 3 * nn
    nva = -(-nv // 4) * 4
    rvn = -(-(32 * sh.npan + b1 + 32) // 4) * 4
    dyn = 3 * nva + rvn + 32 * b1
    nwb = sum(min(2 * r + 2, -(-sh.band // 16)) for r in range(-(-sh.band // 32)))
    common = (
        _COMMON.replace("__NX__", str(nx))
        .replace("__NY__", str(ny))
        .replace("__BW__", str(sh.band))
        .replace("__NPAN__", str(sh.npan))
        .replace("__BYCOL__", "1" if sh.by_column else "0")
    )
    step_src = common + (
        _STEP.replace("__BD__", str(block))
        .replace("__H__", repr(float(sh.h)))
        .replace("__NO__", str(N_OUT))
        .replace("__MO__", str(MAX_OBSTACLES))
        .replace("__OS__", str(OBSTACLE_STRIDE))
        .replace("__MAXC__", str(MAXC))
        .replace("__GC__", str(GPAR_SCALARS))
        .replace("__CS__", str(NODE_STATE))
        .replace("__REFAC__", str(REFACTOR_CG))
        .replace("__NS__", str(sh.substeps))
        .replace("__NVA__", str(nva))
        .replace("__RVN__", str(rvn))
        .replace("__RS__", str(RECORD))
        .replace("__CIT__", str(C_ITERS))
    )
    factor_src = common + _FACTOR.replace("__NWB__", str(nwb))
    win = b1 * b1 + 8

    @wp.func_native(step_src)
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
        obs_g: wp.array[float],
        nobs_g: wp.array[int],
        react_g: wp.array[float],
        out: wp.array[float],
        hist_g: wp.array[float],
        uend_g: wp.array[wp.float64],
        vend_g: wp.array[float],
        edge_g: wp.array[float],
        band_g: wp.array[float],
        bandh_g: wp.array[wp.float16],
        rsc_g: wp.array[float],
        fac_g: wp.array[int],
        rec_g: wp.array[float],
        kb_g: wp.array[float],
        iters_g: wp.array[int],
        mode: int,
        wid: int,
    ): ...

    @wp.kernel(module="unique", enable_backward=False, launch_bounds=(block, 1))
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
        obs_g: wp.array[float],
        nobs_g: wp.array[int],
        react_g: wp.array[float],
        out: wp.array[float],
        hist_g: wp.array[float],
        uend_g: wp.array[wp.float64],
        vend_g: wp.array[float],
        edge_g: wp.array[float],
        band_g: wp.array[float],
        bandh_g: wp.array[wp.float16],
        rsc_g: wp.array[float],
        fac_g: wp.array[int],
        rec_g: wp.array[float],
        kb_g: wp.array[float],
        iters_g: wp.array[int],
        mode: int,
    ):
        wid = wp.tid()
        # the tile reserves the block's dynamic shared memory, which the snippet addresses itself
        wp.tile_zeros(shape=(dyn,), dtype=float, storage="shared")
        step_block(
            u_g, v_g, drive_g, tg0, tg1, wpar, gpar, code_g, pair_g, cst_g, load_g, obs_g, nobs_g, react_g, out,
            hist_g, uend_g, vend_g, edge_g, band_g, bandh_g, rsc_g, fac_g, rec_g, kb_g, iters_g, mode, wid,
        )  # fmt: skip

    @wp.func_native(factor_src)
    def factor_block(
        band_g: wp.array[float], bandh_g: wp.array[wp.float16], rsc_g: wp.array[float], fac_g: wp.array[int], wid: int
    ): ...

    @wp.kernel(module="unique", enable_backward=False, launch_bounds=(1024, 1))
    def factor(band_g: wp.array[float], bandh_g: wp.array[wp.float16], rsc_g: wp.array[float], fac_g: wp.array[int]):
        wid = wp.tid()
        wp.tile_zeros(shape=(win,), dtype=float, storage="shared")
        factor_block(band_g, bandh_g, rsc_g, fac_g, wid)

    return step, factor
