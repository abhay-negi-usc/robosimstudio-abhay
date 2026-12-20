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
  gravity, the bed's normal reaction (the bed is the magnet's rectangle: past it the sheet rests on nothing), and a
  damping that is the bending operator applied to the nodes' velocities (it takes short waves out and leaves rigid
  motion alone). An impulse, not a force held over the fast steps: a held force is not symplectic against the
  membrane and grows.
* The grip's clamp is the exception, and acts every fast step. A node the pads hold is balanced by the stiff,
  undamped membrane; an impulse on it would ring the membrane's fast modes with the kick's own kinetic energy once per
  slow step, and a held pendulum of the sheet would gain energy without bound. So the clamp and the other slow forces
  on a node it holds are held through the fast steps, except the obstacles' contact: that is a stiff spring on the
  node's own state, and held it pumps the membrane's top band (its frequency times the slow step is near 4 pi), so on
  a held node it is a kick like the free nodes'. The clamp's core spring is stepped like the membrane: its
  frequency times the fast step is bounded (``MAX_CLAMP_OMEGA_DT``). An applied load is held through the fast steps
  the same way: it is a constant force, and as a kick at the head of the slow step it would be a sawtooth in the
  node's velocity.
* The bed's friction is a fast-step force too. Each node on the bed has a bristle, a spring to an anchor in the bed's
  plane with a damper critical for the node's mass, held to ``bed_friction`` times the bed's elastic reaction there
  (the magnet's pull is most of it); an anchor pulled past the limit is dragged to where the spring alone gives the
  force held, and the anchor follows the node by the displacement the node just made. It is stepped like the membrane
  (``bed_bristle_stiffness`` is bounded by the fast step), not as a slow kick: a kick of a stiff spring on the node
  resonates with the membrane's fast modes and the sheet runs away.

The pads (``pair``): two faces, each a foam over a rigid core, press the sheet and neither pulls. The cells they
overlap are sampled over the part the faces cover (NSM x NSM points laid evenly over it, so the samples follow the
faces' edge), the sample's offset from the pair's mid-plane taken from its cell's corners with the shape functions, and
what it presses distributed back to them with the same weights. A sample at offset d is c + d deep into face A's foam
and c - d into face B's; a face's pressure is the foam's spring (``foam_stiffness``) over ``foam_thickness`` of depth, then
the core's (``clamp_stiffness``), with a damper on the rate. The compression c is solved each slow step so the two faces'
mean load is the grip force N MuJoCo reads between the shim and the second finger: at 100 N over a few mm of bite the
foam is bottomed out and the core holds. A bite then carries a moment of at most about N times its length, the faces'
load going to the two ends of it, and the sheet turns in the pads past it. In the plane the covered nodes hang on bristle
springs to anchors in the pair's frame, shared by their covered area and capped at 2 mu N (the two faces' friction on the
grip force N), dragged when the load passes it.

A bilinear cell cannot be flat over part of itself and free over the rest, so a bite shorter than the mesh's cell
(10.75 mm on the X1E) is held by the cell's nodes through the shape functions, not by the samples. Against the
Foppl-von Karman reference with an ideal clamp (refined mesh, 2.7 mm elements) the pull and the wrist torque of a lift
agree to 4 percent at bites of 5 mm and more, and fall short by 12 to 16 percent at a 2.7 mm bite. That is the reference's
limit, not the shell's: its ideal clamp also pulls, so it carries a moment of 0.46 N m where faces that only push carry
0.27 N m at 100 N.

The columns of the mesh may differ in width (``PlateSpec.front_spacing``): along x each column of cells has its own width,
the bending's second difference, the cells' areas and masses, the magnet's cells, the slopes and the membrane's shape
gradients take it, and the rows keep one spacing. The smallest cell then sets the steps of the whole sheet: the membrane's
fast step with its width, the bending's slow step with its square. The uniform sheet is the case of equal widths.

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
    "MAX_CLAMP_OMEGA_DT",
    "MAX_DAMPING_STEP",
    "MAX_GRIP_STIFFNESS_TIME",
    "MAX_OBSTACLES",
    "MAX_PLANES",
    "MAX_STRAIN_DAMPING_STEP",
    "N_OUT",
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
    "membrane_frequency",
]

OUT_FORCE, OUT_MOMENT, OUT_ZMAX, OUT_ZMIN, OUT_ATTACHED, OUT_PULL, OUT_BED_LOAD = 0, 3, 6, 7, 8, 9, 10
OUT_NONFINITE, OUT_VMAX, OUT_KINETIC = 11, 12, 13
OUT_FOOTPRINT, OUT_HELD_AREA, OUT_GRIP = 16, 21, 22
OUT_CONTACT, OUT_DEPTH = 14, 15
N_OUT = 24
"""Per-world output row: the driven nodes' reaction force [N] and its moment about the world's reference point
[N m] (what the rest of the sheet puts on them, mean over the step), the highest and lowest node in B [m], the area
within one decay length of the bed [m^2], the magnet's total pull [N], the bed's load [N], the count of non-finite
nodes, the fastest node [m/s], the kinetic energy [J], the shapes' contact force [N] and the deepest a point of the
sheet stood in a shape's surface this step [m]."""
MAX_OBSTACLES, MAX_PLANES = 8, 8
MAXC = 48
"""The most cells a pad pair presses at once."""
GPAR_SCALARS = 35
NODE_STATE = 6
"""Floats of per-node state a world keeps between steps: the pad bristle's held flag and its two anchors, one spare, the bed bristle's two
anchors."""
"""The scalars at the head of the shared parameter array ``gpar``; the columns' x (high part, low part) and widths follow."""
OBSTACLE_STRIDE = 16 + 4 * MAX_PLANES
MAX_GRIP_STIFFNESS_TIME = 0.4
MAX_DAMPING_STEP = 1.5
"""The damper's time times the bending operator's top rate squared times the slow step, at most: 2 is the explicit
scheme's limit. The uniform X1E mesh stands at 0.3."""
MAX_STRAIN_DAMPING_STEP = 0.5
"""The strain-rate damper's time times the membrane's top rate squared times the fast step, at most: 2 is the explicit
scheme's limit."""
MAX_CLAMP_OMEGA_DT = 0.5
"""The clamp's core frequency times the fast step, at most: it is stepped like the membrane, and 0.5 is a quarter of the
explicit scheme's limit."""

_SNIPPET = r"""
#define NX __NX__
#define NY __NY__
#define NN (NX * NY)
#define BD __BD__
#define KK ((NN + BD - 1) / BD)
#define H __H__f
#define NO __NO__
#define MO __MO__
#define OS __OS__
#define MAXC __MAXC__
#define GC __GC__
#define CS __CS__
#define NSM 8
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
const float Y0 = gpar.data[19];
const int id0 = (int)gpar.data[20];
const float kcl = gpar.data[21], kt1_tot = gpar.data[22], kt2_tot = gpar.data[23], zeta = gpar.data[24];
const float msheet = gpar.data[25];
const float zcl = gpar.data[26];
const float ccl = 2.0f * zcl * sqrtf(kcl * rt);
// the obstacles: stiffness per unit area, half the sheet's thickness, Coulomb friction
const float kobs = gpar.data[27], ht = gpar.data[28], muo = gpar.data[29];
// a point inside a shape is pressed out of the face the sheet lies on only if that face is within ``dalign`` of it, and the
// penalty stops growing ``dcap`` in: a pane three millimetres thick and a third of a metre tall is left by its side, and a
// hand driven far into the sheet takes a bounded force, not one that throws the sheet
const float dalign = 0.005f, dcap = 0.004f;
// the pads' foam: stiffness per depth for its first ``tfoam`` of compression, then the rigid core behind it
const float kfoam = gpar.data[30], tfoam = gpar.data[31];
const float bmu = gpar.data[32], kbed = gpar.data[33];
// the membrane's strain-rate damper: the cells see each free node ``sdamp`` of its velocity ahead
const float sdamp = gpar.data[34];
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
const float dts = dtf * (float)nfast;
const float invh = 1.0f / H, invhh = 1.0f / (H * H), hh = 0.5f * H;

// the columns of nodes: each node's x in the lattice, and the width of the column of cells to its right (the last
// column keeps the width of the one before it). A graded sheet has narrower columns toward its front.
__shared__ float xcol[NX], cwd[NX];
for (int e = tid; e < NX; e += BD) { xcol[e] = gpar.data[GC + e]; cwd[e] = gpar.data[GC + 2 * NX + e]; }
__syncthreads();
// a node's area: a quarter of each of its cells
auto narea = [&](unsigned cd, int i) -> float {
    const float wl = i > 0 ? cwd[i - 1] : 0.0f, wr = cwd[i];
    return 0.25f * H * (wl * (float)(((cd & C_SW) ? 1 : 0) + ((cd & C_NW) ? 1 : 0)) + wr * (float)(((cd & C_SE) ? 1 : 0) + ((cd & C_NE) ? 1 : 0)));
};
// the weights of the second difference along x at an interior node, on its left and right neighbours
auto bcl = [&](int i) -> float { const float hl = cwd[i - 1], hr = cwd[i]; return 2.0f / (hl * (hl + hr)); };
auto bcr = [&](int i) -> float { const float hl = cwd[i - 1], hr = cwd[i]; return 2.0f / (hr * (hl + hr)); };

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
__shared__ float racc[MO * 8];
__shared__ float vfs[4];

float v[KK][3], fs[KK][3], dA[KK][3], dS[KK][3], cf[KK][3];
float drv[KK], attk[KK], wk[KK], bsx[KK], bsy[KK], bcap[KK], bon[KK];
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

for (int e = tid; e < NO; e += BD) red[e] = 0.0f;
for (int e = tid; e < MO * 8; e += BD) racc[e] = 0.0f;
if (tid == 0) { rzmax = (int)0x80800000; rzmin = 0x7f7fffff; }
#pragma unroll
for (int k = 0; k < KK; ++k) {
    const int id = tid + k * BD;
    for (int c = 0; c < 3; ++c) { v[k][c] = 0.0f; fs[k][c] = 0.0f; dA[k][c] = 0.0f; dS[k][c] = 0.0f; }
    drv[k] = 0.0f;
    attk[k] = 0.0f;
    wk[k] = 0.0f;
    bsx[k] = bsy[k] = bcap[k] = bon[k] = 0.0f;
    if (id < NN) {
        scd[id] = (unsigned char)code_g.data[id];
        drv[k] = scd[id] != 0 ? drive_g.data[base + id] : 0.0f;
        for (int c = 0; c < 3; ++c) {
            v[k][c] = v_g.data[3 * (base + id) + c];
            sf[3 * id + c] = 0.0f;
        }
        bsx[k] = cst_g.data[CS * (base + id) + 4]; bsy[k] = cst_g.data[CS * (base + id) + 5];
    }
}
__syncthreads();

float acF[3] = {0.0f, 0.0f, 0.0f}, acM[3] = {0.0f, 0.0f, 0.0f};
float pull = 0.0f, bedl = 0.0f, maxdep = 0.0f;

// ---------------------------------------------------------------- the pads: the cells they cover
// Every cell the pad faces overlap is sampled at NSM x NSM points laid evenly over the part of it the faces cover (the
// cell's box in the pair's frame cut to the faces), so the samples follow the faces' edge: the arm of the couple the
// faces can hold, the distance between the outermost points they press, grows with the bite continuously, not in steps
// of the points' spacing in the cell. A point is kept if it lies in the cell, at its place ``(s, t)`` in it (a byte
// each, 255 for none), and has the area ``cl_w`` of the cell's list entry (``cl_id``). ``wnode`` (in b) is each node's
// covered area: the integral of its shape function over what the faces cover.
__shared__ int bx0, bx1, by0, by1, ncl;
__shared__ int cl_id[MAXC];
__shared__ unsigned char cl_st[MAXC * NSM * NSM * 2];
__shared__ float cl_w[MAXC], cl_d[MAXC * 4], cl_r[MAXC * 4], cl_f[MAXC * 4], cl_s[4];
__shared__ float cl_c;
__shared__ unsigned char hc[NN];
if (tid == 0) { bx0 = 0x7f7fffff; bx1 = (int)0x80800000; by0 = 0x7f7fffff; by1 = (int)0x80800000; ncl = 0; }
for (int id = tid; id < NN; id += BD) { b[id] = 0.0f; hc[id] = 0; }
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
    for (int q = 0; q < 4; ++q) atomicAdd(&b[id + (q & 1) + (q >> 1) * NX], wn_[q] * dA);
}
__syncthreads();
const int ncl_ = min(ncl, MAXC);
#pragma unroll
for (int k = 0; k < KK; ++k) {
    const int id = tid + k * BD;
    if (id >= NN) { attk[k] = 0.0f; continue; }
    const unsigned cd = scd[id];
    float att = 0.0f, a1 = 0.0f, a2 = 0.0f;
    if (cd != 0) {
        const float w = b[id];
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
    attk[k] = att;
    cst_g.data[CS * (base + id) + 0] = att;
    cst_g.data[CS * (base + id) + 1] = a1;
    cst_g.data[CS * (base + id) + 2] = a2;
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
    for (int c = 0; c < 3; ++c) {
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
                const float an = narea(cd, i);
                const float kxx = ix ? (w[3 * (id - 1)] - w0) * bcl(i) + (w[3 * (id + 1)] - w0) * bcr(i) : 0.0f;
                const float kyy = jy ? ((w[3 * (id - NX)] - w0) + (w[3 * (id + NX)] - w0)) * invhh : 0.0f;
                const bool ex = ix && !jy, ey = jy && !ix;
                mxx = an * (ex ? D * (1.0f - nu * nu) * kxx : D * (kxx + (ix && jy ? nu * kyy : 0.0f)));
                myy = an * (ey ? D * (1.0f - nu * nu) * kyy : D * (kyy + (ix && jy ? nu * kxx : 0.0f)));
                if (cd & C_NE)
                    mxy = 2.0f * D * (1.0f - nu) / (cwd[i] * H) *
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
            // the moments of the nodes around this one (a moment is zero where the node lacks a neighbour of its own)
            float F = (i > 0 && i < NX - 1 ? (bcl(i) + bcr(i)) * sm[id] : 0.0f) + 2.0f * invhh * sm[NN + id];
            if (i > 1) F -= bcr(i - 1) * sm[id - 1];
            if (i < NX - 2) F -= bcl(i + 1) * sm[id + 1];
            if (j > 0) F -= invhh * sm[NN + id - NX];
            if (j < NY - 1) F -= invhh * sm[NN + id + NX];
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
        if (id >= NN || scd[id] == 0) continue;
        const int j = id / NX, i = id - j * NX;
        const int ia = lft(id, i) ? id - 1 : id, ib = rgt(id, i) ? id + 1 : id;
        const int ja = dwn(id, j) ? id - NX : id, jb = upp(id, j) ? id + NX : id;
        float tx[3], ty[3];
        for (int c = 0; c < 3; ++c) {
            tx[c] = b[3 * ib + c] - b[3 * ia + c] + (c == 0 ? xcol[i + (ib - id)] - xcol[i - (id - ia)] : 0.0f);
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
        const float A = wk[k];
        atomicAdd(&cl[0], A * v[k][0]); atomicAdd(&cl[1], A * v[k][1]); atomicAdd(&cl[2], A * v[k][2]);
        atomicAdd(&cl[4], A * (xcol[i] + (float)u_g.data[3 * (base + id) + 0] - cx0));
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
        const float A = narea(cd, i);
        fs[k][0] += rt * A * gx;
        fs[k][1] += rt * A * gy;
        fs[k][2] += rt * A * gz;
        cf[k][0] += load_g.data[3 * (base + id) + 0]; cf[k][1] += load_g.data[3 * (base + id) + 1]; cf[k][2] += load_g.data[3 * (base + id) + 2];
        const float z = (float)u_g.data[3 * (base + id) + 2];
        const bool lx = lft(id, i), rx = rgt(id, i), ly = dwn(id, j), uy = upp(id, j);
        const float slx = (lx && rx) ? ((b[3 * (id + 1) + 2] - b[3 * id + 2]) * cwd[i - 1] * cwd[i - 1] + (b[3 * id + 2] - b[3 * (id - 1) + 2]) * cwd[i] * cwd[i]) / (cwd[i - 1] * cwd[i] * (cwd[i - 1] + cwd[i]))
                          : (rx ? (b[3 * (id + 1) + 2] - b[3 * id + 2]) / cwd[i]
                                : (lx ? (b[3 * id + 2] - b[3 * (id - 1) + 2]) / cwd[i - 1] : 0.0f));
        const float sly = (ly && uy) ? (b[3 * (id + NX) + 2] - b[3 * (id - NX) + 2]) * (0.5f * invh)
                          : (uy ? (b[3 * (id + NX) + 2] - b[3 * id + 2]) * invh
                                : (ly ? (b[3 * id + 2] - b[3 * (id - NX) + 2]) * invh : 0.0f));
        const float px = xcol[i] + (float)u_g.data[3 * (base + id) + 0];
        const float py = Y0 + (float)j * H + (float)u_g.data[3 * (base + id) + 1];
        // the node's cell: half of each column of cells beside it
        const float hxl = i > 0 ? 0.5f * cwd[i - 1] : 0.0f, hxr = 0.5f * cwd[i];
        auto piece = [&](float xlo, float xhi, float yd, float yu) -> float {
            const float lox = fmaxf(px + xlo, mx0), hix = fminf(px + xhi, mx1);
            const float loy = fmaxf(py + yd, my0), hiy = fminf(py + yu, my1);
            if (!(hix > lox && hiy > loy)) return 0.0f;
            const float ox = 0.5f * (lox + hix) - px, oy = 0.5f * (loy + hiy) - py, ex = hix - lox, ey = hiy - loy;
            const float e = -fmaxf(z + slx * ox + sly * oy, 0.0f) / ell + lnsinhc(slx * ex / (2.0f * ell)) +
                            lnsinhc(sly * ey / (2.0f * ell));
            return ex * ey * peff * expf(fminf(e, 0.0f));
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
        fs[k][2] -= fm;
        pull_s += fm;
        // the bed: z = 0 is where the plate's own bottom rests on it, over the magnet's rectangle (the pad) only: the part of
        // a node's cell past the pad's edge rests on nothing, as the tab and the lip standing out past the bed's ends do
        auto over = [&](float xlo, float xhi, float yd, float yu) -> float {
            const float ex = fminf(px + xhi, mx1) - fmaxf(px + xlo, mx0), ey = fminf(py + yu, my1) - fmaxf(py + yd, my0);
            return ex > 0.0f && ey > 0.0f ? ex * ey : 0.0f;
        };
        const float Ab = z >= 0.0f ? 0.0f
                                   : ((cd & C_SW) ? over(-hxl, 0.0f, -hh, 0.0f) : 0.0f) + ((cd & C_SE) ? over(0.0f, hxr, -hh, 0.0f) : 0.0f) +
                                     ((cd & C_NW) ? over(-hxl, 0.0f, 0.0f, hh) : 0.0f) + ((cd & C_NE) ? over(0.0f, hxr, 0.0f, hh) : 0.0f);
        if (Ab > 0.0f) {
            const float fc = fmaxf(kcA * Ab * (-z) - ccA * Ab * v[k][2], 0.0f);
            fs[k][2] += fc;
            bed_s += fc;
            // Coulomb friction on the bed runs in the fast steps (the bristle on the node's own velocity, stepped like the
            // membrane); here only what it may carry is set: mu times the bed's elastic reaction on the node
            bon[k] = bmu > 0.0f ? 1.0f : 0.0f;
            bcap[k] = bmu * kcA * Ab * (-z);
        } else {
            bon[k] = 0.0f; bsx[k] = 0.0f; bsy[k] = 0.0f;
        }

        // the pair's hold on a node standing between the pads: a spring to the pad's normal plane and a bristle spring to
        // its anchor in the pad's plane with a damper to the pad's motion; the tangential part is held to what the
        // pads' friction on the node's share of the grip can carry, and an anchor that is pulled past it is dragged
        if (attk[k] > 0.5f) {
            const float t = (float)ps * dts;
            // the pad's frame t seconds on: its centre and its axes carried by the pair's velocity and spin
            const float cx = cx0 + vcx * t, cy = cy0 + vcy * t, cz = cz0 + vcz * t;
            float n_[3], e1_[3], e2_[3];
            pair_frame(t, n_, e1_, e2_);
            const float rx = xcol[i] + (float)u_g.data[3 * (base + id) + 0] - cx;
            const float ry = Y0 + (float)j * H + (float)u_g.data[3 * (base + id) + 1] - cy;
            const float rz = (float)u_g.data[3 * (base + id) + 2] - cz;
            const float p1 = rx * e1_[0] + ry * e1_[1] + rz * e1_[2], p2 = rx * e2_[0] + ry * e2_[1] + rz * e2_[2];
            // the pad's point velocity under the node
            const float pvx = vcx + wy * rz - wz * ry, pvy = vcy + wz * rx - wx * rz, pvz = vcz + wx * ry - wy * rx;
            (void)pvx; (void)pvy; (void)pvz;
            const float wrx = vfx - pbx, wry = vfy - pby, wrz = vfz - pbz;
            const float v1 = wrx * e1_[0] + wry * e1_[1] + wrz * e1_[2], v2 = wrx * e2_[0] + wry * e2_[1] + wrz * e2_[2];
            const float share = wk[k] / held_total;
            // the damper is critical for the whole sheet hanging on the pads, and no stronger than a tenth of what the held patch's own mass can
            // take in one kick
            const float dmax = 0.1f * rt * held_total / dts;
            const float d1_ = fminf(2.0f * zeta * sqrtf(kt1_tot * msheet), dmax), d2_ = fminf(2.0f * zeta * sqrtf(kt2_tot * msheet), dmax);
            const float s1 = cst_g.data[CS * (base + id) + 1], s2 = cst_g.data[CS * (base + id) + 2];
            float F1 = -kt1_tot * share * (p1 - s1) - d1_ * share * v1;
            float F2 = -kt2_tot * share * (p2 - s2) - d2_ * share * v2;
            const float cap = fmu * Ngrip * share;
            const float mag = sqrtf(F1 * F1 + F2 * F2);
            if (mag > cap) {
                const float sc = cap / mag;
                F1 *= sc; F2 *= sc;
                // the anchor is dragged to where the spring alone would give the force held
                cst_g.data[CS * (base + id) + 1] = p1 + (F1 + d1_ * share * v1) / (kt1_tot * share);
                cst_g.data[CS * (base + id) + 2] = p2 + (F2 + d2_ * share * v2) / (kt2_tot * share);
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

    // ---------------------------------------------------------------- the obstacles: points on the cells against shapes
    // Sixteen points to a cell (thirds, its edges included, the trapezoid rule's weights), at the cell's bilinear blend of
    // its corners in 3D. A point within half the sheet's thickness of a face the sheet lies on (one turned within 45
    // degrees of its own normal), or at a side wall's surface, presses out along the surface's normal with a spring of
    // ``kobs`` per area, a dashpot critical for its mass share and Coulomb friction held to what the point's mass can
    // stably give up in a step. A finger's face (``o[15]``, its own softer stiffness) does not press the cells the pair holds.
    // What the points press goes to the cell's corners by their weights, and the opposite to the obstacle.
    if (nob > 0) {
        float* const vsh = b + 3 * NN;
        float* const osf = b + 6 * NN;
        for (int e = tid; e < 3 * NN; e += BD) osf[e] = 0.0f;
#pragma unroll
        for (int k = 0; k < KK; ++k) {
            const int id = tid + k * BD;
            if (id < NN) for (int c = 0; c < 3; ++c) vsh[3 * id + c] = v[k][c];
        }
        __syncthreads();
        const float wq[4] = {1.0f / 6.0f, 1.0f / 3.0f, 1.0f / 3.0f, 1.0f / 6.0f};
        for (int ob = 0; ob < nob; ++ob) {
            const float* o = obs_g.data + (wid * MO + ob) * OS;
            const int kind = (int)o[6], np = kind == 0 ? (int)o[7] : 0;
            const bool finger = o[15] > 0.0f;
            const float kar = finger ? fminf(o[15], kobs) : kobs;
            const float mg = ht + (finger ? tfoam : 0.0f);  // a finger's foam stands out of its core by tfoam
#pragma unroll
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
                    P[q][0] = xcol[ni] + (float)u_g.data[3 * (base + nid[q]) + 0];
                    P[q][1] = Y0 + (float)nj * H + (float)u_g.data[3 * (base + nid[q]) + 1];
                    P[q][2] = (float)u_g.data[3 * (base + nid[q]) + 2];
                    for (int c = 0; c < 3; ++c) { lo[c] = fminf(lo[c], P[q][c]); hi[c] = fmaxf(hi[c], P[q][c]); }
                }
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
                const float t1x = P[1][0] - P[0][0] + P[3][0] - P[2][0], t1y = P[1][1] - P[0][1] + P[3][1] - P[2][1], t1z = P[1][2] - P[0][2] + P[3][2] - P[2][2];
                const float t2x = P[2][0] - P[0][0] + P[3][0] - P[1][0], t2y = P[2][1] - P[0][1] + P[3][1] - P[1][1], t2z = P[2][2] - P[0][2] + P[3][2] - P[1][2];
                float sx = t1y * t2z - t1z * t2y, sy = t1z * t2x - t1x * t2z, sz = t1x * t2y - t1y * t2x;
                const float sl = sqrtf(sx * sx + sy * sy + sz * sz) + 1.0e-30f;
                sx /= sl; sy /= sl; sz /= sl;
                // which of the cell's sides are the sheet's edge (no cell beyond them), and the cell's unit tangents
                const bool bw = !(scd[id] & C_NW), bs = !(scd[id] & C_SE), be = !(scd[id + 1] & C_NE), bn = !(scd[id + NX] & C_NE);
                const float lu = sqrtf(t1x * t1x + t1y * t1y + t1z * t1z) + 1.0e-30f, lv = sqrtf(t2x * t2x + t2y * t2y + t2z * t2z) + 1.0e-30f;
                for (int sv = 0; sv < 4; ++sv) {
                    for (int su = 0; su < 4; ++su) {
                        const float uu = (float)su * (1.0f / 3.0f), tt = (float)sv * (1.0f / 3.0f);
                        const float wn[4] = {(1.0f - uu) * (1.0f - tt), uu * (1.0f - tt), (1.0f - uu) * tt, uu * tt};
                        float p[3] = {0.0f, 0.0f, 0.0f}, vs[3] = {0.0f, 0.0f, 0.0f};
                        for (int q = 0; q < 4; ++q)
                            for (int c = 0; c < 3; ++c) { p[c] += wn[q] * P[q][c]; vs[c] += wn[q] * vsh[3 * nid[q] + c]; }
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
                            const float wu = su == 0 && bw ? -1.0f / lu : su == 3 && be ? 1.0f / lu : 0.0f;
                            const float wv = sv == 0 && bs ? -1.0f / lv : sv == 3 && bn ? 1.0f / lv : 0.0f;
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
                        maxdep = fmaxf(maxdep, d - (finger ? tfoam : 0.0f));
                        d = fminf(d, dcap + (finger ? tfoam : 0.0f));
                        const float vx = vs[0] - (o[9] + o[13] * p[2] - o[14] * p[1]);
                        const float vy = vs[1] - (o[10] + o[14] * p[0] - o[12] * p[2]);
                        const float vz = vs[2] - (o[11] + o[12] * p[1] - o[13] * p[0]);
                        const float vn = vx * nx_ + vy * ny_ + vz * nz_;
                        const float area = H * cell_w * wq[su] * wq[sv], ms = rt * area;
                        // a finger: the foam's spring over its thickness, then the core's; the damper on the spring in force
                        const bool coreh = finger && d > tfoam;
                        const float kp_ = (coreh ? kobs : kar) * area;
                        const float pd = coreh ? kar * tfoam + kobs * (d - tfoam) : kar * d;
                        const float fn = fmaxf(pd * area - 2.0f * 0.5f * sqrtf(kp_ * ms) * vn, 0.0f);
                        float tx = vx - vn * nx_, ty = vy - vn * ny_, tz = vz - vn * nz_;
                        const float tl = sqrtf(tx * tx + ty * ty + tz * tz) + 1.0e-12f;
                        const float ft = fminf(muo * fn, 0.3f * ms / dts * tl);
                        const float F[3] = {fn * nx_ - ft * tx / tl, fn * ny_ - ft * ty / tl, fn * nz_ - ft * tz / tl};
                        for (int q = 0; q < 4; ++q)
                            for (int c = 0; c < 3; ++c) atomicAdd(&osf[3 * nid[q] + c], wn[q] * F[c]);
                        float* ra = racc + ob * 8;
                        atomicAdd(&ra[0], -F[0]); atomicAdd(&ra[1], -F[1]); atomicAdd(&ra[2], -F[2]);
                        atomicAdd(&ra[3], -(p[1] * F[2] - p[2] * F[1])); atomicAdd(&ra[4], -(p[2] * F[0] - p[0] * F[2]));
                        atomicAdd(&ra[5], -(p[0] * F[1] - p[1] * F[0])); atomicAdd(&ra[6], fn);
                    }
                }
            }
        }
        __syncthreads();
#pragma unroll
        for (int k = 0; k < KK; ++k) {
            const int id = tid + k * BD;
            if (id >= NN || scd[id] == 0) continue;
            if (drv[k] < 0.5f && wk[k] > 0.005f * H * H) {
                // the contact on a node the clamp holds is a stiff spring on the node's own state, sampled once per slow step: held
                // through the fast steps it does positive work on the membrane's top band, whose frequency times the slow step is
                // near a multiple of 2 pi, and the band rings. It is kicked, like the free nodes' forces
                const float sk = dts / (rt * narea(scd[id], id % NX));
                for (int c = 0; c < 3; ++c) v[k][c] += sk * osf[3 * id + c];
            } else {
                fs[k][0] += osf[3 * id + 0]; fs[k][1] += osf[3 * id + 1]; fs[k][2] += osf[3 * id + 2];
            }
        }
        __syncthreads();
    }
    // the slow forces act as one impulse at the head of the slow step: held constant over the fast steps they would be
    // a force integrated in a non-symplectic way, which grows without bound for the stiffest bending modes
#pragma unroll
    for (int k = 0; k < KK; ++k) {
        const int id = tid + k * BD;
        if (id >= NN || scd[id] == 0) continue;
        if (drv[k] > 0.5f) {
            const int j = id / NX, i = id - j * NX;
            const float rx = xcol[i] - refx + (float)u_g.data[3 * (base + id) + 0];
            const float ry = Y0 + (float)j * H - refy + (float)u_g.data[3 * (base + id) + 1];
            const float rz = (float)u_g.data[3 * (base + id) + 2] - refz;
            const float nf = (float)nfast;
            acF[0] += nf * fs[k][0]; acF[1] += nf * fs[k][1]; acF[2] += nf * fs[k][2];
            acM[0] += nf * (ry * fs[k][2] - rz * fs[k][1]);
            acM[1] += nf * (rz * fs[k][0] - rx * fs[k][2]);
            acM[2] += nf * (rx * fs[k][1] - ry * fs[k][0]);
        } else if (wk[k] > 0.005f * H * H) {
            // a node the clamp holds stiffly is balanced by it: the slow forces on it are held through the fast steps, like
            // the bristle's, and not kicked, which would ring the clamp's spring with the kick's own energy once per slow step
            for (int c = 0; c < 3; ++c) cf[k][c] += fs[k][c];
        } else {
            const float s = dts / (rt * narea(scd[id], id % NX));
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
    }
    __syncthreads();
    // the clamp's cell at the head of this slow step: where its four corners stand against the pair's mid-plane (along its
    // normal), and how fast that plane moves at the cell
    float cd0[4] = {0.0f, 0.0f, 0.0f, 0.0f}, cdp[4] = {0.0f, 0.0f, 0.0f, 0.0f}, cpos[4][3], cn[3] = {0.0f, 0.0f, 1.0f}, cvn = 0.0f;
    int cid = -1;
    if (tid < ncl_) {
        cid = cl_id[tid];
        const float t = (float)ps * dts;
        float e1_[3], e2_[3];
        pair_frame(t, cn, e1_, e2_);
        // the corners' offsets from the plane are 1e-4 m of a position of 0.1 m: taken in float64 (a float32 position is good to
        // 1e-8 m, and 1e-8 m of a stiff clamp is a force that kicks the sheet every slow step)
        const double cxd = (double)cx0 + (double)vcx * (double)t, cyd = (double)cy0 + (double)vcy * (double)t, czd = (double)cz0 + (double)vcz * (double)t;
        float mx = 0.0f, my = 0.0f, mz = 0.0f;
        for (int q = 0; q < 4; ++q) {
            const int nid = cid + (q & 1) + (q >> 1) * NX;
            const int nj = nid / NX, ni = nid - nj * NX;
            const double px = (double)gpar.data[GC + ni] + (double)gpar.data[GC + NX + ni] + u_g.data[3 * (base + nid) + 0];
            const double py = (double)Y0 + (double)nj * (double)H + u_g.data[3 * (base + nid) + 1];
            const double pz = u_g.data[3 * (base + nid) + 2];
            cd0[q] = (float)((px - cxd) * (double)cn[0] + (py - cyd) * (double)cn[1] + (pz - czd) * (double)cn[2]);
            cdp[q] = cd0[q];
            cpos[q][0] = (float)(px - (double)cx0); cpos[q][1] = (float)(py - (double)cy0); cpos[q][2] = (float)(pz - (double)cz0);
            mx += 0.25f * (float)(px - cxd); my += 0.25f * (float)(py - cyd); mz += 0.25f * (float)(pz - czd);
        }
        const float rx = mx, ry = my, rz = mz;
        cvn = (vcx + wy * rz - wz * ry) * cn[0] + (vcy + wz * rx - wx * rz) * cn[1] + (vcz + wx * ry - wy * rx) * cn[2];
    }
    // the faces' compression c: each face presses the sheet with the force the grip has, N, on average. A face at depth
    // c + delta into the foam below it pushes with F(c + delta), F the foam's spring then the core's, and neither can pull.
    // Newton on the mean of the two faces' loads, from the flat sheet's c (a few cells' flat sheet at the step's start).
    if (tid < ncl_) for (int q = 0; q < 4; ++q) cl_d[tid * 4 + q] = cd0[q];
    if (engage && ncl_ > 0) {
        if (ps == 0 && tid == 0) {
            const float pm = Ngrip / held_total;
            cl_c = (kfoam > 0.0f && pm <= kfoam * tfoam) ? pm / kfoam : tfoam + (pm - kfoam * tfoam) / kcl;
        }
        for (int it = 0; it < (ps == 0 ? 4 : 2); ++it) {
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
    // ---------------------------------------------------------------- the fast steps: the membrane
    for (int fk = 0; fk < nfast; ++fk) {
        const float theta = (float)(fk + 1) / (float)nfast;
        if (sdamp > 0.0f) {
#pragma unroll
            for (int k = 0; k < KK; ++k) {
                const int id = tid + k * BD;
                if (id < NN && scd[id] != 0 && drv[k] < 0.5f) for (int c = 0; c < 3; ++c) b[3 * id + c] += sdamp * v[k][c];
            }
            __syncthreads();
        }
#pragma unroll
        for (int k = 0; k < KK; ++k) {
            const int id = tid + k * BD;
            if (id >= NN || !(scd[id] & C_NE)) continue;
            const int a = id, bb = id + 1, cc = id + NX + 1, dd = id + NX;
            const float cwc = cwd[id % NX], invcx = 1.0f / cwc, hx4 = 0.25f * H, hy4 = 0.25f * cwc;
            float dxA[3], dxB[3], dyA[3], dyB[3];
#pragma unroll
            for (int c = 0; c < 3; ++c) {
                const float xa = b[3 * a + c], xb = b[3 * bb + c], xc = b[3 * cc + c], xd = b[3 * dd + c];
                dxA[c] = (b[3 * NN + 6 * a + c] + (xb - xa)) * invcx;
                dxB[c] = (b[3 * NN + 6 * dd + c] + (xc - xd)) * invcx;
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
                        fa[c] -= hx4 * P1[c] * das + hy4 * P2[c] * dat;
                        fb[c] -= hx4 * P1[c] * dbs + hy4 * P2[c] * dbt;
                        fc3[c] -= hx4 * P1[c] * dcs + hy4 * P2[c] * dct;
                        fd[c] -= hx4 * P1[c] * dds + hy4 * P2[c] * ddt;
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
        if (sdamp > 0.0f) {
            __syncthreads();
#pragma unroll
            for (int k = 0; k < KK; ++k) {
                const int id = tid + k * BD;
                if (id < NN && scd[id] != 0 && drv[k] < 0.5f) for (int c = 0; c < 3; ++c) b[3 * id + c] -= sdamp * v[k][c];
            }
            __syncthreads();
        }
        // the clamp, every fast step: each covered cell's samples press the sheet out of the two faces. A sample at offset
        // delta from the mid-plane is at depth c + delta into face A's foam and c - delta into face B's; each pushes back
        // with the foam's then the core's spring and a damper on the rate, and neither pulls. The cell's samples add up on
        // its four corners with their shape weights; the pair takes the opposite.
        if (engage && ncl_ > 0) {
            if (cid >= 0) {
                const float tf = (float)(fk + 1) * dtf;
                for (int q = 0; q < 4; ++q) {
                    const int nq = cid + (q & 1) + (q >> 1) * NX;
                    const float dl = cd0[q] + b[3 * nq] * cn[0] + b[3 * nq + 1] * cn[1] + b[3 * nq + 2] * cn[2] - cvn * tf;
                    cl_r[tid * 4 + q] = fk == 0 ? 0.0f : (dl - cdp[q]) / dtf;
                    cdp[q] = dl;
                    cl_d[tid * 4 + q] = dl;
                    cl_f[tid * 4 + q] = 0.0f;
                }
            }
            __syncthreads();
            for (int item = tid; item < ncl_ * NSM; item += BD) {
                const int slot = item / NSM, sb = item - slot * NSM;
                const float* dq = cl_d + slot * 4;
                const float* rq = cl_r + slot * 4;
                const float w = cl_w[slot];
                float F4[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                for (int sa = 0; sa < NSM; ++sa) {
                    const unsigned char* st = cl_st + ((slot * NSM + sa) * NSM + sb) * 2;
                    if (st[0] == 255) continue;
                    const float s_ = (float)st[0] * (1.0f / 254.0f), t_ = (float)st[1] * (1.0f / 254.0f);
                    const float n0 = (1.0f - s_) * (1.0f - t_), n1 = s_ * (1.0f - t_), n2 = (1.0f - s_) * t_, n3 = s_ * t_;
                    const float dl = n0 * dq[0] + n1 * dq[1] + n2 * dq[2] + n3 * dq[3];
                    const float rate = n0 * rq[0] + n1 * rq[1] + n2 * rq[2] + n3 * rq[3];
                    float pa = face_p(cl_c + dl), pb = face_p(cl_c - dl);
                    if (pa > 0.0f) pa = fmaxf(pa + ccl * rate, 0.0f);
                    if (pb > 0.0f) pb = fmaxf(pb - ccl * rate, 0.0f);
                    const float fq = (pb - pa) * w;
                    F4[0] += n0 * fq; F4[1] += n1 * fq; F4[2] += n2 * fq; F4[3] += n3 * fq;
                }
                for (int q = 0; q < 4; ++q) atomicAdd(&cl_f[slot * 4 + q], F4[q]);
            }
            __syncthreads();
            if (cid >= 0) {
                const int nd_[4] = {cid, cid + 1, cid + NX, cid + NX + 1};
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const float fq = cl_f[tid * 4 + q];
                    const float fx = fq * cn[0], fy = fq * cn[1], fz = fq * cn[2];
                    atomicAdd(&sf[3 * nd_[q] + 0], fx); atomicAdd(&sf[3 * nd_[q] + 1], fy); atomicAdd(&sf[3 * nd_[q] + 2], fz);
                    // the pair takes the opposite of what the node was given, about its centre at the head of the physics step
                    const float rx = cpos[q][0] + b[3 * nd_[q] + 0], ry = cpos[q][1] + b[3 * nd_[q] + 1], rz = cpos[q][2] + b[3 * nd_[q] + 2];
                    acF[0] -= fx; acF[1] -= fy; acF[2] -= fz;
                    acM[0] -= ry * fz - rz * fy;
                    acM[1] -= rz * fx - rx * fz;
                    acM[2] -= rx * fy - ry * fx;
                }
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
            const float m = rt * narea(cd, id % NX);
            float f[3];
            for (int c = 0; c < 3; ++c) { f[c] = sf[3 * id + c]; sf[3 * id + c] = 0.0f; }
            if (drv[k] > 0.5f) {
                const int j = id / NX, i = id - j * NX;
                for (int c = 0; c < 3; ++c) b[3 * id + c] = dA[k][c] + theta * dS[k][c];
                const float rx = xcol[i] - refx + (float)u_g.data[3 * (base + id) + 0] + b[3 * id + 0];
                const float ry = Y0 + (float)j * H - refy + (float)u_g.data[3 * (base + id) + 1] + b[3 * id + 1];
                const float rz = (float)u_g.data[3 * (base + id) + 2] + b[3 * id + 2] - refz;
                acF[0] += f[0]; acF[1] += f[1]; acF[2] += f[2];
                acM[0] += ry * f[2] - rz * f[1];
                acM[1] += rz * f[0] - rx * f[2];
                acM[2] += rx * f[1] - ry * f[0];
            } else {
                const float s = dtf / m;
                const float damp = 1.0f - drag * dtf;
                if (bon[k] > 0.5f) {
                    // the bed's bristle, per unit mass: a spring to its anchor and a damper critical for the node, held to the cap;
                    // an anchor pulled past it is dragged to where the spring alone gives the force held
                    const float bw2 = kbed / rt, bw1 = sqrtf(bw2);
                    float a1 = -bw2 * bsx[k] - 2.0f * bw1 * v[k][0], a2 = -bw2 * bsy[k] - 2.0f * bw1 * v[k][1];
                    const float capa = bcap[k] / m, mag = sqrtf(a1 * a1 + a2 * a2);
                    if (mag > capa) {
                        const float sc = capa / (mag + 1.0e-30f);
                        a1 *= sc; a2 *= sc;
                        bsx[k] = -a1 / bw2; bsy[k] = -a2 / bw2;
                    }
                    f[0] += m * a1; f[1] += m * a2;
                }
                for (int c = 0; c < 3; ++c) {
                    v[k][c] = (v[k][c] + s * (f[c] + cf[k][c])) * damp;
                    b[3 * id + c] += v[k][c] * dtf;
                }
                // the anchor follows the node by the displacement the node just made, so the two never part
                if (bon[k] > 0.5f) { bsx[k] += v[k][0] * dtf; bsy[k] += v[k][1] * dtf; }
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
    cst_g.data[CS * (base + id) + 4] = bsx[k]; cst_g.data[CS * (base + id) + 5] = bsy[k];
    if (cd == 0) continue;
    const float A = narea(cd, id % NX);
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
atomicMax((int*)&red[15], __float_as_int(maxdep));
atomicAdd(&red[11], (float)bad);
atomicAdd(&red[13], ke);
atomicMax((int*)&red[12], __float_as_int(vmax));
atomicMax(&rzmax, ordered(zmax));
atomicMin(&rzmin, ordered(zmin));
__syncthreads();
if (tid == 0) { red[6] = __int_as_float(ordered(__int_as_float(rzmax))); red[7] = __int_as_float(ordered(__int_as_float(rzmin))); }
__syncthreads();
if (tid < MO * 6) react_g.data[wid * MO * 6 + tid] = racc[(tid / 6) * 8 + tid % 6] / (float)nslow;
if (tid == 0) {
    float cs = 0.0f;
    for (int ob = 0; ob < nob; ++ob) cs += racc[ob * 8 + 6];
    out.data[wid * NO + 14] = cs / (float)nslow;
}
if (tid < NO && tid != 14) out.data[wid * NO + tid] = red[tid];
"""


def membrane_frequency(grid: PlateGrid, plate: PlateSpec) -> float:
    """The largest angular frequency of the in-plane membrane on ``grid`` with lumped mass [rad/s], from its stiffness
    matrix at rest (2 x 2 Gauss bilinear cells, the kernel's), by a dense eigenvalue solve."""
    h = grid.h
    cw = grid.cw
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
        wc = cw[i]
        for s in g:
            for t in g:
                dN = np.array([[-(1 - t), -(1 - s)], [(1 - t), -s], [t, s], [-t, (1 - s)]]) / np.array([wc, h])
                B = np.zeros((3, 8))
                for a in range(4):
                    B[0, 2 * a], B[1, 2 * a + 1] = dN[a, 0], dN[a, 1]
                    B[2, 2 * a], B[2, 2 * a + 1] = dN[a, 1], dN[a, 0]
                ke += B.T @ C @ B * (wc * h / 4.0)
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

    The pads' faces are a foam (``foam_stiffness`` per depth over ``foam_thickness``) over a rigid core, whose spring
    ``clamp_stiffness`` is bounded by the fast step (``MAX_CLAMP_OMEGA_DT``), with ``clamp_damping_ratio`` of the core's
    critical damping on the rate. ``grip_stiffness`` is the in-plane give of the held patch, across and along the pinch.

    ``bed_friction`` is the Coulomb coefficient between the sheet and the bed (0 for none) and ``bed_bristle_stiffness``
    the bristle's spring per area [N/m^3]: a node holds its limit after ``limit / (bristle * area)`` of travel, a
    fraction of a millimetre at the default.

    ``drag`` [1/s] takes ``drag * dt`` of every free node's velocity each fast step, a damping ratio of ``drag / (2 omega)``:
    the default gives the real X1E sheet's ring as it hangs from the pads, 0.012 of critical at 4.8 Hz.
    """

    plate: PlateSpec
    magnet: MagnetSpec
    nworld: int
    physics_dt: float = 2.0e-3
    gravity: tuple[float, float, float] = (0.0, 0.0, -9.81)
    damping: float = 1.0e-5
    drag: float = 0.74
    fast_safety: float = 1.5
    bed_stiffness: float = 2.0e6
    block_dim: int = 256
    slow_dt: float = 1.0e-5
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
    strain_damping: float = 3.0e-8
    device: object = None

    def __post_init__(self) -> None:
        p, m = self.plate, self.magnet
        self.grid = plate_grid(p)
        self.nx, self.ny = self.grid.nx, self.grid.ny
        self.nn = self.nx * self.ny
        self.h = p.spacing
        omega = membrane_frequency(self.grid, p)
        self.membrane_omega = omega
        dtf_max = self.fast_safety / omega
        a_area = p.density * p.thickness
        hx = float(self.grid.cw.min())
        bend = 16.0 * p.bending_stiffness / a_area * (1.0 / hx**2 + 1.0 / self.h**2) ** 2
        slow_w2 = (bend + self.bed_stiffness / a_area + 1.5 * m.pressure * 1.0 / (m.decay * a_area)) * 1.2
        slow_max = min(self.slow_dt, 1.0 / math.sqrt(slow_w2))
        self.nslow = max(1, math.ceil(self.physics_dt / slow_max))
        per_slow = self.physics_dt / self.nslow
        if max(self.grip_stiffness) * per_slow > MAX_GRIP_STIFFNESS_TIME:
            raise ValueError(
                f"grip_stiffness {self.grip_stiffness} N/m over a slow step of {per_slow:g} s is past {MAX_GRIP_STIFFNESS_TIME:g} N s/m: "
                "the clamp's force changes once per slow step and is held over the fast steps, and a stiffer one gains energy "
                "against the membrane (a lip hold grows at 1e5 N/m and 1e-5 s, and is steady at 1e5 and 5e-6)"
            )
        if self.damping * bend * per_slow > MAX_DAMPING_STEP:
            raise ValueError(
                f"damping {self.damping:g} s on the bending operator's top rate {math.sqrt(bend):.3g} rad/s over a slow step of "
                f"{per_slow:g} s is past {MAX_DAMPING_STEP:g}: the damper is the bending operator on the velocities, stepped "
                "explicitly, so a finer mesh needs a shorter damping time"
            )
        self.nfast = max(1, math.ceil(per_slow / dtf_max))
        self.dtf = self.physics_dt / (self.nslow * self.nfast)
        if self.strain_damping * omega * omega * self.dtf > MAX_STRAIN_DAMPING_STEP:
            raise ValueError(
                f"strain_damping {self.strain_damping:g} s on the membrane's top rate {omega:.3g} rad/s over a fast step of {self.dtf:g} s "
                f"is past {MAX_STRAIN_DAMPING_STEP:g}: the damper is the membrane's stiffness on the velocities, stepped explicitly"
            )
        if math.sqrt(self.clamp_stiffness / a_area) * self.dtf > MAX_CLAMP_OMEGA_DT:
            raise ValueError(
                f"clamp_stiffness {self.clamp_stiffness:g} N/m^3 against the sheet's {a_area:g} kg/m^2 over a fast step of "
                f"{self.dtf:g} s is past {MAX_CLAMP_OMEGA_DT:g} of the clamp's own frequency times the step: it is stepped like the membrane"
            )
        if math.sqrt(self.bed_bristle_stiffness / a_area) * self.dtf > MAX_CLAMP_OMEGA_DT:
            raise ValueError(
                f"bed_bristle_stiffness {self.bed_bristle_stiffness:g} N/m^3 against the sheet's {a_area:g} kg/m^2 over a fast step of "
                f"{self.dtf:g} s is past {MAX_CLAMP_OMEGA_DT:g} of the bristle's own frequency times the step: it is stepped like the membrane"
            )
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
        _, Y = self.grid.node_coordinates()
        g = np.zeros(GPAR_SCALARS + 3 * self.nx, np.float32)
        g[:GPAR_SCALARS] = [
            p.bending_stiffness, nu, a_area, p.youngs_modulus * p.thickness / (1.0 - nu * nu), self.dtf, self.nfast,
            self.nslow, self.damping, self.drag, *self.gravity, self.bed_stiffness, 0.5 * crit, m.reach, x0, x1, y0, y1,
            Y[0, 0], int(np.argmax(self.grid.code.ravel() > 0)), self.clamp_stiffness, *self.grip_stiffness,
            self.grip_damping_ratio, p.mass, self.clamp_damping_ratio, self.obstacle_stiffness or self.bed_stiffness,
            0.5 * p.contact_thickness, self.obstacle_friction, self.foam_stiffness, self.foam_thickness,
            self.bed_friction, self.bed_bristle_stiffness, self.strain_damping,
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
        for arr, width in ((self.clamp, NODE_STATE), (self.load, 3)):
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
                self.u,
                self.v,
                self.drive,
                self.track0,
                self.track1,
                self.wpar,
                self.gpar,
                self.code,
                self.pair,
                self.clamp,
                self.load,
                self.obstacles,
                self.nobs,
                self.react,
                self.out,
            ],
            block_dim=self.block_dim,
            device=self.device,
        )


def _make_kernel(grid: PlateGrid, h: float, block: int):
    nx, ny = grid.nx, grid.ny
    nn = nx * ny
    smem = 4 * 12 * nn + 2 * nn + 4 * N_OUT + 24 + 4 * (14 * MAXC + 16) + 128 * MAXC + 8 * nx
    if smem > 48 * 1024:
        raise ValueError(f"the shell kernel's {nx} x {ny} nodes need {smem} bytes of shared memory, over 48 KB")
    snippet = (
        _SNIPPET.replace("__NX__", str(nx))
        .replace("__NY__", str(ny))
        .replace("__BD__", str(block))
        .replace("__H__", repr(float(h)))
        .replace("__NO__", str(N_OUT))
        .replace("__MO__", str(MAX_OBSTACLES))
        .replace("__OS__", str(OBSTACLE_STRIDE))
        .replace("__MAXC__", str(MAXC))
        .replace("__GC__", str(GPAR_SCALARS))
        .replace("__CS__", str(NODE_STATE))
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
        obs_g: wp.array[float],
        nobs_g: wp.array[int],
        react_g: wp.array[float],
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
        obs_g: wp.array[float],
        nobs_g: wp.array[int],
        react_g: wp.array[float],
        out: wp.array[float],
    ):
        wid = wp.tid()
        step_block(
            u_g, v_g, drive_g, tg0, tg1, wpar, gpar, code_g, pair_g, cst_g, load_g, obs_g, nobs_g, react_g, out, wid
        )

    return step
