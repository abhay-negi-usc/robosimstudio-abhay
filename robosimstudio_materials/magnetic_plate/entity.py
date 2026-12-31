# SPDX-License-Identifier: Apache-2.0
"""``rss.magnetic_plate``: a flexible magnetic build plate on its bed, gripped by whatever the scene brings.

The plate is its mesh (:mod:`~robosimstudio_materials.magnetic_plate.shell`): every node a free point mass at the
steel's real mass, in the frame ``B`` the plate was built in (a body welded to the world there; it has no shape and no
motion). There is no rigid body for the plate, no weld to the fingers, no seat spring and no mode machine. The
mesh's own dynamics give its rigid motion, its bending, the magnet's hold, the grip's stick and slip and the loads
on the arm.

The fingers are the bodies named in ``fingers`` (two, the pads of a gripper). Between their faces the sheet is held by
the shell's clamp (``pad_stiffness`` over ``pad_foam_thickness``, then ``clamp_stiffness``; ``grip_stiffness`` for the
give behind it): the faces' normal force is MuJoCo's, shared over the lip's covered area by a face that pushes and
never pulls, between a *shim* (a thin box the plate puts on the first finger, as wide as what the sheet overlaps of
the faces and as thick as the sheet: the only shape of the plate's in MuJoCo, which carries no mass and does not move
on its own) and the second finger, and the clamp's reaction goes back onto both fingers as a force and torque. Every
other shape near the sheet is touched by points on its cells, in the shell
(:data:`~robosimstudio_materials.magnetic_plate.shell.OBSTACLE_STRIDE`): the fixed shapes built before the plate that
it stands on are the bed, and the shell's bed plane stands for them; the fingers' faces press it through
their pads' give (``pad_stiffness``) wherever the pair does not hold it; every other shape built after the plate, and
every fixed one that stands over the bed (the posts at the plate's edge), presses it stiffly. Each shape's body takes the opposite, at its centre of mass. The rest of the arm, built before the
plate, is not touched.

Every physics step: the pair's frame, speed and grip force are read from the fingers, the shapes near the plate are
staged in ``B``, the shell steps (its launch is the whole of the plate's cost), and its wrench goes onto the fingers
and the shapes' reactions onto their bodies. The grip force is read after the solve, from the shim's contact with
the second finger, and used by the next step.

The plate stands flat in ``B``'s plane, ``B``'s z up: it is welded where the spec puts it, whose rotation may only
turn it about the vertical. ``readings()["phase"]`` says where the sheet is, from its nodes: on the bed, held by the
pads on the bed, carried, or off the bed and not held.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import warp as wp

from robosimstudio.domains.rigid.entity import EntityRigid
from robosimstudio.scene.ref import Ref
from robosimstudio.scene.registry import register_entity
from robosimstudio.specs import ObjectSpec, Vec3
from robosimstudio.specs.asset import ShapeSpec
from robosimstudio.specs.params import REBUILD, RECAPTURE, ui
from robosimstudio_materials.magnetic_plate import shell as SH
from robosimstudio_materials.magnetic_plate.grid import plate_grid
from robosimstudio_materials.magnetic_plate.spec import MagnetSpec, PlateSpec

__all__ = ["EntityMagneticPlate", "MagneticPlateRef", "MagneticPlateSpec", "PadFace", "magnetic_plate"]

ON_BED, HELD_ON_BED, CARRIED, FREE = 0, 1, 2, 3
"""``readings()["phase"]``: the sheet lies on the bed and is not held; it is held with some of it still on the bed; held
with none of it on the bed; not held and off the bed."""

STAGE_MARGIN = 0.01
"""How near the plate's box a shape must come to be staged for a physics step [m]: what the sheet and the shape may
close in a step, with room to spare."""

BED_REACH = 2.0e-3
"""How far from the plate's outline a fixed shape built before it, and no higher than the sheet's mid-plane, is part of
the bed [m]: the shell's bed plane stands in for it."""

MIN_ATTACHED = 1.0e-4
"""The area on the bed [m^2] under which the sheet counts as off it."""

FAULT_DEPTH, FAULT_SPEED = 5.0e-3, 20.0
"""``readings()["failed"]``: a point of the sheet past this depth in a shape [m] (the contact force stops growing at 4 mm,
so the shape is being pushed through), or a node past this speed [m/s] (a sheet falling onto a shape hits it at 3)."""

GATE_ALWAYS, GATE_FINGER = 0, 1
"""A candidate shape: pressed by the sheet's points at its own stiffness, or a finger's face, at the pads' give."""


@dataclass(frozen=True, kw_only=True)
class PadFace:
    """A finger's face, in the finger body's frame: where its middle is, which way the other finger lies, the way its
    length runs (toward the pinched edge's inside: the bite direction) and half its sides.

    The default is the 2F-85's 3D-printed casing (36 mm across, 44.5 mm toward the tip), whose -y faces the other finger.
    """

    centre: Vec3 = (0.0, -0.0081, 0.02225)
    normal: Vec3 = (0.0, -1.0, 0.0)
    along: Vec3 = (0.0, 0.0, 1.0)
    half: tuple[float, float] = (0.02225, 0.018)


@dataclass(frozen=True, kw_only=True)
class MagneticPlateSpec(ObjectSpec):
    """A magnetic build plate: the plate, its magnet and how the fingers hold it.

    Attributes:
        plate: The plate's size and material.
        magnet: The bed's magnet.
        fingers: Labels (the last path segment) of the two bodies that pinch the plate. The first carries the shim.
        pad_face: The fingers' faces (both alike, in each finger's frame).
        grip_stiffness: The give of the fingers and pads between the wrist and the stuck sheet along the faces' length
            (across the pinch line, for a grip on an edge) [N/m]: the springs that hold the sheet's anchors in the
            pair's frame. On the X1E's recorded peels the in-plane force at the Axia80 answered the pinch's travel at
            0.7-8 Hz with 15-29 kN/m along the fingers.
        grip_stiffness_along: The same give along the pinch line, across the faces' length [N/m]: 2-6 kN/m on the X1E's
            recorded peels.
        grip_damping_ratio: The pair's damper on the held patch, as a share of its critical.
        clamp_stiffness: The rigid core behind a pad's foam, pressure per depth once the foam is bottomed out [N/m^3].
            Each face presses the sheet and neither pulls, with the grip force on average, so a bite carries a moment
            of at most about the grip force times its length.
        grip_threshold: The grip force under which the pair does not hold [N].
        pad_stiffness: The foam on the fingers' casing faces, pressure per depth [Pa/m] over its first ``pad_foam_thickness``
            of compression, in the pair's hold and outside it; past that the rigid core takes the load. 2.5e7 is a flat
            20 N press sinking 0.5 mm into the X1E cell's 36 x 44.5 mm casing faces (``door_rl/calibrate_foam.py``). The
            model's casings are the cores: build the scene with rigid casings (not the ``foam`` casing's own slabs), or
            the foam is counted twice.
        pad_foam_thickness: The foam's thickness [m] on the casing's inside, tip, top and bottom faces: 0.5 to 1 mm.
        bed_stiffness: The bed's and every other rigid shape's pressure per depth [Pa/m].
        bed_friction: Coulomb friction between the sheet and the bed [1], node by node on the bed's reaction there (the magnet's
            pull and the sheet's weight): a bristle spring to an anchor that is dragged past the limit.
    """

    plate: PlateSpec = field(default_factory=PlateSpec, metadata=ui(tier=REBUILD, group="sheet"))
    magnet: MagnetSpec = field(default_factory=MagnetSpec, metadata=ui(tier=REBUILD, group="magnet"))
    fingers: tuple[str, ...] = field(default=(), metadata=ui(tier=REBUILD, group="grip"))
    pad_face: PadFace = field(default_factory=PadFace, metadata=ui(tier=REBUILD, group="grip"))
    grip_stiffness: float = field(
        default=2.0e4, metadata=ui(tier=REBUILD, unit="N/m", log=True, range=(1.0e2, 1.0e5), group="grip")
    )
    grip_stiffness_along: float = field(
        default=5.0e3, metadata=ui(tier=REBUILD, unit="N/m", log=True, range=(1.0e2, 1.0e5), group="grip")
    )
    grip_damping_ratio: float = field(default=0.7, metadata=ui(tier=REBUILD, range=(0.0, 2.0), group="grip"))
    clamp_stiffness: float = field(
        default=4.0e11, metadata=ui(tier=REBUILD, unit="N/m^3", log=True, range=(1.0e9, 5.0e11), group="grip")
    )
    grip_threshold: float = field(default=5.0, metadata=ui(tier=REBUILD, unit="N", range=(0.5, 100.0), group="grip"))
    pad_stiffness: float = field(
        default=2.5e7, metadata=ui(tier=RECAPTURE, unit="Pa/m", log=True, range=(1.0e5, 1.0e10), group="grip")
    )
    pad_foam_thickness: float = field(
        default=0.75e-3, metadata=ui(tier=REBUILD, unit="m", range=(0.0, 5.0e-3), group="grip")
    )
    bed_stiffness: float = field(
        default=2.0e9, metadata=ui(tier=REBUILD, unit="Pa/m", log=True, range=(1.0e6, 1.0e10), group="sheet")
    )
    bed_friction: float = field(default=0.35, metadata=ui(tier=REBUILD, range=(0.0, 2.0), group="sheet"))


def magnetic_plate(
    *,
    name: str = "plate",
    at: Vec3 = (0.0, 0.0, 0.0),
    plate: PlateSpec | None = None,
    magnet: MagnetSpec | None = None,
    **kwargs: Any,
) -> MagneticPlateSpec:
    """A magnetic build plate seated on a bed.

    Args:
        name: Key in handles.
        at: The plate's centre in the work-surface frame, on the bed, as the plate's mid-plane stands when it rests:
            half its contact thickness over the bed's top. The frame's rotation may only turn it about the vertical.
        plate: The plate. ``None`` is the placeholder X1E sheet (257 x 257 x 0.5 mm steel).
        magnet: The magnet. ``None`` is the placeholder (10 kPa, 0.30 mm).
        **kwargs: Any other :class:`MagneticPlateSpec` field; ``fingers`` names the bodies that pinch it and
            ``friction`` is the sheet's friction with the shapes it touches.
    """
    plate = plate or PlateSpec()
    magnet = magnet or MagnetSpec()
    rects = plate.rectangles
    lo_x, hi_x = min(r[0] for r in rects), max(r[1] for r in rects)
    lo_y, hi_y = min(r[2] for r in rects), max(r[3] for r in rects)
    half = (0.5 * (hi_x - lo_x), 0.5 * (hi_y - lo_y), 0.5 * plate.contact_thickness)
    kwargs.setdefault("color", (0.55, 0.57, 0.6))
    kwargs.setdefault("obb_grasp", False)  # the plate has no shape for a grasp box to fit
    kwargs.setdefault("contact_gap", 2.0e-4)  # the plate is 0.5 mm thick: a builder-default 2 mm gap would swallow it
    return MagneticPlateSpec(
        name=name,
        shape=ShapeSpec(kind="box", half_extents=half),
        pose=at,
        mass=plate.mass,
        static=True,
        entity="magnetic_plate",
        plate=plate,
        magnet=magnet,
        **kwargs,
    )


# =============================================================================
# Kernels
# =============================================================================
# One thread a world unless it says otherwise. ``bpw`` is the bodies a world holds, so world w's copy of the template
# body ``b`` is ``b + w * bpw``.


@wp.kernel
def _pair(
    body_q: wp.array[wp.transform],
    plate: int,
    bpw: int,
    fa: int,
    fb: int,
    face_c: wp.vec3,
    face_n: wp.vec3,
    face_e1: wp.vec3,
    face_e2: wp.vec3,
    half1: float,
    half2: float,
    slack: float,
    grip: wp.array[float],
    fmu: float,
    nmin: float,
    dt: float,
    first: wp.array[int],
    hist: wp.array2d[float],
    pair: wp.array[float],
):
    # the pad pair's frame in B (centre midway between the faces, normal from the first finger toward the second, e1 along
    # the faces' length), its speed and spin from the last step's, and what it holds (the grip force the last solve read)
    w = wp.tid()
    inv = wp.transform_inverse(body_q[plate + w * bpw])
    ta = inv * body_q[fa + w * bpw]
    tb = inv * body_q[fb + w * bpw]
    n = wp.quat_rotate(wp.transform_get_rotation(ta), face_n)
    e1 = wp.quat_rotate(wp.transform_get_rotation(ta), face_e1)
    e2 = wp.quat_rotate(wp.transform_get_rotation(ta), face_e2)
    pa = wp.transform_point(ta, face_c)
    pb = wp.transform_point(tb, face_c)
    c = 0.5 * (pa + pb)
    vc = wp.vec3(0.0)
    om = wp.vec3(0.0)
    if first[w] == 0:
        pc = wp.vec3(hist[w, 0], hist[w, 1], hist[w, 2])
        vc = (c - pc) / dt
        pn = wp.vec3(hist[w, 3], hist[w, 4], hist[w, 5])
        p1 = wp.vec3(hist[w, 6], hist[w, 7], hist[w, 8])
        p2 = wp.vec3(hist[w, 9], hist[w, 10], hist[w, 11])
        om = 0.5 / dt * (wp.cross(n, n - pn) + wp.cross(e1, e1 - p1) + wp.cross(e2, e2 - p2))
    first[w] = 0
    for k in range(3):
        hist[w, k] = c[k]
        hist[w, 3 + k] = n[k]
        hist[w, 6 + k] = e1[k]
        hist[w, 9 + k] = e2[k]
        pair[w * 32 + k] = c[k]
        pair[w * 32 + 3 + k] = n[k]
        pair[w * 32 + 6 + k] = e1[k]
        pair[w * 32 + 9 + k] = e2[k]
        pair[w * 32 + 12 + k] = vc[k]
        pair[w * 32 + 15 + k] = om[k]
    pair[w * 32 + 18] = half1
    pair[w * 32 + 19] = half2
    pair[w * 32 + 20] = 0.5 * wp.length(pb - pa) + slack
    pair[w * 32 + 21] = grip[w]
    pair[w * 32 + 22] = fmu
    pair[w * 32 + 23] = wp.where(grip[w] > nmin, 1.0, 0.0)


@wp.kernel
def _stage(
    body_q: wp.array[wp.transform],
    body_qd: wp.array[wp.spatial_vector],
    body_com: wp.array[wp.vec3],
    shape_transform: wp.array[wp.transform],
    plate: int,
    bpw: int,
    first: wp.array[int],
    shape: wp.array[int],
    owner: wp.array[int],
    frame: wp.array[int],
    gate: wp.array[int],
    kind: wp.array[int],
    nplanes: wp.array[int],
    planes: wp.array2d[wp.vec4],
    round_: wp.array[wp.vec2],
    box_c: wp.array[wp.vec3],
    box_h: wp.array[wp.vec3],
    outline: wp.vec4,
    out: wp.array[float],
    half_thickness: float,
    margin: float,
    pad: float,
    obstacles: wp.array[float],
    nobs: wp.array[int],
    obs_shape: wp.array2d[int],
    obs_body: wp.array2d[int],
    crowded: wp.array[int],
):
    # One thread a world: the shapes that may touch the sheet this step, in B, as many as fit. A candidate is culled by its box
    # against the sheet's (the outline's, between the lowest and highest node) and by any of its planes the whole box lies past.
    w = wp.tid()
    inv = wp.transform_inverse(body_q[plate + w * bpw])
    zmax = out[w * SH.N_OUT + SH.OUT_ZMAX]
    zmin = out[w * SH.N_OUT + SH.OUT_ZMIN]
    lo = wp.vec3(outline[0] - margin, outline[2] - margin, zmin - half_thickness - margin)
    hi = wp.vec3(outline[1] + margin, outline[3] + margin, zmax + half_thickness + margin)
    pc = 0.5 * (lo + hi)
    ph = 0.5 * (hi - lo)
    count = int(0)
    over = int(0)
    for c in range(first[w], first[w + 1]):
        ob = owner[c]
        ts = shape_transform[shape[c]]
        if frame[c] >= 0:
            ts = body_q[frame[c]] * ts
        vb = wp.vec3(0.0)
        wb = wp.vec3(0.0)
        cb = wp.vec3(0.0)
        if ob >= 0:
            vb = wp.spatial_top(body_qd[ob])
            wb = wp.spatial_bottom(body_qd[ob])
            cb = wp.transform_point(body_q[ob], body_com[ob])
        rel = inv * ts
        r = wp.quat_to_matrix(wp.transform_get_rotation(rel))
        t = wp.transform_get_translation(rel)
        bc = wp.transform_point(rel, box_c[c])
        h = box_h[c]
        bh = wp.vec3(
            wp.abs(r[0, 0]) * h[0] + wp.abs(r[0, 1]) * h[1] + wp.abs(r[0, 2]) * h[2],
            wp.abs(r[1, 0]) * h[0] + wp.abs(r[1, 1]) * h[1] + wp.abs(r[1, 2]) * h[2],
            wp.abs(r[2, 0]) * h[0] + wp.abs(r[2, 1]) * h[1] + wp.abs(r[2, 2]) * h[2],
        )
        if wp.abs(bc[0] - pc[0]) > bh[0] + ph[0] or wp.abs(bc[1] - pc[1]) > bh[1] + ph[1]:
            continue
        if wp.abs(bc[2] - pc[2]) > bh[2] + ph[2]:
            continue
        k = kind[c]
        n = nplanes[c]
        apart = int(0)
        for q in range(n):
            pl = planes[c, q]
            nn = r * wp.vec3(pl[0], pl[1], pl[2])
            d = pl[3] + wp.dot(nn, t)
            near = wp.dot(nn, pc) - (wp.abs(nn[0]) * ph[0] + wp.abs(nn[1]) * ph[1] + wp.abs(nn[2]) * ph[2])
            if near - d > 0.0:
                apart = 1
        if apart == 1:
            continue
        if count >= SH.MAX_OBSTACLES:
            over = 1
            continue
        o = (w * SH.MAX_OBSTACLES + count) * SH.OBSTACLE_STRIDE
        for a in range(3):
            obstacles[o + 2 * a] = wp.max(bc[a] - bh[a], lo[a] - margin)
            obstacles[o + 2 * a + 1] = wp.min(bc[a] + bh[a], hi[a] + margin)
        obstacles[o + 6] = float(k)
        obstacles[o + 7] = float(n)
        obstacles[o + 15] = wp.where(gate[c] == GATE_FINGER, pad, 0.0)
        # B stands still: the shape's rate at B's origin, and its turn, in B's axes
        wbb = wp.quat_rotate_inv(wp.transform_get_rotation(body_q[plate + w * bpw]), wb)
        v0 = wp.quat_rotate_inv(
            wp.transform_get_rotation(body_q[plate + w * bpw]),
            vb + wp.cross(wb, wp.transform_get_translation(body_q[plate + w * bpw]) - cb),
        )
        for a in range(3):
            obstacles[o + 9 + a] = v0[a]
            obstacles[o + 12 + a] = wbb[a]
        if k == 0:
            for q in range(n):
                pl = planes[c, q]
                nn = r * wp.vec3(pl[0], pl[1], pl[2])
                for a in range(3):
                    obstacles[o + 16 + 4 * q + a] = nn[a]
                obstacles[o + 19 + 4 * q] = pl[3] + wp.dot(nn, t)
        else:
            ax = r * wp.vec3(0.0, 0.0, 1.0)
            for a in range(3):
                obstacles[o + 16 + a] = t[a]
                obstacles[o + 19 + a] = ax[a]
            obstacles[o + 22] = round_[c][0]
            obstacles[o + 23] = round_[c][1]
        obs_shape[w, count] = shape[c]
        obs_body[w, count] = ob
        count += 1
    nobs[w] = count
    crowded[w] = crowded[w] + over


@wp.kernel
def _react(
    nobs: wp.array[int],
    obs_body: wp.array2d[int],
    react: wp.array[float],
    body_q: wp.array[wp.transform],
    body_com: wp.array[wp.vec3],
    plate: int,
    bpw: int,
    obs_force: wp.array2d[wp.vec3],
    obs_press: wp.array2d[wp.spatial_vector],
    body_f: wp.array[wp.spatial_vector],
):
    # One thread a world and staged shape: what the sheet's points put on the shape, in world axes, onto its body at the
    # centre of mass, and read whole with its moment about the world's origin
    w, k = wp.tid()
    if k >= nobs[w]:
        obs_force[w, k] = wp.vec3(0.0)
        obs_press[w, k] = wp.spatial_vector()
        return
    tp = body_q[plate + w * bpw]
    q = wp.transform_get_rotation(tp)
    o = (w * SH.MAX_OBSTACLES + k) * 6
    f = wp.quat_rotate(q, wp.vec3(react[o], react[o + 1], react[o + 2]))
    m = wp.quat_rotate(q, wp.vec3(react[o + 3], react[o + 4], react[o + 5]))
    at = wp.transform_get_translation(tp)
    obs_force[w, k] = f
    obs_press[w, k] = wp.spatial_vector(f, m + wp.cross(at, f))
    ob = obs_body[w, k]
    if ob < 0:
        return
    com = wp.transform_point(body_q[ob], body_com[ob])
    wp.atomic_add(body_f, ob, wp.spatial_vector(f, m + wp.cross(at - com, f)))


@wp.kernel
def _wrench(
    out: wp.array[float],
    pair: wp.array[float],
    body_q: wp.array[wp.transform],
    body_com: wp.array[wp.vec3],
    plate: int,
    bpw: int,
    fa: int,
    fb: int,
    faults: wp.array[int],
    clamp: wp.array2d[float],
    body_f: wp.array[wp.spatial_vector],
):
    # the sheet's force and moment on the pair, about its centre, in B: half onto each finger, at its centre of mass
    w = wp.tid()
    f = wp.vec3(out[w * SH.N_OUT], out[w * SH.N_OUT + 1], out[w * SH.N_OUT + 2])
    m = wp.vec3(out[w * SH.N_OUT + 3], out[w * SH.N_OUT + 4], out[w * SH.N_OUT + 5])
    # the shell skips a non-finite node in its sums: its count is the sheet's fault, the wrench alone may still read finite
    nonfinite = out[w * SH.N_OUT + SH.OUT_NONFINITE]
    if nonfinite > 0.0 or not (
        wp.isfinite(f[0]) and wp.isfinite(f[1]) and wp.isfinite(f[2]) and wp.isfinite(m[0]) and wp.isfinite(m[1])
    ):
        faults[w] = faults[w] + 1
        for k in range(9):
            clamp[w, k] = 0.0
        return
    tp = body_q[plate + w * bpw]
    q = wp.transform_get_rotation(tp)
    fw = wp.quat_rotate(q, f)
    mw = wp.quat_rotate(q, m)
    c = wp.transform_point(tp, wp.vec3(pair[w * 32], pair[w * 32 + 1], pair[w * 32 + 2]))
    for k in range(3):
        clamp[w, k] = fw[k]
        clamp[w, 3 + k] = mw[k]
        clamp[w, 6 + k] = c[k]
    for s in range(2):
        b = fa + w * bpw
        if s == 1:
            b = fb + w * bpw
        com = wp.transform_point(body_q[b], body_com[b])
        wp.atomic_add(body_f, b, wp.spatial_vector(0.5 * fw, 0.5 * mw + wp.cross(c - com, 0.5 * fw)))


@wp.kernel
def _shim(
    out: wp.array[float],
    pair: wp.array[float],
    body_q: wp.array[wp.transform],
    plate: int,
    bpw: int,
    fa: int,
    face_c: wp.vec3,
    face_n: wp.vec3,
    face_e1: wp.vec3,
    face_e2: wp.vec3,
    shim: int,
    thickness: float,
    size: wp.array2d[wp.vec3],
    pos: wp.array2d[wp.vec3],
):
    # the shim: the box of the pad faces the sheet overlaps, a sheet's thickness thick, on the first finger's face (its
    # axes are the finger's own: the pair's frame is built from them); with nothing under the faces, a speck in the finger
    w = wp.tid()
    x0 = out[w * SH.N_OUT + SH.OUT_FOOTPRINT]
    x1 = out[w * SH.N_OUT + SH.OUT_FOOTPRINT + 1]
    y0 = out[w * SH.N_OUT + SH.OUT_FOOTPRINT + 2]
    y1 = out[w * SH.N_OUT + SH.OUT_FOOTPRINT + 3]
    tf = body_q[fa + w * bpw]
    tp = body_q[plate + w * bpw]
    qp = wp.transform_get_rotation(tp)
    c = wp.transform_point(tp, wp.vec3(pair[w * 32], pair[w * 32 + 1], pair[w * 32 + 2]))
    e1 = wp.quat_rotate(qp, wp.vec3(pair[w * 32 + 6], pair[w * 32 + 7], pair[w * 32 + 8]))
    e2 = wp.quat_rotate(qp, wp.vec3(pair[w * 32 + 9], pair[w * 32 + 10], pair[w * 32 + 11]))
    n = wp.quat_rotate(wp.transform_get_rotation(tf), face_n)
    face = wp.transform_point(tf, face_c)
    lat = c - n * wp.dot(c - face, n)
    inv = wp.transform_inverse(tf)
    if x1 > x0 and y1 > y0:
        mid = lat + e1 * (0.5 * (x0 + x1)) + e2 * (0.5 * (y0 + y1)) + n * (0.5 * thickness)
        h1 = 0.5 * (x1 - x0)
        h2 = 0.5 * (y1 - y0)
        ht = 0.5 * thickness
        size[w, shim] = wp.vec3(
            wp.abs(face_e1[0]) * h1 + wp.abs(face_e2[0]) * h2 + wp.abs(face_n[0]) * ht,
            wp.abs(face_e1[1]) * h1 + wp.abs(face_e2[1]) * h2 + wp.abs(face_n[1]) * ht,
            wp.abs(face_e1[2]) * h1 + wp.abs(face_e2[2]) * h2 + wp.abs(face_n[2]) * ht,
        )
        pos[w, shim] = wp.transform_point(inv, mid)
    else:
        size[w, shim] = wp.vec3(1.0e-6, 1.0e-6, 1.0e-6)
        pos[w, shim] = wp.transform_point(inv, lat) - face_n * 2.0e-3


@wp.kernel
def _grip_force(
    nacon: wp.array[int],
    geom: wp.array[wp.vec2i],
    worldid: wp.array[int],
    force: wp.array[wp.spatial_vector],
    shim: int,
    partner: wp.array[int],
    grip: wp.array[float],
):
    # the grip force: the normal force of the shim's contacts with the second finger
    i = wp.tid()
    if i >= nacon[0]:
        return
    g = geom[i]
    if (g[0] == shim and partner[g[1]] == 1) or (g[1] == shim and partner[g[0]] == 1):
        f = force[i]
        wp.atomic_add(grip, worldid[i], wp.length(wp.vec3(f[0], f[1], f[2])))


@wp.kernel
def _draw_sheet(
    body_q: wp.array[wp.transform],
    u: wp.array[wp.float64],
    nodes: wp.array[wp.vec3],
    node_id: wp.array[int],
    nn: int,
    plate: int,
    bpw: int,
    first: int,
    per_world: int,
    particle_q: wp.array[wp.vec3],
):
    # each world's sheet node, from B into the world: what MagneticPlateRef.sheet() gives, for the renderers' mesh to read
    world, k = wp.tid()
    id = node_id[k]
    o = 3 * (world * nn + id)
    d = wp.vec3(float(u[o]), float(u[o + 1]), float(u[o + 2]))
    particle_q[first + world * per_world + k] = wp.transform_point(body_q[plate + world * bpw], nodes[k] + d)


def _fixed_bodies(model) -> np.ndarray:
    """Per body: whether it is fixed to the world through fixed joints only."""
    import newton

    kind, parent, child = model.joint_type.numpy(), model.joint_parent.numpy(), model.joint_child.numpy()
    fixed = np.zeros(model.body_count, bool)
    welded = kind == int(newton.JointType.FIXED)
    while True:
        new = welded & ((parent < 0) | fixed[np.maximum(parent, 0)]) & ~fixed[child]
        if not new.any():
            return fixed
        fixed[child[new]] = True


def _rotation(q: np.ndarray) -> np.ndarray:
    x, y, z, w = (float(v) for v in q)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def _compose(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``a * b`` for transforms ``(p, q)`` as Newton stores them, as a rotation and a translation."""
    ra = _rotation(a[3:7])
    return ra @ _rotation(b[3:7]), ra @ b[:3] + a[:3]


def _relative(frame: np.ndarray, pose) -> tuple[np.ndarray, np.ndarray]:
    """``pose`` (a stored transform or a rotation and translation) in ``frame``'s axes."""
    r, t = pose if isinstance(pose, tuple) else (_rotation(pose[3:7]), pose[:3])
    rf = _rotation(frame[3:7])
    return rf.T @ r, rf.T @ (t - frame[:3])


def _touches(pose: tuple[np.ndarray, np.ndarray], geometry, box: tuple[np.ndarray, np.ndarray]) -> bool:
    """Whether a shape at ``pose`` meets the axis-aligned ``box``: its own box does, and none of its planes has the
    box wholly outside."""
    r, t = pose
    _, _, planes, centre, half = geometry
    c, h = r @ centre + t, np.abs(r) @ half
    pc, ph = 0.5 * (box[0] + box[1]), 0.5 * (box[1] - box[0])
    if np.any(np.abs(c - pc) > h + ph):
        return False
    for *n, d in planes:
        nn = r @ np.asarray(n)
        if nn @ pc - np.abs(nn) @ ph - (d + nn @ t) > 0.0:
            return False
    return True


def _top(pose: tuple[np.ndarray, np.ndarray], geometry) -> float:
    """The height of a shape's top at ``pose``: its own box's."""
    r, t = pose
    _, _, _, centre, half = geometry
    return float((r @ centre + t)[2] + (np.abs(r) @ half)[2])


def _box_planes(centre: np.ndarray, half: np.ndarray) -> list[tuple[float, float, float, float]]:
    return [
        tuple(float(v) for v in (*(sign * np.eye(3)[a]), sign * centre[a] + half[a]))
        for a in range(3)
        for sign in (1.0, -1.0)
    ]


def _shape_geometry(kind: int, scale: np.ndarray, source: Any):
    """A shape as the sheet touches it, in its own frame: ``(kind, (radius, half height), planes, box centre, box
    half)``, the kinds the step kernel's (0 a convex polytope, 1 a sphere, 2 a capsule, 3 a cylinder, the round ones
    along their z). A mesh is its convex hull, as MuJoCo collides it, or past ``MAX_PLANES`` faces its bounding box;
    a plane is its half-space. ``None`` for a shape it does not touch."""
    import newton

    g = newton.GeoType
    sx, sy, sz = (float(v) for v in scale[:3])
    zero = np.zeros(3)
    if kind == g.BOX:
        half = np.array([sx, sy, sz])
        return 0, (0.0, 0.0), _box_planes(zero, half), zero, half
    if kind == g.PLANE:
        big = 1.0e3
        return 0, (0.0, 0.0), [(0.0, 0.0, 1.0, 0.0)], np.array([0.0, 0.0, -big]), np.array([big, big, big])
    if kind == g.SPHERE:
        return 1, (sx, 0.0), [], zero, np.array([sx, sx, sx])
    if kind == g.CAPSULE:
        return 2, (sx, sy), [], zero, np.array([sx, sx, sy + sx])
    if kind == g.CYLINDER:
        return 3, (sx, sy), [], zero, np.array([sx, sx, sy])
    if kind in (g.ELLIPSOID, g.CONE):
        half = np.array([sx, sy, sz]) if kind == g.ELLIPSOID else np.array([sx, sx, sy])
        return 0, (0.0, 0.0), _box_planes(zero, half), zero, half
    if kind in (g.MESH, g.CONVEX_MESH) and source is not None:
        v = np.asarray(source.vertices, np.float64).reshape(-1, 3) * np.array([sx, sy, sz])
        lo, hi = v.min(axis=0), v.max(axis=0)
        centre, half = 0.5 * (lo + hi), 0.5 * (hi - lo)
        tri = np.asarray(source.indices, np.int64).reshape(-1, 3)
        n = np.cross(v[tri[:, 1]] - v[tri[:, 0]], v[tri[:, 2]] - v[tri[:, 0]])
        size = float(np.max(hi - lo))
        length = np.linalg.norm(n, axis=1)
        keep = length > 1.0e-12 * max(size, 1.0e-9) ** 2
        n = n[keep] / length[keep, None]
        d = np.einsum("ij,ij->i", n, v[tri[keep, 0]])
        out = n @ v.mean(axis=0) > d
        n[out], d[out] = -n[out], -d[out]
        # a hull's face has every vertex on its inner side; a mesh with a face that does not is not convex
        support = (v @ n.T - d[None, :] <= 1.0e-5 * size).all(axis=0)
        _, at = np.unique(np.round(np.c_[n, d / max(size, 1.0e-9)] * 1.0e4), axis=0, return_index=True)
        unique = sorted(set(at.tolist()))
        if support.all() and 4 <= len(unique) <= SH.MAX_PLANES:
            return 0, (0.0, 0.0), [(*n[k], d[k]) for k in unique], centre, half
        return 0, (0.0, 0.0), _box_planes(centre, half), centre, half
    return None


class MagneticPlateRef(Ref):
    """What ``scene.add(rss.magnetic_plate(...))`` hands back."""

    __slots__ = ()

    def readings(self) -> dict[str, np.ndarray]:
        """Per world, from the last physics step: ``phase`` (0 on the bed, 1 held with some on the bed, 2 carried, 3 off
        the bed and not held), ``grip`` (the pair's normal force [N]), ``held_area`` (what the pads hold [m^2]),
        ``attached_area`` (within a decay length of the bed [m^2]), ``pull`` (the magnet's total pull [N]), ``bed_load``
        (the bed's [N]), ``lift`` (the highest node over the bed [m]), ``contact`` (what the sheet put on the shapes it
        touched, summed [N]), ``crowded`` (steps on which more shapes stood near the plate than it stages), ``faults``
        (steps its sheet went non-finite and its wrench was dropped), ``speed`` (the fastest node [m/s]), ``depth`` (the
        deepest a point of the sheet stood in a shape's surface, ``eo`` and a finger's foam aside [m]) and ``failed``
        (the sheet went non-finite, or a point stood past :data:`FAULT_DEPTH` in a shape, or a node ran past
        :data:`FAULT_SPEED`: an episode that reads it can end there)."""
        return self.entity.readings()

    def contacts(self) -> dict[str, np.ndarray]:
        """Per world and staged shape, the shape, the force the sheet put on it and that push's moment about the world's
        origin [N, N m], in world axes."""
        return self.entity.contacts()

    def sheet(self) -> np.ndarray:
        """Per world, where the sheet's nodes stand in the world, ``(worlds, nodes, 3)`` [m]."""
        return self.entity.sheet()


@register_entity("magnetic_plate")
class EntityMagneticPlate(EntityRigid):
    """The welded frame B, the pair's shim and the shell behind them, one set per world."""

    spec: MagneticPlateSpec
    world_aware = True
    ref = MagneticPlateRef

    def _add_primitive(self, builder, pose) -> None:
        """B: a body welded where the spec puts the plate, with no shape, and the sheet's particles for the renderers."""
        xform = wp.transform(tuple(float(v) for v in pose[:3]), wp.quat(*[float(v) for v in pose[3:7]]))
        self.body = self._add_welded_link(builder, xform)
        r = _rotation(np.asarray(pose[3:7], float))
        if abs(r[2, 2]) < 1.0 - 1.0e-6:
            raise ValueError(
                f"magnetic plate {self.spec.name!r} may only be turned about the vertical, got {pose[3:7]}"
            )
        self._shape_mark = builder.shape_count
        self._add_sheet(builder, pose)

    def _add_sheet(self, builder, pose) -> None:
        """One inert, massless particle per sheet node, for the renderers' mesh to stand on, flat at the seat for now.

        Flags 0: no solver or collision pass reads a particle that is not active, so nothing acts on them; the
        :func:`_draw_sheet` stage writes them from the shell after every control step. They are not in
        :meth:`owned_particles`.
        """
        grid = plate_grid(self.spec.plate)
        X, Y = grid.node_coordinates()
        rotation = _rotation(np.asarray(pose[3:7], float))
        flat = np.stack([X[grid.exists], Y[grid.exists], np.zeros(int(grid.exists.sum()))], -1)
        world = flat @ rotation.T + np.asarray(pose[:3], float)
        first = builder.particle_count
        for p in world:
            builder.add_particle(
                wp.vec3(*[float(v) for v in p]), wp.vec3(0.0, 0.0, 0.0), mass=0.0, radius=1.0e-3, flags=0
            )
        self._sheet_range = (first, builder.particle_count)

    def owned_particles(self) -> np.ndarray:
        return np.zeros(0, dtype=np.int32)

    def extra_handles(self, model) -> dict[str, Any]:
        """The sheet as a mesh over its nodes' particles (in the order of :meth:`MagneticPlateRef.sheet`)."""
        from robosimstudio.scene.handles import DeformableHandle

        del model
        first, last = self._sheet_range
        return {
            f"{self.name}_sheet": DeformableHandle(
                name=f"{self.name}_sheet",
                particles=np.arange(first, last, dtype=np.int32),
                triangles=plate_grid(self.spec.plate).triangles(),
            )
        }

    def after_scene_built(self, builder, entities) -> None:
        """The shim on the first finger's face; the two fingers' shapes do not touch each other."""
        del entities
        from robosimstudio.scene.entity import label_index

        if len(self.spec.fingers) != 2:
            raise ValueError(f"a magnetic plate is pinched by two fingers, got {self.spec.fingers}")
        fa, fb = (label_index(builder.body_label, name) for name in self.spec.fingers)
        self._finger_bodies = [fa, fb]
        shapes = [[s for s in range(builder.shape_count) if int(builder.shape_body[s]) == b] for b in (fa, fb)]
        # two fingers on the faces of a 0.5 mm sheet stand closer than their contacts' give: unfiltered, a 235 N pinch
        # pressed pad on pad through the sheet instead of on it. The shim is added after these, so it meets the second.
        for a in shapes[0]:
            for b in shapes[1]:
                builder.add_shape_collision_filter_pair(a, b)
        face = self.spec.pad_face
        e1, n = np.asarray(face.along, float), np.asarray(face.normal, float)
        for v in (e1, n):
            if np.sort(np.abs(v))[-1] < 1.0 - 1.0e-9 or abs(np.linalg.norm(v) - 1.0) > 1.0e-9:
                raise ValueError(f"the pad face's axes must be a finger's own axes, got {face}")
        cfg = builder.default_shape_cfg.copy()
        cfg.density = 0.0
        cfg.mu = 0.0
        cfg.has_particle_collision = False
        cfg.is_visible = False
        cfg.gap = self.spec.contact_gap if self.spec.contact_gap is not None else 2.0e-4
        t = self.spec.plate.contact_thickness
        c = np.asarray(face.centre, float) + n * 0.5 * t
        shim = builder.add_shape_box(
            body=fa,
            xform=wp.transform(tuple(float(v) for v in c), wp.quat_identity()),
            hx=float(abs(e1[0]) * face.half[0] + abs(n[0]) * 0.5 * t + 1.0e-3 * (1 - abs(e1[0]) - abs(n[0]))),
            hy=float(abs(e1[1]) * face.half[0] + abs(n[1]) * 0.5 * t + 1.0e-3 * (1 - abs(e1[1]) - abs(n[1]))),
            hz=float(abs(e1[2]) * face.half[0] + abs(n[2]) * 0.5 * t + 1.0e-3 * (1 - abs(e1[2]) - abs(n[2]))),
            label=f"{self.spec.name}_shim",
            cfg=cfg,
        )
        # the shim's contacts take its condim (1: no friction) and its solref and solimp, as it outranks the finger's shapes
        priority = builder.custom_attributes["mujoco:geom_priority"]
        condim = builder.custom_attributes["mujoco:condim"]
        ranks = priority.values or {}
        top = max((int(ranks.get(s, priority.default)) for mine in shapes for s in mine), default=priority.default)
        priority.values = {**ranks, shim: top + 1}
        condim.values = {**(condim.values or {}), shim: 1}
        self._template_shim = shim

    def contribute_hooks(self, hooks) -> None:
        model = self.stepping_model or self.model
        worlds = self.worlds
        self._nw = worlds.num_worlds if worlds is not None else 1
        self._bpw = worlds.bodies_per_world if worlds is not None else model.body_count
        self._device = model.device
        self._model = model
        spec = self.spec
        mu = 1.0 if spec.friction is None else float(spec.friction)
        self._mu = mu
        self.shell = SH.PlateShell(
            spec.plate,
            spec.magnet,
            nworld=self._nw,
            device=self._device,
            bed_stiffness=spec.bed_stiffness,
            grip_stiffness=(spec.grip_stiffness, spec.grip_stiffness_along),
            grip_damping_ratio=spec.grip_damping_ratio,
            clamp_stiffness=spec.clamp_stiffness,
            foam_stiffness=spec.pad_stiffness,
            foam_thickness=spec.pad_foam_thickness,
            obstacle_friction=mu,
            bed_friction=spec.bed_friction,
        )
        dev, nw = self._device, self._nw
        self._grip = wp.zeros(nw, dtype=float, device=dev)
        self._first = wp.ones(nw, dtype=int, device=dev)
        self._hist = wp.zeros((nw, 12), dtype=float, device=dev)
        self._faults, self._crowded = wp.zeros(nw, dtype=int, device=dev), wp.zeros(nw, dtype=int, device=dev)
        mo = SH.MAX_OBSTACLES
        self.obstacle_shape = wp.full((nw, mo), -1, dtype=int, device=dev)
        """Per world and staged shape, the model's shape index; the first ``nobs`` of each world are staged."""
        self.obstacle_body = wp.full((nw, mo), -1, dtype=int, device=dev)
        self.obstacle_force = wp.zeros((nw, mo), dtype=wp.vec3, device=dev)
        self.obstacle_press = wp.zeros((nw, mo), dtype=wp.spatial_vector, device=dev)
        """Per world and staged shape, what the sheet's points pressed on it: the force and its moment about the world's
        origin, in world axes [N, N m]. ``obstacle_body`` says whose it is."""
        self.clamp = wp.zeros((nw, 9), dtype=float, device=dev)
        """Per world, what the sheet put on the fingers through the pair, in world axes: the force [N] and the moment about
        the pair's centre [N m], and that centre [m]. The two fingers took half each."""
        self._set_obstacles()
        grid = self.shell.grid
        X, Y = grid.node_coordinates()
        self._nodes = wp.array(
            np.stack([X[grid.exists], Y[grid.exists], np.zeros(int(grid.exists.sum()))], 1), dtype=wp.vec3, device=dev
        )
        self._node_id = wp.array(np.flatnonzero(grid.exists.ravel()), dtype=int, device=dev)
        hooks.add("rigid_force", self._force_stage, name=f"magnetic-plate:{self.name}")
        hooks.add("after", self._draw, name=f"magnetic-plate-sheet:{self.name}")

    # ------------------------------------------------------------------ the substep
    def _force_stage(self, state, dt) -> None:
        spec, sh, dev, nw, model = self.spec, self.shell, self._device, self._nw, self._model
        if abs(dt - sh.physics_dt) > 1.0e-6:
            raise RuntimeError(f"the plate's shell steps {sh.physics_dt} s and the scene's physics step is {dt} s")
        fa, fb = self._finger_bodies
        face = spec.pad_face
        n = wp.vec3(*face.normal)
        e1 = wp.vec3(*face.along)
        e2 = wp.vec3(*np.cross(face.normal, face.along))
        wp.launch(
            _pair, dim=nw, device=dev,
            inputs=[
                state.body_q, self.body, self._bpw, fa, fb, wp.vec3(*face.centre), n, e1, e2, face.half[0], face.half[1],
                1.0e-3, self._grip, 2.0 * self._mu, spec.grip_threshold, float(dt), self._first, self._hist, sh.pair,
            ],
        )  # fmt: skip
        ob = self._obstacles
        wp.launch(
            _stage, dim=nw, device=dev,
            inputs=[
                state.body_q, state.body_qd, model.body_com, model.shape_transform, self.body, self._bpw, ob["first"],
                ob["shape"], ob["owner"], ob["frame"], ob["gate"], ob["kind"], ob["nplanes"], ob["planes"], ob["round"], ob["box_c"],
                ob["box_h"], ob["outline"], sh.out, 0.5 * spec.plate.contact_thickness, STAGE_MARGIN, spec.pad_stiffness,
                sh.obstacles, sh.nobs, self.obstacle_shape, self.obstacle_body, self._crowded,
            ],
        )  # fmt: skip
        sh.step()
        wp.launch(
            _react, dim=(nw, SH.MAX_OBSTACLES), device=dev,
            inputs=[
                sh.nobs, self.obstacle_body, sh.react, state.body_q, model.body_com, self.body, self._bpw,
                self.obstacle_force, self.obstacle_press, state.body_f,
            ],
        )  # fmt: skip
        wp.launch(
            _wrench, dim=nw, device=dev,
            inputs=[sh.out, sh.pair, state.body_q, model.body_com, self.body, self._bpw, fa, fb, self._faults, self.clamp, state.body_f],
        )  # fmt: skip
        wp.launch(
            _shim, dim=nw, device=dev,
            inputs=[
                sh.out, sh.pair, state.body_q, self.body, self._bpw, fa, wp.vec3(*face.centre), n, e1, e2, self._shim_geom,
                spec.plate.contact_thickness, self.solver.mjw_model.geom_size, self.solver.mjw_model.geom_pos,
            ],
        )  # fmt: skip

    def _contact_stage(self, state, dt) -> None:
        """After MuJoCo's solve: the grip force the next step's pair holds with."""
        del state, dt
        data, model, dev = self.solver.mjw_data, self.solver.mjw_model, self._device
        self._grip.zero_()
        with wp.ScopedDevice(dev):
            self._mjw.contact_force(model, data, self._ids, True, self._cforce)
        wp.launch(
            _grip_force, dim=int(data.contact.geom.shape[0]), device=dev,
            inputs=[data.nacon, data.contact.geom, data.contact.worldid, self._cforce, self._shim_geom, self._partner, self._grip],
        )  # fmt: skip

    def _draw(self, state, dt=0.0) -> None:
        """Write every world's sheet nodes into the particles the renderers draw it by."""
        del dt
        per_world = self.worlds.particles_per_world if self.worlds is not None else 0
        wp.launch(
            _draw_sheet, dim=(self._nw, self._nodes.shape[0]), device=self._device,
            inputs=[state.body_q, self.shell.u, self._nodes, self._node_id, self.shell.nn, self.body, self._bpw,
                    self._sheet_range[0], per_world, state.particle_q],
        )  # fmt: skip

    # ------------------------------------------------------------------ lifecycle
    def on_scene_ready(self, pipeline) -> None:
        from robosimstudio.core.schedule import Stage

        solver = getattr(getattr(pipeline, "program", None), "mujoco_solver", None)
        if solver is None:
            raise RuntimeError(
                "a magnetic plate reads its pinch from MuJoCo's contacts: the scene has no MuJoCo solver"
            )
        import mujoco_warp as mjw

        self.solver, self._mjw = solver, mjw
        dev, nw = self._device, self._nw
        model, data = solver.mjw_model, solver.mjw_data
        cap = int(data.contact.geom.shape[0])
        self._ids = wp.array(np.arange(cap, dtype=np.int32), dtype=int, device=dev)
        self._cforce = wp.zeros(cap, dtype=wp.spatial_vector, device=dev)
        shape_of = solver.mjc_geom_to_newton_shape.numpy()[0]
        body_of = self._model.shape_body.numpy()
        shim = self._shim_shapes()[0]  # MuJoCo's geoms are world 0's shapes, batched over the worlds
        _, fb = self._finger_bodies
        geoms = np.arange(len(shape_of))
        is_shim = shape_of == shim
        if not is_shim.any():
            raise RuntimeError(f"the plate's shim (shape {shim}) is not a MuJoCo geom")
        self._shim_geom = int(geoms[is_shim][0])
        on_b = np.array([s >= 0 and int(body_of[s]) == fb for s in shape_of])
        self._partner = wp.array(on_b.astype(np.int32), dtype=int, device=dev)
        # the shim's size and place are per world
        for name in ("geom_size", "geom_pos"):
            arr = getattr(model, name)
            if arr.shape[0] != nw:
                setattr(model, name, wp.array(np.tile(arr.numpy()[:1], (nw, 1, 1)), dtype=arr.dtype, device=dev))
        # the shim touches the second finger and nothing else: MuJoCo's own pair table, for every other geom
        pairs = {tuple(sorted((int(self._shim_geom), int(g)))) for g in geoms[~on_b & ~is_shim]}
        for table, ids in (
            (model.nxn_geom_pair, model.nxn_pairid),
            (model.nxn_geom_pair_filtered, model.nxn_pairid_filtered),
        ):
            rows = [k for k, p in enumerate(table.numpy().tolist()) if tuple(p) in pairs]
            if rows:
                pid = ids.numpy()
                pid[rows, 0] = -2  # MuJoCo Warp's excluded contact; a collision sensor's column is left alone
                ids.assign(pid)
        pipeline.schedule.add(
            Stage(name=f"magnetic-plate-contacts:{self.name}", fn=self._contact_stage, phase="post_solve")
        )
        pipeline.invalidate_graph()
        self.pipeline = pipeline

    def _shim_shapes(self) -> list[int]:
        """The model's index of every world's shim, world 0's first: the scene's builder is replicated after the shim is
        added, so each world's first finger carries a copy."""
        labels = [str(s).rsplit("/", 1)[-1] for s in self._model.shape_label]
        return [i for i, label in enumerate(labels) if label == f"{self.spec.name}_shim"]

    def _set_obstacles(self) -> None:
        """The shapes the sheet may touch in each world, each one's geometry in its own frame, for :func:`_stage`.

        A colliding shape off the plate is a candidate, unless it is a moving body's built before the plate other than a
        finger's (the rest of the arm: those it never touches). A fixed one built before it that lies under the plate where
        it stands, no higher than the sheet's mid-plane (the bed and its pad), is what the shell's bed plane stands for, and
        is left out; one that stands over the bed beside the plate (the posts and guides at its edge) stops the sheet like
        any other. A finger's presses through its pad's give where the pair does not hold the sheet. No world's shim is
        one: it is MuJoCo's stand-in for the sheet between the faces.

        A shape stands where its body puts it, read every step (``frame``), whether the body moves or is welded to the
        world: a static of a build with several worlds, and an articulation's fixed root (a printer's case), carry their
        shapes on such a body. Only a moving body (``owner``) takes the sheet's push and lends the shape its motion.
        """
        import newton

        model, nw, bpw, dev = self._model, self._nw, self._bpw, self._device
        body_of = model.shape_body.numpy()
        world_of = model.shape_world.numpy()
        flags = model.shape_flags.numpy()
        types = model.shape_type.numpy()
        scale = model.shape_scale.numpy()
        fixed = _fixed_bodies(model)
        body_q = model.body_q.numpy()
        shape_tf = model.shape_transform.numpy()
        rects = self.spec.plate.rectangles
        under = (
            np.array([min(r[0] for r in rects) - BED_REACH, min(r[2] for r in rects) - BED_REACH, -1.0e3]),
            np.array([max(r[1] for r in rects) + BED_REACH, max(r[3] for r in rects) + BED_REACH, 0.0]),
        )
        collide = (flags & int(newton.ShapeFlags.COLLIDE_SHAPES)) != 0
        shims = set(self._shim_shapes())
        fingers = {b + w * bpw for b in self._finger_bodies for w in range(nw)}
        first_shape = {w: int(np.flatnonzero(world_of == w)[0]) for w in range(nw) if (world_of == w).any()}
        rows, first, skipped = [], [0], set()
        for w in range(nw):
            cands = [
                int(s)
                for s in np.flatnonzero(collide & ((world_of == w) | (world_of == -1)))
                if int(body_of[s]) != self.body + w * bpw and int(s) not in shims
            ]
            for s in cands:
                b = int(body_of[s])
                still = b < 0 or bool(fixed[b])
                finger = b in fingers
                before = int(world_of[s]) == -1 or int(s) - first_shape[w] < self._shape_mark
                if before and not still and not finger:
                    continue
                geometry = _shape_geometry(int(types[s]), scale[s], model.shape_source[s])
                if geometry is None:
                    skipped.add(int(types[s]))
                    continue
                if before and not finger:
                    pose = _compose(body_q[b], shape_tf[s]) if b >= 0 else shape_tf[s]
                    rel = _relative(body_q[self.body + w * bpw], pose)
                    if _touches(rel, geometry, under) and _top(rel, geometry) <= 0.0:
                        continue
                rows.append((int(s), b if not still else -1, GATE_FINGER if finger else GATE_ALWAYS, *geometry, b))
            first.append(len(rows))
        if skipped:
            print(f"[rss] magnetic plate {self.name}: the sheet does not touch shapes of type {sorted(skipped)}")
        planes = np.zeros((max(len(rows), 1), SH.MAX_PLANES, 4), np.float32)
        for r, row in enumerate(rows):
            planes[r, : len(row[5])] = row[5]
        col = lambda k, dtype=np.float32: np.array([row[k] for row in rows] or [0], dtype)  # noqa: E731
        vec = lambda k, n: np.array([row[k] for row in rows] or [np.zeros(n)], np.float32)  # noqa: E731
        self._obstacles = {
            "first": wp.array(np.array(first, np.int32), dtype=int, device=dev),
            "shape": wp.array(col(0, np.int32), dtype=int, device=dev),
            "owner": wp.array(col(1, np.int32), dtype=int, device=dev),
            "frame": wp.array(col(8, np.int32), dtype=int, device=dev),
            "gate": wp.array(col(2, np.int32), dtype=int, device=dev),
            "kind": wp.array(col(3, np.int32), dtype=int, device=dev),
            "nplanes": wp.array(np.array([len(row[5]) for row in rows] or [0], np.int32), dtype=int, device=dev),
            "round": wp.array(vec(4, 2), dtype=wp.vec2, device=dev),
            "planes": wp.array(planes, dtype=wp.vec4, device=dev),
            "box_c": wp.array(vec(6, 3), dtype=wp.vec3, device=dev),
            "box_h": wp.array(vec(7, 3), dtype=wp.vec3, device=dev),
            "outline": wp.vec4(
                min(r[0] for r in rects), max(r[1] for r in rects), min(r[2] for r in rects), max(r[3] for r in rects)
            ),
        }

    def reset(self, pipeline, episode, *, world: int = 0) -> None:
        """Lay this world's sheet flat on the bed at rest, its pair open and its shim a speck."""
        del pipeline, episode
        flags = np.zeros(self._nw, np.int32)
        flags[world] = 1
        self.shell.reset(flags)
        for arr, value in ((self._first, 1), (self._grip, 0.0), (self._faults, 0)):
            host = arr.numpy()
            host[world] = value
            arr.assign(host)

    def contacts(self) -> dict[str, np.ndarray]:
        """Per world and staged shape, what the sheet put on it in the last physics step: ``shape`` (the model's shape
        index, -1 past the staged ones), ``force`` (what its body took) [N], and ``pressed`` and ``pressed_moment`` (the
        same, with that push's moment about the world's origin) [N, N m], in world axes."""
        nobs = self.shell.nobs.numpy()
        shape = self.obstacle_shape.numpy().copy()
        shape[np.arange(SH.MAX_OBSTACLES)[None, :] >= nobs[:, None]] = -1
        press = self.obstacle_press.numpy()
        return {
            "shape": shape,
            "force": self.obstacle_force.numpy().copy(),
            "pressed": press[..., :3].copy(),
            "pressed_moment": press[..., 3:].copy(),
        }

    def sheet(self) -> np.ndarray:
        """Per world, where the sheet's nodes stand in the world, ``(worlds, nodes, 3)`` [m], in the order of the grid's
        nodes (:attr:`~robosimstudio_materials.magnetic_plate.grid.PlateGrid.exists`, row by row)."""
        grid = self.shell.grid
        nodes = self.shell.positions().reshape(self._nw, -1, 3)[:, grid.exists.ravel()]
        bq = self.pipeline.state_0.body_q.numpy()
        out = np.empty_like(nodes)
        for world in range(self._nw):
            r, t = _compose(bq[self.body + world * self._bpw], np.array([0, 0, 0, 0, 0, 0, 1.0]))
            out[world] = nodes[world] @ r.T + t
        return out

    def pose(self) -> tuple[np.ndarray, np.ndarray]:
        """Per world, where the sheet is as a rigid body: its mass centre in the world ``(worlds, 3)`` and the rotation (xyzw,
        ``(worlds, 4)``) that best carries its resting nodes onto where they are (a bent sheet's mean attitude)."""
        from scipy.spatial.transform import Rotation

        grid = self.shell.grid
        keep = grid.exists.ravel()
        rest = self.shell.rest.reshape(-1, 3)[keep]
        cur = self.shell.positions().reshape(self._nw, -1, 3)[:, keep]
        bq = self.pipeline.state_0.body_q.numpy().reshape(self._nw, self._bpw, 7)[:, self.body]
        pos, quat = np.empty((self._nw, 3)), np.empty((self._nw, 4))
        rest0 = rest - rest.mean(0)
        for w in range(self._nw):
            c0 = cur[w] - cur[w].mean(0)
            u, _, vt = np.linalg.svd(c0.T @ rest0)
            d = np.sign(np.linalg.det(u @ vt))
            r = u @ np.diag([1.0, 1.0, d]) @ vt
            rb = Rotation.from_quat(bq[w, 3:7])
            pos[w] = rb.apply(cur[w].mean(0)) + bq[w, :3]
            quat[w] = (rb * Rotation.from_matrix(r)).as_quat()
        return pos, quat

    def readings(self) -> dict[str, np.ndarray]:
        out = self.shell.out.numpy().reshape(self._nw, SH.N_OUT)
        held = out[:, SH.OUT_HELD_AREA] > 1.0e-9
        on_bed = out[:, SH.OUT_ATTACHED] > MIN_ATTACHED
        phase = np.where(held, np.where(on_bed, HELD_ON_BED, CARRIED), np.where(on_bed, ON_BED, FREE))
        return {
            "phase": phase.astype(np.int32),
            "grip": self._grip.numpy().copy(),
            "held_area": out[:, SH.OUT_HELD_AREA].copy(),
            "attached_area": out[:, SH.OUT_ATTACHED].copy(),
            "pull": out[:, SH.OUT_PULL].copy(),
            "bed_load": out[:, SH.OUT_BED_LOAD].copy(),
            "lift": out[:, SH.OUT_ZMAX].copy(),
            "contact": out[:, SH.OUT_CONTACT].copy(),
            "crowded": self._crowded.numpy().copy(),
            "faults": self._faults.numpy().copy(),
            "speed": out[:, SH.OUT_VMAX].copy(),
            "depth": out[:, SH.OUT_DEPTH].copy(),
            "failed": (self._faults.numpy() > 0)
            | (out[:, SH.OUT_DEPTH] > FAULT_DEPTH)
            | (out[:, SH.OUT_VMAX] > FAULT_SPEED),
        }
