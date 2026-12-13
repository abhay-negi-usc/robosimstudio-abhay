# SPDX-License-Identifier: Apache-2.0
"""``rss.magnetic_plate``: a flexible magnetic build plate on its bed, gripped by whatever the scene brings.

The plate is a **proxy body** ``P`` of the sheet's own mass: a free box the size of the plate that collides with
everything built after it (grippers, arms) and with nothing built before it (the bed), except the bodies named as
its ``fingers``. ``P`` is the plate's rigid frame; the bending lives in
:mod:`~robosimstudio_materials.magnetic_plate.fe`, in ``P``'s frame, and reaches the rest of the scene through
``P``.

A grip is a **weld**: one MuJoCo weld row from each finger to ``P``, built switched off and switched on in one world
when that world's pads pinch the plate, with the pose ``P`` has in the finger's frame then. The pads' contacts still
squeeze ``P``; the weld holds it against turning in the pinch, which a contact pinch on a 0.26 kg body cannot (its
stiffness is the body's mass over the substep squared, 17 N m/rad about the edge where the elements ask for up to
0.8 N m). What the weld may carry is what the pinch's friction can: the grip force ``F`` (the normal force on the face
the welded finger does not touch) times the pad's depth about the edge, times its width about the other in-plane
axis, ``2 mu F r`` in twist and ``2 mu F`` in the plane. Past that the weld's pose error on that axis is scaled back to
the capacity every substep, so the plate turns or slides in the pads with the capacity resisting it.

Each world is in one of five modes (:mod:`~robosimstudio_materials.magnetic_plate.modes`):

* ``SEATED``: a six-degree-of-freedom spring holds ``P`` where it was built, the finite elements idle.
* ``GRIPPED``: welded. The contact patch (found from the contacts, in ``P``'s frame) holds the nodes it covers, the
  bed becomes a plane in ``P``'s frame (starting where the seat's spring left ``P`` and settling onto the bed in
  ``ENTRY_TIME``), and the finite elements' normal force and torque go onto ``P``. ``P``'s own
  weight is cancelled (the elements carry the plate's). In the plane, the attached nodes hold ``P`` by a stick spring
  that lets go at mu times their load on the bed.
* ``CARRIED``: welded with nothing on the bed for ``carry_steps``: the elements idle and ``P`` is a rigid body of
  the sheet's mass on the weld, kept above the bed's plane by a spring on its four corners.
* ``DROPPED``: the pinch was lost with nothing attached. ``P`` falls; terminal until a reset.
* ``FAULT``: the world's elements or ``P`` went non-finite. Nothing more goes onto ``P`` and the elements idle, so the
  other worlds step on; terminal until that world is reset. ``readings()["faults"]`` counts the times per world.

A world whose plate slopes more than ``slope_limit`` in ``P``'s frame is past what a small-slope plate describes: it is
carried rigidly from then on, and ``readings()["beyond_model"]`` says so until a reset, for the caller to end the
episode.

The contacts and the weld's force are read after every substep's solve, on the device, so a captured graph runs the
whole thing.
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
from robosimstudio_materials.magnetic_plate import fe as FE
from robosimstudio_materials.magnetic_plate.modes import CARRIED, DROPPED, FAULT, GRIPPED, SEATED, next_mode
from robosimstudio_materials.magnetic_plate.spec import MagnetSpec, PlateSpec

__all__ = ["EntityMagneticPlate", "MagneticPlateRef", "MagneticPlateSpec", "magnetic_plate"]

GRAVITY = 9.81


@dataclass(frozen=True, kw_only=True)
class MagneticPlateSpec(ObjectSpec):
    """A magnetic build plate: the proxy body's ObjectSpec plus the plate, its magnet and how it is held.

    Attributes:
        plate: The plate's size and material, and the finite elements' numerics.
        magnet: The bed's magnet.
        seat_stiffness: Spring that holds a seated proxy body in place [N/m]; softened to what the substep allows.
        seat_damping_ratio: Its damping ratio.
        entry_steps: Substeps a two-sided pinch must last to grip the plate.
        release_steps: Substeps without a pinch before a gripped plate is let go.
        reseat_fraction: Share of the footprint that must still lie on the bed for a let-go plate to snap back
            rather than fall.
        friction_arm: Lever with which a yaw of the plate on the bed is resisted [m]: the torque it can take is
            mu times the bed load times this.
        fingers: Labels (the last path segment) of the bodies that can grip the plate. Each gets a weld row to the
            plate, its shapes touch the plate even when it was built before it, and not each other.
        grip_threshold: Normal force on the face the welded finger does not touch below which the pinch counts as
            open [N].
        carry_steps: Substeps with none of the plate on the bed before a gripped plate is carried rigidly.
        slope_limit: Largest slope of the plate in its body's frame that the small-slope elements describe.
    """

    plate: PlateSpec = field(default_factory=PlateSpec, metadata=ui(tier=REBUILD, group="sheet"))
    magnet: MagnetSpec = field(default_factory=MagnetSpec, metadata=ui(tier=REBUILD, group="magnet"))
    seat_stiffness: float = field(
        default=2.0e4, metadata=ui(tier=RECAPTURE, unit="N/m", log=True, range=(1.0e2, 1.0e6), group="seat")
    )
    seat_damping_ratio: float = field(default=1.0, metadata=ui(tier=RECAPTURE, range=(0.1, 3.0), group="seat"))
    entry_steps: int = field(default=5, metadata=ui(tier=REBUILD, range=(1, 100), group="grip"))
    release_steps: int = field(default=10, metadata=ui(tier=REBUILD, range=(1, 200), group="grip"))
    reseat_fraction: float = field(default=0.01, metadata=ui(tier=REBUILD, range=(0.0, 1.0), group="grip"))
    friction_arm: float = field(default=0.06, metadata=ui(tier=RECAPTURE, unit="m", range=(0.005, 0.2), group="grip"))
    fingers: tuple[str, ...] = field(default=(), metadata=ui(tier=REBUILD, group="grip"))
    grip_threshold: float = field(default=5.0, metadata=ui(tier=REBUILD, unit="N", range=(0.5, 100.0), group="grip"))
    carry_steps: int = field(default=50, metadata=ui(tier=REBUILD, range=(1, 1000), group="grip"))
    slope_limit: float = field(default=0.35, metadata=ui(tier=REBUILD, range=(0.05, 1.0), group="grip"))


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
        at: The plate's centre in the work-surface frame, on the bed. The bed's top is taken to be here.
        plate: The plate. ``None`` is the placeholder X1E sheet (257 x 257 x 0.5 mm steel).
        magnet: The magnet. ``None`` is the placeholder (10 kPa, 0.30 mm).
        **kwargs: Any other :class:`MagneticPlateSpec` field; ``fingers`` names the bodies that grip it and
            ``friction`` is its contact friction with them.
    """
    plate = plate or PlateSpec()
    magnet = magnet or MagnetSpec()
    half = (0.5 * plate.side, 0.5 * plate.side, 0.5 * plate.thickness)
    mass = plate.side**2 * plate.thickness * plate.density
    kwargs.setdefault("color", (0.55, 0.57, 0.6))
    kwargs.setdefault("contact_gap", 2.0e-4)  # the plate is 0.5 mm thick: a builder-default 2 mm gap would swallow it
    return MagneticPlateSpec(
        name=name,
        shape=ShapeSpec(kind="box", half_extents=half),
        pose=at,
        mass=mass,
        entity="magnetic_plate",
        plate=plate,
        magnet=magnet,
        **kwargs,
    )


# =============================================================================
# Kernels
# =============================================================================
# One thread a world unless it says otherwise. ``bpw`` is the bodies a world holds, so world w's copy of the
# template body ``b`` is ``b + w * bpw``.

TOUCH_FORCE = 0.5
"""A contact pushing with at least this force [N] counts as touching. Not a distance: the narrow phase reports
contacts a couple of millimetres before the faces meet, and those push with nothing."""

MAX_FINGERS = 4
"""The most fingers a plate keeps a weld row for."""

ENTRY_TIME = 0.05
"""How fast the elements' bed reaches the true bed after a grip starts [s], as a time constant. The seated plate stands
on its seat's spring, which the first finger to close presses in or lifts by up to a millimetre; the elements start
flat, so the bed starts where that left the plate and closes the gap at this pace. Started on the true bed, half a
millimetre of it put 1000 N on the plate in one step, threw it off the pads and could take the elements non-finite."""

EQUALITY = wp.constant(0)
"""MuJoCo's constraint type of an equality row (``mjCNSTR_EQUALITY``)."""

vec11 = wp.types.vector(length=11, dtype=float)


@wp.kernel
def _scan_begin(
    counts: wp.array2d[int], box: wp.array2d[float], face_n: wp.array2d[float], finger_n: wp.array2d[float]
):
    w = wp.tid()
    counts[w, 0] = 0
    counts[w, 1] = 0
    box[w, 0] = 1.0e9
    box[w, 1] = -1.0e9
    box[w, 2] = 1.0e9
    box[w, 3] = -1.0e9
    face_n[w, 0] = 0.0
    face_n[w, 1] = 0.0
    for k in range(MAX_FINGERS):
        finger_n[w, k] = 0.0


@wp.kernel
def _scan(
    nacon: wp.array[int],
    geom: wp.array[wp.vec2i],
    worldid: wp.array[int],
    pos: wp.array[wp.vec3],
    frame: wp.array[wp.mat33],
    force: wp.array[wp.spatial_vector],
    is_p: wp.array[int],
    geom_finger: wp.array[int],
    body_q: wp.array[wp.transform],
    body: int,
    bpw: int,
    counts: wp.array2d[int],
    box: wp.array2d[float],
    face_n: wp.array2d[float],
    finger_n: wp.array2d[float],
):
    # One thread a contact. MuJoCo's normal points from the pair's first geom to its second. Face 0 is P's +z face.
    i = wp.tid()
    if i >= nacon[0]:
        return
    g = geom[i]
    a = is_p[g[0]]
    b = is_p[g[1]]
    sv = force[i]
    f = wp.vec3(sv[0], sv[1], sv[2])
    if a == b or wp.length(f) < TOUCH_FORCE:
        return
    w = worldid[i]
    tf = body_q[body + w * bpw]
    q = wp.transform_get_rotation(tf)
    n = frame[i][0]
    other = g[1]
    if a == 0:
        n = -n  # now it points out of P
        other = g[0]
    normal = wp.abs(wp.dot(f, n))
    face = 1
    if wp.dot(n, wp.quat_rotate(q, wp.vec3(0.0, 0.0, 1.0))) > 0.0:
        face = 0
    wp.atomic_add(counts, w, face, 1)
    wp.atomic_add(face_n, w, face, normal)
    k = geom_finger[other]
    if k >= 0:
        wp.atomic_add(finger_n, w, k, normal)
    local = wp.quat_rotate_inv(q, pos[i] - wp.transform_get_translation(tf))
    wp.atomic_min(box, w, 0, local[0])
    wp.atomic_max(box, w, 1, local[0])
    wp.atomic_min(box, w, 2, local[1])
    wp.atomic_max(box, w, 3, local[1])


@wp.kernel
def _weld_read(
    nefc: wp.array[int],
    efc_type: wp.array2d[int],
    efc_id: wp.array2d[int],
    efc_force: wp.array2d[float],
    rows: wp.array[int],
    weld_on: wp.array[int],
    eq_data: wp.array2d[vec11],
    body_q: wp.array[wp.transform],
    body: int,
    bpw: int,
    weld: wp.array2d[float],
):
    # The weld's force and torque on P about its anchor, and the anchor, in world axes, from its six solver rows. The
    # rows are the Jacobian of finger minus P: the translational ones at the anchor, the rotational ones half the
    # angular velocity in P's frame.
    w = wp.tid()
    for c in range(9):
        weld[w, c] = 0.0
    k = weld_on[w]
    if k < 0:
        return
    eq = rows[k]
    j0 = int(-1)
    for j in range(wp.min(nefc[w], efc_type.shape[1] - 5)):
        if j0 < 0 and efc_type[w, j] == EQUALITY and efc_id[w, j] == eq:
            j0 = j
    if j0 < 0:
        return
    tf = body_q[body + w * bpw]
    q = wp.transform_get_rotation(tf)
    d = eq_data[w, eq]
    f = -wp.vec3(efc_force[w, j0], efc_force[w, j0 + 1], efc_force[w, j0 + 2])
    t = wp.quat_rotate(q, -0.5 * wp.vec3(efc_force[w, j0 + 3], efc_force[w, j0 + 4], efc_force[w, j0 + 5]))
    a = wp.transform_point(tf, wp.vec3(d[0], d[1], d[2]))
    for c in range(3):
        weld[w, c] = f[c]
        weld[w, 3 + c] = t[c]
        weld[w, 6 + c] = a[c]


@wp.func
def _weld_pose(
    body_q: wp.array[wp.transform], b: int, fb: int, anchor: wp.vec3, eq_data: wp.array2d[vec11], w: int, eq: int
):
    # The weld row's data for P where it stands now in the finger's frame, held at ``anchor`` (P's frame).
    tp = body_q[b]
    tf = body_q[fb]
    qf = wp.transform_get_rotation(tf)
    rel = wp.quat_inverse(qf) * wp.transform_get_rotation(tp)
    c = wp.quat_rotate_inv(qf, wp.transform_point(tp, anchor) - wp.transform_get_translation(tf))
    d = eq_data[w, eq]
    d[0] = anchor[0]
    d[1] = anchor[1]
    d[2] = anchor[2]
    d[3] = c[0]
    d[4] = c[1]
    d[5] = c[2]
    d[6] = rel[3]  # MuJoCo's quaternions are w first
    d[7] = rel[0]
    d[8] = rel[1]
    d[9] = rel[2]
    d[10] = 1.0
    eq_data[w, eq] = d


@wp.kernel
def _modes(
    counts: wp.array2d[int],
    box: wp.array2d[float],
    face_n: wp.array2d[float],
    finger_n: wp.array2d[float],
    out: wp.array2d[float],
    mode: wp.array[int],
    runs: wp.array2d[int],
    fresh: wp.array[int],
    patch: wp.array2d[float],
    weld_on: wp.array[int],
    weld_face: wp.array[int],
    grip: wp.array[float],
    beyond: wp.array[int],
    body_q: wp.array[wp.transform],
    body: int,
    bpw: int,
    finger_body: wp.array[int],
    rows: wp.array[int],
    eq_data: wp.array2d[vec11],
    nfingers: int,
    threshold: float,
    slope_limit: float,
    entry_steps: int,
    release_steps: int,
    carry_steps: int,
    min_attached: float,
):
    w = wp.tid()
    old = mode[w]
    # The grip force: the face the welded finger does not touch carries the whole pinch; before the weld, the weaker face.
    s = weld_face[w]
    fn = wp.min(face_n[w, 0], face_n[w, 1])
    touched = counts[w, 0] > 0 and counts[w, 1] > 0
    if weld_on[w] >= 0:
        fn = face_n[w, 1 - s]
        touched = counts[w, 1 - s] > 0
    grip[w] = fn
    pinched = int(0)
    if touched and fn >= threshold:
        pinched = 1
    new, pinch_run, free_run, bare_run = next_mode(
        old, runs[w, 0], runs[w, 1], runs[w, 2], pinched, out[w, FE.OUT_ATTACHED], entry_steps, release_steps,
        carry_steps, min_attached,
    )  # fmt: skip
    runs[w, 0] = pinch_run
    runs[w, 1] = free_run
    runs[w, 2] = bare_run
    mode[w] = new
    fresh[w] = 0
    if new == GRIPPED and out[w, FE.OUT_SLOPE] > slope_limit:
        # past what a small-slope plate describes its elements would not stay finite: the sheet goes rigid
        beyond[w] = 1
        new = CARRIED
        mode[w] = new
    if old == SEATED and new == GRIPPED:
        fresh[w] = 1
        for c in range(4):
            patch[w, c] = box[w, c]
        best = int(-1)
        most = float(0.0)
        for k in range(nfingers):
            if finger_n[w, k] > most:
                most = finger_n[w, k]
                best = k
        if best >= 0:
            b = body + w * bpw
            fb = finger_body[best] + w * bpw
            # the face the finger presses on: the side of P its body stands on
            rel = wp.quat_rotate_inv(
                wp.transform_get_rotation(body_q[b]),
                wp.transform_get_translation(body_q[fb]) - wp.transform_get_translation(body_q[b]),
            )
            weld_face[w] = 1
            if rel[2] > 0.0:
                weld_face[w] = 0
            centre = wp.vec3(0.5 * (box[w, 0] + box[w, 1]), 0.5 * (box[w, 2] + box[w, 3]), 0.0)
            _weld_pose(body_q, b, fb, centre, eq_data, w, rows[best])
        weld_on[w] = best
    if new != GRIPPED and new != CARRIED:
        weld_on[w] = -1


@wp.func
def _rotvec(q: wp.quat):
    v = wp.vec3(q[0], q[1], q[2])
    s = wp.length(v)
    if s < 1.0e-9:
        return v * 2.0
    a = 2.0 * wp.atan2(s, q[3])
    if a > wp.pi:
        a -= 2.0 * wp.pi
    return v * (a / s)


@wp.func
def _quat_of(r: wp.vec3):
    a = wp.length(r)
    if a < 1.0e-9:
        return wp.quat(0.5 * r[0], 0.5 * r[1], 0.5 * r[2], 1.0)
    return wp.quat_from_axis_angle(r / a, a)


@wp.kernel
def _slip(
    mode: wp.array[int],
    fresh: wp.array[int],
    weld_on: wp.array[int],
    weld: wp.array2d[float],
    grip: wp.array[float],
    patch: wp.array2d[float],
    mu: wp.array[float],
    body_q: wp.array[wp.transform],
    body: int,
    bpw: int,
    finger_body: wp.array[int],
    rows: wp.array[int],
    eq_data: wp.array2d[vec11],
    slipping: wp.array[int],
    slips: wp.array[int],
):
    # Past what the pinch's friction holds, the weld's pose error on that axis is scaled back to the capacity: the
    # plate creeps in the pads by the excess, resisted by the capacity.
    w = wp.tid()
    k = weld_on[w]
    m = mode[w]
    if k < 0 or fresh[w] == 1 or (m != GRIPPED and m != CARRIED):
        slipping[w] = 0
        return
    F = grip[w]
    lx = wp.max(patch[w, 1] - patch[w, 0], 0.0)
    ly = wp.max(patch[w, 3] - patch[w, 2], 0.0)
    cap = wp.vec3(F * ly, F * lx, 2.0 * mu[k] * F * 0.26 * wp.sqrt(lx * lx + ly * ly))
    cap_f = 2.0 * mu[k] * F
    qp = wp.transform_get_rotation(body_q[body + w * bpw])
    tq = wp.quat_rotate_inv(qp, wp.vec3(weld[w, 3], weld[w, 4], weld[w, 5]))
    fp = wp.quat_rotate_inv(qp, wp.vec3(weld[w, 0], weld[w, 1], weld[w, 2]))
    fxy = wp.sqrt(fp[0] * fp[0] + fp[1] * fp[1])
    over = int(0)
    for c in range(3):
        if wp.abs(tq[c]) > cap[c]:
            over = 1
    if fxy > cap_f:
        over = 1
    if over == 1:
        eq = rows[k]
        b = body + w * bpw
        fb = finger_body[k] + w * bpw
        tp = body_q[b]
        tf = body_q[fb]
        qf = wp.transform_get_rotation(tf)
        d = eq_data[w, eq]
        rel = wp.quat(d[7], d[8], d[9], d[6])
        err = _rotvec(wp.quat_inverse(qf * rel) * qp)
        for c in range(3):
            if wp.abs(tq[c]) > cap[c]:
                err[c] = err[c] * cap[c] / wp.abs(tq[c])
        rel = wp.quat_inverse(qf) * qp * wp.quat_inverse(_quat_of(err))
        anchor = wp.vec3(d[0], d[1], d[2])
        at = wp.transform_point(tp, anchor)
        dp = wp.quat_rotate_inv(qp, at - wp.transform_point(tf, wp.vec3(d[3], d[4], d[5])))
        if fxy > cap_f:
            dp = wp.vec3(dp[0] * cap_f / fxy, dp[1] * cap_f / fxy, dp[2])
        c3 = wp.quat_rotate_inv(qf, at - wp.quat_rotate(qp, dp) - wp.transform_get_translation(tf))
        d[3] = c3[0]
        d[4] = c3[1]
        d[5] = c3[2]
        d[6] = rel[3]
        d[7] = rel[0]
        d[8] = rel[1]
        d[9] = rel[2]
        eq_data[w, eq] = d
        if slipping[w] == 0:
            slips[w] = slips[w] + 1
    slipping[w] = over


@wp.kernel
def _weld_sync(mode: wp.array[int], weld_on: wp.array[int], rows: wp.array[int], eq_active: wp.array2d[bool]):
    # One world's rows: the welded finger's on while the plate is gripped or carried, every other off.
    w, k = wp.tid()
    m = mode[w]
    if m != GRIPPED and m != CARRIED:
        weld_on[w] = -1
    eq_active[w, rows[k]] = weld_on[w] == k


@wp.kernel
def _patch(
    fresh: wp.array[int],
    patch: wp.array2d[float],
    hold: wp.array3d[float],
    side: float,
    spacing: float,
):
    # The nodes the contact patch covers, snapped as :func:`~robosimstudio_materials.magnetic_plate.fe.patch_mask`.
    w, j, i = wp.tid()
    if fresh[w] == 0:
        return
    cx = 0.5 * (patch[w, 0] + patch[w, 1])
    cy = 0.5 * (patch[w, 2] + patch[w, 3])
    kx = wp.max(1, int(wp.floor((patch[w, 1] - patch[w, 0]) / spacing + 0.5)))
    ky = wp.max(1, int(wp.floor((patch[w, 3] - patch[w, 2]) / spacing + 0.5)))
    i0 = int(wp.floor((cx + 0.5 * side) / spacing - 0.5 * float(kx) + 0.5))
    j0 = int(wp.floor((cy + 0.5 * side) / spacing - 0.5 * float(ky) + 0.5))
    if i >= i0 and i <= i0 + kx and j >= j0 and j <= j0 + ky:
        hold[w, j, i] = 1.0


@wp.kernel
def _pose(
    body_q: wp.array[wp.transform],
    body: int,
    bpw: int,
    seat: wp.array2d[float],
    mode: wp.array[int],
    fresh: wp.array[int],
    bed: wp.array2d[float],
    bed_prev: wp.array2d[float],
    entry: wp.array2d[float],
    decay: float,
    wpar: wp.array2d[float],
):
    # The bed in P's frame: the horizontal plane at the seat's height, z_world = seat_z, offset by what is left of
    # the plate's offset from it when the grip started (ENTRY_TIME).
    w = wp.tid()
    tf = body_q[body + w * bpw]
    q = wp.transform_get_rotation(tf)
    rx = wp.quat_rotate(q, wp.vec3(1.0, 0.0, 0.0))
    ry = wp.quat_rotate(q, wp.vec3(0.0, 1.0, 0.0))
    rz = wp.quat_rotate(q, wp.vec3(0.0, 0.0, 1.0))
    c = wp.max(rz[2], 0.2)
    true_bed = wp.vec3((seat[w, 2] - wp.transform_get_translation(tf)[2]) / c, -rx[2] / c, -ry[2] / c)
    for k in range(3):
        if fresh[w] == 1:
            entry[w, k] = -true_bed[k]
        bed[w, k] = true_bed[k] + entry[w, k]
        entry[w, k] = entry[w, k] * decay
        if fresh[w] == 1:
            bed_prev[w, k] = bed[w, k]
    wpar[w, 2] = GRAVITY * rz[2]
    wpar[w, 3] = 1.0
    if mode[w] == GRIPPED:
        wpar[w, 3] = 0.0


@wp.kernel
def _guard(
    out: wp.array2d[float],
    body_q: wp.array[wp.transform],
    body_qd: wp.array[wp.spatial_vector],
    body: int,
    bpw: int,
    mode: wp.array[int],
    faults: wp.array[int],
):
    # A world whose elements or proxy went non-finite is faulted, once, and reports nothing from then on.
    w = wp.tid()
    b = body + w * bpw
    tf = body_q[b]
    ok = wp.isfinite(wp.transform_get_translation(tf)) and wp.isfinite(wp.transform_get_rotation(tf))
    ok = ok and wp.isfinite(body_qd[b])
    for k in range(FE.N_OUT):
        ok = ok and wp.isfinite(out[w, k])
    if not ok and mode[w] != FAULT:
        mode[w] = FAULT
        faults[w] = faults[w] + 1
    if mode[w] == FAULT or mode[w] == CARRIED:
        for k in range(FE.N_OUT):
            out[w, k] = 0.0


@wp.kernel
def _wrench(
    body_q: wp.array[wp.transform],
    body_qd: wp.array[wp.spatial_vector],
    body_mass: wp.array[float],
    body: int,
    bpw: int,
    side: float,
    thickness: float,
    mode: wp.array[int],
    fresh: wp.array[int],
    seat: wp.array2d[float],
    anchor: wp.array2d[float],
    out: wp.array2d[float],
    stiffness: float,
    damping_ratio: float,
    friction: float,
    arm: float,
    dt: float,
    body_f: wp.array[wp.spatial_vector],
):
    w = wp.tid()
    m = mode[w]
    if m == DROPPED or m == FAULT:
        return
    b = body + w * bpw
    tf = body_q[b]
    p = wp.transform_get_translation(tf)
    q = wp.transform_get_rotation(tf)
    v = wp.spatial_top(body_qd[b])
    om = wp.spatial_bottom(body_qd[b])
    mass = body_mass[b]
    inertia = mass * side * side / 12.0
    omega0 = 0.5 / dt  # softened to half the substep rate, as the vacuum cup's spring is
    k = wp.min(stiffness, mass * omega0 * omega0)
    c = 2.0 * damping_ratio * wp.sqrt(k * mass)
    kt = wp.min(stiffness * arm * arm, inertia * omega0 * omega0)
    ct = 2.0 * damping_ratio * wp.sqrt(kt * inertia)
    seat_p = wp.vec3(seat[w, 0], seat[w, 1], seat[w, 2])
    seat_q = wp.quat(seat[w, 3], seat[w, 4], seat[w, 5], seat[w, 6])
    qe = q * wp.quat_inverse(seat_q)
    rv = wp.vec3(qe[0], qe[1], qe[2]) * (2.0 * wp.sign(qe[3]))  # the turn from the seat, small
    f = wp.vec3(0.0)
    tq = wp.vec3(0.0)
    if m == CARRIED:
        # A rigid sheet of its own weight: its four bottom corners kept above the bed's plane by a spring each.
        top = seat_p[2] - 0.5 * thickness
        for corner in range(4):
            sx = float(corner % 2) - 0.5
            sy = float(corner / 2) - 0.5
            r = wp.quat_rotate(q, wp.vec3(sx * side, sy * side, -0.5 * thickness))
            depth = top - (p[2] + r[2])
            if depth > 0.0:
                vz = (v + wp.cross(om, r))[2]
                fc = wp.max(0.25 * k * depth - 0.5 * c * vz, 0.0)
                f += wp.vec3(0.0, 0.0, fc)
                tq += wp.cross(r, wp.vec3(0.0, 0.0, fc))
        body_f[b] = body_f[b] + wp.spatial_vector(f, tq)
        return
    f = wp.vec3(0.0, 0.0, mass * GRAVITY)  # P's own weight, cancelled: the elements carry the plate's
    if m == SEATED:
        f += -k * (p - seat_p) - c * v
        tq += -kt * rv - ct * om
    else:
        rx = wp.quat_rotate(q, wp.vec3(1.0, 0.0, 0.0))
        ry = wp.quat_rotate(q, wp.vec3(0.0, 1.0, 0.0))
        rz = wp.quat_rotate(q, wp.vec3(0.0, 0.0, 1.0))
        f += rz * out[w, FE.OUT_FZ]
        tq += rx * out[w, FE.OUT_TAU_X] + ry * out[w, FE.OUT_TAU_Y]
        # In the plane, a stick spring on the offset from the seat that lets go at mu times the bed load.
        if fresh[w] == 1:
            anchor[w, 0] = p[0] - seat_p[0]
            anchor[w, 1] = p[1] - seat_p[1]
            anchor[w, 2] = rv[2]
        cap = friction * out[w, FE.OUT_BED_LOAD]
        fs = wp.vec2(-k * (p[0] - seat_p[0] - anchor[w, 0]), -k * (p[1] - seat_p[1] - anchor[w, 1]))
        mag = wp.length(fs)
        if mag > cap:
            fs = fs * (cap / mag)
            anchor[w, 0] = p[0] - seat_p[0] + fs[0] / k
            anchor[w, 1] = p[1] - seat_p[1] + fs[1] / k
        fx = fs[0] - c * v[0]
        fy = fs[1] - c * v[1]
        tot = wp.sqrt(fx * fx + fy * fy)
        if tot > cap:
            fx = fx * (cap / tot)
            fy = fy * (cap / tot)
        f += wp.vec3(fx, fy, 0.0)
        cap_t = cap * arm
        ts = -kt * (rv[2] - anchor[w, 2])
        if wp.abs(ts) > cap_t:
            ts = wp.sign(ts) * cap_t
            anchor[w, 2] = rv[2] + ts / kt
        tz = ts - ct * om[2]
        if wp.abs(tz) > cap_t:
            tz = wp.sign(tz) * cap_t
        tq += wp.vec3(0.0, 0.0, tz)
    body_f[b] = body_f[b] + wp.spatial_vector(f, tq)


# =============================================================================
# The entity
# =============================================================================


class MagneticPlateRef(Ref):
    """What ``scene.add(rss.magnetic_plate(...))`` hands back."""

    __slots__ = ()

    def readings(self) -> dict[str, np.ndarray]:
        """Per world: ``mode`` (0 seated, 1 gripped, 2 dropped, 3 faulted, 4 carried), the force and torques the
        elements put on the proxy body, the attached area [m^2], the magnet's pull [N], the bed's load on the attached
        nodes [N], ``grip`` (the pinch's normal force [N]), ``slips`` (times the plate began to slip in the pads),
        ``beyond_model`` (1 once the plate sloped past ``slope_limit``) and ``faults`` (times it went non-finite)."""
        return self.entity.readings()


@register_entity("magnetic_plate")
class EntityMagneticPlate(EntityRigid):
    """The proxy body, its weld rows to the fingers and the finite elements behind it, one set per world."""

    spec: MagneticPlateSpec
    world_aware = True
    ref = MagneticPlateRef

    def build(self, builder, episode) -> None:
        before = builder.shape_count
        super().build(builder, episode)
        # Everything built before the plate (the place, the scenery) is the bed and its surroundings: the
        # plate's own shape does not touch it, and the elements' bed plane stands in for it. A finger built
        # before it (a robot builds first) is not the bed.
        fingers = set(self.spec.fingers)
        for mine in range(before, builder.shape_count):
            for other in range(before):
                body = int(builder.shape_body[other])
                if body < 0 or builder.body_label[body].split("/")[-1] not in fingers:
                    builder.add_shape_collision_filter_pair(other, mine)

    def after_scene_built(self, builder, entities) -> None:
        """One switched-off weld row from each finger (body 1) to the plate (body 2)."""
        del entities
        from newton.solvers import SolverMuJoCo

        from robosimstudio.scene.entity import label_index

        if len(self.spec.fingers) > MAX_FINGERS:
            raise ValueError(f"a magnetic plate keeps at most {MAX_FINGERS} fingers, got {self.spec.fingers}")
        defaults = {
            key: attr.default
            for key, attr in builder.custom_attributes.items()
            if getattr(attr, "frequency", None) == "mujoco:equality_constraint"
        }
        self._finger_bodies, self._weld_rows = [], []
        for name in self.spec.fingers:
            finger = label_index(builder.body_label, name)
            indices = builder.add_custom_values(
                **{
                    **defaults,
                    "mujoco:equality_constraint_type": int(SolverMuJoCo.EqType.WELD),
                    "mujoco:equality_constraint_objtype": 1,  # mjOBJ_BODY
                    "mujoco:equality_constraint_body1": finger,
                    "mujoco:equality_constraint_body2": int(self.body),
                    "mujoco:equality_constraint_torquescale": 1.0,
                    "mujoco:equality_constraint_label": f"{self.spec.name}/grip/{name}",
                    "mujoco:equality_constraint_enabled": False,
                    "mujoco:equality_constraint_world": builder.current_world,
                }
            )
            self._finger_bodies.append(finger)
            self._weld_rows.append(int(indices["mujoco:equality_constraint_type"]))
        # Two fingers on the faces of a 0.5 mm sheet stand closer than their contacts' give: unfiltered, a 235 N pinch
        # pressed 75 N pad on pad through the sheet instead of on it.
        shapes = [
            [s for s in range(builder.shape_count) if int(builder.shape_body[s]) == b] for b in self._finger_bodies
        ]
        for i, mine in enumerate(shapes):
            for theirs in shapes[i + 1 :]:
                for a in mine:
                    for b in theirs:
                        builder.add_shape_collision_filter_pair(a, b)

    def contribute_hooks(self, hooks) -> None:
        model = self.stepping_model or self.model
        worlds = self.worlds
        self._nw = worlds.num_worlds if worlds is not None else 1
        self._bpw = worlds.bodies_per_world if worlds is not None else 0
        self._device = model.device
        self._model = model
        spec = self.spec
        self.fe = FE.PlateFE(spec.plate, spec.magnet, nworld=self._nw, device=self._device)
        dev, nw = self._device, self._nw
        zi = lambda *shape: wp.zeros(shape, dtype=int, device=dev)  # noqa: E731
        zf = lambda *shape: wp.zeros(shape, dtype=float, device=dev)  # noqa: E731
        self.mode = zi(nw)
        self._runs, self._fresh = zi(nw, 3), zi(nw)
        self._counts, self._box, self._patch = zi(nw, 2), zf(nw, 4), zf(nw, 4)
        self._face_n, self._finger_n = zf(nw, 2), zf(nw, MAX_FINGERS)
        self._seat, self._anchor, self._entry = zf(nw, 7), zf(nw, 3), zf(nw, 3)
        self._faults, self._beyond, self._slips, self._slipping = zi(nw), zi(nw), zi(nw), zi(nw)
        self._weld_on = wp.full(nw, -1, dtype=int, device=dev)
        self._weld_face, self._grip = zi(nw), zf(nw)
        self.weld = zf(nw, 9)
        """Per world, the weld's force and torque on the plate body about its anchor, and the anchor, in world axes
        [N, N m, m]. What the finger feels is the opposite, at the same point."""
        # Until a reset writes it again, the seat is where the spec stood the plate.
        declared = np.asarray(self._body_frame(self._placed(self._declared)), np.float32)[:7]
        self._seat.assign(np.tile(declared, (nw, 1)))
        self._is_p: wp.array | None = None
        hooks.add("rigid_force", self._force_stage, name=f"magnetic-plate:{self.name}")

    # ------------------------------------------------------------------ the substep
    def _force_stage(self, state, dt) -> None:
        spec, fe, dev, nw = self.spec, self.fe, self._device, self._nw
        n = spec.plate.nodes
        wp.launch(
            FE.reset_kernel, dim=(nw, n, n), device=dev,
            inputs=[self._fresh, fe.w, fe.v, fe.hold, fe.bed, fe.bed_prev],
        )  # fmt: skip
        wp.launch(_patch, dim=(nw, n, n), inputs=[self._fresh, self._patch, fe.hold, spec.plate.side, fe.h], device=dev)
        wp.launch(
            _pose, dim=nw, device=dev,
            inputs=[
                state.body_q, self.body, self._bpw, self._seat, self.mode, self._fresh, fe.bed, fe.bed_prev,
                self._entry, float(np.exp(-dt / ENTRY_TIME)), fe.wpar,
            ],
        )  # fmt: skip
        fe.step()
        wp.launch(
            _guard, dim=nw, device=dev,
            inputs=[fe.out, state.body_q, state.body_qd, self.body, self._bpw, self.mode, self._faults],
        )  # fmt: skip
        self._sync_welds()
        wp.launch(
            _wrench, dim=nw, device=dev,
            inputs=[
                state.body_q, state.body_qd, self._model.body_mass, self.body, self._bpw, spec.plate.side,
                spec.plate.thickness, self.mode, self._fresh, self._seat, self._anchor, fe.out, spec.seat_stiffness,
                spec.seat_damping_ratio, spec.plate.friction, spec.friction_arm, float(dt), state.body_f,
            ],
        )  # fmt: skip

    def _contact_stage(self, state, dt) -> None:
        del dt
        data, model, dev, nw = self.solver.mjw_data, self.solver.mjw_model, self._device, self._nw
        wp.launch(_scan_begin, dim=nw, inputs=[self._counts, self._box, self._face_n, self._finger_n], device=dev)
        with wp.ScopedDevice(dev):
            self._mjw.contact_force(self.solver.mjw_model, data, self._ids, True, self._cforce)
        wp.launch(
            _scan, dim=int(data.contact.geom.shape[0]), device=dev,
            inputs=[
                data.nacon, data.contact.geom, data.contact.worldid, data.contact.pos, data.contact.frame,
                self._cforce, self._is_p, self._geom_finger, state.body_q, self.body, self._bpw, self._counts,
                self._box, self._face_n, self._finger_n,
            ],
        )  # fmt: skip
        wp.launch(
            _weld_read, dim=nw, device=dev,
            inputs=[
                data.nefc, data.efc.type, data.efc.id, data.efc.force, self._rows, self._weld_on, model.eq_data,
                state.body_q, self.body, self._bpw, self.weld,
            ],
        )  # fmt: skip
        spec = self.spec
        wp.launch(
            _modes, dim=nw, device=dev,
            inputs=[
                self._counts, self._box, self._face_n, self._finger_n, self.fe.out, self.mode, self._runs,
                self._fresh, self._patch, self._weld_on, self._weld_face, self._grip, self._beyond, state.body_q,
                self.body, self._bpw, self._fingers, self._rows, model.eq_data, len(self._weld_rows),
                spec.grip_threshold, spec.slope_limit, spec.entry_steps, spec.release_steps, spec.carry_steps,
                spec.reseat_fraction * spec.plate.side**2,
            ],
        )  # fmt: skip
        wp.launch(
            _slip, dim=nw, device=dev,
            inputs=[
                self.mode, self._fresh, self._weld_on, self.weld, self._grip, self._patch, self._mu, state.body_q,
                self.body, self._bpw, self._fingers, self._rows, model.eq_data, self._slipping, self._slips,
            ],
        )  # fmt: skip
        self._sync_welds()

    def _sync_welds(self) -> None:
        if self._weld_rows:
            wp.launch(
                _weld_sync, dim=(self._nw, len(self._weld_rows)), device=self._device,
                inputs=[self.mode, self._weld_on, self._rows, self.solver.mjw_data.eq_active],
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
        dev = self._device
        cap = int(solver.mjw_data.contact.geom.shape[0])
        self._ids = wp.array(np.arange(cap, dtype=np.int32), dtype=int, device=dev)
        self._cforce = wp.zeros(cap, dtype=wp.spatial_vector, device=dev)
        shape_of = solver.mjc_geom_to_newton_shape.numpy()[0]
        body_of = self._model.shape_body.numpy()
        mine = {int(s) for s in self._model_shapes()}
        self._exclude_filtered(solver, shape_of, mine)
        self._is_p = wp.array([1 if int(s) in mine else 0 for s in shape_of], dtype=int, device=dev)
        fingers = getattr(self, "_finger_bodies", [])
        rows = getattr(self, "_weld_rows", [])
        finger_of = {b: k for k, b in enumerate(fingers)}
        self._geom_finger = wp.array(
            [finger_of.get(int(body_of[s]), -1) if s >= 0 else -1 for s in shape_of], dtype=int, device=dev
        )
        # The MuJoCo row of each finger's weld: world 0's rows are the template's.
        to_newton = solver.mjc_eq_to_newton_eq.numpy() if rows else np.zeros((1, 0), np.int32)
        mjc = [int(np.flatnonzero(to_newton[0] == r)[0]) for r in rows]
        model, data = solver.mjw_model, solver.mjw_data
        if rows and (model.eq_data.shape[0] != self._nw or data.eq_active.shape[0] != self._nw):
            raise RuntimeError(f"the plate's weld needs eq_data per world, got {tuple(model.eq_data.shape)}")
        # The stiffest reference the solver takes at its step (twice the timestep), as the default would be 20 ms.
        if mjc:
            solref = model.eq_solref.numpy()
            solref[:, mjc] = (2.0 * float(model.opt.timestep.numpy()[0]), 1.0)
            model.eq_solref.assign(solref)
            attr = getattr(getattr(self._model, "mujoco", None), "eq_solref", None)
            if attr is not None:
                at = attr.numpy()
                at[[int(r) for r in to_newton[:, mjc].ravel()]] = solref[0, mjc[0]]
                attr.assign(at)
        friction = model.geom_friction.numpy()[0, :, 0]
        plate_mu = max((float(friction[g]) for g, s in enumerate(shape_of) if int(s) in mine), default=1.0)
        mu = []
        for b in fingers:
            theirs = [float(friction[g]) for g, s in enumerate(shape_of) if s >= 0 and int(body_of[s]) == b]
            mu.append(max([plate_mu, *theirs]))
        # Warp arrays cannot be empty: a plate with no fingers keeps one unused slot.
        self._rows = wp.array(mjc or [0], dtype=int, device=dev)
        self._fingers = wp.array(list(fingers) or [0], dtype=int, device=dev)
        self._mu = wp.array(mu or [1.0], dtype=float, device=dev)
        pipeline.schedule.add(
            Stage(name=f"magnetic-plate-contacts:{self.name}", fn=self._contact_stage, phase="post_solve")
        )
        pipeline.invalidate_graph()
        self.pipeline = pipeline

    def _exclude_filtered(self, solver, shape_of: np.ndarray, mine: set[int]) -> None:
        """Exclude in MuJoCo's own pair table every pair of the plate's geoms that Newton filters.

        Newton hands MuJoCo its filters as body excludes and contype masks. A shape on the world body (a one-world
        build's static bed) has no body to exclude, and a scene past Newton's exact mask compile gets masks that may
        let the pair collide: the plate then rests on the bed it was built not to touch.
        """
        geoms = np.flatnonzero(shape_of >= 0)
        is_mine = np.isin(shape_of[geoms], list(mine))
        a, b = np.meshgrid(geoms[is_mine], geoms[~is_mine], indexing="ij")
        pairs = np.sort(np.stack([a.ravel(), b.ravel()], axis=1), axis=1)
        pairs = pairs[self._model.shape_collision_filter_mask(shape_of[pairs].astype(np.int64))]
        mjm = solver.mjw_model
        for table, ids in ((mjm.nxn_geom_pair, mjm.nxn_pairid), (mjm.nxn_geom_pair_filtered, mjm.nxn_pairid_filtered)):
            at = {tuple(p): k for k, p in enumerate(table.numpy().tolist())}
            rows = [at[p] for p in map(tuple, pairs.tolist()) if p in at]
            if rows:
                pid = ids.numpy()
                pid[rows, 0] = -2  # MuJoCo Warp's excluded contact; a collision sensor's column is left alone
                ids.assign(pid)

    def _model_shapes(self) -> np.ndarray:
        model = self._model
        body = np.asarray(model.shape_body.numpy())
        return np.flatnonzero(body == self.body)

    def reset(self, pipeline, episode, *, world: int = 0) -> None:
        """Put this world's plate back on its seat at rest, its weld off, and start its FE and mode machine afresh."""
        if self.coord_start < 0:
            return
        raw = self._episode_pose(episode)
        pose = np.asarray(self._body_frame(self._placed(raw))[:7], dtype=np.float32)
        c = self.worlds.coord(self.coord_start, world) if self.worlds is not None else self.coord_start
        d = self.worlds.dof(self.dof_start, world) if self.worlds is not None else self.dof_start
        for state in (pipeline.state_0, pipeline.state_1):
            if state is None:
                continue
            state.joint_q[c : c + 7].assign(pose)
            state.joint_qd[d : d + 6].zero_()
        seat = self._seat.numpy()
        seat[world] = pose
        self._seat.assign(seat)
        flags = np.zeros(self._nw, np.int32)
        flags[world] = 1
        self.fe.reset(flags)
        for arr, value in ((self.mode, 0), (self._runs, 0), (self._fresh, 0), (self._weld_on, -1), (self._beyond, 0)):
            host = arr.numpy()
            host[world] = value
            arr.assign(host)
        self._sync_welds()

    def readings(self) -> dict[str, np.ndarray]:
        out = self.fe.out.numpy()
        return {
            "mode": self.mode.numpy().copy(),
            "force": out[:, FE.OUT_FZ].copy(),
            "torque_x": out[:, FE.OUT_TAU_X].copy(),
            "torque_y": out[:, FE.OUT_TAU_Y].copy(),
            "attached_area": out[:, FE.OUT_ATTACHED].copy(),
            "pull": out[:, FE.OUT_PULL].copy(),
            "bed_load": out[:, FE.OUT_BED_LOAD].copy(),
            "slope": out[:, FE.OUT_SLOPE].copy(),
            "grip": self._grip.numpy().copy(),
            "slips": self._slips.numpy().copy(),
            "beyond_model": self._beyond.numpy().copy(),
            "faults": self._faults.numpy().copy(),
        }
