# SPDX-License-Identifier: Apache-2.0
"""``rss.magnetic_plate``: a flexible magnetic build plate on its bed, gripped by whatever the scene brings.

The plate is a **proxy body** ``P`` of the sheet's own mass: a free body with one box for each rectangle of its
outline (a coating's thickness included), which in MuJoCo touch only the bodies named as its ``fingers``. ``P`` is the
plate's rigid frame, its origin the main square's centre; the bending lives in
:mod:`~robosimstudio_materials.magnetic_plate.fe`, in the elements' frame (``P``'s, tilted about the pinch to follow
the sheet, below), and reaches the rest of the scene through ``P``, as a force and torque about that frame's
origin, which are moved to the body's centre of mass.

Everything else the sheet touches in its own shape, the elements' (see the ``fe`` module): every physics step the
shapes near it are staged in the elements' frame, and points on its cells press on them. What presses along the sheet's
normal bends it and reaches ``P`` through the pinch; what presses in its plane goes onto ``P`` rigidly; and each
shape's body takes the opposite, at its centre of mass, as much of it as the body's mass takes in a physics step (a
sensor on it reads the whole push: :meth:`MagneticPlateRef.contacts`). The bed (the fixed shapes built before the
plate that it stands on or against, within ``BED_REACH``, and anything under it) is the elements' bed plane while the
plate is seated, gripped or released, and shapes from when it is carried or dropped; every other shape is there in
every mode. The fingers touch the sheet in its own shape through their pads' give (``pad_stiffness``, the pinch's
give spread over their faces) while it is gripped as well as released (a carried sheet hangs from their clamp, which
stands for them), so the sheet the pads hold never sits inside one and letting it go changes nothing at once; they
touch ``P`` in MuJoCo while it is seated or gripped. Other moving bodies built before it (the rest of the arm) it does
not touch.

A grip is a **weld**: one MuJoCo weld row from each finger to ``P``, built switched off and switched on in one world
when that world's pads pinch the plate, with the pose ``P`` has in the finger's frame then. The pads' contacts still
squeeze ``P``; the weld holds it against turning in the pinch, which a contact pinch on a 0.26 kg body cannot (its
stiffness is the body's mass over the substep squared, 17 N m/rad). What the weld may carry is what the pinch's
friction can: the grip force ``F`` (the normal force on the face the welded finger does not touch) times the pad's
depth about the edge, times its width about the other in-plane axis, ``2 mu F r`` in twist and ``2 mu F`` in the
plane. Past that the weld's pose error on that axis is scaled back to the capacity every substep, so the plate turns
or slides in the pads with the capacity resisting it. That friction is the weld's alone: the boxes' contacts with the
fingers only press (``condim`` 1; the boxes outrank the fingers' shapes, so those contacts take the boxes' solref and
solimp too). With MuJoCo's friction there as well, the pads and the weld held ``P`` from different places and pulled
against each other: over the X1E's recorded peels ``P`` crept up to 3 mm along the pads as the hand turned, and the
pads' give carried little of the pull.

Each world is in one of six modes (:mod:`~robosimstudio_materials.magnetic_plate.modes`):

* ``SEATED``: a six-degree-of-freedom spring holds ``P`` where it was built, the finite elements flat and still.
* ``GRIPPED``: welded, from a seated plate (its elements start flat) or a released one. The contact patch (found from the fingers' contacts, in ``P``'s frame) holds the nodes on its
  pinch line, the line through its centre along its longer side: a hinge, which the sheet turns about as it does in a
  real pinch. With a ``pinch_stiffness`` the line's nodes ride springs to where the fingers hold them, the pads' give
  along the normal; the rest of the sheet under the pads presses them through that give spread over their faces. The bed becomes a plane in the elements' frame (starting where the seat's spring left ``P`` and settling onto
  the bed in ``ENTRY_TIME``), and the finite elements' normal force and torque go onto ``P``. ``P``'s own weight is
  cancelled (the elements carry the plate's). In the plane, the pads' give holds ``P`` at the patch's centre, where
  the grip found it: ``grip_stiffness`` across the pinch line and ``grip_stiffness_along`` along it, letting go at
  ``grip_slip`` or at mu times the attached nodes' load on the bed, whichever is less; about the normal, the same give
  spread over the patch. A hand that turns about the pinch turns the sheet with nothing but that give against it.
* ``RELEASED``: let go while still on the bed. A sheet whose front was peeled and let go rests on what is under it
  (the finger that held it) with about the force it took to hold it there, and slides along it; with nothing under
  it, the part still on the bed pulls the rest back down. So the elements step on, freed of the pinch, in a frame
  that stands still in the world, the sheet where the pinch left it, its line now on the pads' faces; ``P`` goes back
  to its seat
  (moved there in one step, the frame re-expressed so the sheet does not move), held there by the seat's spring,
  and its MuJoCo boxes touch nothing (:data:`RELEASED_MARGIN`). Once every node lies on the bed for
  ``release_steps`` the plate is seated: ``P`` is back on its seat and its elements flat again. Two fingers pressing
  the sheet from both sides for ``entry_steps`` grip it again, once the pinch it was let go from has let go (:func:`~robosimstudio_materials.magnetic_plate.modes.next_mode`). ``P`` is wedged between their
  faces as the sheet is: jaws closing on a sheet tilted between them touch it at opposite corners of what both
  cover, so ``P`` leans from the plane midway between the faces the way the sheet does, as far as touches both, and
  lies on that plane once they have pressed it flat. The elements are re-expressed in its frame, and the grip goes on as any other.
* ``CARRIED``: welded with nothing on the bed for ``carry_steps``. The elements step on, ``P``'s frame their rest:
  the pinch line and the line beside it toward the plate's middle are clamped where they stand, so the sheet hangs
  from the pads at the angle it left the bed and sags under its weight, and the bed is a shape like the rest. The
  elements carry the weight along the sheet's normal and ``P`` the part in its plane.
* ``DROPPED``: the pinch was lost with nothing attached, or a released plate was lifted wholly off the bed with no pad
  under it. ``P`` falls, its sheet in the shape it had; terminal until a reset.
* ``FAULT``: the world's elements or ``P`` went non-finite. Nothing more goes onto ``P`` and the elements idle, so the
  other worlds step on; terminal until that world is reset. ``readings()["faults"]`` counts the times per world.

The elements' grid stands in their frame's plane, so a sheet tilted in that frame is as long as its shadow on it:
``1 / cos`` too long along the tilt, 21 mm on a carried X1E sheet at 0.4. So the frame follows the sheet: every step a
gripped or carried plate's frame tilts, about the pinch line's middle, by the middle of the sheet's slopes along each
axis, and the heights, the bed and the plane the pinch holds its line on are re-expressed in it, so nothing moves and
the steepest slope is half their spread. A grip starts the frame on ``P``'s, and :meth:`MagneticPlateRef.sheet` gives
the sheet's nodes in the world.

A world whose plate still slopes more than ``slope_limit`` in that frame is past what a small-slope plate describes:
it is carried in the shape it had, rigidly, from then on, and ``readings()["beyond_model"]`` says so until a reset, for
the caller to end the episode.

The contacts and the weld's force are read after every substep's solve, on the device, so a captured graph runs the
whole thing.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import warp as wp

from robosimstudio.domains.rigid.entity import EntityRigid
from robosimstudio.scene.build.bodies import set_body_mass
from robosimstudio.scene.ref import Ref
from robosimstudio.scene.registry import register_entity
from robosimstudio.specs import ObjectSpec, Vec3
from robosimstudio.specs.asset import ShapeSpec
from robosimstudio.specs.params import REBUILD, RECAPTURE, ui
from robosimstudio_materials.magnetic_plate import fe as FE
from robosimstudio_materials.magnetic_plate.grid import plate_grid
from robosimstudio_materials.magnetic_plate.modes import CARRIED, DROPPED, FAULT, GRIPPED, RELEASED, SEATED, next_mode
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
        grip_stiffness: The give of the fingers and pads between the wrist and the stuck sheet, which the weld does
            not have, across the pinch line (along the fingers, for a grip on an edge) [N/m]: a spring at the contact
            patch's centre that holds a gripped proxy body in the plane where the grip found the pinch. Spread over
            the patch, it and ``grip_stiffness_along`` hold the body about the normal too. On the X1E's recorded
            peels the in-plane force at the Axia80 answered the pinch's travel at 0.7-8 Hz with 15-29 kN/m along the
            fingers (this is capped at the proxy body's mass times half the substep rate squared, 17 kN/m for the
            X1E's sheet at 500 Hz).
        grip_stiffness_along: The same give along the pinch line [N/m]: 2-6 kN/m on the X1E's recorded peels.
        grip_slip: The in-plane force at which the give lets go and the pinch creeps [N]; the bed's friction (mu
            times the attached nodes' load on it) caps it as well. On the X1E's recorded peels the in-plane force at
            the Axia80 followed the pinch's travel to 13-39 N (95th percentile) while the pinch was within 8 mm of the
            bed, and higher up stopped following it at 9.5-16 N; one peel, whose jaws closed slowly, slid at 5 N.
            Replayed, eight of those peels put their wrist's torque peaks 0.38 N m from the real on average at 12 N
            (0.54 at 8 N).
        pinch_stiffness: The pinch's give along the plate's normal [N/m]: each node of the pinch line rides an equal
            share of a critically damped spring of it to where the fingers hold it, so the line sinks and tilts in
            the pads as their casings and the fingers yield. 0 holds the line rigidly in the fingers. On the X1E's
            recorded peels a rigid line pressed the bed (-33 to -43 N at the sensor against the real 0 to +7 N):
            the pads stood rolled 3 to 6 degrees to the plate, so one end of the line sat in the bed; 1e4 N/m put the
            lift in the first second after the shut within 3.6 N RMS of the sensor's (rigid: 16.6 N), and anything
            from 5e3 to 2e4 within 0.5 N of that.
        pad_stiffness: The fingers' pads where they press the sheet in its own shape, the pressure per depth [Pa/m]:
            the same give as the pinch's, spread over the pads' faces, so the sheet the pads hold never sits in a
            rigid finger and letting it go hands its weight from the pinch to the pad under it without a jolt. 2.5e7
            is a flat 20 N press sinking 0.5 mm into the X1E cell's 36 x 44.5 mm casing faces (the door twin's foam),
            and over the X1E's lip (36 x 10.75 mm) it is the pinch's 1e4 N/m.
        entry_steps: Substeps a two-sided pinch must last to grip the plate.
        release_steps: Substeps without a pinch before a gripped plate is let go.
        reseat_fraction: Share of the footprint that must still lie on the bed for a let-go plate to snap back
            rather than fall.
        friction_arm: Lever with which a yaw of the seated plate on its seat is resisted [m]: the seat's turning
            spring is ``seat_stiffness`` times it squared.
        fingers: Labels (the last path segment) of the bodies that can grip the plate. Each gets a weld row to the
            plate, its shapes touch the plate even when it was built before it, and not each other.
        grip_threshold: Normal force on the face the welded finger does not touch below which the pinch counts as
            open [N]. A released sheet is pinched by any press of both pads: ``P`` stands in between their faces as
            they close on it, and takes the threshold from there.
        carry_steps: Substeps with none of the plate on the bed before a gripped plate is carried rigidly.
        slope_limit: Largest slope of the plate in the elements' frame that the small-slope elements describe: the
            grid stands in the frame's plane, so along a slope of 0.3 the sheet is 4% longer than the steel.
    """

    plate: PlateSpec = field(default_factory=PlateSpec, metadata=ui(tier=REBUILD, group="sheet"))
    magnet: MagnetSpec = field(default_factory=MagnetSpec, metadata=ui(tier=REBUILD, group="magnet"))
    seat_stiffness: float = field(
        default=2.0e4, metadata=ui(tier=RECAPTURE, unit="N/m", log=True, range=(1.0e2, 1.0e6), group="seat")
    )
    seat_damping_ratio: float = field(default=1.0, metadata=ui(tier=RECAPTURE, range=(0.1, 3.0), group="seat"))
    grip_stiffness: float = field(
        default=2.0e4, metadata=ui(tier=RECAPTURE, unit="N/m", log=True, range=(1.0e2, 1.0e6), group="grip")
    )
    grip_stiffness_along: float = field(
        default=5.0e3, metadata=ui(tier=RECAPTURE, unit="N/m", log=True, range=(1.0e2, 1.0e6), group="grip")
    )
    grip_slip: float = field(default=12.0, metadata=ui(tier=RECAPTURE, unit="N", range=(0.0, 1.0e3), group="grip"))
    pinch_stiffness: float = field(
        default=1.0e4, metadata=ui(tier=REBUILD, unit="N/m", range=(0.0, 1.0e6), group="grip")
    )
    pad_stiffness: float = field(
        default=2.5e7, metadata=ui(tier=RECAPTURE, unit="Pa/m", log=True, range=(1.0e5, 1.0e10), group="grip")
    )
    entry_steps: int = field(default=5, metadata=ui(tier=REBUILD, range=(1, 100), group="grip"))
    release_steps: int = field(default=10, metadata=ui(tier=REBUILD, range=(1, 200), group="grip"))
    reseat_fraction: float = field(default=0.01, metadata=ui(tier=REBUILD, range=(0.0, 1.0), group="grip"))
    friction_arm: float = field(default=0.06, metadata=ui(tier=RECAPTURE, unit="m", range=(0.005, 0.2), group="grip"))
    fingers: tuple[str, ...] = field(default=(), metadata=ui(tier=REBUILD, group="grip"))
    grip_threshold: float = field(default=5.0, metadata=ui(tier=REBUILD, unit="N", range=(0.5, 100.0), group="grip"))
    carry_steps: int = field(default=50, metadata=ui(tier=REBUILD, range=(1, 1000), group="grip"))
    slope_limit: float = field(default=0.3, metadata=ui(tier=REBUILD, range=(0.05, 1.0), group="grip"))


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
        plate: The plate. ``None`` is the placeholder X1E sheet (257 x 257 x 0.5 mm steel). With an ``outline`` the
            proxy body has a box for each rectangle and weighs the steel's volume over their area.
        magnet: The magnet. ``None`` is the placeholder (10 kPa, 0.30 mm).
        **kwargs: Any other :class:`MagneticPlateSpec` field; ``fingers`` names the bodies that grip it and
            ``friction`` is its contact friction with them.
    """
    plate = plate or PlateSpec()
    magnet = magnet or MagnetSpec()
    rects = plate.rectangles
    lo_x, hi_x = min(r[0] for r in rects), max(r[1] for r in rects)
    lo_y, hi_y = min(r[2] for r in rects), max(r[3] for r in rects)
    # the outline's bounding box stands for the shape: the entity draws one box for each rectangle itself
    half = (0.5 * (hi_x - lo_x), 0.5 * (hi_y - lo_y), 0.5 * plate.contact_thickness)
    kwargs.setdefault("color", (0.55, 0.57, 0.6))
    kwargs.setdefault("contact_gap", 2.0e-4)  # the plate is 0.5 mm thick: a builder-default 2 mm gap would swallow it
    return MagneticPlateSpec(
        name=name,
        shape=ShapeSpec(kind="box", half_extents=half),
        pose=at,
        mass=plate.mass,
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

STAGE_MARGIN = 0.01
"""How near the plate's box a shape must come to be staged for a physics step [m]: what the sheet and the shape may
close in a step, with room to spare."""

BED_REACH = 2.0e-3
"""How far from the seated plate's outline, and over its top, a fixed shape built before it is part of the bed [m]:
the bed's plane stands in for it while the plate is seated or gripped."""
OBSTACLE_MASS_SHARE = 0.25
"""The share of a moving body's mass its contact with the sheet is capped at, over the physics step squared: a hinged
door's far edge moves as a third of its mass, and a contact past that would kick it."""
RELEASED_MARGIN = wp.constant(-1.0e3)
"""MuJoCo's contact margin ``P``'s boxes take while the plate is released [m]: a contact is active only deeper than
minus the margin, so they touch nothing and the broadphase drops their pairs. ``P`` touches only the fingers, and
while the sheet is released they touch the sheet itself; its boxes on the seat lie where the peel lifted the sheet
from, in the way of a finger under it."""
MIN_OBSTACLE_MASS = 1.0e-3
"""The least mass a moving obstacle's cap is taken at [kg]: a body MuJoCo gives no mass of its own (a link whose shapes
are massless) is still not a fixed one, whose contact is not capped."""

EQUALITY = wp.constant(0)
"""MuJoCo's constraint type of an equality row (``mjCNSTR_EQUALITY``)."""

EVENT_NONE = wp.constant(0)
"""What a world's mode change this substep asks of the next physics step: nothing."""
EVENT_GRIP = wp.constant(1)
"""Seated to gripped: the elements start flat in ``P``'s frame and hold the pinch line."""
EVENT_REGRIP = wp.constant(2)
"""Released to gripped: ``P`` is wedged between the jaws as the sheet is; the elements are re-expressed in its frame
(``tilt``) and hold the pinch line."""
EVENT_RELEASE = wp.constant(3)
"""Gripped to released: ``P`` is back on its seat, the elements' frame re-expressed so the sheet stays put; the pinch
line lets go."""
EVENT_SEAT = wp.constant(4)
"""Released to seated: the elements, back on the bed, are flat again in ``P``'s frame."""
EVENT_CARRY = wp.constant(5)
"""Gripped to carried: the pinch line and the one beside it are clamped where they stand."""

GATE_ALWAYS = wp.constant(0)
"""A candidate shape staged in every mode."""
GATE_BED = wp.constant(1)
"""The bed: staged while the plate is carried or dropped; the elements' bed plane stands for it otherwise."""
GATE_FINGER = wp.constant(2)
"""A finger: staged through its pad (``pad_stiffness``) while the elements step or the plate is released; it touches
``P`` in MuJoCo while the plate is seated or gripped as well."""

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
    # One thread a contact, of a finger on P (the posts and guides round the bed touch it too, and are no pinch).
    # MuJoCo's normal points from the pair's first geom to its second. Face 0 is P's +z face.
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
    k = geom_finger[other]
    if k < 0:
        return
    normal = wp.abs(wp.dot(f, n))
    face = 1
    if wp.dot(n, wp.quat_rotate(q, wp.vec3(0.0, 0.0, 1.0))) > 0.0:
        face = 0
    wp.atomic_add(counts, w, face, 1)
    wp.atomic_add(face_n, w, face, normal)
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


@wp.func
def _put(
    body_q: wp.array[wp.transform],
    body_qd: wp.array[wp.spatial_vector],
    joint_q: wp.array[float],
    joint_qd: wp.array[float],
    b: int,
    coord: int,
    dof: int,
    tf: wp.transform,
):
    # Move P to ``tf``, at rest, in the state the next physics step starts from.
    body_q[b] = tf
    body_qd[b] = wp.spatial_vector()
    p = wp.transform_get_translation(tf)
    q = wp.transform_get_rotation(tf)
    for c in range(3):
        joint_q[coord + c] = p[c]
    for c in range(4):
        joint_q[coord + 3 + c] = q[c]
    for c in range(6):
        joint_qd[dof + c] = 0.0


@wp.func
def _seat_pose(seat: wp.array2d[float], w: int):
    return wp.transform(
        wp.vec3(seat[w, 0], seat[w, 1], seat[w, 2]), wp.quat(seat[w, 3], seat[w, 4], seat[w, 5], seat[w, 6])
    )


@wp.kernel
def _reach(
    mode: wp.array[int],
    geoms: wp.array[int],
    margin: wp.array2d[float],
    geom_margin: wp.array2d[float],
):
    # P's MuJoCo boxes touch the fingers but while the plate is released
    w, k = wp.tid()
    g = geoms[k]
    if mode[w] == RELEASED:
        geom_margin[w, g] = RELEASED_MARGIN
    else:
        geom_margin[w, g] = margin[w, k]


@wp.func
def _extent(obstacles: wp.array3d[float], w: int, k: int, x: float, y: float):
    # How far a staged polytope reaches along the elements' normal over (x, y): its bottom and its top, the bottom
    # above the top where it does not stand over the point.
    lo = float(-1.0e30)
    hi = float(1.0e30)
    for q in range(int(obstacles[w, k, 7])):
        nz = obstacles[w, k, 18 + 4 * q]
        e = obstacles[w, k, 19 + 4 * q] - obstacles[w, k, 16 + 4 * q] * x - obstacles[w, k, 17 + 4 * q] * y
        if nz > 1.0e-6:
            hi = wp.min(hi, e / nz)
        elif nz < -1.0e-6:
            lo = wp.max(lo, e / nz)
        elif e < 0.0:
            hi = -1.0e30
    return wp.vec2(lo, hi)


@wp.func
def _face(obstacles: wp.array3d[float], nobs: wp.array[int], obs_body: wp.array2d[int], w: int, fb: int, x: float,
          y: float, above: bool):  # fmt: skip
    # How high along the elements' normal a finger's polytopes reach over (x, y): the lowest of their bottoms for a
    # finger above the sheet, the highest of their tops for one under it; +-1e30 where none of them stands over it.
    best = float(1.0e30)
    if not above:
        best = -1.0e30
    for k in range(nobs[w]):
        if obs_body[w, k] == fb and obstacles[w, k, 6] == 0.0:
            r = _extent(obstacles, w, k, x, y)
            if r[0] < r[1]:
                if above:
                    best = wp.min(best, r[0])
                else:
                    best = wp.max(best, r[1])
    return best


@wp.func
def _height(fe_w: wp.array3d[float], code: wp.array[int], w: int, nx: int, ny: int, h: float, ci: float, cj: float,
            x: float, y: float):  # fmt: skip
    # The sheet's height at (x, y) in the elements' frame, bilinear on its cell; 0 where the plate has no cell.
    fi = x / h + ci
    fj = y / h + cj
    i = int(wp.floor(fi))
    j = int(wp.floor(fj))
    if i < 0 or j < 0 or i >= nx - 1 or j >= ny - 1:
        return 0.0
    if (code[j * nx + i] & 8) == 0:  # the cell with node (i, j) at its lowest corner (grid.CELL_NE)
        return 0.0
    u = fi - float(i)
    t = fj - float(j)
    return (1.0 - t) * ((1.0 - u) * fe_w[w, j, i] + u * fe_w[w, j, i + 1]) + t * (
        (1.0 - u) * fe_w[w, j + 1, i] + u * fe_w[w, j + 1, i + 1]
    )


@wp.func
def _wedge(obstacles: wp.array3d[float], nobs: wp.array[int], obs_body: wp.array2d[int], w: int, top: int, under: int,
           lo: wp.vec2, hi: wp.vec2, slope: wp.vec2, ht: float):  # fmt: skip
    # Where P stands between two fingers' faces over a patch, in the elements' frame: its mid-plane's height at the
    # patch's middle and its slopes along x and y, and 1 when both faces stand over the patch's corners. Jaws closing
    # on a sheet tilted between them touch it at opposite corners first, so P leans from the plane midway between the
    # faces the way the sheet does (``slope``: the sheet's slopes over the patch) until its bottom rests on the lower
    # face at the corner the sheet leans down to and its top meets the upper face at the one it leans up to. Jaws
    # that have pressed the sheet flat hold P on that middle plane.
    # each face is a plane: found a little inside the patch's corners, where both stand, and taken to the corners
    c = 0.5 * (lo + hi)
    e = 0.1 * (hi - lo)
    xs = wp.vec2(lo[0] + e[0], hi[0] - e[0])
    ys = wp.vec2(lo[1] + e[1], hi[1] - e[1])
    if xs[1] <= xs[0] or ys[1] <= ys[0]:
        return wp.vec4(0.0)
    tf = wp.mat22(0.0)
    uf = wp.mat22(0.0)
    for a in range(2):
        for b in range(2):
            tf[a, b] = _face(obstacles, nobs, obs_body, w, top, xs[a], ys[b], True)
            uf[a, b] = _face(obstacles, nobs, obs_body, w, under, xs[a], ys[b], False)
            if tf[a, b] > 1.0e29 or uf[a, b] < -1.0e29:
                return wp.vec4(0.0)
    m0 = 0.125 * (tf[0, 0] + tf[0, 1] + tf[1, 0] + tf[1, 1] + uf[0, 0] + uf[0, 1] + uf[1, 0] + uf[1, 1])
    g0 = 0.125 * (tf[0, 0] + tf[0, 1] + tf[1, 0] + tf[1, 1] - uf[0, 0] - uf[0, 1] - uf[1, 0] - uf[1, 1])
    dx = 0.25 / (xs[1] - xs[0])
    dy = 0.25 / (ys[1] - ys[0])
    # the middle plane's slopes, and the half gap's
    mx = (tf[1, 0] + tf[1, 1] + uf[1, 0] + uf[1, 1] - tf[0, 0] - tf[0, 1] - uf[0, 0] - uf[0, 1]) * dx
    my = (tf[0, 1] + tf[1, 1] + uf[0, 1] + uf[1, 1] - tf[0, 0] - tf[1, 0] - uf[0, 0] - uf[1, 0]) * dy
    gx = (tf[1, 0] + tf[1, 1] - uf[1, 0] - uf[1, 1] - tf[0, 0] - tf[0, 1] + uf[0, 0] + uf[0, 1]) * dx
    gy = (tf[0, 1] + tf[1, 1] - uf[0, 1] - uf[1, 1] - tf[0, 0] - tf[1, 0] + uf[0, 0] + uf[1, 0]) * dy
    rx = slope[0] - mx
    ry = slope[1] - my
    # the corners the sheet leans down to and up to, relative to the middle plane, and the room P's faces have there
    rl = float(1.0e30)
    rh = float(-1.0e30)
    gl = float(0.0)
    gh = float(0.0)
    for a in range(2):
        for b in range(2):
            px = lo[0] + float(a) * (hi[0] - lo[0]) - c[0]
            py = lo[1] + float(b) * (hi[1] - lo[1]) - c[1]
            r = rx * px + ry * py
            g = g0 + gx * px + gy * py - ht
            if r < rl:
                rl = r
                gl = g
            if r > rh:
                rh = r
                gh = g
    lean = float(0.0)
    shift = float(0.0)
    if rh - rl > 1.0e-9 and gh + gl > 0.0:
        lean = (gh + gl) / (rh - rl)
        shift = gh - lean * rh
    return wp.vec4(m0 + shift, mx + lean * rx, my + lean * ry, 1.0)


@wp.kernel
def _modes(
    counts: wp.array2d[int],
    box: wp.array2d[float],
    face_n: wp.array2d[float],
    finger_n: wp.array2d[float],
    out: wp.array2d[float],
    wpar: wp.array2d[float],
    mode: wp.array[int],
    runs: wp.array2d[int],
    event: wp.array[int],
    patch: wp.array2d[float],
    tilt: wp.array2d[float],
    weld_on: wp.array[int],
    weld_face: wp.array[int],
    grip: wp.array[float],
    beyond: wp.array[int],
    body_q: wp.array[wp.transform],
    body_qd: wp.array[wp.spatial_vector],
    joint_q: wp.array[float],
    joint_qd: wp.array[float],
    body: int,
    bpw: int,
    coord: int,
    cpw: int,
    dof: int,
    dpw: int,
    seat: wp.array2d[float],
    frame: wp.array[wp.transform],
    finger_body: wp.array[int],
    rows: wp.array[int],
    eq_data: wp.array2d[vec11],
    nfingers: int,
    nobs: wp.array[int],
    obs_body: wp.array2d[int],
    obstacles: wp.array3d[float],
    press: wp.array3d[float],
    fe_w: wp.array3d[float],
    code: wp.array[int],
    nx: int,
    ny: int,
    spacing: float,
    ci: float,
    cj: float,
    outline: wp.vec4,
    thick: float,
    threshold: float,
    slope_limit: float,
    entry_steps: int,
    release_steps: int,
    carry_steps: int,
    min_attached: float,
):
    w = wp.tid()
    old = mode[w]
    b = body + w * bpw
    # The grip force: the face the welded finger does not touch carries the whole pinch; before the weld, the weaker face.
    s = weld_face[w]
    fn = wp.min(face_n[w, 0], face_n[w, 1])
    touched = counts[w, 0] > 0 and counts[w, 1] > 0
    if weld_on[w] >= 0:
        fn = face_n[w, 1 - s]
        touched = counts[w, 1 - s] > 0
    # A released plate's pinch is on the sheet: what each finger's shapes take along the elements' normal (up from
    # the sheet's top face, down from its bottom), the finger that presses from above against the one under it.
    up = wp.vec4(0.0)
    top = int(-1)
    under = int(-1)
    lo = wp.vec2(outline[0], outline[2])
    hi = wp.vec2(outline[1], outline[3])
    jaws = wp.vec4(0.0)
    held_up = int(0)
    if old == RELEASED:
        for k in range(nobs[w]):
            for g in range(nfingers):
                if obs_body[w, k] == finger_body[g] + w * bpw:
                    up[g] = up[g] + press[w, k, 2]
        best_top = float(0.0)
        best_under = float(0.0)
        for g in range(nfingers):
            if up[g] > best_top:
                best_top = up[g]
                top = g
            if -up[g] > best_under:
                best_under = -up[g]
                under = g
        fn = wp.min(best_top, best_under)
        if under >= 0:
            held_up = 1
        touched = top >= 0 and under >= 0
        if touched:
            # the patch: where the two fingers' shapes overlap over the plate, in the elements' frame
            for k in range(nobs[w]):
                if obs_body[w, k] == finger_body[top] + w * bpw or obs_body[w, k] == finger_body[under] + w * bpw:
                    lo = wp.vec2(wp.max(lo[0], obstacles[w, k, 0]), wp.max(lo[1], obstacles[w, k, 2]))
                    hi = wp.vec2(wp.min(hi[0], obstacles[w, k, 1]), wp.min(hi[1], obstacles[w, k, 3]))
            hi = wp.vec2(wp.max(hi[0], lo[0]), wp.max(hi[1], lo[1]))
            # the sheet's slopes over the patch, from its heights a fifth in from its sides
            e = 0.2 * (hi - lo)
            slope = wp.vec2(0.0)
            if e[0] > 0.0 and e[1] > 0.0:
                z00 = _height(fe_w, code, w, nx, ny, spacing, ci, cj, lo[0] + e[0], lo[1] + e[1])
                z10 = _height(fe_w, code, w, nx, ny, spacing, ci, cj, hi[0] - e[0], lo[1] + e[1])
                z01 = _height(fe_w, code, w, nx, ny, spacing, ci, cj, lo[0] + e[0], hi[1] - e[1])
                z11 = _height(fe_w, code, w, nx, ny, spacing, ci, cj, hi[0] - e[0], hi[1] - e[1])
                slope = wp.vec2(
                    0.5 * ((z10 + z11) - (z00 + z01)) / (hi[0] - lo[0] - 2.0 * e[0]),
                    0.5 * ((z01 + z11) - (z00 + z10)) / (hi[1] - lo[1] - 2.0 * e[1]),
                )
            jaws = _wedge(
                obstacles, nobs, obs_body, w, finger_body[top] + w * bpw, finger_body[under] + w * bpw, lo, hi, slope,
                0.5 * thick,
            )  # fmt: skip
        # a released sheet's pinch counts only where P can stand between the fingers' faces
        touched = touched and jaws[3] > 0.5
    grip[w] = fn
    pinched = int(0)
    # P's faces take the threshold; a released sheet's pinch is any, the moment both pads close on it: P stands in
    # between their faces there, and the squeeze builds on it as on a seated plate's, where the pads' give would
    # have closed them on the sheet past P's thickness by the time they pressed it with the threshold
    if touched and (old == RELEASED or fn >= threshold):
        pinched = 1
    # the pad the weld is not on, still on P's boxes; a released sheet, on a pad that holds it up
    touching = int(0)
    if weld_on[w] >= 0:
        if counts[w, 1 - s] > 0:
            touching = 1
    elif old == RELEASED:
        touching = held_up
    elif counts[w, 0] > 0 or counts[w, 1] > 0:
        touching = 1
    flat = int(0)
    if out[w, FE.OUT_LIFT] <= wpar[w, 1] and beyond[w] == 0:
        flat = 1
    new, pinch_run, free_run, bare_run, flat_run = next_mode(
        old, runs[w, 0], runs[w, 1], runs[w, 2], runs[w, 3], pinched, touching, out[w, FE.OUT_ATTACHED], flat, entry_steps,
        release_steps, carry_steps, min_attached,
    )  # fmt: skip
    runs[w, 0] = pinch_run
    runs[w, 1] = free_run
    runs[w, 2] = bare_run
    runs[w, 3] = flat_run
    mode[w] = new
    event[w] = EVENT_NONE
    if beyond[w] == 0 and out[w, FE.OUT_SLOPE] > slope_limit:
        # past what a small-slope plate describes its elements would not stay finite: the sheet goes rigid
        if new == GRIPPED or new == CARRIED:
            beyond[w] = 1
            new = CARRIED
            mode[w] = new
        elif new == RELEASED:
            beyond[w] = 1
    if old == GRIPPED and new == CARRIED and beyond[w] == 0:
        event[w] = EVENT_CARRY
    best = int(-1)
    if old == SEATED and new == GRIPPED:
        event[w] = EVENT_GRIP
        for c in range(4):
            patch[w, c] = box[w, c]
        # the weld goes to a finger under P, the one the sheet rests on once the pinch lets go (as a re-grip's
        # does), the one that presses harder among them; to the one that presses harder when none is under it
        most = float(0.0)
        low = int(0)
        for k in range(nfingers):
            if finger_n[w, k] > 0.0:
                fb = finger_body[k] + w * bpw
                # the side of P the finger's body stands on: under it (its bottom face, 1) or over it (its top, 0)
                rel = wp.quat_rotate_inv(
                    wp.transform_get_rotation(body_q[b]),
                    wp.transform_get_translation(body_q[fb]) - wp.transform_get_translation(body_q[b]),
                )
                below = int(0)
                if rel[2] < 0.0:
                    below = 1
                if below > low or (below == low and finger_n[w, k] > most):
                    low = below
                    most = finger_n[w, k]
                    best = k
        frame[w] = wp.transform_identity()
        if best >= 0:
            weld_face[w] = low
    if old == RELEASED and new == GRIPPED:
        event[w] = EVENT_REGRIP
        patch[w, 0] = lo[0]
        patch[w, 1] = hi[0]
        patch[w, 2] = lo[1]
        patch[w, 3] = hi[1]
        # the weld goes to the finger that presses harder (the one the sheet rests on, as a rule)
        best = under
        weld_face[w] = 1
        if up[top] > -up[under]:
            best = top
            weld_face[w] = 0
        # P wedged between the jaws, as they hold the sheet; the elements' frame becomes P's
        cx = 0.5 * (lo[0] + hi[0])
        cy = 0.5 * (lo[1] + hi[1])
        tilt[w, 0] = jaws[0]
        tilt[w, 1] = jaws[1]
        tilt[w, 2] = jaws[2]
        tilt[w, 3] = cx
        tilt[w, 4] = cy
        pc = wp.vec3(cx, cy, 0.0)
        sl = wp.sqrt(jaws[1] * jaws[1] + jaws[2] * jaws[2])
        turn = wp.quat_identity()
        if sl > 0.0:
            turn = wp.quat_from_axis_angle(wp.vec3(jaws[2], -jaws[1], 0.0) / sl, wp.atan(sl))
        onto = wp.transform(wp.vec3(0.0, 0.0, jaws[0]), wp.quat_identity()) * wp.transform(
            pc - wp.quat_rotate(turn, pc), turn
        )
        tp = body_q[b] * frame[w] * onto
        tp = wp.transform(wp.transform_get_translation(tp), wp.normalize(wp.transform_get_rotation(tp)))
        _put(body_q, body_qd, joint_q, joint_qd, b, coord + w * cpw, dof + w * dpw, tp)
        frame[w] = wp.transform_identity()
    if best >= 0:
        centre = wp.vec3(0.5 * (patch[w, 0] + patch[w, 1]), 0.5 * (patch[w, 2] + patch[w, 3]), 0.0)
        _weld_pose(body_q, b, finger_body[best] + w * bpw, centre, eq_data, w, rows[best])
        weld_on[w] = best
    if old == GRIPPED and new == RELEASED:
        event[w] = EVENT_RELEASE
        # P back on its seat; the elements' frame keeps its place in the world
        home = _seat_pose(seat, w)
        kept = wp.transform_inverse(home) * body_q[b] * frame[w]
        frame[w] = wp.transform(wp.transform_get_translation(kept), wp.normalize(wp.transform_get_rotation(kept)))
        _put(body_q, body_qd, joint_q, joint_qd, b, coord + w * cpw, dof + w * dpw, home)
    if old == RELEASED and new == SEATED:
        event[w] = EVENT_SEAT
        frame[w] = wp.transform_identity()
        _put(body_q, body_qd, joint_q, joint_qd, b, coord + w * cpw, dof + w * dpw, _seat_pose(seat, w))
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
    event: wp.array[int],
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
    if k < 0 or event[w] == EVENT_GRIP or event[w] == EVENT_REGRIP or (m != GRIPPED and m != CARRIED):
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


@wp.func
def _line(patch: wp.array2d[float], w: int, side: float, spacing: float, ox: int, oy: int):
    # The pinch line: the nodes on the line through the contact patch's centre along its longer side, as many as
    # :meth:`~robosimstudio_materials.magnetic_plate.grid.PlateGrid.patch_mask` would hold along it (``ox`` and ``oy``
    # are the columns and rows of cells the plate has behind its main square): its first node and its length in
    # columns and rows, one of them 0.
    cx = 0.5 * (patch[w, 0] + patch[w, 1])
    cy = 0.5 * (patch[w, 2] + patch[w, 3])
    lx = patch[w, 1] - patch[w, 0]
    ly = patch[w, 3] - patch[w, 2]
    kx = wp.max(1, int(wp.floor(lx / spacing + 0.5)))
    ky = wp.max(1, int(wp.floor(ly / spacing + 0.5)))
    i0 = int(wp.floor((cx + 0.5 * side) / spacing + float(ox) - 0.5 * float(kx) + 0.5))
    j0 = int(wp.floor((cy + 0.5 * side) / spacing + float(oy) - 0.5 * float(ky) + 0.5))
    if lx <= ly:
        i0 = int(wp.floor((cx + 0.5 * side) / spacing + float(ox) + 0.5))
        kx = 0
    else:
        j0 = int(wp.floor((cy + 0.5 * side) / spacing + float(oy) + 0.5))
        ky = 0
    return i0, j0, kx, ky


@wp.kernel
def _on_event(
    event: wp.array[int],
    patch: wp.array2d[float],
    tilt: wp.array2d[float],
    code: wp.array[int],
    fe_w: wp.array3d[float],
    v: wp.array3d[float],
    hold: wp.array3d[float],
    bed: wp.array2d[float],
    bed_prev: wp.array2d[float],
    pin: wp.array2d[float],
    side: float,
    spacing: float,
    ox: int,
    oy: int,
    cx: float,
    cy: float,
):
    # What a mode change does to the nodes. A grip from the seat and a seat from a release start the elements flat
    # and still; a re-grip re-expresses them in P's new frame, wedged between the jaws (``tilt``: its mid-plane's
    # height, its slopes along x and y, and where); a release lets the pinch line go. A grip of either kind holds the
    # nodes on its pinch line, which is a hinge: the sheet turns freely about it, as it does in a real pinch (the
    # sensor's moment is the lift force times its lever, to 0.2 N m, over twelve peels).
    w, j, i = wp.tid()
    e = event[w]
    if e == EVENT_NONE or e == EVENT_CARRY:
        return
    hold[w, j, i] = 0.0
    if e == EVENT_GRIP or e == EVENT_SEAT:
        fe_w[w, j, i] = 0.0
        v[w, j, i] = 0.0
        if j == 0 and i < 3:
            bed[w, i] = 0.0
            bed_prev[w, i] = 0.0
            pin[w, i] = 0.0
    if e == EVENT_REGRIP:
        if code[j * fe_w.shape[2] + i] != 0:
            x = (float(i) - cx) * spacing
            y = (float(j) - cy) * spacing
            fe_w[w, j, i] = fe_w[w, j, i] - tilt[w, 0] - tilt[w, 1] * (x - tilt[w, 3]) - tilt[w, 2] * (y - tilt[w, 4])
        if j == 0 and i < 3:
            pin[w, i] = 0.0
    if e == EVENT_GRIP or e == EVENT_REGRIP:
        i0, j0, kx, ky = _line(patch, w, side, spacing, ox, oy)
        if i >= i0 and i <= i0 + kx and j >= j0 and j <= j0 + ky:
            hold[w, j, i] = 1.0


@wp.kernel
def _clamp(
    event: wp.array[int],
    patch: wp.array2d[float],
    rate: wp.array2d[float],
    hold: wp.array3d[float],
    v: wp.array3d[float],
    side: float,
    spacing: float,
    ox: int,
    oy: int,
    cx: float,
    cy: float,
):
    # A plate carried off the bed hangs from the pads, which hold it as a clamp: the pinch line and the line beside it
    # toward the plate's middle are held where they stand, so the sheet keeps the angle it left the bed at and the
    # clamp takes its moment. A hinge would let the sheet swing down past what the elements describe; the pinch's give
    # under that moment (30 N on the line for the X1E's sheet) would turn it a third of a radian. The nodes' rates,
    # relative to the bed until now, become relative to the carried plane :func:`_pose` turns about the pinch: the
    # bed's own rate there is added (``cx, cy`` the main square's centre in nodes).
    w, j, i = wp.tid()
    if event[w] != EVENT_CARRY:
        return
    i0, j0, kx, ky = _line(patch, w, side, spacing, ox, oy)
    if kx == 0:
        s = 1
        if float(i0) > cx:
            s = -1
        if (i == i0 or i == i0 + s) and j >= j0 and j <= j0 + ky:
            hold[w, j, i] = 2.0
    else:
        s = 1
        if float(j0) > cy:
            s = -1
        if (j == j0 or j == j0 + s) and i >= i0 and i <= i0 + kx:
            hold[w, j, i] = 2.0
    px = 0.5 * (patch[w, 0] + patch[w, 1])
    py = 0.5 * (patch[w, 2] + patch[w, 3])
    v[w, j, i] = v[w, j, i] + rate[w, 0] + rate[w, 1] * px + rate[w, 2] * py


@wp.func
def _live(m: int, beyond: int):
    # whether the elements step: gripped, or carried or released while they still describe the sheet
    return m == GRIPPED or ((m == CARRIED or m == RELEASED) and beyond == 0)


@wp.kernel
def _rebase(
    mode: wp.array[int],
    event: wp.array[int],
    beyond: wp.array[int],
    patch: wp.array2d[float],
    out: wp.array2d[float],
    code: wp.array[int],
    frame: wp.array[wp.transform],
    w_: wp.array3d[float],
    bed: wp.array2d[float],
    bed_prev: wp.array2d[float],
    pin: wp.array2d[float],
    side: float,
    spacing: float,
    ox: int,
    oy: int,
    cx: float,
    cy: float,
):
    # The elements' frame follows the sheet: each step a live plate's frame tilts, about the last pinch line's middle,
    # by the middle of the sheet's slopes along x and along y, so the steepest is half their spread, and the heights,
    # the bed and the pinch's plane are re-expressed in it, so nothing moves. A grip starts the frame on P's; a mode
    # change other than a carry sets the frame itself (the slopes this would read are the last frame's).
    w, j, i = wp.tid()
    first = j == 0 and i == 0
    if event[w] != EVENT_NONE and event[w] != EVENT_CARRY:
        return
    if not _live(mode[w], beyond[w]):
        return
    i0, j0, kx, ky = _line(patch, w, side, spacing, ox, oy)
    c = wp.vec3((float(i0) + 0.5 * float(kx) - cx) * spacing, (float(j0) + 0.5 * float(ky) - cy) * spacing, 0.0)
    tx = 0.5 * (out[w, FE.OUT_SLOPE_X] + out[w, FE.OUT_SLOPE_X + 1])
    ty = 0.5 * (out[w, FE.OUT_SLOPE_Y] + out[w, FE.OUT_SLOPE_Y + 1])
    if code[j * w_.shape[2] + i] != 0:
        w_[w, j, i] = w_[w, j, i] - tx * ((float(i) - cx) * spacing - c[0]) - ty * ((float(j) - cy) * spacing - c[1])
    if first:
        # the frame's normal turns to the plane of slopes (tx, ty), about c
        t = wp.sqrt(tx * tx + ty * ty)
        if t > 0.0:
            turn = wp.quat_from_axis_angle(wp.vec3(ty, -tx, 0.0) / t, wp.atan(t))
            f = frame[w] * wp.transform(c - wp.quat_rotate(turn, c), turn)
            frame[w] = wp.transform(wp.transform_get_translation(f), wp.normalize(wp.transform_get_rotation(f)))
        shift = tx * c[0] + ty * c[1]
        bed[w, 0] = bed[w, 0] + shift
        bed[w, 1] = bed[w, 1] - tx
        bed[w, 2] = bed[w, 2] - ty
        bed_prev[w, 0] = bed_prev[w, 0] + shift
        bed_prev[w, 1] = bed_prev[w, 1] - tx
        bed_prev[w, 2] = bed_prev[w, 2] - ty
        pin[w, 0] = pin[w, 0] + shift
        pin[w, 1] = pin[w, 1] - tx
        pin[w, 2] = pin[w, 2] - ty


@wp.kernel
def _pose(
    body_q: wp.array[wp.transform],
    body: int,
    bpw: int,
    frame: wp.array[wp.transform],
    seat: wp.array2d[float],
    mode: wp.array[int],
    event: wp.array[int],
    beyond: wp.array[int],
    bed: wp.array2d[float],
    bed_prev: wp.array2d[float],
    entry: wp.array2d[float],
    rate: wp.array2d[float],
    decay: float,
    dt: float,
    wpar: wp.array2d[float],
    patch: wp.array2d[float],
):
    # The bed in the elements' frame: the horizontal plane at the seat's height, z_world = seat_z, offset by what is
    # left of the plate's offset from it when a grip from the seat started (ENTRY_TIME). A carried plate's elements
    # have no bed: it stands a metre under the pinch and turns with the world's tilt about it, so the sheet's inertia
    # answers P's turn but not P's translation. Rates relative to P leave the turn out, and a pad's rim under the sheet
    # then feeds P's turn back into itself through the clamp, which the 2F-85's free fingers let grow; P's
    # translation, in a sheet whose inertia is mass_scale times its own, would load it that many times its weight as
    # a lift snaps it off the bed. The step that starts the carry keeps the bed's rate in ``rate`` for the clamp to
    # add at the pinch. Any other mode change starts the step on the bed as it is in the new frame.
    w = wp.tid()
    tf = body_q[body + w * bpw] * frame[w]
    q = wp.transform_get_rotation(tf)
    rx = wp.quat_rotate(q, wp.vec3(1.0, 0.0, 0.0))
    ry = wp.quat_rotate(q, wp.vec3(0.0, 1.0, 0.0))
    rz = wp.quat_rotate(q, wp.vec3(0.0, 0.0, 1.0))
    c = wp.max(rz[2], 0.2)
    true_bed = wp.vec3((seat[w, 2] - wp.transform_get_translation(tf)[2]) / c, -rx[2] / c, -ry[2] / c)
    m = mode[w]
    e = event[w]
    for k in range(3):
        if e == EVENT_GRIP:
            entry[w, k] = -true_bed[k]
        elif e != EVENT_NONE and e != EVENT_CARRY:
            entry[w, k] = 0.0
        new = true_bed[k] + entry[w, k]
        entry[w, k] = entry[w, k] * decay
        rate[w, k] = (new - bed[w, k]) / dt
        if m == CARRIED and k == 0:
            px = 0.5 * (patch[w, 0] + patch[w, 1])
            py = 0.5 * (patch[w, 2] + patch[w, 3])
            new = -1.0 - (true_bed[1] + entry[w, 1]) * px - (true_bed[2] + entry[w, 2]) * py
            if e == EVENT_CARRY:
                bed_prev[w, 0] = -1.0 - bed_prev[w, 1] * px - bed_prev[w, 2] * py
        bed[w, k] = new
        if e != EVENT_NONE and e != EVENT_CARRY:
            bed_prev[w, k] = new
    wpar[w, 2] = GRAVITY * rz[2]
    # the elements step while gripped, carried or released, hold their shape otherwise, and are off once faulted
    wpar[w, 3] = 1.0
    if _live(m, beyond[w]):
        wpar[w, 3] = 0.0
    if m == FAULT:
        wpar[w, 3] = 2.0


@wp.kernel
def _guard(
    out: wp.array2d[float],
    push: wp.array2d[float],
    nobs: wp.array[int],
    body_q: wp.array[wp.transform],
    body_qd: wp.array[wp.spatial_vector],
    body: int,
    bpw: int,
    mode: wp.array[int],
    faults: wp.array[int],
):
    # A world whose elements or proxy went non-finite is faulted, once, and puts nothing on anything from then on.
    w = wp.tid()
    b = body + w * bpw
    tf = body_q[b]
    ok = wp.isfinite(wp.transform_get_translation(tf)) and wp.isfinite(wp.transform_get_rotation(tf))
    ok = ok and wp.isfinite(body_qd[b])
    for k in range(FE.N_OUT):
        ok = ok and wp.isfinite(out[w, k])
    for k in range(6):
        ok = ok and wp.isfinite(push[w, k])
    if not ok and mode[w] != FAULT:
        mode[w] = FAULT
        faults[w] = faults[w] + 1
    if mode[w] == FAULT:
        for k in range(FE.N_OUT):
            out[w, k] = 0.0
        out[w, FE.OUT_CONTACT_OBSTACLE] = -1.0
        for k in range(6):
            push[w, k] = 0.0
        nobs[w] = 0


@wp.kernel
def _stage(
    mode: wp.array[int],
    body_q: wp.array[wp.transform],
    body_qd: wp.array[wp.spatial_vector],
    body_com: wp.array[wp.vec3],
    shape_transform: wp.array[wp.transform],
    body: int,
    bpw: int,
    frame: wp.array[wp.transform],
    first: wp.array[int],
    shape: wp.array[int],
    owner: wp.array[int],
    gate: wp.array[int],
    kind: wp.array[int],
    nplanes: wp.array[int],
    kcap: wp.array[float],
    planes: wp.array2d[wp.vec4],
    round_: wp.array[wp.vec2],
    box_c: wp.array[wp.vec3],
    box_h: wp.array[wp.vec3],
    outline: wp.vec4,
    out: wp.array2d[float],
    half_thickness: float,
    margin: float,
    obstacles: wp.array3d[float],
    nobs: wp.array[int],
    obs_shape: wp.array2d[int],
    obs_body: wp.array2d[int],
    crowded: wp.array[int],
    pad: float,
):
    # One thread a world: the shapes that may touch the sheet this step, in the elements' frame, as many as fit. A
    # candidate is culled by its box against the plate's (the outline's, between the lowest and highest node) and by
    # any of its planes the whole plate box lies past, and by its ``gate``: the bed's plane stands in for the bed while
    # the plate is seated, gripped or released, and the fingers touch the sheet through their pads (``pad``) while
    # the elements step or the plate is released.
    w = wp.tid()
    m = mode[w]
    count = int(0)
    over = int(0)
    if m != FAULT:
        tp = body_q[body + w * bpw] * frame[w]
        qp = wp.transform_get_rotation(tp)
        pp = wp.transform_get_translation(tp)
        inv = wp.transform_inverse(tp)
        lo = wp.vec3(outline[0] - margin, outline[2] - margin, out[w, FE.OUT_W_MIN] - half_thickness - margin)
        hi = wp.vec3(outline[1] + margin, outline[3] + margin, out[w, FE.OUT_W_MAX] + half_thickness + margin)
        pc = 0.5 * (lo + hi)
        ph = 0.5 * (hi - lo)
        # P's rate, at its centre of mass, and where that is
        vp = wp.spatial_top(body_qd[body + w * bpw])
        wpp = wp.spatial_bottom(body_qd[body + w * bpw])
        cp = wp.transform_point(tp, body_com[body + w * bpw])
        for c in range(first[w], first[w + 1]):
            if gate[c] == GATE_BED and m != CARRIED and m != DROPPED:
                continue
            # the pads press a gripped or released sheet; a carried one hangs from their clamp, which stands for them
            if gate[c] == GATE_FINGER and m != RELEASED and m != GRIPPED:
                continue
            ob = owner[c]
            ts = shape_transform[shape[c]]
            vb = wp.vec3(0.0)
            wb = wp.vec3(0.0)
            cb = wp.vec3(0.0)
            if ob >= 0:
                ts = body_q[ob] * ts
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
            if count >= FE.MAX_OBSTACLES:
                over = 1
                continue
            # the shape's box, kept within the plate's (a ground's half-space has no bound of its own)
            for a in range(3):
                obstacles[w, count, 2 * a] = wp.max(bc[a] - bh[a], lo[a] - margin)
                obstacles[w, count, 2 * a + 1] = wp.min(bc[a] + bh[a], hi[a] + margin)
            obstacles[w, count, 6] = float(k)
            obstacles[w, count, 7] = float(n)
            obstacles[w, count, 8] = kcap[c]
            obstacles[w, count, FE.OBSTACLE_PAD] = wp.where(gate[c] == GATE_FINGER, pad, 0.0)
            # the shape's rate relative to P at the frame's origin, and its turn, in the frame
            om = wb - wpp
            v0 = vb - wp.cross(wb, cb) - vp + wp.cross(wpp, cp) + wp.cross(om, pp)
            v0 = wp.quat_rotate_inv(qp, v0)
            om = wp.quat_rotate_inv(qp, om)
            for a in range(3):
                obstacles[w, count, 9 + a] = v0[a]
                obstacles[w, count, 12 + a] = om[a]
            if k == 0:
                for q in range(n):
                    pl = planes[c, q]
                    nn = r * wp.vec3(pl[0], pl[1], pl[2])
                    for a in range(3):
                        obstacles[w, count, 16 + 4 * q + a] = nn[a]
                    obstacles[w, count, 19 + 4 * q] = pl[3] + wp.dot(nn, t)
            else:
                ax = r * wp.vec3(0.0, 0.0, 1.0)
                for a in range(3):
                    obstacles[w, count, 16 + a] = t[a]
                    obstacles[w, count, 19 + a] = ax[a]
                obstacles[w, count, 22] = round_[c][0]
                obstacles[w, count, 23] = round_[c][1]
            obs_shape[w, count] = shape[c]
            obs_body[w, count] = -1
            if kcap[c] > 0.0:
                obs_body[w, count] = ob
            count += 1
    nobs[w] = count
    crowded[w] = crowded[w] + over


@wp.kernel
def _react(
    nobs: wp.array[int],
    obs_body: wp.array2d[int],
    react: wp.array3d[float],
    press: wp.array3d[float],
    body_q: wp.array[wp.transform],
    body_com: wp.array[wp.vec3],
    body: int,
    bpw: int,
    frame: wp.array[wp.transform],
    obs_force: wp.array2d[wp.vec3],
    obs_press: wp.array2d[wp.spatial_vector],
    body_f: wp.array[wp.spatial_vector],
):
    # One thread a world and staged shape: what the sheet put on the shape, in world axes, and a moving body takes it
    # at its centre of mass; and what its points pressed on it whole, with its moment about the world's origin.
    w, k = wp.tid()
    if k >= nobs[w]:
        obs_force[w, k] = wp.vec3(0.0)
        obs_press[w, k] = wp.spatial_vector()
        return
    tp = body_q[body + w * bpw] * frame[w]
    q = wp.transform_get_rotation(tp)
    f = wp.quat_rotate(q, wp.vec3(react[w, k, 0], react[w, k, 1], react[w, k, 2]))
    obs_force[w, k] = f
    fp = wp.quat_rotate(q, wp.vec3(press[w, k, 0], press[w, k, 1], press[w, k, 2]))
    mp = wp.quat_rotate(q, wp.vec3(press[w, k, 3], press[w, k, 4], press[w, k, 5]))
    obs_press[w, k] = wp.spatial_vector(fp, mp + wp.cross(wp.transform_get_translation(tp), fp))
    ob = obs_body[w, k]
    if ob < 0:
        return
    t = wp.quat_rotate(q, wp.vec3(react[w, k, 3], react[w, k, 4], react[w, k, 5]))
    com = wp.transform_point(body_q[ob], body_com[ob])
    t = t + wp.cross(wp.transform_get_translation(tp) - com, f)
    wp.atomic_add(body_f, ob, wp.spatial_vector(f, t))


@wp.kernel
def _wrench(
    body_q: wp.array[wp.transform],
    body_qd: wp.array[wp.spatial_vector],
    body_mass: wp.array[float],
    body_inertia: wp.array[wp.mat33],
    body_com: wp.array[wp.vec3],
    body: int,
    bpw: int,
    frame: wp.array[wp.transform],
    mode: wp.array[int],
    beyond: wp.array[int],
    event: wp.array[int],
    seat: wp.array2d[float],
    anchor: wp.array2d[float],
    out: wp.array2d[float],
    push: wp.array2d[float],
    patch: wp.array2d[float],
    stiffness: float,
    grip_stiffness: float,
    grip_stiffness_along: float,
    grip_slip: float,
    damping_ratio: float,
    friction: float,
    arm: float,
    dt: float,
    body_f: wp.array[wp.spatial_vector],
):
    # The elements' force and torque, and the obstacles' share, are about the elements' frame's origin, the seat's
    # spring acts at P's and the pads' give at the pinch; body_f is about the body's centre of mass, which an outline
    # with a lip and a tab puts a few millimetres from the origin.
    w = wp.tid()
    m = mode[w]
    if m == FAULT:
        return
    b = body + w * bpw
    tf = body_q[b]
    p = wp.transform_get_translation(tf)
    q = wp.transform_get_rotation(tf)
    v = wp.spatial_top(body_qd[b])
    om = wp.spatial_bottom(body_qd[b])
    mass = body_mass[b]
    inertia = body_inertia[b]
    inertia_min = wp.min(wp.min(inertia[0, 0], inertia[1, 1]), inertia[2, 2])
    lever = -wp.quat_rotate(q, body_com[b])  # from the centre of mass to the origin
    sheet = tf * frame[w]
    qs = wp.transform_get_rotation(sheet)
    rx = wp.quat_rotate(qs, wp.vec3(1.0, 0.0, 0.0))
    ry = wp.quat_rotate(qs, wp.vec3(0.0, 1.0, 0.0))
    rz = wp.quat_rotate(qs, wp.vec3(0.0, 0.0, 1.0))
    # what the obstacles put on P rigidly, at the frame's origin
    at_frame = wp.quat_rotate(qs, wp.vec3(push[w, 0], push[w, 1], push[w, 2]))
    tq = wp.quat_rotate(qs, wp.vec3(push[w, 3], push[w, 4], push[w, 5]))
    at_origin = wp.vec3(0.0)
    at_com = wp.vec3(0.0)  # a force whose moment about the centre of mass is already in tq
    weight = wp.vec3(0.0)
    omega0 = 0.5 / dt  # softened to half the substep rate, as the vacuum cup's spring is
    if m == SEATED or m == RELEASED:
        k = wp.min(stiffness, mass * omega0 * omega0)
        c = 2.0 * damping_ratio * wp.sqrt(k * mass)
        kt = wp.min(stiffness * arm * arm, inertia_min * omega0 * omega0)
        ct = 2.0 * damping_ratio * wp.sqrt(kt * inertia_min)
        home = _seat_pose(seat, w)
        seat_p = wp.transform_get_translation(home)
        qe = q * wp.quat_inverse(wp.transform_get_rotation(home))
        rv = wp.vec3(qe[0], qe[1], qe[2]) * (2.0 * wp.sign(qe[3]))  # the turn from the seat, small
        at_origin += -k * (p - seat_p) - c * v
        tq += -kt * rv - ct * om
        weight = wp.vec3(0.0, 0.0, mass * GRAVITY)  # the seat holds it all
    elif m == GRIPPED or (m == CARRIED and beyond[w] == 0):
        seat_p = wp.vec3(seat[w, 0], seat[w, 1], seat[w, 2])
        seat_q = wp.quat(seat[w, 3], seat[w, 4], seat[w, 5], seat[w, 6])
        qe = q * wp.quat_inverse(seat_q)
        rv = wp.vec3(qe[0], qe[1], qe[2]) * (2.0 * wp.sign(qe[3]))
        at_frame += rz * out[w, FE.OUT_FZ]
        tq += rx * out[w, FE.OUT_TAU_X] + ry * out[w, FE.OUT_TAU_Y]
        # In the plane, the pads' give, at the patch's centre: a spring across the pinch line and a softer one along
        # it, from where the grip found the pinch, that lets go at the give's slip or at mu times the bed load,
        # whichever is less (none once carried); about the normal, the same give spread over the patch.
        lx = wp.max(patch[w, 1] - patch[w, 0], 0.0)
        ly = wp.max(patch[w, 3] - patch[w, 2], 0.0)
        pin = wp.transform_point(tf, wp.vec3(0.5 * (patch[w, 0] + patch[w, 1]), 0.5 * (patch[w, 2] + patch[w, 3]), 0.0))
        line = wp.quat_rotate(q, wp.vec3(0.0, 1.0, 0.0))  # the pinch line runs along the patch's longer side
        length = ly
        width = lx
        if lx > ly:
            line = wp.quat_rotate(q, wp.vec3(1.0, 0.0, 0.0))
            length = lx
            width = ly
        ua = wp.normalize(wp.vec2(line[0], line[1]))
        uc = wp.vec2(-ua[1], ua[0])
        ka = wp.min(grip_stiffness_along, mass * omega0 * omega0)
        kc = wp.min(grip_stiffness, mass * omega0 * omega0)
        kt = wp.min((kc * length * length + ka * width * width) / 12.0, inertia_min * omega0 * omega0)
        ct = 2.0 * damping_ratio * wp.sqrt(kt * inertia_min)
        if event[w] == EVENT_GRIP or event[w] == EVENT_REGRIP:
            anchor[w, 0] = pin[0] - seat_p[0]
            anchor[w, 1] = pin[1] - seat_p[1]
            anchor[w, 2] = rv[2]
        cap = wp.min(grip_slip, friction * out[w, FE.OUT_BED_LOAD])
        d = wp.vec2(pin[0] - seat_p[0] - anchor[w, 0], pin[1] - seat_p[1] - anchor[w, 1])
        dc = wp.dot(d, uc)
        da = wp.dot(d, ua)
        fs = -kc * dc * uc - ka * da * ua
        mag = wp.length(fs)
        if mag > cap:
            fs = fs * (cap / wp.max(mag, 1.0e-12))
            back = wp.dot(fs, uc) / kc * uc + wp.dot(fs, ua) / ka * ua  # the spring's stretch at the cap, negated
            anchor[w, 0] = pin[0] - seat_p[0] + back[0]
            anchor[w, 1] = pin[1] - seat_p[1] + back[1]
        vp = v + wp.cross(om, pin - (p - lever))
        vv = wp.vec2(vp[0], vp[1])
        fd = fs - 2.0 * damping_ratio * (
            wp.sqrt(kc * mass) * wp.dot(vv, uc) * uc + wp.sqrt(ka * mass) * wp.dot(vv, ua) * ua
        )
        tot = wp.length(fd)
        if tot > cap:
            fd = fd * (cap / wp.max(tot, 1.0e-12))
        at_com = wp.vec3(fd[0], fd[1], 0.0)
        tq += wp.cross(pin - (p - lever), at_com)
        cap_t = 0.25 * cap * length
        ts = -kt * (rv[2] - anchor[w, 2])
        if wp.abs(ts) > cap_t:
            ts = wp.sign(ts) * cap_t
            anchor[w, 2] = rv[2] + ts / wp.max(kt, 1.0e-12)
        tz = ts - ct * om[2]
        if wp.abs(tz) > cap_t:
            tz = wp.sign(tz) * cap_t
        tq += wp.vec3(0.0, 0.0, tz)
        # the elements carry the weight along the sheet's normal; on the bed, the bed holds the part in its plane, and
        # off it P keeps that part
        weight = wp.vec3(0.0, 0.0, mass * GRAVITY)
        if m == CARRIED:
            weight = rz * (mass * GRAVITY * rz[2])
    # P's weight, where cancelled, acts at the centre of mass; the rest at the origins
    f = weight + at_origin + at_frame + at_com
    tq += wp.cross(lever, at_origin) + wp.cross(lever + wp.transform_get_translation(sheet) - p, at_frame)
    body_f[b] = body_f[b] + wp.spatial_vector(f, tq)


@wp.kernel
def _draw_sheet(
    body_q: wp.array[wp.transform],
    frame: wp.array[wp.transform],
    w: wp.array3d[float],
    node_ji: wp.array[wp.vec2i],
    node_xy: wp.array[wp.vec2],
    body: int,
    bodies_per_world: int,
    first: int,
    per_world: int,
    particle_q: wp.array[wp.vec3],
):
    # each world's sheet node, from the elements' frame into the world: what MagneticPlateRef.sheet() gives, for the
    # renderers' mesh to read off the particle state
    world, k = wp.tid()
    ji = node_ji[k]
    xy = node_xy[k]
    pose = wp.transform_multiply(body_q[body + world * bodies_per_world], frame[world])
    particle_q[first + world * per_world + k] = wp.transform_point(pose, wp.vec3(xy[0], xy[1], w[world, ji[0], ji[1]]))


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
        if support.all() and 4 <= len(unique) <= FE.MAX_PLANES:
            return 0, (0.0, 0.0), [(*n[k], d[k]) for k in unique], centre, half
        return 0, (0.0, 0.0), _box_planes(centre, half), centre, half
    return None


# =============================================================================
# The entity
# =============================================================================


class MagneticPlateRef(Ref):
    """What ``scene.add(rss.magnetic_plate(...))`` hands back."""

    __slots__ = ()

    def readings(self) -> dict[str, np.ndarray]:
        """Per world: ``mode`` (0 seated, 1 gripped, 2 dropped, 3 faulted, 4 carried, 5 released), the force and torques
        the elements put on the proxy body, the attached area [m^2], the magnet's pull [N], the bed's load on the
        attached nodes [N], ``lift`` (the highest any node stands over the bed [m], 0 while the elements idle),
        ``give`` (how far the pinch line stands off the fingers along the normal [m]), ``grip`` (the pinch's normal force
        [N], on the sheet while released), ``slips`` (times the plate began to slip in the pads),
        ``beyond_model`` (1 once the plate sloped past ``slope_limit``), ``faults`` (times it went non-finite),
        ``contact`` (the force the sheet put on the shapes it touched, the sizes summed [N]), ``contact_at`` (where it
        pressed, force-weighted, ``x, y`` on the sheet's grid [m]), ``contact_shape`` (the model's shape that took the
        most, -1 for none) and ``crowded`` (steps on which more shapes stood near the plate than it stages)."""
        return self.entity.readings()

    def contacts(self) -> dict[str, np.ndarray]:
        """Per world and staged shape, the shape, the force the sheet put on it and what its points pressed on it whole
        (what a sensor on a light moving body reads, which takes only part of it) with that push's moment about the
        world's origin [N, N m], in world axes."""
        return self.entity.contacts()

    def sheet(self) -> np.ndarray:
        """Per world, where the sheet's nodes stand in the world, ``(worlds, nodes, 3)`` [m]."""
        return self.entity.sheet()


@register_entity("magnetic_plate")
class EntityMagneticPlate(EntityRigid):
    """The proxy body, its weld rows to the fingers and the finite elements behind it, one set per world."""

    spec: MagneticPlateSpec
    world_aware = True
    ref = MagneticPlateRef

    def _add_primitive(self, builder, pose) -> None:
        """The proxy body: one box for each rectangle of the plate's outline, as thick as the steel and its coating.

        The base entity draws the spec's one shape. The boxes share a density, so the body's inertia is the
        outline's, scaled to the sheet's mass.
        """
        plate = self.spec.plate
        body = builder.add_body(
            xform=wp.transform(tuple(float(v) for v in pose[:3]), wp.quat(*[float(v) for v in pose[3:7]])),
            label=self.spec.name,
        )
        joint = builder.joint_count - 1
        self.coord_start = int(builder.joint_q_start[joint])
        self.dof_start = int(builder.joint_qd_start[joint])
        self.body = body
        cfg = self._contact_cfg(builder)
        cfg.is_visible = False  # the sheet's mesh is what is seen (see _add_sheet)
        for x0, x1, y0, y1 in plate.rectangles:
            builder.add_shape_box(
                body=body,
                xform=wp.transform((0.5 * (x0 + x1), 0.5 * (y0 + y1), 0.0), wp.quat_identity()),
                hx=0.5 * (x1 - x0),
                hy=0.5 * (y1 - y0),
                hz=0.5 * plate.contact_thickness,
                label=self.spec.name,
                cfg=cfg,
            )
        set_body_mass(builder, body, float(self.spec.mass))
        self._add_sheet(builder, pose)

    def _add_sheet(self, builder, pose) -> None:
        """One inert, massless particle per sheet node, for the renderers' mesh to stand on, flat at the seat for now.

        Flags 0: no solver or collision pass reads a particle that is not active, so nothing acts on them; the
        :func:`_draw_sheet` stage writes them from the elements after every control step. They are not in
        :meth:`owned_particles`: the plate stays a rigid body to the composer.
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
        """One switched-off weld row from each finger (body 1) to the plate (body 2); the boxes press the fingers only."""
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
        # The pinch's friction is the weld's (see the module's notes): a finger's contact with the boxes takes their
        # condim, 1, as they outrank every finger shape.
        priority = builder.custom_attributes["mujoco:geom_priority"]
        condim = builder.custom_attributes["mujoco:condim"]
        ranks = priority.values or {}
        top = max((int(ranks.get(s, priority.default)) for mine in shapes for s in mine), default=priority.default)
        boxes = [s for s in range(builder.shape_count) if int(builder.shape_body[s]) == self.body]
        priority.values = {**ranks, **dict.fromkeys(boxes, top + 1)}
        condim.values = {**(condim.values or {}), **dict.fromkeys(boxes, 1)}

    def contribute_hooks(self, hooks) -> None:
        model = self.stepping_model or self.model
        worlds = self.worlds
        self._nw = worlds.num_worlds if worlds is not None else 1
        self._bpw = worlds.bodies_per_world if worlds is not None else 0
        self._strides = (worlds.coords_per_world, worlds.dofs_per_world) if worlds is not None else (0, 0)
        """A world's coordinates and degrees of freedom, as many as each world's copy of ``P``'s joint is past the last."""
        self._device = model.device
        self._model = model
        spec = self.spec
        self.fe = FE.PlateFE(
            spec.plate, spec.magnet, nworld=self._nw, device=self._device, pinch_stiffness=spec.pinch_stiffness
        )
        dev, nw = self._device, self._nw
        zi = lambda *shape: wp.zeros(shape, dtype=int, device=dev)  # noqa: E731
        zf = lambda *shape: wp.zeros(shape, dtype=float, device=dev)  # noqa: E731
        self.mode = zi(nw)
        self._runs, self._event, self._tilt = zi(nw, 4), zi(nw), zf(nw, 5)
        self._counts, self._box, self._patch = zi(nw, 2), zf(nw, 4), zf(nw, 4)
        self._face_n, self._finger_n = zf(nw, 2), zf(nw, MAX_FINGERS)
        self._seat, self._anchor, self._entry = zf(nw, 7), zf(nw, 3), zf(nw, 3)
        self._faults, self._beyond, self._slips, self._slipping = zi(nw), zi(nw), zi(nw), zi(nw)
        self._weld_on = wp.full(nw, -1, dtype=int, device=dev)
        self._weld_face, self._grip = zi(nw), zf(nw)
        self._rate, self._crowded = zf(nw, 3), zi(nw)
        self._frame = wp.array([wp.transform_identity()] * nw, dtype=wp.transform, device=dev)
        """Per world, the elements' frame in P's: P's own, tilted about the pinch to follow the sheet."""
        self._obs_shape = wp.full((nw, FE.MAX_OBSTACLES), -1, dtype=int, device=dev)
        self.obstacle_shape = self._obs_shape
        """Per world and staged shape, the model's shape index; the first ``fe.nobs`` of each world are staged."""
        self._obs_body = wp.full((nw, FE.MAX_OBSTACLES), -1, dtype=int, device=dev)
        self.obstacle_body = self._obs_body
        """Per world and staged shape, the moving body it is on (-1 for a fixed one)."""
        self._obs_force = wp.zeros((nw, FE.MAX_OBSTACLES), dtype=wp.vec3, device=dev)
        self.obstacle_press = wp.zeros((nw, FE.MAX_OBSTACLES), dtype=wp.spatial_vector, device=dev)
        """Per world and staged shape (``fe.nobs`` of them), what the sheet's points pressed on it, whole: the force
        and its moment about the world's origin, in world axes [N, N m]. ``obstacle_body`` says whose it is."""
        self.weld = zf(nw, 9)
        """Per world, the weld's force and torque on the plate body about its anchor, and the anchor, in world axes
        [N, N m, m]. What the finger feels is the opposite, at the same point."""
        self._set_obstacles()
        # Until a reset writes it again, the seat is where the spec stood the plate.
        declared = np.asarray(self._body_frame(self._placed(self._declared)), np.float32)[:7]
        self._seat.assign(np.tile(declared, (nw, 1)))
        self._is_p: wp.array | None = None
        self._nodes: tuple[wp.array, wp.array] | None = None
        hooks.add("rigid_force", self._force_stage, name=f"magnetic-plate:{self.name}")
        hooks.add("after", self._draw, name=f"magnetic-plate-sheet:{self.name}")

    # ------------------------------------------------------------------ the substep
    def _force_stage(self, state, dt) -> None:
        spec, fe, dev, nw, model = self.spec, self.fe, self._device, self._nw, self._model
        grid = fe.grid
        ci, cj = grid.origin
        wp.launch(
            _on_event, dim=(nw, grid.ny, grid.nx), device=dev,
            inputs=[
                self._event, self._patch, self._tilt, fe.code, fe.w, fe.v, fe.hold, fe.bed, fe.bed_prev, fe.pin,
                spec.plate.side, fe.h, grid.ox, grid.oy, float(ci), float(cj),
            ],
        )  # fmt: skip
        wp.launch(
            _rebase, dim=(nw, grid.ny, grid.nx), device=dev,
            inputs=[
                self.mode, self._event, self._beyond, self._patch, fe.out, fe.code, self._frame, fe.w, fe.bed,
                fe.bed_prev, fe.pin, spec.plate.side, fe.h, grid.ox, grid.oy, float(ci), float(cj),
            ],
        )  # fmt: skip
        wp.launch(
            _pose, dim=nw, device=dev,
            inputs=[
                state.body_q, self.body, self._bpw, self._frame, self._seat, self.mode, self._event, self._beyond,
                fe.bed, fe.bed_prev, self._entry, self._rate, float(np.exp(-dt / ENTRY_TIME)), float(dt), fe.wpar,
                self._patch,
            ],
        )  # fmt: skip
        wp.launch(
            _clamp, dim=(nw, grid.ny, grid.nx), device=dev,
            inputs=[
                self._event, self._patch, self._rate, fe.hold, fe.v, spec.plate.side, fe.h, grid.ox, grid.oy,
                float(ci), float(cj),
            ],
        )  # fmt: skip
        ob = self._obstacles
        wp.launch(
            _stage, dim=nw, device=dev,
            inputs=[
                self.mode, state.body_q, state.body_qd, model.body_com, model.shape_transform, self.body, self._bpw,
                self._frame, ob["first"], ob["shape"], ob["owner"], ob["gate"], ob["kind"], ob["nplanes"], ob["kcap"],
                ob["planes"], ob["round"], ob["box_c"], ob["box_h"], ob["outline"], fe.out,
                0.5 * spec.plate.contact_thickness, STAGE_MARGIN, fe.obstacles, fe.nobs, self._obs_shape,
                self._obs_body, self._crowded, spec.pad_stiffness,
            ],
        )  # fmt: skip
        fe.step()
        wp.launch(
            _guard, dim=nw, device=dev,
            inputs=[fe.out, fe.push, fe.nobs, state.body_q, state.body_qd, self.body, self._bpw, self.mode, self._faults],
        )  # fmt: skip
        wp.launch(
            _react, dim=(nw, FE.MAX_OBSTACLES), device=dev,
            inputs=[
                fe.nobs, self._obs_body, fe.react, fe.press, state.body_q, model.body_com, self.body, self._bpw,
                self._frame, self._obs_force, self.obstacle_press, state.body_f,
            ],
        )  # fmt: skip
        self._sync_solver()
        wp.launch(
            _wrench, dim=nw, device=dev,
            inputs=[
                state.body_q, state.body_qd, model.body_mass, model.body_inertia, model.body_com, self.body,
                self._bpw, self._frame, self.mode, self._beyond, self._event, self._seat, self._anchor, fe.out, fe.push,
                self._patch, spec.seat_stiffness, spec.grip_stiffness, spec.grip_stiffness_along, spec.grip_slip,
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
        spec, fe = self.spec, self.fe
        grid = fe.grid
        ci, cj = grid.origin
        cpw, dpw = self._strides
        wp.launch(
            _modes, dim=nw, device=dev,
            inputs=[
                self._counts, self._box, self._face_n, self._finger_n, fe.out, fe.wpar, self.mode, self._runs,
                self._event, self._patch, self._tilt, self._weld_on, self._weld_face, self._grip, self._beyond,
                state.body_q, state.body_qd, state.joint_q, state.joint_qd, self.body, self._bpw, self.coord_start, cpw,
                self.dof_start, dpw, self._seat, self._frame, self._fingers, self._rows, model.eq_data,
                len(self._weld_rows), fe.nobs, self._obs_body, fe.obstacles, fe.press, fe.w, fe.code, grid.nx, grid.ny,
                fe.h, float(ci), float(cj), self._obstacles["outline"], spec.plate.contact_thickness,
                spec.grip_threshold, spec.slope_limit,
                spec.entry_steps, spec.release_steps, spec.carry_steps, spec.reseat_fraction * spec.plate.area,
            ],
        )  # fmt: skip
        wp.launch(
            _slip, dim=nw, device=dev,
            inputs=[
                self.mode, self._event, self._weld_on, self.weld, self._grip, self._patch, self._mu, state.body_q,
                self.body, self._bpw, self._fingers, self._rows, model.eq_data, self._slipping, self._slips,
            ],
        )  # fmt: skip
        self._sync_solver()

    def _draw(self, state, dt=0.0) -> None:
        """Write every world's sheet nodes into the particles the renderers draw it by."""
        del dt
        grid = plate_grid(self.spec.plate)
        if self._nodes is None:
            X, Y = grid.node_coordinates()
            j, i = np.nonzero(grid.exists)
            dev = self._device
            self._nodes = (
                wp.array(np.stack([j, i], 1), dtype=wp.vec2i, device=dev),
                wp.array(np.stack([X[grid.exists], Y[grid.exists]], 1), dtype=wp.vec2, device=dev),
            )
        ji, xy = self._nodes
        per_world = self.worlds.particles_per_world if self.worlds is not None else 0
        wp.launch(
            _draw_sheet, dim=(self._nw, ji.shape[0]), device=self._device,
            inputs=[state.body_q, self._frame, self.fe.w, ji, xy, self.body, self._bpw, self._sheet_range[0], per_world,
                    state.particle_q],
        )  # fmt: skip

    def _sync_solver(self) -> None:
        """MuJoCo's side of each world's mode: which weld row is on, and whether ``P``'s boxes touch anything."""
        if self._weld_rows:
            wp.launch(
                _weld_sync, dim=(self._nw, len(self._weld_rows)), device=self._device,
                inputs=[self.mode, self._weld_on, self._rows, self.solver.mjw_data.eq_active],
            )  # fmt: skip
        wp.launch(
            _reach, dim=(self._nw, self._p_geoms.shape[0]), device=self._device,
            inputs=[self.mode, self._p_geoms, self._p_margin, self.solver.mjw_model.geom_margin],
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
        fingers = getattr(self, "_finger_bodies", [])
        self._touch_fingers_only(solver, shape_of, body_of, mine, set(fingers))
        self._is_p = wp.array([1 if int(s) in mine else 0 for s in shape_of], dtype=int, device=dev)
        geoms = [g for g, s in enumerate(shape_of) if int(s) in mine]
        margin = solver.mjw_model.geom_margin
        if margin.shape[0] != self._nw:
            raise RuntimeError(f"a released plate's boxes need geom_margin per world, got {tuple(margin.shape)}")
        self._p_geoms = wp.array(geoms, dtype=int, device=dev)
        self._p_margin = wp.array(margin.numpy()[:, geoms], dtype=float, device=dev)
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

    def _touch_fingers_only(
        self, solver, shape_of: np.ndarray, body_of: np.ndarray, mine: set[int], fingers: set[int]
    ) -> None:
        """Exclude in MuJoCo's own pair table every pair of the plate's geoms with a geom not on a finger.

        The sheet touches the rest in its own shape (see :meth:`_set_obstacles`); in MuJoCo the proxy's boxes are
        only what the fingers pinch. Newton's filters cannot say this: a shape on the world body (a static bed, the
        ground) has no body to exclude, and a scene past Newton's exact mask compile gets masks that may let a pair
        collide.
        """
        geoms = np.arange(len(shape_of))
        is_mine = np.isin(shape_of, list(mine))
        on_finger = np.array([s >= 0 and int(body_of[s]) in fingers for s in shape_of], dtype=bool)
        a, b = np.meshgrid(geoms[is_mine], geoms[~is_mine & ~on_finger], indexing="ij")
        pairs = {tuple(p) for p in np.sort(np.stack([a.ravel(), b.ravel()], axis=1), axis=1).tolist()}
        mjm = solver.mjw_model
        for table, ids in ((mjm.nxn_geom_pair, mjm.nxn_pairid), (mjm.nxn_geom_pair_filtered, mjm.nxn_pairid_filtered)):
            rows = [k for k, p in enumerate(table.numpy().tolist()) if tuple(p) in pairs]
            if rows:
                pid = ids.numpy()
                pid[rows, 0] = -2  # MuJoCo Warp's excluded contact; a collision sensor's column is left alone
                ids.assign(pid)

    def _set_obstacles(self) -> None:
        """The shapes the sheet may touch in each world, each one's geometry in its own frame, for :func:`_stage`.

        A colliding shape off the plate is a candidate, unless it is a moving body's built before the plate other than
        a finger's (the rest of the arm: those it never touched). A fixed one built before it that touches the plate
        where it was built (the bed, the posts at its edge) is what the elements' bed plane stands for, and is gated
        to the modes off the bed; a finger's is gated to the released plate. A moving body's contact is capped at
        :data:`OBSTACLE_MASS_SHARE` of its mass over the physics step squared.
        """
        import newton

        model, nw, bpw, dev = self._model, self._nw, self._bpw, self._device
        body_of = model.shape_body.numpy()
        world_of = model.shape_world.numpy()
        flags = model.shape_flags.numpy()
        types = model.shape_type.numpy()
        scale = model.shape_scale.numpy()
        mass = model.body_mass.numpy()
        fixed = _fixed_bodies(model)
        body_q = model.body_q.numpy()
        shape_tf = model.shape_transform.numpy()
        rects = self.spec.plate.rectangles
        # The bed is what the seated plate stands on or against: a fixed shape built before it (static scenery builds
        # first, wherever it was added) that reaches within BED_REACH of its outline and no higher than BED_REACH
        # over its top, down to anything under it.
        top = 0.5 * self.spec.plate.contact_thickness + BED_REACH
        under = (
            np.array([min(r[0] for r in rects) - BED_REACH, min(r[2] for r in rects) - BED_REACH, -1.0e3]),
            np.array([max(r[1] for r in rects) + BED_REACH, max(r[3] for r in rects) + BED_REACH, top]),
        )
        collide = (flags & int(newton.ShapeFlags.COLLIDE_SHAPES)) != 0
        plates = {self.body + w * bpw for w in range(nw)}
        fingers = {b + w * bpw for b in getattr(self, "_finger_bodies", []) for w in range(nw)}
        rows, first, skipped = [], [0], set()
        dt2 = self.fe.physics_dt**2
        for w in range(nw):
            mine = np.flatnonzero(body_of == self.body + w * bpw)
            cands = [
                s
                for s in np.flatnonzero(collide & ((world_of == w) | (world_of == -1)))
                if int(body_of[s]) not in plates
            ]
            pairs = np.sort(np.array([[int(mine[0]), int(s)] for s in cands], np.int64).reshape(-1, 2), axis=1)
            filtered = model.shape_collision_filter_mask(pairs) if cands else np.zeros(0, bool)
            for s, before in zip(cands, filtered, strict=True):
                b = int(body_of[s])
                still = b < 0 or bool(fixed[b])
                finger = b in fingers
                if before and not still and not finger:
                    continue
                geometry = _shape_geometry(int(types[s]), scale[s], model.shape_source[s])
                if geometry is None:
                    skipped.add(int(types[s]))
                    continue
                kcap = 0.0 if still else OBSTACLE_MASS_SHARE * max(float(mass[b]), MIN_OBSTACLE_MASS) / dt2
                gate = GATE_FINGER if finger else GATE_ALWAYS
                if before and not finger:
                    pose = _compose(body_q[b], shape_tf[s]) if b >= 0 else shape_tf[s]
                    if _touches(_relative(body_q[self.body + w * bpw], pose), geometry, under):
                        gate = GATE_BED
                rows.append((int(s), b, int(gate), kcap, *geometry))
            first.append(len(rows))
        if skipped:
            print(f"[rss] magnetic plate {self.name}: the sheet does not touch shapes of type {sorted(skipped)}")
        planes = np.zeros((max(len(rows), 1), FE.MAX_PLANES, 4), np.float32)
        for r, row in enumerate(rows):
            planes[r, : len(row[6])] = row[6]
        col = lambda k, dtype=np.float32: np.array([row[k] for row in rows] or [0], dtype)  # noqa: E731
        vec = lambda k, n: np.array([row[k] for row in rows] or [np.zeros(n)], np.float32)  # noqa: E731
        rects = self.spec.plate.rectangles
        self._obstacles = {
            "first": wp.array(np.array(first, np.int32), dtype=int, device=dev),
            "shape": wp.array(col(0, np.int32), dtype=int, device=dev),
            "owner": wp.array(col(1, np.int32), dtype=int, device=dev),
            "gate": wp.array(col(2, np.int32), dtype=int, device=dev),
            "kcap": wp.array(col(3), dtype=float, device=dev),
            "kind": wp.array(col(4, np.int32), dtype=int, device=dev),
            "nplanes": wp.array(np.array([len(row[6]) for row in rows] or [0], np.int32), dtype=int, device=dev),
            "round": wp.array(vec(5, 2), dtype=wp.vec2, device=dev),
            "planes": wp.array(planes, dtype=wp.vec4, device=dev),
            "box_c": wp.array(vec(7, 3), dtype=wp.vec3, device=dev),
            "box_h": wp.array(vec(8, 3), dtype=wp.vec3, device=dev),
            "outline": wp.vec4(
                min(r[0] for r in rects), max(r[1] for r in rects), min(r[2] for r in rects), max(r[3] for r in rects)
            ),
        }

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
        for arr, value in (
            (self.mode, 0), (self._runs, 0), (self._event, 0), (self._weld_on, -1), (self._beyond, 0),
            (self._frame, (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0)),
        ):  # fmt: skip
            host = arr.numpy()
            host[world] = value
            arr.assign(host)
        self._sync_solver()

    def contacts(self) -> dict[str, np.ndarray]:
        """Per world and staged shape, what the sheet put on it in the last physics step: ``shape`` (the model's shape
        index, -1 past the staged ones), ``force`` (what its body took) [N], and ``pressed`` and ``pressed_moment``
        (what the sheet's points pressed on it, whole, and that push's moment about the world's origin) [N, N m], in
        world axes. A fixed shape takes all of the push; a moving body as much as its mass takes in a physics step
        (:data:`OBSTACLE_MASS_SHARE`)."""
        nobs = self.fe.nobs.numpy()
        shape = self._obs_shape.numpy().copy()
        shape[np.arange(FE.MAX_OBSTACLES)[None, :] >= nobs[:, None]] = -1
        press = self.obstacle_press.numpy()
        return {
            "shape": shape,
            "force": self._obs_force.numpy().copy(),
            "pressed": press[..., :3].copy(),
            "pressed_moment": press[..., 3:].copy(),
        }

    def sheet(self) -> np.ndarray:
        """Per world, where the sheet's nodes stand in the world, ``(worlds, nodes, 3)`` [m], in the order of the grid's
        nodes (:attr:`~robosimstudio_materials.magnetic_plate.grid.PlateGrid.exists`, row by row)."""
        grid = self.fe.grid
        X, Y = grid.node_coordinates()
        w = self.fe.w.numpy()[:, grid.exists]
        local = np.stack([np.broadcast_to(X[grid.exists], w.shape), np.broadcast_to(Y[grid.exists], w.shape), w], -1)
        bq = self.pipeline.state_0.body_q.numpy()
        frame = self._frame.numpy()
        nodes = np.empty_like(local)
        for world in range(self._nw):
            r, t = _compose(bq[self.body + world * self._bpw], frame[world])
            nodes[world] = local[world] @ r.T + t
        return nodes

    def readings(self) -> dict[str, np.ndarray]:
        out = self.fe.out.numpy()
        best = out[:, FE.OUT_CONTACT_OBSTACLE].astype(int)
        staged = self._obs_shape.numpy()
        return {
            "mode": self.mode.numpy().copy(),
            "force": out[:, FE.OUT_FZ].copy(),
            "torque_x": out[:, FE.OUT_TAU_X].copy(),
            "torque_y": out[:, FE.OUT_TAU_Y].copy(),
            "attached_area": out[:, FE.OUT_ATTACHED].copy(),
            "pull": out[:, FE.OUT_PULL].copy(),
            "bed_load": out[:, FE.OUT_BED_LOAD].copy(),
            "lift": out[:, FE.OUT_LIFT].copy(),
            "slope": out[:, FE.OUT_SLOPE].copy(),
            "give": out[:, FE.OUT_GIVE].copy(),
            "grip": self._grip.numpy().copy(),
            "slips": self._slips.numpy().copy(),
            "beyond_model": self._beyond.numpy().copy(),
            "faults": self._faults.numpy().copy(),
            "contact": out[:, FE.OUT_CONTACT].copy(),
            "contact_at": out[:, FE.OUT_CONTACT_AT : FE.OUT_CONTACT_AT + 2].copy(),
            "contact_shape": np.where(best >= 0, staged[np.arange(self._nw), np.maximum(best, 0)], -1),
            "crowded": self._crowded.numpy().copy(),
        }
