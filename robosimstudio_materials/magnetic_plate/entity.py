# SPDX-License-Identifier: Apache-2.0
"""``rss.magnetic_plate``: a flexible magnetic build plate on its bed, gripped by whatever the scene brings.

The plate is a **proxy body** ``P``: a free box the size of the plate that collides with everything built
after it (grippers, arms) and with nothing built before it (the bed). ``P`` is the plate's rigid frame; the
bending lives in :mod:`~robosimstudio_materials.magnetic_plate.fe`, in ``P``'s frame, and reaches the rest of
the scene only through ``P``'s contacts and the wrench the finite elements put on it.

Each world is in one of four modes (:mod:`~robosimstudio_materials.magnetic_plate.modes`):

* ``SEATED``: a six-degree-of-freedom spring holds ``P`` where it was built, the finite elements idle.
* ``GRIPPED``: pads touch ``P`` from both faces. The contact patch (found from the contacts, in ``P``'s
  frame) holds the nodes it covers, the bed becomes a plane in ``P``'s frame, and the finite elements'
  normal force and torque go onto ``P``. ``P``'s own weight is cancelled (the elements carry the plate's).
  In the plane, the attached nodes hold ``P`` by a stick spring that lets go at mu times their load on the
  bed. Carrying is this mode with nothing attached.
* ``DROPPED``: the pinch was lost with nothing attached. ``P`` falls; terminal until a reset.
* ``FAULT``: the world's elements or ``P`` went non-finite. Nothing more goes onto ``P`` and the elements idle, so the
  other worlds step on; terminal until that world is reset. ``readings()["faults"]`` counts the times per world.

The contacts are read after every substep's solve, on the device, so a captured graph runs the whole thing.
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
from robosimstudio_materials.magnetic_plate.modes import DROPPED, FAULT, GRIPPED, SEATED, next_mode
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
        **kwargs: Any other :class:`MagneticPlateSpec` field;
            ``friction`` is the pads' contact friction; ``mass`` [kg] replaces the sheet's own. The solver's contact
            stiffness at a pinch is that of the lighter body over the step squared, so a 0.26 kg sheet gripped by a
            4 kg finger lets the grip rotate about its edge; ten times the mass holds it.
    """
    plate = plate or PlateSpec()
    magnet = magnet or MagnetSpec()
    half = (0.5 * plate.side, 0.5 * plate.side, 0.5 * plate.thickness)
    mass = kwargs.pop("mass", plate.side**2 * plate.thickness * plate.density)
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


@wp.kernel
def _scan_begin(counts: wp.array2d[int], box: wp.array2d[float]):
    w = wp.tid()
    counts[w, 0] = 0
    counts[w, 1] = 0
    box[w, 0] = 1.0e9
    box[w, 1] = -1.0e9
    box[w, 2] = 1.0e9
    box[w, 3] = -1.0e9


@wp.kernel
def _scan(
    nacon: wp.array[int],
    geom: wp.array[wp.vec2i],
    worldid: wp.array[int],
    pos: wp.array[wp.vec3],
    frame: wp.array[wp.mat33],
    force: wp.array[wp.spatial_vector],
    is_p: wp.array[int],
    body_q: wp.array[wp.transform],
    body: int,
    bpw: int,
    counts: wp.array2d[int],
    box: wp.array2d[float],
):
    # One thread a contact. MuJoCo's normal points from the pair's first geom to its second.
    i = wp.tid()
    if i >= nacon[0]:
        return
    g = geom[i]
    a = is_p[g[0]]
    b = is_p[g[1]]
    sv = force[i]
    if a == b or wp.length(wp.vec3(sv[0], sv[1], sv[2])) < TOUCH_FORCE:
        return
    w = worldid[i]
    tf = body_q[body + w * bpw]
    q = wp.transform_get_rotation(tf)
    n = frame[i][0]
    if a == 0:
        n = -n  # now it points out of P
    if wp.dot(n, wp.quat_rotate(q, wp.vec3(0.0, 0.0, 1.0))) > 0.0:
        wp.atomic_add(counts, w, 0, 1)
    else:
        wp.atomic_add(counts, w, 1, 1)
    local = wp.quat_rotate_inv(q, pos[i] - wp.transform_get_translation(tf))
    wp.atomic_min(box, w, 0, local[0])
    wp.atomic_max(box, w, 1, local[0])
    wp.atomic_min(box, w, 2, local[1])
    wp.atomic_max(box, w, 3, local[1])


@wp.kernel
def _modes(
    counts: wp.array2d[int],
    box: wp.array2d[float],
    out: wp.array2d[float],
    mode: wp.array[int],
    runs: wp.array2d[int],
    fresh: wp.array[int],
    patch: wp.array2d[float],
    entry_steps: int,
    release_steps: int,
    min_attached: float,
):
    w = wp.tid()
    pinched = int(0)
    if counts[w, 0] > 0 and counts[w, 1] > 0:
        pinched = 1
    old = mode[w]
    new, pinch_run, free_run = next_mode(
        old, runs[w, 0], runs[w, 1], pinched, out[w, FE.OUT_ATTACHED], entry_steps, release_steps, min_attached
    )
    runs[w, 0] = pinch_run
    runs[w, 1] = free_run
    mode[w] = new
    fresh[w] = 0
    if old == SEATED and new == GRIPPED:
        fresh[w] = 1
        for k in range(4):
            patch[w, k] = box[w, k]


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
    wpar: wp.array2d[float],
):
    # The bed in P's frame: the horizontal plane at the seat's height, z_world = seat_z.
    w = wp.tid()
    tf = body_q[body + w * bpw]
    q = wp.transform_get_rotation(tf)
    rx = wp.quat_rotate(q, wp.vec3(1.0, 0.0, 0.0))
    ry = wp.quat_rotate(q, wp.vec3(0.0, 1.0, 0.0))
    rz = wp.quat_rotate(q, wp.vec3(0.0, 0.0, 1.0))
    c = wp.max(rz[2], 0.2)
    bed[w, 0] = (seat[w, 2] - wp.transform_get_translation(tf)[2]) / c
    bed[w, 1] = -rx[2] / c
    bed[w, 2] = -ry[2] / c
    if fresh[w] == 1:
        for k in range(3):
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
    if mode[w] == FAULT:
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
    f = wp.vec3(0.0, 0.0, mass * GRAVITY)  # P's own weight, cancelled: the elements carry the plate's
    tq = wp.vec3(0.0)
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
        """Per-world ``mode`` (0 seated, 1 gripped, 2 dropped, 3 faulted), the force and torques the elements put on
        the proxy body, the attached area [m^2], the magnet's pull [N], the bed's load on the attached nodes [N] and
        ``faults``, the times the world went non-finite since it was built."""
        return self.entity.readings()


@register_entity("magnetic_plate")
class EntityMagneticPlate(EntityRigid):
    """The proxy body and the finite elements behind it, one set per world."""

    spec: MagneticPlateSpec
    world_aware = True
    ref = MagneticPlateRef

    def build(self, builder, episode) -> None:
        before = builder.shape_count
        super().build(builder, episode)
        # Everything built before the plate (the place, the scenery) is the bed and its surroundings: the
        # plate's own shape does not touch it, and the elements' bed plane stands in for it.
        for mine in range(before, builder.shape_count):
            for other in range(before):
                builder.add_shape_collision_filter_pair(other, mine)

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
        self._runs, self._fresh = zi(nw, 2), zi(nw)
        self._counts, self._box, self._patch = zi(nw, 2), zf(nw, 4), zf(nw, 4)
        self._seat, self._anchor = zf(nw, 7), zf(nw, 3)
        self._faults = zi(nw)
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
            inputs=[state.body_q, self.body, self._bpw, self._seat, self.mode, self._fresh, fe.bed, fe.bed_prev, fe.wpar],
        )  # fmt: skip
        fe.step()
        wp.launch(
            _guard, dim=nw, device=dev,
            inputs=[fe.out, state.body_q, state.body_qd, self.body, self._bpw, self.mode, self._faults],
        )  # fmt: skip
        wp.launch(
            _wrench, dim=nw, device=dev,
            inputs=[
                state.body_q, state.body_qd, self._model.body_mass, self.body, self._bpw, spec.plate.side, self.mode,
                self._fresh, self._seat, self._anchor, fe.out, spec.seat_stiffness, spec.seat_damping_ratio,
                spec.plate.friction, spec.friction_arm, float(dt), state.body_f,
            ],
        )  # fmt: skip

    def _contact_stage(self, state, dt) -> None:
        del dt
        data, dev = self.solver.mjw_data, self._device
        wp.launch(_scan_begin, dim=self._nw, inputs=[self._counts, self._box], device=dev)
        with wp.ScopedDevice(dev):
            self._mjw.contact_force(self.solver.mjw_model, data, self._ids, True, self._cforce)
        wp.launch(
            _scan, dim=int(data.contact.geom.shape[0]), device=dev,
            inputs=[
                data.nacon, data.contact.geom, data.contact.worldid, data.contact.pos, data.contact.frame,
                self._cforce, self._is_p, state.body_q, self.body, self._bpw, self._counts, self._box,
            ],
        )  # fmt: skip
        spec = self.spec
        wp.launch(
            _modes, dim=self._nw, device=dev,
            inputs=[
                self._counts, self._box, self.fe.out, self.mode, self._runs, self._fresh, self._patch,
                spec.entry_steps, spec.release_steps, spec.reseat_fraction * spec.plate.side**2,
            ],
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
        cap = int(solver.mjw_data.contact.geom.shape[0])
        self._ids = wp.array(np.arange(cap, dtype=np.int32), dtype=int, device=self._device)
        self._cforce = wp.zeros(cap, dtype=wp.spatial_vector, device=self._device)
        shape_of = solver.mjc_geom_to_newton_shape.numpy()[0]
        mine = {int(s) for s in self._model_shapes()}
        self._is_p = wp.array([1 if int(s) in mine else 0 for s in shape_of], dtype=int, device=self._device)
        pipeline.schedule.add(
            Stage(name=f"magnetic-plate-contacts:{self.name}", fn=self._contact_stage, phase="post_solve")
        )
        pipeline.invalidate_graph()
        self.pipeline = pipeline

    def _model_shapes(self) -> np.ndarray:
        model = self._model
        body = np.asarray(model.shape_body.numpy())
        return np.flatnonzero(body == self.body)

    def reset(self, pipeline, episode, *, world: int = 0) -> None:
        """Put this world's plate back on its seat at rest, and start its FE and mode machine afresh."""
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
        for arr in (self.mode, self._runs, self._fresh):
            host = arr.numpy()
            host[world] = 0
            arr.assign(host)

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
            "faults": self._faults.numpy().copy(),
        }
