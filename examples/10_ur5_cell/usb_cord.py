# SPDX-License-Identifier: Apache-2.0
"""The USB cord, McMaster-Carr 4974T135, measured off McMaster's STEP model.

A USB-A plug to USB-A socket extension cord: 936 mm end to end, a 5.5 mm cord
between two moulded housings. Every size here is a solid's bounding box in
``4974T135_USB Cord.STEP`` (inches in the file, millimetres here):

========================  ==========================  ==============================
part                      size [mm]                   in the twin
========================  ==========================  ==============================
cord                      5.5 across, 858.6 long      a SuperDex rod
plug housing (male)       36.0 x 16.0 x 8.0           a rigid body (see below)
plug's metal (USB-A)      14.0 x 12.0 x 4.5, past it  left out: never touched
socket housing (female)   36.8 x 17.3 x 10.0          a rigid body (see below)
socket's metal (USB-A)    14.7 x 14.7 x 7.0, past it  left out: never touched
========================  ==========================  ==============================

Two grasps (:data:`GRAPHS`), and each pulls the other way, so the housings are
built the way the grasp's pull needs (:func:`lay`):

* **By the cord** (``"cable"``, the default): the hand pulls the cord and the
  cord pulls the plug. The housings are rigid-core SuperDex bodies with the
  cord's last 18 mm moulded into each (``RodSpec.joins``), so the pull goes
  both ways inside one engine. The jaws hold the cord through
  :class:`CordJaws`.
* **By the plug** (``"plug"``): the hand pulls the plug and the plug pulls the
  cord. The housings are rigid boxes in the arm's own MuJoCo island, so the
  2F-85 closes on the plug's housing exactly as on the cube -- a SuperDex body
  cannot be pinched: its push reaches the position-driven jaws a control step
  late through a capped wrench, and they closed straight through one (0.00
  open, the housing unmoved). The cord's end nodes ride each housing
  (:class:`Moulding`): one way, a carried plug drags the cord.
"""

from __future__ import annotations

import math

import numpy as np

import robosimstudio as rss
import robosimstudio_bench as bench
from robosimstudio.assetlib import register_asset
from robosimstudio.assetlib.record import AssetRecord, SpecFactory
from robosimstudio.domains.rigid import Body
from robosimstudio.specs.declare import SimRequirements
from robosimstudio_materials.rod import Rod
from robosimstudio_materials.rod.spec import RodSpec
from robosimstudio_materials.soft import SoftMaterialSpec, SoftSpec

CORD_RADIUS = 0.00275
"""The cord's 5.5 mm jacket, halved [m]."""
CORD_LENGTH = 0.8586
"""Between the housings' backs [m]."""
PLUG = (0.036, 0.016, 0.008)
"""The plug's housing: length along the cord, width, thickness [m]."""
SOCKET = (0.0368, 0.0173, 0.010)
"""The socket's housing, the same way [m]: 1.3 mm wider and 2 mm thicker than the plug's."""
PLUG_MASS, SOCKET_MASS = 0.008, 0.010
"""Moulded PVC round a brass shell [kg]: estimated, not weighed."""
MOULDED = 0.018
"""How much of the cord runs inside a SuperDex housing [m]: to its middle."""
STANDOFF = 0.0015
"""How far behind a MuJoCo housing's back face the cord's first node is laid [m]: past
SuperDex's 1 mm contact stand-off, so the cord does not start pressed into it."""
BLACK = (0.04, 0.04, 0.045)

PLUG_AT = (-0.03, -0.07, 0.0)
"""The plug's housing centre (x, y) [m] and heading [deg] in the work frame, where the sim run starts it.
Heading 0 points the plug's metal along +x; the cord leaves its back, toward -x."""
PLACE_AT = (0.04, 0.09)
"""Where its centre goes, in the work frame: inside the patch the camera searches."""
PARK_AT = (0.80, -0.30, 90.0)
"""The real run's twin lays its cord here, out of reach, as it parks its cube."""

GRAPHS = {"cable": "pick_usb", "plug": "pick_usb_plug"}
"""Which graph each grasp runs; ``"cable"`` is the default."""

ARRANGEMENTS = {
    # The cube's arrangement -- the arm in one MuJoCo island, 50 Hz over 500 Hz --
    # with the cord, and the housings moulded into it, on one SuperDex engine.
    "cable": rss.replace(
        rss.MUJOCO_500HZ,
        backends=(
            ("rod", rss.backend("superdex", substeps=2)),
            ("soft", rss.backend("superdex", substeps=2)),
            *rss.MUJOCO_500HZ.backends,
        ),
    ),
    # The housings with the arm on MuJoCo; the cord on SuperDex, not pushing back
    # on the hand, as :data:`~robosimstudio.specs.arrangement.CPU` has it.
    "plug": rss.MUJOCO_500HZ.with_backend("rod", rss.backend("superdex", substeps=2, feedback="off")),
}


def _box(name: str, size, centre_xy, heading: float, mass: float):
    """A MuJoCo housing lying flat at ``centre_xy`` [m], its long side along ``heading`` [rad]."""
    half = heading / 2
    return rss.box(
        name=name,
        half=tuple(s / 2 for s in size),
        at=(float(centre_xy[0]), float(centre_xy[1]), size[2] / 2),
        quat=(0.0, 0.0, math.sin(half), math.cos(half)),
        mass=mass,
        color=BLACK,
    )


def _moulded(name: str, size, centre_xy, heading: float, mass: float) -> SoftSpec:
    """A SuperDex housing on a rigid core, lying flat at ``centre_xy`` [m] along ``heading`` [rad]."""
    half = heading / 2
    return SoftSpec(
        name=name,
        size=size,
        cells=(6, 2, 1),
        pose=(float(centre_xy[0]), float(centre_xy[1]), 0.0),  # the bottom face's centre
        quat=(0.0, 0.0, math.sin(half), math.cos(half)),
        material=SoftMaterialSpec(young=1.0e9, density=mass / (size[0] * size[1] * size[2])),
        rigid=lambda rest: np.ones(len(rest), dtype=bool),
        settle_frames=0,
        color=BLACK,
    )


def lay(plug_at=PLUG_AT, grasp: str = "cable", *, leg: float = 0.20, bend: float = 0.09, nodes: int = 116):
    """The cord as it is laid out for ``grasp``: the plug at ``plug_at``, the cord out
    of its back straight for ``leg``, round a half turn of radius ``bend`` and back
    alongside.

    Returns ``(plug, cord, socket)`` specs, positions in the work frame.
    """
    x, y, heading_deg = plug_at
    h = math.radians(heading_deg)
    ahead, left = np.array([math.cos(h), math.sin(h)]), np.array([-math.sin(h), math.cos(h)])
    back = -ahead
    joined = grasp == "cable"
    # Moulded, the cord starts at the housing's middle; riding, just behind its back face.
    start = np.array([x, y], dtype=float) + back * (0.0 if joined else PLUG[0] / 2 + STANDOFF)
    length = CORD_LENGTH + (2 * MOULDED if joined else 0.0)
    points = []
    for i in range(nodes + 1):
        s = length * i / nodes
        if s <= leg:
            p = start + back * s
        elif s <= leg + math.pi * bend:
            a = (s - leg) / bend
            p = start + back * leg + left * bend - left * bend * math.cos(a) + back * bend * math.sin(a)
        else:
            p = start + back * leg + left * 2 * bend - back * (s - leg - math.pi * bend)
        points.append((float(p[0]), float(p[1]), CORD_RADIUS + 0.0005))
    tail, before = np.array(points[-1][:2]), np.array(points[-2][:2])
    out = (tail - before) / np.linalg.norm(tail - before)  # the way the cord runs into the socket's back
    socket_c = tail + out * (0.0 if joined else SOCKET[0] / 2 + STANDOFF)
    housing = _moulded if joined else _box
    plug = housing("plug", PLUG, (x, y), h, PLUG_MASS)
    socket = housing("socket", SOCKET, socket_c, math.atan2(out[1], out[0]), SOCKET_MASS)
    cord = RodSpec(
        name="cord",
        nodes=tuple(points),
        length=length,
        radius=CORD_RADIUS,
        density=1300.0,
        young_modulus=2.0e7,  # a soft PVC jacket over copper: lies where it is put
        joins=(("start", "plug", MOULDED), ("end", "socket", MOULDED)) if joined else (),
        color=BLACK,
    )
    return plug, cord, socket


def _soft_record(spec: SoftSpec, name: str) -> AssetRecord:
    summary = f"A USB cord's moulded housing, {spec.size[0] * 1e3:.0f} x {spec.size[1] * 1e3:.0f} mm."
    return AssetRecord(name=name, summary=summary, sim=SimRequirements(domain="soft"), build=SpecFactory(spec))


def register(plug_at=PLUG_AT, grasp: str = "cable") -> str:
    """Register the cord laid out from ``plug_at`` for ``grasp`` and its physics; returns the task document."""
    plug, cord, socket = lay(plug_at, grasp)
    for spec, name in ((plug, "usb_plug_housing"), (socket, "usb_socket_housing")):
        register_asset(_soft_record(spec, name) if isinstance(spec, SoftSpec) else Body.from_spec(spec, name=name))
    register_asset(Rod.from_spec(cord, name="usb_cord"))
    bench.register_arrangement(f"ur5_usb_{grasp}@v1", ARRANGEMENTS[grasp])
    return task(grasp)


class Moulding:
    """Holds each end of the cord in its housing: the cord's strain relief.

    A pre-step hook. Before the first step of every episode (an episode's
    rebuild or reset removes the engine's pins) it pins the cord's first two
    and last two nodes where they lie and has the engine carry each pair on its
    housing's body (``bridge.ride``), re-aimed before every engine substep.
    """

    def __init__(self, cord: str = "cord", ends: tuple[str, str] = ("plug", "socket"), each: int = 2):
        self.cord, self.ends, self.each = cord, ends, each
        self.pins: list[int] = []
        self._bridge = None

    def __call__(self, env) -> None:
        rod = env.deformables().get(self.cord)
        bridge = getattr(rod, "bridge", None)
        if bridge is None:
            return
        if bridge is self._bridge and all(bridge.has_pin(p) for p in self.pins):
            return
        from robosimstudio.core.math import quat_to_mat

        labels = list(env.model.body_label)
        body_q = np.asarray(env.state.body_q.numpy(), dtype=np.float64)
        nodes = np.asarray(rod.positions(env.state), dtype=np.float64)
        n = len(nodes)
        self.pins = []
        bodies = [
            next((i for i, lb in enumerate(labels) if lb.split("/")[-1] == end or lb == end), -1) for end in self.ends
        ]
        if min(bodies) < 0:  # moulded into SuperDex housings instead: nothing to ride
            self._bridge = bridge
            self.pins = []
            return
        for body, which in zip(bodies, (np.arange(self.each), np.arange(n - self.each, n)), strict=True):
            frame = body_q[body]
            here = nodes[which]
            pin = bridge.pin_nodes(self.cord, np.asarray(rod.particles)[which], here.copy())
            bridge.ride(pin, body, (here - frame[:3]) @ quat_to_mat(frame[3:7]))
            self.pins.append(pin)
        self._bridge = bridge


class CordJaws:
    """The twin's jaws on the cord: they stop on it, and it rides them.

    The position-driven MuJoCo jaws close straight through a SuperDex rod (as
    they did through a SuperDex housing), so on the cord the twin stands in for
    the pinch with the rod's own grasp, ``hold`` -- an engine node pin carried
    on the hand every substep, the one the cable demos' hand uses -- and stops
    the jaws at the cord's width, where the real ones stall. A pre-step hook,
    so it serves whatever drives the gripper (the graph's facade, the page's
    buttons):

    * the gripper commanded shut, the jaws come down to ``width`` plus 2 mm,
      and a cord node lies between them -- within ``side`` of the tool centre
      across the table and ``below`` under it -- that node is taken, and from
      then on the command is servoed on the measured gap to hold the jaws at
      the cord's width less ``squeeze``;
    * commanded open, it lets go.

    A close on the plug's 16 mm housing never comes down to the cord's width,
    so this leaves that grasp to MuJoCo.
    """

    def __init__(self, cord: str = "cord", arm: str = "right", *, width: float = 2 * CORD_RADIUS,
                 side: float = 0.008, below: float = 0.02, squeeze: float = 0.0005,
                 stroke: float = 0.085, gain: float = 0.5):  # fmt: skip
        self.cord, self.arm = cord, arm
        self.stroke, self.gain = stroke, gain
        self.width, self.side, self.below, self.squeeze = width, side, below, squeeze
        self.held = False
        self.stop = 1.0
        self.node = -1
        self._bridge = None

    def __call__(self, env) -> None:
        rod = env.deformables().get(self.cord)
        gripper = env.scene.embodiment.grippers.get(self.arm)
        if rod is None or gripper is None or getattr(rod, "bridge", None) is None:
            return
        if rod.bridge is not self._bridge:  # a rebuild: whatever was held is gone
            self._bridge, self.held = rod.bridge, False
        if gripper.command < 0.5:
            if self.held:
                rod.hold(False, arm=self.arm)
                self.held = False
            return
        if self.held:
            # Servo the command on the measured gap: this hand's width law is the
            # uncalibrated default, by which 5 mm is command 0.94 -- shut, on the twin.
            error = (self.width - self.squeeze) - gripper.width(env.state)
            self.stop = float(np.clip(self.stop - self.gain * error / self.stroke, 0.0, 1.0))
            gripper.command = self.stop
            gripper.apply(env.control.joint_target_q)
            return
        if gripper.width(env.state) > self.width + 0.002:
            return
        body_q = np.asarray(env.state.body_q.numpy(), dtype=np.float64)
        _, tcp, _ = rod.hand_tcp(self.arm, body_q)
        nodes = np.asarray(rod.positions(env.state), dtype=np.float64)
        offset = nodes - tcp
        between = (np.linalg.norm(offset[:, :2], axis=1) <= self.side) & (offset[:, 2] <= 0.0)
        between &= offset[:, 2] >= -self.below
        if not between.any():
            return
        node = int(np.flatnonzero(between)[np.argmin(np.linalg.norm(offset[between, :2], axis=1))])
        if rod.hold(True, env.state, arm=self.arm, at=node) < 0:
            return
        self.held, self.node = True, node
        self.stop = float(gripper.command)


def install(env) -> tuple[Moulding, CordJaws]:
    """Install the :class:`Moulding` and the :class:`CordJaws` on ``env`` before its first reset, so a reset keeps them.

    Each does nothing where it has nothing to do: the moulding where the
    housings are moulded into the cord already, the jaws on a close that stops
    on the plug's housing.
    """
    hooks = (Moulding(), CordJaws())
    env.pre_step_hooks.extend(hooks)
    return hooks


def task(grasp: str = "cable") -> str:
    """The task document: the cord moved so its plug lands on the place spot, by ``grasp``.

    Success is the plug's housing wholly inside 80 mm round the place spot, on
    the table (under 15 mm up), held for half a second. By the plug, also at
    rest and with the hand 80 mm or more away: the cube's goal. By the cord the
    housing is a SuperDex body, which ``speed`` and ``hands-clear`` do not
    measure (they read rigid bodies and the capsule-chain rope); the graph lets
    go and goes home before it ends, which is what ``hands-clear`` stood for.
    """
    held = "(>= (containment plug place) 1.0)"
    if grasp == "plug":
        held = f"(and {held} (<= (speed plug) 0.02) (> (hands-clear plug) 0.08))"
    x, y = PLACE_AT
    return f"""
(define (problem ur5_usb_pick_place)
  (:staging (:scene ur5_table) (:embodiment ur5_cb3_cell) (:physics ur5_usb_{grasp}@v1) (:max-steps 6000)
            (:cameras ur5_wrist@v1))
  (:objects plug - usb_plug_housing cord - usb_cord socket - usb_socket_housing)
  (:regions (place (:ranges (({x - 0.04} {y - 0.04} {x + 0.04} {y + 0.04}))) (:z-range 0.0 0.015)))
  (:goal (once (hold-for 0.5 {held})))
  (:artifacts (:graph {GRAPHS[grasp]} "{GRAPHS[grasp]}")))
"""
