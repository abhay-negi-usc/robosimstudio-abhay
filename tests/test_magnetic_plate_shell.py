# SPDX-License-Identifier: Apache-2.0
"""The plate's mesh on the GPU, against statics, energy and a finite-element reference that need no scene.

The sheet is its mesh: every node a free point mass at the steel's real mass, so the rigid motion, the bending, the
magnet's hold and the grip's stick and slip all come out of the nodes' own dynamics. These tests drive that mesh with
the pair of pads a scene would hand it and read what it puts back.

* A sheet let go falls at g and keeps its shape.
* A sheet on its bed is pressed down by its weight and the magnet's pull, and the pull is the pressure times the footprint.
  The bed is the magnet's pad: a sheet raised at its lip lies on the pad's rear, and its tab past the pad's end hangs.
* A sheet hung from the pads loads them with its weight, carried by its whole edge it sags as a cantilever, and held over a
  corner it swings down and never gains energy.
* A pinch holds a load up to twice its friction times the grip force, and slips under more at that force.
* A sheet lifted off its bed by a pinch on the front edge pulls back with the force and the moment a Foppl-von Karman
  finite-element reference gives for the same clamp, in the middle and at a corner.
* A sheet seated on its bed holds against an in-plane load up to the friction coefficient times what the bed presses it
  with, node by node, without creeping, and slides past it. A concentrated load below the sum of the limits is held through
  a slip zone that grows to a size and stops.
* A box under the sheet takes its weight, a box that rises lifts the sheet with no jolt, and a box drawn along under a sheet
  clamped at its front edge takes up to its weight and feels friction only in its plane. A post a millimetre over the
  bed stops the sheet's edge that meets it and does not lift it onto its top.
"""

from __future__ import annotations

import math
import unittest

import numpy as np

TIER = "medium"
"""Launches kernels on the GPU."""

SIDE = 0.258
SHIFT = 0.5 * SIDE + 0.0372
X1E = (
    (-0.2928 + SHIFT, -0.0372 + SHIFT, -0.129, 0.129),
    (-0.0372 + SHIFT, -0.0266 + SHIFT, -0.055, 0.129),
    (-0.304 + SHIFT, -0.2928 + SHIFT, -0.026, 0.026),
)
BED = (-0.294 + SHIFT, -0.036 + SHIFT, -0.129, 0.129)
LIP_FRONT = -0.0266 + SHIFT
"""The x1e's outline, the magnet under it and the lip's outer edge, in the plate's frame [m]."""
LARM = 0.1616
"""From the pads back to the wrist's force sensor [m]."""
G = 9.81


def _shell(nworld: int = 1, *, x1e: bool = False, pressure: float | None = None, **kw):
    import warp as wp

    from robosimstudio_materials.magnetic_plate import MagnetSpec, PlateSpec
    from robosimstudio_materials.magnetic_plate import shell as SH

    wp.init()
    plate = PlateSpec(side=SIDE, outline=X1E, thickness=0.5e-3, coating=0.2e-3) if x1e else PlateSpec()
    magnet = MagnetSpec(rect=BED if x1e else None, **({} if pressure is None else {"pressure": pressure}))
    return SH.PlateShell(plate, magnet, nworld=nworld, **kw), SH, wp


def _lay(sh, wp, dz: float = 0.0, dx: float = 0.0) -> None:
    """Every node of every world displaced to ``(dx, 0, dz)`` from the bed's plane, at rest."""
    u = np.zeros((sh.nworld, sh.nn, 3))
    u[..., 0], u[..., 2] = dx, dz
    wp.copy(sh.u, wp.array(u.ravel(), dtype=wp.float64))


def _pair(centre, half, force: float, fmu: float, *, vel=(0.0, 0.0, 0.0)) -> np.ndarray:
    """The pair of pads in the plate's frame: facing up (normal +z), the bite along x, ``half`` the face's half extents
    ``(along x, along y)``, ``fmu`` the friction on both faces (2 mu)."""
    p = np.zeros(32, np.float32)
    p[0:3], p[3:6], p[6:9], p[9:12] = centre, (0, 0, 1), (1, 0, 0), (0, 1, 0)
    p[12:15] = vel
    p[18], p[19], p[20], p[21], p[22], p[23] = half[0], half[1], 1.0e-3, force, fmu, 1.0
    return p


def _mass(sh) -> float:
    """What the mesh weighs [kg]: its cells' area, not quite the outline's."""
    return float((sh.grid.area * sh.plate.density * sh.plate.thickness).sum())


def _momentum(sh) -> np.ndarray:
    """The sheet's momentum [kg m/s], its nodes' own."""
    v = sh.v.numpy().reshape(sh.nworld, sh.ny, sh.nx, 3).astype(float)
    mass = sh.grid.area * sh.plate.density * sh.plate.thickness
    return (mass[None, ..., None] * v).sum((1, 2))


def _set(wp, arr, value, dtype=float) -> None:
    wp.copy(arr, wp.array(np.ascontiguousarray(value).ravel(), dtype=dtype))


def _run(sh, wp, seconds: float, pair: np.ndarray | None = None, every=None):
    """Step ``seconds`` with ``pair`` held (one row a world or one for all); ``every(k, out)`` sees each step's outputs."""
    if pair is not None:
        _set(wp, sh.pair, np.broadcast_to(pair, (sh.nworld, 32)).astype(np.float32))
    for k in range(round(seconds / sh.physics_dt)):
        sh.step()
        if every is not None:
            every(k, sh.out.numpy().reshape(sh.nworld, -1))


def _raised_on_its_lip():
    """An X1E sheet with no magnet to speak of, raised 45 mm at its lip on a block and settled for 0.4 s; and the turn."""
    sh, _, wp = _shell(x1e=True, pressure=1.0e-3, bed_stiffness=2.0e9)
    X, _ = sh.grid.node_coordinates()
    x0 = X1E[2][0]
    th = math.asin(0.045 / (LIP_FRONT - x0))
    u = np.zeros((1, sh.ny, sh.nx, 3))
    u[..., 0], u[..., 2] = (X - x0) * (math.cos(th) - 1.0), (X - x0) * math.sin(th)  # turned about the tab's end
    _set(wp, sh.u, u, dtype=wp.float64)
    r, ht = LIP_FRONT - 0.005 - x0, 0.5 * sh.plate.contact_thickness
    _boxes(sh, wp, [_box((x0 + r * math.cos(th), 0.0, r * math.sin(th) - ht - 0.005), (0.005, 0.02, 0.005))])
    _run(sh, wp, 0.4)
    return sh, th


class TestFreeSheet(unittest.TestCase):
    def test_a_sheet_let_go_falls_at_g_and_keeps_its_shape(self):
        sh, SH, wp = _shell(pressure=1.0e-3)
        _lay(sh, wp, dz=0.5)
        t = 0.2
        _run(sh, wp, t)
        z = sh.positions()[0, ..., 2][sh.grid.exists]
        np.testing.assert_allclose(0.5 - z.mean(), 0.5 * G * t**2, rtol=0.01)
        self.assertLess(float(z.max() - z.min()), 5.0e-5, "a falling sheet does not bend")
        out = sh.out.numpy().reshape(1, -1)[0]
        ke = 0.5 * _mass(sh) * (G * t) ** 2
        self.assertAlmostEqual(float(out[SH.OUT_KINETIC]), ke, delta=0.02 * ke)

    def test_a_sheet_on_the_bed_is_pressed_by_the_pull_and_its_weight(self):
        sh, SH, wp = _shell()
        p = sh.plate
        _run(sh, wp, 0.4)
        out = sh.out.numpy().reshape(1, -1)[0]
        pull = sh.magnet.pressure * p.side**2
        self.assertAlmostEqual(float(out[SH.OUT_PULL]), pull, delta=0.02 * pull)
        self.assertAlmostEqual(float(out[SH.OUT_BED_LOAD]), pull + p.mass * G, delta=0.02 * (pull + p.mass * G))
        self.assertAlmostEqual(float(out[SH.OUT_ATTACHED]), p.side**2, delta=0.02 * p.side**2)

    def test_a_sheet_resting_raised_on_its_lip_lies_on_the_pads_rear_and_its_tab_past_the_pad_hangs(self):
        """The bed is the magnet's pad. An X1E sheet raised 45 mm at its lip, the lip on a block (a released lip on the lower
        pad), rests with its main rear edge on the pad, and the tab that stands past the pad's end hangs below its top."""
        sh, _ = _raised_on_its_lip()
        z = sh.positions()[0, ..., 2]
        col = np.arange(sh.nx)[None, :]
        rear, tab = sh.grid.exists & (col == 1), sh.grid.exists & (col == 0)
        self.assertLess(float(np.abs(z[rear]).max()), 0.3e-3, "the main rear edge lies on the pad")
        self.assertLess(float(z[tab].max()), -1.0e-3, "the tab past the pad's end hangs below its top")

    def test_a_sheet_resting_raised_on_its_lip_rests_its_tab_on_the_pads_rear_edge_and_not_in_the_pad(self):
        """The tab crosses the pad's rear edge 1.2 mm behind the main rear edge. Raised on its lip the sheet turns about that
        edge, not about the main rear edge's nodes: over the pad's edge it stands at the pad's top (to the bed's give under
        a line load, 0.03 mm), where a sheet held only at its nodes sinks into the pad by the turn times the 1.2 mm
        (0.19 mm), and the tab's lever holds the main rear edge off the pad."""
        sh, th = _raised_on_its_lip()
        p = sh.positions()[0]
        tab = sh.grid.cells[:, 0]
        rows = np.flatnonzero(np.r_[tab, False] | np.r_[False, tab])  # the tab's rows of nodes
        pad_rear, lever = BED[0], X1E[0][0] - BED[0]
        end, edge = p[rows, 0], p[rows, 1]
        over = end[:, 2] + (pad_rear - end[:, 0]) / (edge[:, 0] - end[:, 0]) * (edge[:, 2] - end[:, 2])
        self.assertGreater(float(over.min()), -0.1e-3, "the sheet over the pad's rear edge is not in the pad")
        self.assertGreater(float(np.median(edge[:, 2])), 0.5 * math.sin(th) * lever, "the tab lifts the main edge")

    def test_a_sheet_hung_from_the_pads_loads_them_with_its_weight(self):
        """The sheet swings on its pads and has little damping, so what they carry at an instant is its weight plus its
        momentum's rate; over a window it is the weight and the momentum's change over the window."""
        sh, SH, wp = _shell(x1e=True)
        _lay(sh, wp, dz=0.3)
        pair = _pair((LIP_FRONT - 0.005 + 0.5 * 0.010, 0.0, 0.3), (0.5 * 0.010 + 0.0025, 0.018), 100.0, 1.4)
        _run(sh, wp, 1.0, pair)
        p0, load = _momentum(sh)[0, 2], []
        _run(sh, wp, 2.0, pair, every=lambda k, out: load.append(-float(out[0, SH.OUT_FORCE + 2])))
        window = len(load) * sh.physics_dt
        carried = float(np.mean(load)) - (_momentum(sh)[0, 2] - p0) / window
        self.assertAlmostEqual(carried, _mass(sh) * G, delta=0.02 * _mass(sh) * G)
        out = sh.out.numpy().reshape(1, -1)[0]
        self.assertEqual(float(out[SH.OUT_NONFINITE]), 0.0)


class TestCarried(unittest.TestCase):
    def test_a_sheet_carried_by_its_whole_edge_sags_as_a_cantilever(self):
        sh, _, wp = _shell(gravity=(0.0, 0.0, -G))
        zc = 0.3
        _lay(sh, wp, dz=zc)
        bite = 0.010
        x_edge = 0.5 * SIDE
        pair = _pair(
            (x_edge - bite + 0.5 * bite + 0.0025, 0.0, zc), (0.5 * bite + 0.0025, 0.5 * SIDE + 0.01), 100.0, 1.4
        )
        tip = []
        _run(sh, wp, 1.5, pair)
        _run(
            sh,
            wp,
            2.5,
            pair,
            every=lambda k, out: tip.append(float(sh.positions()[0, ..., 2][:, 0].mean())) if k % 5 == 0 else None,
        )
        length = 0.5 * SIDE + (0.5 * SIDE - bite)  # the clamp's root is the pads' inner edge
        q = sh.plate.density * sh.plate.thickness * G
        theory = q * length**4 / (8.0 * sh.plate.bending_stiffness)
        # let go flat it swings about its rest and has little damping: the middle of the swing is the static sag
        sag = zc - float(np.mean(tip))
        # a sheet as wide as it is long and free at its sides sags about a tenth more than the beam's cylindrical bending
        self.assertAlmostEqual(sag, theory, delta=0.14 * theory)


class TestGripEnergy(unittest.TestCase):
    """The hold's force is stiff against the membrane's fast modes, and a hold that fed them would gain energy. Let go flat
    from a pair on the lip, in the middle (15 nodes held) and over a corner (6), the sheet swings down about it: its
    kinetic energy and its weight's potential, which the elastic energy only adds to, stay at or below the start's zero."""

    def test_a_held_sheet_swinging_about_its_pads_never_gains_energy(self):
        sh, _, wp = _shell(2, x1e=True)
        zc = 0.3
        _lay(sh, wp, dz=zc)
        bite = 0.010
        pair = np.stack([
            _pair((LIP_FRONT - bite + 0.5 * bite + 0.0025, y, zc), (0.5 * bite + 0.0025, 0.018), 100.0, 1.4) for y in (0.0, 0.110)
        ])  # fmt: skip
        mass = (sh.grid.area * sh.plate.density * sh.plate.thickness)[None]
        top = np.zeros(2)
        energy = np.zeros((0, 2))

        def watch(k, out):
            nonlocal energy
            if k % 20:
                return
            u = sh.u.numpy().reshape(2, sh.ny, sh.nx, 3)
            v = sh.v.numpy().reshape(2, sh.ny, sh.nx, 3)
            ke = 0.5 * (mass * (v**2).sum(-1)).sum((1, 2))
            pe = (mass * G * (u[..., 2] - zc)).sum((1, 2))
            energy = np.vstack([energy, ke + pe])
            top[:] = np.maximum(top, np.linalg.norm(v, axis=-1).reshape(2, -1).max(1))

        _run(sh, wp, 2.0, pair, every=watch)
        gain = 0.002 * _mass(sh) * G * SIDE
        self.assertLess(float(energy.max()), gain, "kinetic and potential energy never rise above the start's")
        self.assertLess(float(energy.min(axis=0).max()), -0.01, "the sheet swung down")
        self.assertLess(
            float(top.max()), math.sqrt(3.0 * G * SIDE), "no node is faster than a rod's tip falling the same way"
        )
        self.assertTrue(np.isfinite(sh.u.numpy()).all())


class TestPinch(unittest.TestCase):
    def test_a_pinch_holds_up_to_twice_its_friction_times_the_grip_force_and_slips_past_it(self):
        sh, SH, wp = _shell(2, x1e=True, gravity=(0.0, 0.0, 0.0))
        zc = 0.3
        _lay(sh, wp, dz=zc)
        bite, grip, fmu = 0.010, 10.0, 1.0
        pair = _pair((LIP_FRONT - bite + 0.5 * bite + 0.0025, 0.0, zc), (0.5 * bite + 0.0025, 0.018), grip, fmu)
        cap = fmu * grip
        pull = np.zeros((2, sh.ny, sh.nx, 3), np.float32)
        loads = (0.5 * cap, 1.5 * cap)
        for w, f in enumerate(loads):
            pull[w][sh.grid.exists, 0] = -f / int(sh.grid.exists.sum())
        _set(wp, sh.load, pull)
        reaction = []
        _run(sh, wp, 0.05, pair, every=lambda k, out: reaction.append(-out[:, SH.OUT_FORCE]))
        p0 = _momentum(sh)[:, 0]
        n0 = len(reaction)
        _run(sh, wp, 0.10, pair, every=lambda k, out: reaction.append(-out[:, SH.OUT_FORCE]))
        window = (len(reaction) - n0) * sh.physics_dt
        mean = np.mean(reaction[n0:], axis=0)
        accel = (_momentum(sh)[:, 0] - p0) / window
        slid = -sh.u.numpy().reshape(2, sh.ny, sh.nx, 3)[..., 0][:, sh.grid.exists].mean(1)
        self.assertLess(float(slid[0]), 2.0e-3, "under the friction's limit the sheet stays with the pads")
        self.assertAlmostEqual(
            float(mean[0] - accel[0]) / loads[0],
            1.0,
            delta=0.05,
            msg="the pads carry the load the sheet is pulled with",
        )
        self.assertGreater(
            float(slid[1]),
            0.5 * 0.5 * (loads[1] - cap) / sh.plate.mass * 0.15**2 * 0.5,
            "past it the sheet slides away",
        )
        held = np.array(reaction)[:, 1]
        plateau = max(
            float(np.mean(held[i : i + 5])) for i in range(len(held) - 5)
        )  # before the sheet slides out from the pads
        self.assertAlmostEqual(plateau / cap, 1.0, delta=0.1, msg="and they carry no more than the friction's limit")


# The finite-element reference: a Foppl-von Karman plate on the x1e's lip, its main square's 33 elements a side and the
# clamp the same two faces of the lip's patch, lifted quasi-statically at 5 mm of bite. Per lift height h [mm] the pull F [N]
# and the wrist torque tau_h = |F L + My| [N m] at the 161.6 mm lever, for the middle of the lip and for a corner.
REFERENCE = {
    "mid": {2: (25.57, 4.657), 5: (14.64, 2.989), 10: (10.67, 2.412)},
    "corner": {2: (12.80, 2.410), 5: (12.33, 2.433), 10: (11.90, 2.465)},
}


class TestPeel(unittest.TestCase):
    def test_the_pull_and_moment_of_a_lift_off_the_bed_match_the_finite_element_reference(self):
        sh, SH, wp = _shell(2, x1e=True, bed_stiffness=2.0e9)
        bite, speed, settle, grip = 0.005, 0.004, 0.1, 100.0
        half = (0.5 * (bite + 0.005), 0.018)
        xcen = LIP_FRONT - bite + half[0]
        ys = (0.0, 0.110)
        refs = (
            [LIP_FRONT - 0.5 * 0.005375, 0.0],
            [LIP_FRONT - 0.5 * 0.005375, 0.110],
        )
        want = {h: [] for h in (2, 5, 10)}
        dt = sh.physics_dt
        for k in range(round((settle + 0.0105 / speed) / dt)):
            z = max(0.0, k * dt - settle) * speed
            pair = np.stack([
                _pair((xcen, y, z), half, grip, 1.4, vel=(0.0, 0.0, speed if k * dt >= settle else 0.0)) for y in ys
            ])  # fmt: skip
            _set(wp, sh.pair, pair.astype(np.float32))
            sh.step()
            if k * dt < settle:
                continue
            h = (k * dt - settle + dt) * speed * 1e3
            for target, bucket in want.items():
                if abs(h - target) <= max(0.03 * target, 0.02):
                    out = sh.out.numpy().reshape(2, -1)
                    row = []
                    for w in range(2):
                        f, m = (
                            out[w, SH.OUT_FORCE : SH.OUT_FORCE + 3].astype(float),
                            out[w, SH.OUT_MOMENT : SH.OUT_MOMENT + 3].astype(float),
                        )
                        c = np.array([xcen, ys[w], z])
                        mp = m + np.cross(c - np.array([refs[w][0], refs[w][1], z]), f)
                        row.append((-f[2], math.hypot(-f[2] * LARM - mp[1], mp[0])))
                    bucket.append(row)
        for target, rows in want.items():
            self.assertTrue(rows, f"no step at {target} mm of lift")
            mean = np.mean(np.array(rows), axis=0)
            for w, where in enumerate(("mid", "corner")):
                f_ref, tau_ref = REFERENCE[where][target]
                # The reference's clamp holds the lip rigidly: its moment is up to 1.4 times the grip force times the bite. Two
                # faces that cannot pull carry at most the grip force times the bite, so that is the reference to match.
                my_ref = tau_ref - f_ref * LARM
                tau_ref = f_ref * LARM + min(my_ref, grip * bite)
                self.assertAlmostEqual(mean[w, 0] / f_ref, 1.0, delta=0.07, msg=f"{where} pull at {target} mm")
                self.assertAlmostEqual(
                    mean[w, 1] / tau_ref, 1.0, delta=0.07, msg=f"{where} wrist torque at {target} mm"
                )


# The same lift against the bite, and the refined reference's (2.7 mm elements, an ideal clamp) at the bites it was run at:
# the wrist torque at 5 mm of lift, mid lip, in N m.
BITE_REFERENCE = {5.375: 2.973, 8.0625: 3.045}


class TestBite(unittest.TestCase):
    """The pads press the cells they overlap over the part the faces cover, not by whole cells: the lift's wrist torque
    grows with the bite without a step where it crosses a cell's edge, the pads' moment is the grip force times the bite at
    most, and at bites of 5 mm and more the lift matches the ideal clamp's."""

    def test_the_wrist_torque_of_a_lift_grows_with_the_bite_in_no_steps_and_the_moment_is_the_grips(self):
        sh_bites = [*np.arange(1.0, 11.01, 0.5), 5.375, 8.0625]
        order = sorted({round(float(b), 4) for b in sh_bites})
        sh, SH, wp = _shell(len(order), x1e=True, bed_stiffness=2.0e9)
        speed, settle, grip = 0.004, 0.1, 100.0
        dt = sh.physics_dt
        taus, moments = np.zeros(len(order)), np.zeros(len(order))
        count = 0
        for k in range(round((settle + 0.0052 / speed) / dt)):
            z = max(0.0, k * dt - settle) * speed
            rows = []
            for b in order:
                half = (0.5 * (b * 1e-3 + 0.005), 0.018)
                rows.append(
                    _pair(
                        (LIP_FRONT - b * 1e-3 + half[0], 0.0, z),
                        half,
                        grip,
                        1.4,
                        vel=(0.0, 0.0, speed if k * dt >= settle else 0.0),
                    )
                )
            _set(wp, sh.pair, np.array(rows, np.float32))
            sh.step()
            h = (k * dt - settle + dt) * speed
            if k * dt >= settle and abs(h - 0.005) <= 0.1e-3:
                out = sh.out.numpy().reshape(len(order), -1)
                for w, b in enumerate(order):
                    f, m = (
                        out[w, SH.OUT_FORCE : SH.OUT_FORCE + 3].astype(float),
                        out[w, SH.OUT_MOMENT : SH.OUT_MOMENT + 3].astype(float),
                    )
                    c = np.array([LIP_FRONT - b * 1e-3 + 0.5 * (b * 1e-3 + 0.005), 0.0, z])
                    mp = m + np.cross(c - np.array([LIP_FRONT, 0.0, z]), f)
                    taus[w] += math.hypot(-f[2] * LARM - mp[1], mp[0])
                    moments[w] += abs(mp[1])
                count += 1
        taus, moments = taus / count, moments / count
        self.assertTrue(np.isfinite(taus).all())
        regular = [i for i, b in enumerate(order) if abs(b * 2 - round(b * 2)) < 1e-9]
        steps = np.abs(np.diff(taus[regular])) / taus[regular][:-1]
        self.assertLess(
            float(steps.max()), 0.08, f"the wrist torque steps by {steps.max():.1%} between bites half a mm apart"
        )
        for w, b in enumerate(order):
            self.assertLess(
                moments[w],
                1.05 * grip * b * 1e-3,
                f"the pads' moment at a {b} mm bite is no more than the grip force times it",
            )
        for b, ref in BITE_REFERENCE.items():
            self.assertAlmostEqual(taus[order.index(b)] / ref, 1.0, delta=0.06, msg=f"wrist torque at a {b} mm bite")


def _box(centre, half, v0=(0.0, 0.0, 0.0)) -> np.ndarray:
    """An obstacle row: a box as six half-spaces, moving at ``v0``."""
    from robosimstudio_materials.magnetic_plate import shell as SH

    o = np.zeros(SH.OBSTACLE_STRIDE, np.float32)
    c, h = np.asarray(centre, float), np.asarray(half, float)
    o[0:6] = (c[0] - h[0], c[0] + h[0], c[1] - h[1], c[1] + h[1], c[2] - h[2], c[2] + h[2])
    o[6], o[7] = 0, 6
    o[9:12] = v0
    k = 16
    for a in range(3):
        for sign in (1.0, -1.0):
            n = np.zeros(3)
            n[a] = sign
            o[k : k + 3], o[k + 3] = n, sign * c[a] + h[a]
            k += 4
    return o


def _boxes(sh, wp, rows) -> None:
    """One box a world (``rows``), the rest empty."""
    from robosimstudio_materials.magnetic_plate import shell as SH

    obs = np.zeros((sh.nworld, SH.MAX_OBSTACLES, SH.OBSTACLE_STRIDE), np.float32)
    for w, row in enumerate(rows):
        obs[w, 0] = row
    _set(wp, sh.obstacles, obs)
    _set(wp, sh.nobs, np.ones(sh.nworld, np.int32), int)


class TestObstacles(unittest.TestCase):
    def test_a_box_under_the_sheet_takes_its_weight_and_one_that_rises_lifts_it_without_a_jolt(self):
        sh, SH, wp = _shell(2)
        top, z0 = 0.020, 0.0212
        _lay(sh, wp, dz=z0)
        weight = _mass(sh) * G
        rise, history = 0.0, ([], [])
        for k in range(600):
            t = k * sh.physics_dt
            vz = 0.05 * min(max(t - 0.4, 0.0) / 0.05, 1.0)  # a mover speeds up, it does not jump to its speed
            rise += vz * sh.physics_dt
            _boxes(sh, wp, [
                _box((0.0, 0.0, top - 0.01), (0.06, 0.04, 0.01)),
                _box((0.0, 0.0, top - 0.01 + rise), (0.06, 0.04, 0.01), (0.0, 0.0, vz)),
            ])  # fmt: skip
            sh.step()
            react = sh.react.numpy().reshape(2, SH.MAX_OBSTACLES, 6)[:, 0]
            for w in range(2):
                history[w].append((t, -react[w, 2]))  # the sheet's push on the box, down
        for w in range(2):
            h = np.array(history[w])
            late = h[h[:, 0] > 0.7, 1]
            self.assertAlmostEqual(float(late.mean()), weight, delta=0.03 * weight, msg=f"world {w}")
        started = np.array(history[1])
        self.assertLess(
            float(started[started[:, 0] > 0.45, 1].max()), 1.5 * weight, "no jolt as the box starts to rise"
        )
        self.assertGreater(
            float(sh.positions()[1, ..., 2][sh.grid.exists].min()), top + rise - 2.0e-3, "the box lifted the sheet"
        )

    def test_a_box_drawn_along_under_a_sheet_clamped_at_its_front_edge_takes_up_to_its_weight_and_its_friction_is_bounded(
        self,
    ):
        """The sheet falls onto the box as the tip sags past its top and swings on it; over the window the box takes the sheet's
        weight less what the clamp holds, and what it feels in its plane is the friction's, as it slides under the sheet."""
        sh, SH, wp = _shell(x1e=True, pressure=1.0e-3)
        zc, bite = 0.3, 0.010
        _lay(sh, wp, dz=zc)
        pair = _pair((LIP_FRONT - bite + 0.5 * bite + 0.0025, 0.0, zc), (0.5 * bite + 0.0025, 0.018), 100.0, 1.4)
        weight = _mass(sh) * G
        top, x0, speed, drawn = zc - 0.003, -0.10, 0.1, 1.0
        series = []
        _set(wp, sh.pair, pair.astype(np.float32)[None])
        for k in range(round(3.0 / sh.physics_dt)):
            t = k * sh.physics_dt
            x = x0 + speed * min(t, drawn)
            _boxes(sh, wp, [_box((x, 0.0, top - 0.01), (0.05, 0.12, 0.01), (speed if t < drawn else 0.0, 0.0, 0.0))])
            sh.step()
            series.append(sh.react.numpy().reshape(-1, SH.MAX_OBSTACLES, 6)[0, 0].copy())
        react = np.array(series)
        down = -react[:, 2]
        late = float(down[len(down) // 2 :].mean())
        self.assertLess(late, weight, "the box takes the sheet's weight, less what the clamp holds")
        self.assertGreater(late, 0.1 * weight, "the sheet rests on it")
        side = np.hypot(react[:, 0], react[:, 1])
        self.assertLess(
            float(side.max()), 0.6 * float(down.max()) + 0.1, "what it feels in its plane is friction's, no more"
        )
        self.assertTrue(np.isfinite(sh.u.numpy()).all())

    def test_a_thin_wall_driven_into_the_sheets_edge_pushes_it_aside_and_does_not_launch_it(self):
        """A glass pane is 3 mm thick and a third of a metre tall: a point of the sheet inside it is pressed out of its
        nearest face, the pane's side, and not out of the top or bottom, which are a hand's span away."""
        sh, SH, wp = _shell(1)
        top, z0, speed = 0.020, 0.0212, 0.05
        _lay(sh, wp, dz=z0)
        x_face = -0.5 * sh.plate.side - 0.002
        zmax, xs, speeds = 0.0, [], []
        _set(wp, sh.nobs, np.full(1, 2, np.int32), int)
        for k in range(round(0.6 / sh.physics_dt)):
            t = k * sh.physics_dt
            moving = t > 0.1
            wall = _box((x_face + speed * max(t - 0.1, 0.0) - 0.00165, 0.0, 0.2), (0.00165, 0.2, 0.2))
            wall[9:12] = (speed if moving else 0.0, 0.0, 0.0)
            obs = np.zeros((1, SH.MAX_OBSTACLES, SH.OBSTACLE_STRIDE), np.float32)
            obs[0, 0], obs[0, 1] = _box((0.0, 0.0, top - 0.01), (0.2, 0.2, 0.01)), wall
            _set(wp, sh.obstacles, obs)
            sh.step()
            if k % 50 == 0:
                pos = sh.positions()[0][sh.grid.exists]
                zmax = max(zmax, float(pos[:, 2].max()))
                xs.append(float(pos[:, 0].min()))
                speeds.append(float(sh.out.numpy().reshape(1, -1)[0, SH.OUT_VMAX]))
        self.assertTrue(np.isfinite(sh.u.numpy()).all())
        self.assertLess(zmax, z0 + 2.0e-3, "the sheet stays on its box: the wall does not throw it up")
        self.assertLess(max(speeds), 1.0, "and moves no faster than the wall")
        self.assertGreater(xs[-1] - xs[0], 0.004, "the wall pushed the sheet along")

    def test_a_post_a_millimetre_over_the_bed_stops_the_sheets_edge_and_does_not_lift_it_over(self):
        """The X1E's positioning posts stand 1 mm over the bed, 3 mm deep and 2.2 mm behind the plate's rear edge. A sheet's
        edge that meets one is held by its face, not lifted onto its top: a post driven into the edge of a sheet on the bed
        pushes the sheet along."""
        sh, _, wp = _shell(1, x1e=True, pressure=1.0e-3, bed_stiffness=2.0e9, obstacle_friction=1.0)
        _lay(sh, wp)
        top = 1.0e-3 - 0.5 * sh.plate.contact_thickness  # the bed is half the sheet's thickness under its mid-plane
        y, gap, speed = 0.1155, 0.0022, 0.05
        edge = X1E[0][0]
        xs, lead, zmax = [], [], 0.0
        for k in range(round(0.6 / sh.physics_dt)):
            t = k * sh.physics_dt
            face = edge - gap + speed * max(t - 0.1, 0.0)
            post = _box((face - 0.0015, y, top - 0.004), (0.0015, 0.0075, 0.004), (speed if t > 0.1 else 0.0, 0, 0))
            _boxes(sh, wp, [post])
            sh.step()
            pos = sh.positions()[0]
            at = pos[sh.grid.exists & (np.abs(pos[..., 1] - y) < 0.0075)]
            xs.append(float(at[:, 0].min()))
            lead.append(xs[-1] - face)
            zmax = max(zmax, float(at[:, 2].max()))
        self.assertTrue(np.isfinite(sh.u.numpy()).all())
        self.assertGreater(
            min(lead), -0.5e-3, "the post's face holds the sheet's edge: the post does not pass under it"
        )
        self.assertLess(zmax, top, "the sheet is not lifted onto the post")
        self.assertGreater(xs[-1] - xs[0], 0.8 * (0.5 * speed - gap), "the post pushed the sheet along the bed")

    def test_a_box_dropped_deep_into_the_sheet_leaves_it_finite_and_is_reported(self):
        sh, SH, wp = _shell(1)
        top, z0, depth = 0.020, 0.0212, 0.015
        _lay(sh, wp, dz=z0)
        floor = _box((0.0, 0.0, top - 0.01), (0.2, 0.2, 0.01))
        hand = _box((0.0, 0.0, z0 - depth + 0.02), (0.05, 0.05, 0.02))  # its underside `depth` below the sheet's top
        obs = np.zeros((1, SH.MAX_OBSTACLES, SH.OBSTACLE_STRIDE), np.float32)
        obs[0, 0], obs[0, 1] = floor, hand
        _set(wp, sh.obstacles, obs)
        _set(wp, sh.nobs, np.full(1, 2, np.int32), int)
        biggest, fastest = 0.0, 0.0
        for _ in range(round(0.2 / sh.physics_dt)):
            sh.step()
            out = sh.out.numpy().reshape(1, -1)
            biggest = max(biggest, float(out[0, SH.OUT_DEPTH]))
            fastest = max(fastest, float(out[0, SH.OUT_VMAX]))
        self.assertTrue(np.isfinite(sh.u.numpy()).all())
        self.assertGreater(biggest, 0.8 * depth, "the depth reading says how far into the shape the sheet was pushed")
        self.assertLess(fastest, 50.0, "a sheet pushed deep into a shape is not thrown out of it")


def _bed_limits(sh) -> np.ndarray:
    """Each node's friction limit [N, per world]: ``bed_friction`` times the bed's elastic reaction on it."""
    z = sh.positions()[..., 2]
    return sh.bed_friction * sh.bed_stiffness * np.maximum(-z, 0.0) * sh.grid.area[None]


def _slipping(sh, limits: np.ndarray) -> np.ndarray:
    """Per world, how many nodes hold their limit: the bristle's anchor stretched to it."""
    clamp = sh.clamp.numpy().reshape(sh.nworld, sh.ny, sh.nx, -1)
    force = np.hypot(clamp[..., 4], clamp[..., 5]) * sh.bed_bristle_stiffness * sh.grid.area[None]
    return ((force > 0.98 * limits) & (limits > 1.0e-3) & sh.grid.exists[None]).sum((1, 2))


def _off_rigid(a: np.ndarray, b: np.ndarray) -> float:
    """How far [m] the in-plane points ``b`` lie from the rigid move of ``a`` (a turn and a shift) that fits them best."""
    ca, cb = a.mean(0), b.mean(0)
    u, _, vt = np.linalg.svd((a - ca).T @ (b - cb))
    return float(np.linalg.norm((a - ca) @ (vt.T @ u.T).T + cb - b, axis=1).max())


class TestBedFriction(unittest.TestCase):
    """The sheet on its bed holds against an in-plane load up to ``bed_friction`` times what the bed presses it with, and
    slides past it. Nothing creeps below the limit: a creep there would be a leak in the bristle."""

    def _seated(self, nworld: int, **kw):
        sh, _, wp = _shell(nworld, x1e=True, bed_stiffness=2.0e9, **kw)
        _run(sh, wp, 0.2)
        return sh, wp

    def test_a_body_force_below_the_limit_leaves_the_seated_sheet_at_rest_and_one_above_it_slides(self):
        fractions = (0.5, 0.9, 1.3)
        sh, wp = self._seated(len(fractions), bed_friction=0.35)
        limits = _bed_limits(sh)
        load = np.zeros((sh.nworld, sh.ny, sh.nx, 3), np.float32)
        load[..., 0] = np.array(fractions)[:, None, None] * limits * sh.grid.exists[None]
        _set(wp, sh.load, load)
        ex = sh.grid.exists
        x0 = sh.positions()[..., 0][:, ex].mean(1)
        travel = {}
        for k in range(round(0.3 / sh.physics_dt)):
            sh.step()
            if k in (4, 49, 99, 149):
                travel[k] = sh.positions()[..., 0][:, ex].mean(1) - x0
        for w in (0, 1):
            self.assertLess(
                float(travel[149][w]), 3.0e-4, f"world {w}: the sheet gives by the bristle's own travel and stops"
            )
            self.assertAlmostEqual(float(travel[149][w]), float(travel[49][w]), delta=5.0e-6, msg=f"world {w} creeps")
        self.assertGreater(float(travel[149][2]), 0.1, "above the limit the sheet slides off")
        mass, force = _mass(sh), float(limits[2].sum())
        expect = 0.5 * (fractions[2] - 1.0) * force / mass * (5 * sh.physics_dt) ** 2
        self.assertAlmostEqual(
            float(travel[4][2]), expect, delta=0.25 * expect, msg="past the limit it is the excess that accelerates it"
        )

    def test_a_point_load_is_held_by_the_whole_bed_until_it_passes_the_sum_of_the_limits(self):
        """0.5 mm steel is stiff in its plane, so a load at one spot spreads over the whole seated sheet: no node reaches
        its own limit while the load is under their sum, and past the sum the sheet slides as one piece."""
        loads = (100.0, 200.0, 300.0)
        sh, wp = self._seated(len(loads), bed_friction=0.35)
        limits = _bed_limits(sh)
        total = float(limits[0].sum())
        self.assertLess(loads[1], total, "the loads held are under the sum of the limits")
        self.assertGreater(loads[2], total, "the last load is past it")
        j, i = sh.ny // 2, sh.nx // 2
        load = np.zeros((sh.nworld, sh.ny, sh.nx, 3), np.float32)
        load[:, j - 1 : j + 2, i - 1 : i + 2, 0] = np.array(loads)[:, None, None] / 9.0
        _set(wp, sh.load, load)
        ex = sh.grid.exists
        xy0 = sh.positions()[:, ex, :2]
        seen = {}
        for k in range(round(0.4 / sh.physics_dt)):
            sh.step()
            if k in (9, 49, 199):
                seen[k] = (sh.positions()[:, ex, :2], _slipping(sh, limits))
        for w in (0, 1):
            travel = {k: float((seen[k][0][w, :, 0] - xy0[w, :, 0]).mean()) for k in (49, 199)}
            self.assertLess(travel[199], 5.0e-4, f"{loads[w]:g} N is held")
            self.assertAlmostEqual(travel[199], travel[49], delta=5.0e-6, msg=f"{loads[w]:g} N creeps")
            self.assertEqual(int(seen[199][1][w]), 0, f"{loads[w]:g} N: a node reached its own limit")
        xy = seen[9][0][2]
        self.assertGreater(float((xy[:, 0] - xy0[2, :, 0]).mean()), 0.01, f"{loads[2]:g} N slides the sheet")
        self.assertLess(_off_rigid(xy0[2], xy), 1.0e-4, "it slides as one piece: no node leaves a rigid move by 0.1 mm")

    def test_with_no_friction_a_load_accelerates_the_sheet_freely(self):
        sh, wp = self._seated(1, bed_friction=0.0)
        load = np.zeros((1, sh.ny, sh.nx, 3), np.float32)
        load[..., 0] = 50.0 * sh.grid.area[None] / sh.grid.area.sum() * sh.grid.exists[None]
        _set(wp, sh.load, load)
        ex = sh.grid.exists
        x0 = sh.positions()[..., 0][:, ex].mean(1)
        _run(sh, wp, 0.02)
        expect = 0.5 * 50.0 / _mass(sh) * 0.02**2
        self.assertAlmostEqual(float(sh.positions()[..., 0][:, ex].mean(1)[0] - x0[0]), expect, delta=0.05 * expect)


class TestWorldsAreIndependent(unittest.TestCase):
    """A world is its own: the same inputs give the same sheet in every world, and what a neighbour does changes nothing.
    Each world's lift is a pair on the lip pulling off the seated sheet while a body force drags it along the bed, so the
    magnet, the bed's friction, the bristle's anchors and the pad's hold are all in play."""

    LIFT = 0.004
    """The pads' lift speed [m/s]."""

    def _lift(self, ys, speeds, seconds: float = 0.15):
        sh, _, wp = _shell(len(ys), x1e=True, bed_stiffness=2.0e9, bed_friction=0.35)
        _run(sh, wp, 0.2)
        load = np.zeros((sh.nworld, sh.ny, sh.nx, 3), np.float32)
        load[..., 0] = 20.0 * sh.grid.area[None] / sh.grid.area.sum() * sh.grid.exists[None]
        _set(wp, sh.load, load)
        bite = 0.005
        half = (0.5 * (bite + 0.005), 0.018)
        xcen = LIP_FRONT - bite + half[0]
        dt = sh.physics_dt
        for k in range(round(seconds / dt)):
            t = k * dt
            pair = np.stack(
                [_pair((xcen, y, v * t), half, 100.0, 1.4, vel=(0.0, 0.0, v)) for y, v in zip(ys, speeds, strict=True)]
            )
            _set(wp, sh.pair, pair.astype(np.float32))
            sh.step()
        return sh.positions()[:, sh.grid.exists], sh.out.numpy().reshape(len(ys), -1).astype(float)

    def test_identical_worlds_end_alike(self):
        pos, out = self._lift((0.0, 0.0, 0.0), (self.LIFT,) * 3)
        lift = float(pos[0, :, 2].max())
        self.assertGreater(lift, 0.3 * self.LIFT * 0.15, "the pads lifted the sheet")
        for w in (1, 2):
            self.assertLess(float(np.abs(pos[w] - pos[0]).max()), 1.0e-6, f"world {w}'s nodes")
            self.assertLess(
                float(np.abs(out[w] - out[0]).max()), 1.0e-3 * float(np.abs(out[0]).max()), f"world {w}'s outputs"
            )

    def test_a_world_is_not_changed_by_what_its_neighbour_does(self):
        alone, out_alone = self._lift((0.0,), (self.LIFT,))
        pos, out = self._lift((0.0, 0.110, -0.05), (self.LIFT, 2.0 * self.LIFT, 0.0))
        self.assertGreater(float(np.abs(pos[1] - pos[0]).max()), 1.0e-4, "the neighbours were doing something else")
        self.assertLess(float(np.abs(pos[0] - alone[0]).max()), 1.0e-6)
        self.assertLess(float(np.abs(out[0] - out_alone[0]).max()), 1.0e-3 * float(np.abs(out_alone[0]).max()))


class TestTopBand(unittest.TestCase):
    """The membrane's fastest in-plane mode, a checkerboard of the nodes' x velocities, rings at tens of kHz and nothing
    physical feeds it: the step takes it out and nothing in the step may pump it. In the routine's release the casings'
    contact on the lip nodes the pads hold once did, until the lip's corners ran at 20 to 230 m/s with a few mJ of peel
    energy to give them."""

    AMPLITUDE = 5.0
    """The checkerboard's x velocity [m/s]."""

    def _ring(self, **kw) -> float:
        """The most the checkerboard carries of the sheet's x velocity over the 2nd to 5th steps in the air, of what it began with."""
        sh, _, wp = _shell(1, x1e=True, **kw)
        _lay(sh, wp, dz=0.05)
        sign = (-1.0) ** (np.add.outer(np.arange(sh.ny), np.arange(sh.nx)))
        v = np.zeros((1, sh.ny, sh.nx, 3), np.float32)
        v[0, ..., 0] = self.AMPLITUDE * sign * sh.grid.exists
        _set(wp, sh.v, v)
        share = []
        for _ in range(5):
            sh.step()
            vx = sh.v.numpy().reshape(sh.ny, sh.nx, 3)[..., 0]
            share.append(abs(float((vx * sign * sh.grid.exists).sum())) / (self.AMPLITUDE * sh.grid.exists.sum()))
        return max(share[1:])

    def test_the_fastest_in_plane_mode_dies_out(self):
        self.assertLess(self._ring(), 0.01, "the step takes the mode out within a few steps")

    SEED = 0.01
    """The x velocity of the checkerboard on the lifted lip [m/s]."""

    def _lifted_lip(self, **kw):
        """A lip held in the pads, turned 15 degrees and clear of the bed, with a casing (a finger's foam face) pressed 2 mm into
        its core on each side, the sheet seeded with a 1 cm/s checkerboard."""
        sh, SH, wp = _shell(1, x1e=True, gravity=(0.0, 0.0, 0.0), **kw)
        th, zc, bite, press = math.radians(15.0), 0.3, 0.005, 2.0e-3
        c = np.array([LIP_FRONT, 0.0, zc])
        n, e1, e2 = (
            np.array([-math.sin(th), 0.0, math.cos(th)]),
            np.array([math.cos(th), 0.0, math.sin(th)]),
            np.array([0.0, 1.0, 0.0]),
        )
        rest = sh.positions()[0]
        turn = np.array([e1, e2, n]).T
        _set(wp, sh.u, c + (rest + np.array([0.0, 0.0, zc]) - c) @ turn.T - rest, wp.float64)
        hx = 0.5 * bite + 0.0025
        pair = _pair(c, (hx, 0.018), 100.0, 1.4)
        pair[3:12] = (*n, *e1, *e2)
        obs = np.zeros((1, SH.MAX_OBSTACLES, SH.OBSTACLE_STRIDE), np.float32)
        for row, side in enumerate((-1.0, 1.0)):
            # 36 mm across, from 20 mm behind the lip's front to 20 mm past it, 20 mm thick; the face stands half the sheet's
            # thickness less ``press`` from its mid-plane, the foam's own give ahead of that
            half = np.array([0.020, 0.018, 0.010])
            centre = c + n * side * (0.5 * sh.plate.contact_thickness - press + half[2])
            o = obs[0, row]
            corners = np.array(
                [
                    centre + e1 * a * half[0] + e2 * b * half[1] + n * g * half[2]
                    for a in (-1, 1)
                    for b in (-1, 1)
                    for g in (-1, 1)
                ]
            )
            o[0:6] = (*np.ravel(np.column_stack([corners.min(0), corners.max(0)])),)
            o[6], o[7], o[15] = 0, 6, 2.5e7
            for q, (axis, h) in enumerate(((e1, half[0]), (e2, half[1]), (n, half[2]))):
                for k, sg in enumerate((1.0, -1.0)):
                    o[16 + 8 * q + 4 * k : 19 + 8 * q + 4 * k], o[19 + 8 * q + 4 * k] = (
                        sg * axis,
                        sg * axis @ centre + h,
                    )
        _set(wp, sh.obstacles, obs)
        _set(wp, sh.nobs, np.full(1, 2, np.int32), int)
        _set(wp, sh.pair, pair[None])
        v = np.zeros((1, sh.ny, sh.nx, 3), np.float32)
        v[0, ..., 0] = self.SEED * (-1.0) ** np.add.outer(np.arange(sh.ny), np.arange(sh.nx)) * sh.grid.exists
        _set(wp, sh.v, v)
        return sh, SH

    def _lifted_lip_peak_speed(self, **kw) -> float:
        """The fastest node [m/s] over 0.4 s of the lifted lip."""
        sh, SH = self._lifted_lip(**kw)
        peak = 0.0
        for _ in range(200):
            sh.step()
            peak = max(peak, float(sh.out.numpy().reshape(1, -1)[0, SH.OUT_VMAX]))
        return peak

    def test_a_casing_pressed_on_a_lifted_lip_the_pads_hold_does_not_ring_it(self):
        """A stiff contact on the nodes the pads hold once took the checkerboard from 1 cm/s to 0.67 m/s in 0.4 s."""
        self.assertLess(self._lifted_lip_peak_speed(), 10.0 * self.SEED)


if __name__ == "__main__":
    unittest.main()
