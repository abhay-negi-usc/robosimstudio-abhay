# SPDX-License-Identifier: Apache-2.0
"""The plate's sheet touches the world in its own shape, both ways, under the pads of
``examples/03_materials/15_magnetic_plate.py``.

* A lip lifted up into a shelf 4 mm over it stays under the shelf: the shelf takes the sheet's push, and the pads,
  which must now hold the sheet down against it as well, pull that much harder.
* A carried plate driven sideways into a wall stops at it: the wall takes the push, and the pads drive on past where
  the plate's edge stays, but for the few millimetres the push sinks it in: the wall's share on the plate's body is
  as stiff as that body's mass takes in one physics step.
* A plate carried by a pinch along its whole front edge sags at its far edge as a clamped cantilever does,
  ``q L^4 / 8 D``.
* A plate peeled by its whole front edge off a strong magnet bends past a slope of 0.25 before it lets go; lifted
  clear, its curl springs back and it sags as that cantilever, tilted, still in the elements: they follow the sheet.
* A lip peeled 30 mm and let go by the top pad rests on the bottom one, pressing it with about what the pads held it
  up with; with the bottom pad withdrawn the plate lies flat on its seat again.
* The top pad closed again on that resting lip grips it where it lies: the sheet does not jump, and lifting peels on.
* Opening the top pad on that peeled lip does not jolt the pads: in no substep do they feel twice what they held the
  lip up with (the jolt was over 15 times it).
"""

from __future__ import annotations

import importlib.util
import unittest
from pathlib import Path

import numpy as np
import warp as wp

TIER = "medium"
"""Builds and steps scenes on the GPU."""

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "03_materials" / "15_magnetic_plate.py"

SHELF_GAP = 0.004
"""How far the shelf's underside stands over the plate's top face [m]."""
SHELF_Y = (-0.115, -0.075)
"""The strip of the plate the shelf covers [m]: from 5.6 mm behind the pads' inner faces, 40 mm deep."""
WALL_X = 0.16
"""The wall's face [m]: 31.5 mm off the plate's side edge."""
PEEL = 0.03
"""How far the pads lift the lip before the top one lets go [m]: the routine's first lift."""


@wp.kernel
def _drive_to(
    body_q: wp.array[wp.transform],
    body_qd: wp.array[wp.spatial_vector],
    body_mass: wp.array[float],
    top: int,
    bot: int,
    target: wp.array[float],
    plate_y: float,
    dt: float,
    grip: float,
    half_pad: float,
    tilt_stiffness: float,
    body_f: wp.array[wp.spatial_vector],
):
    # The example's pad drive with the pads' common height and their gap set from outside, ``target`` (centre, gap):
    # the gap's drive limited to ``grip``, x, y and the pads' orientation held by springs.
    qt, qb = body_q[top], body_q[bot]
    pt, pb = wp.transform_get_translation(qt), wp.transform_get_translation(qb)
    vt, vb = wp.spatial_top(body_qd[top]), wp.spatial_top(body_qd[bot])
    mass = body_mass[top]
    omega = 0.5 / dt
    kc = 2.0 * mass * omega * omega * 0.2
    fc = kc * (target[0] - 0.5 * (pt[2] + pb[2])) - 2.0 * wp.sqrt(kc * 2.0 * mass) * 0.5 * (vt[2] + vb[2])
    kg = 0.5 * mass * omega * omega * 1.2
    fg = kg * (target[1] - (pt[2] - pb[2])) - 2.0 * wp.sqrt(kg * 0.5 * mass) * (vt[2] - vb[2])
    fg = wp.min(wp.max(fg, -grip), grip)
    kx = mass * omega * omega * 0.2
    cx = 2.0 * wp.sqrt(kx * mass)
    ft = wp.vec3(-kx * pt[0] - cx * vt[0], kx * (plate_y - pt[1]) - cx * vt[1], 0.5 * fc + fg + mass * 9.81)
    fb = wp.vec3(-kx * pb[0] - cx * vb[0], kx * (plate_y - pb[1]) - cx * vb[1], 0.5 * fc - fg + mass * 9.81)
    ixy = mass * (0.0079 * 0.0079 + 4.0 * half_pad * half_pad) / 12.0
    inertia = wp.vec3(ixy, ixy, mass * (0.0198 * 0.0198 + 0.0079 * 0.0079) / 12.0)
    for k in range(2):
        b = top
        f = ft
        qr = wp.transform_get_rotation(qt)
        if k == 1:
            b = bot
            f = fb
            qr = wp.transform_get_rotation(qb)
        om = wp.spatial_bottom(body_qd[b])
        rv = wp.vec3(qr[0], qr[1], qr[2]) * (2.0 * wp.sign(qr[3]))
        tq = wp.vec3(0.0)
        for i in range(3):
            ct = 2.0 * wp.sqrt(tilt_stiffness * inertia[i])
            tq[i] = -(tilt_stiffness * rv[i] + (ct + dt * tilt_stiffness) * om[i]) / (
                1.0 + dt * ct / inertia[i] + dt * dt * tilt_stiffness / inertia[i]
            )
        body_f[b] = body_f[b] + wp.spatial_vector(f, tq)


@wp.kernel
def _peak_z(
    total: wp.array2d[float],
    substeps: int,
    seen: wp.array[int],
    before: wp.array[float],
    peak: wp.array[float],
):
    # Once a substep, after the drive's sensor: how much of ``total``'s z (the sum of the control step's substeps) this
    # substep added, its largest size since the caller last zeroed ``peak``. ``total`` starts at zero each control step.
    if seen[0] % substeps == 0:
        before[0] = 0.0
    seen[0] = seen[0] + 1
    now = total[0, 2]
    peak[0] = wp.max(peak[0], wp.abs(now - before[0]))
    before[0] = now


def _peak(drive, substeps):
    """The most the drive's reading of z moved in one substep since the caller last zeroed the returned device array
    ``(1,)``, one world."""
    from robosimstudio.core.schedule import Stage

    seen = wp.zeros(1, dtype=int, device=drive.device)
    before = wp.zeros(1, dtype=float, device=drive.device)
    peak = wp.zeros(1, dtype=float, device=drive.device)

    def stage(state, dt) -> None:
        del state, dt
        wp.launch(
            _peak_z, dim=1, device=drive.device, inputs=[drive.total, substeps, seen, before, peak]
        )  # fmt: skip

    drive.sim.pipeline.schedule.add(Stage(name="pads-peak", fn=stage, phase="post_solve"))
    drive.sim.pipeline.invalidate_graph()
    return peak


def _target_drive(ex, sim):
    """The example's pads and sensor, driven to a centre height and a gap the test sets, in one world."""

    class Drive(ex.PadDrive):
        def _drive_stage(self, state, dt) -> None:
            wp.launch(
                _drive_to, dim=1, device=self.device,
                inputs=[
                    state.body_q, state.body_qd, self.sim.pipeline.model.body_mass, self.top, self.bot, self.target,
                    self.plate_y, float(dt), ex.GRIP_FORCE, ex.PAD_HALF[2], self.tilt, state.body_f,
                ],
            )  # fmt: skip

    drive = Drive(sim, np.array([0.0]))
    drive.target = wp.zeros(2, dtype=float, device=drive.device)
    return drive


def _example():
    spec = importlib.util.spec_from_file_location("magnetic_plate_contact_example", EXAMPLE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _build(ex, *, shelf: bool = False, wall: bool = False, pressure: float | None = None):
    """The example's scene, with a shelf over the front strip or a wall beside the plate, and its magnet's pressure."""
    import robosimstudio as rss
    from robosimstudio_materials.magnetic_plate import MagnetSpec

    scene = rss.Scene(cell="void", physics=rss.MUJOCO_500HZ, name="magnetic_plate_contact")
    bed_half_y = 0.5 * ex.SIDE - 0.5 * ex.OVERHANG
    scene.add(
        rss.slab(
            name="bed",
            half=(0.5 * ex.SIDE, bed_half_y, 0.5 * ex.BED_TOP),
            at=(0.0, 0.5 * ex.OVERHANG, 0.5 * ex.BED_TOP),
        )
    )
    magnet = {} if pressure is None else {"magnet": MagnetSpec(pressure=pressure)}
    scene.add(
        rss.magnetic_plate(
            name="plate",
            at=(0.0, 0.0, ex.BED_TOP + 0.5 * ex.THICK),
            friction=1.0,
            fingers=("pad_top", "pad_bottom"),
            **magnet,
        )
    )
    for name, z in (("pad_top", ex.PAD_TOP_Z), ("pad_bottom", ex.PAD_BOTTOM_Z)):
        scene.add(
            rss.box(
                name=name, half=ex.PAD_HALF, at=(0.0, ex.PAD_Y, z), mass=ex.PAD_MASS, friction=1.0, contact_gap=2e-4
            )
        )
    if shelf:
        bottom = ex.BED_TOP + ex.THICK + SHELF_GAP
        scene.add(
            rss.slab(
                name="shelf",
                half=(0.14, 0.5 * (SHELF_Y[1] - SHELF_Y[0]), 0.005),
                at=(0.0, 0.5 * (SHELF_Y[0] + SHELF_Y[1]), bottom + 0.005),
            )
        )
    if wall:
        scene.add(rss.slab(name="wall", half=(0.02, 0.2, 0.2), at=(WALL_X + 0.02, 0.0, 0.3)))
    return scene.build(num_worlds=1)


def _peel_and_let_go(ex, sim, drive, then, sheets=None):
    """Pinch the lip, lift it ``PEEL``, open the top pad 10 mm with the bottom one held, and rest; then ``then``, a
    list of (seconds, (bottom pad's height, gap) at its end), each a ramp from the last. Per control step: the time,
    the mode, what the pads feel (the drive's reading, z, up on the pads, the step's mean), what the sheet pressed on the
    bottom pad (z), and the most the pads felt in one of its substeps; and the sheet's nodes into ``sheets``, if
    given."""
    plate = sim["plate"].entity
    substeps = int(sim.pipeline.substeps)
    dt = substeps * 2e-3
    closed = 0.5 * ex.THICK + ex.PAD_HALF[2]
    z0 = drive.plate_z
    pinch = 2.0 * closed - 0.01  # 10 mm past the faces: the grip's force limit holds it
    bottom = z0 - closed
    legs = [
        (ex.CLOSE_TIME, (bottom, pinch)),
        (ex.DWELL_TIME, (bottom, pinch)),
        (PEEL / ex.LIFT_SPEED, (bottom + PEEL, pinch)),
        (0.3, (bottom + PEEL, pinch)),
        (0.3, (bottom + PEEL, 2.0 * closed + 0.01)),  # the top pad 10 mm off the sheet
        (0.4, (bottom + PEEL, 2.0 * closed + 0.01)),
        *then,
    ]
    start = (bottom - ex.OPEN_GAP, 2.0 * (closed + ex.OPEN_GAP))  # where the drive stood the pads
    bot_shape = _shape(sim, "pad_bottom")
    peak = _peak(drive, substeps)
    log, t = [], 0.0
    for seconds, end in legs:
        n = max(int(round(seconds / dt)), 1)
        for k in range(n):
            u = (k + 1) / n
            zb, gap = (start[i] + (end[i] - start[i]) * u for i in range(2))
            drive.target.assign(np.array([zb + 0.5 * max(gap, 2.0 * closed), gap], np.float32))
            sim.run(1)
            t += dt
            reading = drive.read(substeps)
            contacts = plate.contacts()
            on = contacts["shape"][0] == bot_shape
            mode = int(plate.readings()["mode"][0])
            most = float(peak.numpy()[0])
            peak.zero_()
            log.append((t, mode, -float(reading[0, 2]), float(contacts["pressed"][0][on, 2].sum()), most))
            if sheets is not None:
                sheets.append(sim["plate"].sheet()[0].copy())
        start = end
    return np.array(log)


def _shape(sim, name: str) -> int:
    return next(s for s, label in enumerate(sim.pipeline.model.shape_label) if str(label).endswith(name))


def _off_tangent(sim, plate) -> float:
    """How far the far edge's middle node stands below the tangent of the clamped lines (the pinch line and the one
    beside it) at the middle of a pinch along the front edge, along the tangent's normal [m]: the cantilever's sag,
    negative for a curl up."""
    grid = plate.fe.grid
    index = -np.ones(grid.code.shape, int)
    index[grid.exists] = np.arange(int(grid.exists.sum()))
    nodes = sim["plate"].sheet()[0]
    rows = sorted(set(np.nonzero(plate.fe.hold.numpy()[0] > 1.5)[0].tolist()))
    mid = grid.code.shape[1] // 2
    root, next_, far = (nodes[index[j, mid]] for j in (*rows, grid.code.shape[0] - 1))
    along = (next_ - root) / np.linalg.norm(next_ - root)
    normal = np.cross([1.0, 0.0, 0.0], along)
    return float(np.dot(next_ - far, normal))


class TestContact(unittest.TestCase):
    def test_a_lip_lifted_into_a_shelf_stays_under_it_and_the_pads_feel_it(self):
        ex = _example()
        lift_time = ex.CLOSE_TIME + ex.DWELL_TIME + 0.5  # 10 mm of lift: the strip would rise past the shelf
        felt, pushed = {}, []
        for shelf in (False, True):
            sim = _build(ex, shelf=shelf)
            drive = ex.PadDrive(sim, np.array([0.0]))
            plate = sim["plate"].entity
            substeps = int(sim.pipeline.substeps)
            lift = []
            for k in range(int(lift_time / (substeps * 2e-3))):
                sim.run(1)
                reading = drive.read(substeps)
                if (k + 1) * substeps * 2e-3 > lift_time - 0.1:
                    lift.append(-float(reading[0, 2]))
                    if shelf:
                        contacts = plate.contacts()
                        on_shelf = contacts["shape"][0] == _shape(sim, "shelf")
                        pushed.append(contacts["force"][0][on_shelf].sum(axis=0))
            felt[shelf] = float(np.mean(lift))
            readings = plate.readings()
            self.assertEqual(int(readings["mode"][0]), 1)
            self.assertEqual(int(readings["faults"][0]), 0)
        nodes = sim["plate"].sheet()[0]
        under = (nodes[:, 1] > SHELF_Y[0]) & (nodes[:, 1] < SHELF_Y[1])
        top = nodes[under, 2] + 0.5 * plate.spec.plate.contact_thickness
        self.assertLess(float(top.max()), ex.BED_TOP + ex.THICK + SHELF_GAP + 3.0e-4, "the sheet stays under the shelf")
        up = float(np.mean(pushed, axis=0)[2])
        self.assertGreater(up, 5.0, "the sheet pushes the shelf up")
        self.assertEqual(int(readings["contact_shape"][0]), _shape(sim, "shelf"))
        # the pads hold the sheet down against the shelf too: they pull up harder by much of what the shelf takes, the
        # magnet the rest (the strip pressed down lays more of the sheet on it, and the pads' faces hold the lip's
        # slope)
        extra = felt[True] - felt[False]
        self.assertGreater(extra, 0.4 * up, "the pads feel the shelf")
        self.assertLess(extra, 1.3 * up)

    def test_a_carried_plate_driven_into_a_wall_stops_at_it(self):
        ex = _example()
        ex.LIFT_SPEED = 0.1  # off the bed before the sheet, slowed by its mass scale, can follow it down
        sim = _build(ex, wall=True, pressure=1.0e3)
        drive = ex.PadDrive(sim, np.array([0.0]))
        plate = sim["plate"].entity
        substeps = int(sim.pipeline.substeps)
        wall = _shape(sim, "wall")
        target, carried, edge, pushed = 0.0, None, [], []
        for k in range(int(2.6 / (substeps * 2e-3))):
            if carried is None and int(plate.readings()["mode"][0]) == 4:
                carried = k
            if carried is not None and k > carried + 10:
                target = min(target + 0.002, 0.045)  # the pads would put the plate's edge 13.5 mm into the wall
                drive.where.assign(np.array([target], np.float32))
            sim.run(1)
            drive.read(substeps)
            edge.append(float(sim["plate"].sheet()[0][:, 0].max()))
            contacts = plate.contacts()
            pushed.append(float(contacts["force"][0][contacts["shape"][0] == wall].sum(axis=0)[0]))
        readings = plate.readings()
        self.assertIsNotNone(carried, "the plate is carried")
        self.assertEqual(int(readings["mode"][0]), 4)
        self.assertEqual(int(readings["faults"][0]), 0)
        self.assertEqual(int(readings["contact_shape"][0]), wall)
        force, sunk = float(np.mean(pushed[-10:])), float(np.mean(edge[-10:])) - WALL_X
        self.assertGreater(force, 30.0, "the sheet pushes the wall")
        # the pads drive on to 13.5 mm past the face; the edge gives under them only as far as P's mass over a
        # physics step lets the contact's share on it be stiff: over 15 kN/m (the scene's rigid contacts: 60)
        self.assertLess(sunk, force / 1.5e4, "and stops at it")
        self.assertLess(max(edge), WALL_X + 0.01, "even as it strikes it")

    def test_a_plate_carried_by_its_whole_edge_sags_as_a_cantilever(self):
        ex = _example()
        ex.LIFT_SPEED = 0.1
        ex.PAD_HALF = (0.5 * ex.SIDE, ex.PAD_HALF[1], ex.PAD_HALF[2])  # the pads span the front edge
        sim = _build(ex, pressure=1.0e3)
        drive = ex.PadDrive(sim, np.array([0.0]))
        plate = sim["plate"].entity
        substeps = int(sim.pipeline.substeps)
        for _ in range(int(2.5 / (substeps * 2e-3))):
            sim.run(1)
            drive.read(substeps)
        readings = plate.readings()
        self.assertEqual(int(readings["mode"][0]), 4)
        self.assertEqual(int(readings["beyond_model"][0]), 0)
        fe, p = plate.fe, plate.spec.plate
        w, hold = fe.w.numpy()[0], fe.hold.numpy()[0]
        _, Y = fe.grid.node_coordinates()
        rows = sorted(set(np.nonzero(hold > 1.5)[0].tolist()))
        self.assertEqual(len(rows), 2, "the pinch line and the one beside it are clamped")
        self.assertEqual(int((hold[rows] > 1.5).sum()), 2 * fe.nx, "along the whole edge")
        j0, j1 = rows
        far = fe.ny - 1
        # the sag below the clamp's tangent, against the clamped cantilever's from the clamp's middle line
        slope = (w[j1] - w[j0]) / (Y[j1, 0] - Y[j0, 0])
        sag = w[j1] + slope * (Y[far, 0] - Y[j1, 0]) - w[far]
        span = Y[far, 0] - 0.5 * (Y[j0, 0] + Y[j1, 0])
        q = p.density * p.thickness * 9.81
        np.testing.assert_allclose(sag[fe.nx // 2], q * span**4 / (8.0 * p.bending_stiffness), rtol=0.1)

    def test_a_plate_peeled_into_a_curl_and_lifted_clear_springs_back_and_sags_as_a_cantilever(self):
        from scipy.spatial.transform import Rotation

        ex = _example()
        ex.LIFT_SPEED = 0.1
        ex.PAD_HALF = (0.5 * ex.SIDE, ex.PAD_HALF[1], ex.PAD_HALF[2])  # the pads span the front edge
        sim = _build(ex, pressure=2.0e4)  # strong enough to bend the sheet past 0.25 before it lets go
        drive = ex.PadDrive(sim, np.array([0.0]))
        plate = sim["plate"].entity
        substeps = int(sim.pipeline.substeps)
        steepest, curl = 0.0, None
        for _ in range(int(2.5 / (substeps * 2e-3))):
            sim.run(1)
            drive.read(substeps)
            mode = int(plate.readings()["mode"][0])
            if mode == 1:
                # the sheet's slope along the peel in P's frame, the pads': where it leaves them, it is the steepest
                q = sim.pipeline.state_0.body_q.numpy()[plate.body]
                local = Rotation.from_quat(q[3:]).inv().apply(sim["plate"].sheet()[0] - q[:3])
                steps = np.diff(local.reshape(-1, plate.fe.grid.code.shape[1], 3), axis=0)
                steepest = max(steepest, float(np.abs(steps[..., 2] / steps[..., 1]).max()))
            # the clamp is laid in the substep after the one that turns the mode to CARRIED, so a run that ends on that
            # substep reads the mode with no clamped line yet
            if mode == 4 and curl is None and (plate.fe.hold.numpy()[0] > 1.5).any():
                curl = _off_tangent(sim, plate)
        readings = plate.readings()
        self.assertGreater(steepest, 0.25, "the peel bent the sheet past a slope of 0.25 in the pads' frame")
        self.assertIsNotNone(curl, "the plate is carried")
        self.assertEqual(int(readings["mode"][0]), 4)
        self.assertEqual(int(readings["beyond_model"][0]), 0, "the elements still describe it")
        self.assertEqual(int(readings["faults"][0]), 0)
        self.assertLess(curl, 0.0, "it left the bed curled up off the clamp's tangent")
        # sprung back: it hangs below the clamp's tangent as a cantilever under the weight's share across it
        fe, p = plate.fe, plate.spec.plate
        _, Y = fe.grid.node_coordinates()
        rows = sorted(set(np.nonzero(fe.hold.numpy()[0] > 1.5)[0].tolist()))
        span = Y[-1, 0] - 0.5 * (Y[rows[0], 0] + Y[rows[1], 0])
        nodes = sim["plate"].sheet()[0].reshape(-1, fe.grid.code.shape[1], 3)[:, fe.grid.code.shape[1] // 2]
        along = (nodes[rows[1]] - nodes[rows[0]]) / np.linalg.norm(nodes[rows[1]] - nodes[rows[0]])
        q = p.density * p.thickness * 9.81 * np.sqrt(1.0 - along[2] ** 2)
        np.testing.assert_allclose(_off_tangent(sim, plate), q * span**4 / (8.0 * p.bending_stiffness), rtol=0.1)

    def test_a_peeled_lip_let_go_rests_on_the_pad_under_it_and_seats_when_the_pad_is_withdrawn(self):
        ex = _example()
        sim = _build(ex)
        drive = _target_drive(ex, sim)
        plate = sim["plate"].entity
        closed = 0.5 * ex.THICK + ex.PAD_HALF[2]
        withdrawn = drive.plate_z - closed - 0.04  # the bottom pad 40 mm under the plate's seat
        apart = 2.0 * closed + 0.05  # the top pad 20 mm over the plate's seat at the end
        log = _peel_and_let_go(ex, sim, drive, [(0.8, (withdrawn, apart)), (0.5, (withdrawn, apart))])
        t, mode, held, pressed, _ = log.T
        lifted = ex.CLOSE_TIME + ex.DWELL_TIME + PEEL / ex.LIFT_SPEED + 0.3
        holding = float(np.mean(held[(t > lifted - 0.1) & (t <= lifted)]))
        rest = (t > lifted + 0.5) & (t <= lifted + 0.7)
        self.assertTrue(np.all(mode[(t > lifted - 0.1) & (t <= lifted)] == 1), "the pads held the lip")
        self.assertGreater(holding, 2.0, "up against the magnet")
        self.assertTrue(np.all(mode[rest] == 5), "let go, the plate is released, not seated")
        # it rests on the bottom pad (the sheet presses it down) with about what the pads held it up with
        np.testing.assert_allclose(-np.mean(pressed[rest]), holding, rtol=0.3)
        readings = plate.readings()
        self.assertEqual(int(readings["mode"][0]), 0, "the pad withdrawn, the plate is seated")
        self.assertEqual(int(readings["faults"][0]), 0)
        nodes = sim["plate"].sheet()[0]
        np.testing.assert_allclose(nodes[:, 2], ex.BED_TOP + 0.5 * ex.THICK, atol=1.0e-4, err_msg="flat on its seat")

    def test_a_released_lip_closed_on_again_is_gripped_where_it_lies_and_lifting_peels_on(self):
        ex = _example()
        sim = _build(ex)
        drive = _target_drive(ex, sim)
        plate = sim["plate"].entity
        closed = 0.5 * ex.THICK + ex.PAD_HALF[2]
        bottom = drive.plate_z - closed + PEEL
        pinch = 2.0 * closed - 0.01
        sheets = []
        log = _peel_and_let_go(
            ex, sim, drive, [(0.3, (bottom, pinch)), (0.2, (bottom, pinch)), (0.5, (bottom + 0.01, pinch))], sheets
        )
        _, mode, held, _, _ = log.T
        released = np.flatnonzero(mode == 5)
        self.assertGreater(len(released), 0, "let go, the plate was released")
        again = int(released[-1]) + 1
        self.assertEqual(int(mode[again]), 1, "closed on again, it is gripped")
        # P moved onto the sheet in one step and the elements re-expressed in its frame: the sheet stays where it lay
        jump = np.linalg.norm(sheets[again + 1] - sheets[again - 1], axis=1).max()
        self.assertLess(jump, 2.0e-3, "the sheet does not jump")
        readings = plate.readings()
        self.assertIn(int(readings["mode"][0]), (1, 4), "lifted on, it stays in the pads")
        self.assertEqual(int(readings["faults"][0]), 0)
        lifted = np.max(sheets[-1][:, 2]) - np.max(sheets[again + 1][:, 2])
        self.assertGreater(lifted, 5.0e-3, "and the lip rises with them")
        self.assertGreater(float(np.mean(held[-5:])), 0.5, "the pads carry it")

    def test_opening_the_jaws_on_a_peeled_plate_does_not_jolt_the_wrist(self):
        ex = _example()
        sim = _build(ex)
        drive = _target_drive(ex, sim)
        closed = 0.5 * ex.THICK + ex.PAD_HALF[2]
        rest = (drive.plate_z - closed + PEEL, 2.0 * closed + 0.01)
        log = _peel_and_let_go(ex, sim, drive, [(0.5, rest)])
        t, mode, held, _, most = log.T
        opening = ex.CLOSE_TIME + ex.DWELL_TIME + PEEL / ex.LIFT_SPEED + 0.3
        holding = (t > opening - 0.3) & (t <= opening)
        self.assertTrue(np.all(mode[holding] == 1), "the pads held the lip")
        self.assertTrue(np.all(mode[-10:] == 5), "and let it go onto the bottom pad")
        lift = float(np.mean(held[holding]))
        self.assertGreater(lift, 2.0, "up against the magnet")
        # from the top pad's first move on, the lip settling onto the bottom pad puts no substep's twice that lift on it
        jolt = float(most[t > opening].max())
        self.assertLess(jolt, 2.0 * lift, f"the pads held {lift:.1f} N and felt {jolt:.1f} N")


class TestDrawn(unittest.TestCase):
    def test_the_plate_is_drawn_as_the_bent_sheet_and_not_as_its_proxy_boxes(self):
        import newton

        from robosimstudio.core.render.deformables import deformable_drawables

        ex = _example()
        sim = _build(ex)
        drive = _target_drive(ex, sim)
        sheets = []
        _peel_and_let_go(ex, sim, drive, [], sheets)
        nodes = sim["plate"].sheet()[0]
        self.assertGreater(float(np.ptp(nodes[:, 2])), 5.0e-3, "the sheet is bent")
        drawn = deformable_drawables(sim.model, sim.scene.handles.deformables)
        self.assertEqual(len(drawn.meshes), 1, "one mesh, the sheet")
        mesh = drawn.meshes[0]
        particle_q = sim.state.particle_q.numpy()
        np.testing.assert_allclose(mesh.positions(particle_q), nodes, atol=1.0e-5)
        self.assertEqual(mesh.triangles.max() + 1, len(nodes), "every node is on a triangle")
        flat = np.cross(
            nodes[mesh.triangles[:, 1]] - nodes[mesh.triangles[:, 0]],
            nodes[mesh.triangles[:, 2]] - nodes[mesh.triangles[:, 0]],
        )
        self.assertGreater(float(np.mean(flat[:, 2] > 0.0)), 0.99, "the triangles face up")
        # nothing steps or collides with the sheet's particles, and the proxy's boxes are not drawn
        flags = sim.model.particle_flags.numpy()[mesh.particles]
        self.assertFalse(np.any(flags & int(newton.ParticleFlags.ACTIVE)))
        plate = sim["plate"].entity
        shape_flags = sim.model.shape_flags.numpy()[plate._model_shapes()]
        self.assertFalse(np.any(shape_flags & int(newton.ShapeFlags.VISIBLE)), "the proxy's boxes are not drawn")


if __name__ == "__main__":
    unittest.main()
