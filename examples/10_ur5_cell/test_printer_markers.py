# SPDX-License-Identifier: Apache-2.0
"""printer_markers on synthetic views: a marker drawn into an image comes back where it was; after a registration a
moved printer, an opened door and a shifted plate are found, exactly from exact corners and within the stated bounds
from noisy ones; touches on the CAD door give the printer's pose; and the views it plans see the markers from 0.4 m.
Run as a script; needs opencv-contrib (cv2.aruco) and scipy, no camera and no robot."""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import printer_markers as PM

K = np.array([[607.3008, 0.0, 324.5818], [0.0, 607.1533, 233.7083], [0.0, 0.0, 1.0]])  # cell.D415_640
NO_DIST = np.zeros(5)


def look_at(eye, target) -> np.ndarray:
    """A camera at ``eye`` looking at ``target`` (base frame), OpenCV axes: +z forward, +y down (world -z)."""
    z = np.asarray(target, float) - eye
    z /= np.linalg.norm(z)
    x = np.cross(z, [0.0, 0.0, 1.0])
    x /= np.linalg.norm(x)
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = np.c_[x, np.cross(z, x), z], eye
    return T


def face(centre, normal, up=(0.0, 0.0, 1.0)) -> np.ndarray:
    """A marker's 4x4 pose in the printer's frame: its centre, its face's normal (its +z) and its +y as near ``up``."""
    n = np.asarray(normal, float) / np.linalg.norm(normal)
    y = np.asarray(up, float) - (np.asarray(up, float) @ n) * n
    y /= np.linalg.norm(y)
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = np.c_[np.cross(y, n), y, n], centre
    return T


FRAME = face((0.0, 0.08, 0.43), (1.0, 0.0, 0.0))  # the top bar's front face, handle side
DOOR = face((-0.0005, 0.125, 0.35), (1.0, 0.0, 0.0))  # the glass's top handle-side corner
DOOR_HINGE_SIDE = face((-0.0005, -0.12, 0.35), (1.0, 0.0, 0.0))  # the glass's top hinge-side corner
PLATE = face((-0.25, -0.12, 0.2805), (0.0, 0.0, 1.0), up=(1.0, 0.0, 0.0))  # the plate's rear corner, face up
HINGE_SIDE_ID, PLATE_ID = 9, 0
ROLES = {12: "frame", 8: "door", HINGE_SIDE_ID: "door", PLATE_ID: "plate"}
EYES = [(0.33, y, 0.61) for y in (-0.12, 0.0, 0.12)]
"""Three views 0.4 m from the markers' middle, 35 deg above it, spread over 0.24 m (as ``PM.waypoints`` plans)."""
HANDLE, PLATE_CENTRE = np.array([0.0425, 0.1407, 0.262]), np.array([-0.17, 0.0, 0.28])


def corners(T: np.ndarray, size: float) -> np.ndarray:
    return PM.marker_corners(size) @ T[:3, :3].T + T[:3, 3]


def opened(T: np.ndarray, deg: float) -> np.ndarray:
    """A door-borne pose turned ``deg`` open about the hinge (the handle side out, clockwise from above)."""
    th = -math.radians(deg)
    R = np.eye(4)
    R[:2, :2] = [[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]]
    h = np.array([*PM.DOOR.hinge, 0.0])
    out = R @ T
    out[:3, 3] = R[:3, :3] @ (T[:3, 3] - h) + h
    return out


def view(printer: PM.Pose, eye_p, target_p, markers: dict[int, tuple[np.ndarray, float]], k=K, size=(640, 480)):
    """What a camera at ``eye_p`` looking at ``target_p`` (printer frame) sees of ``markers`` (id -> pose, size):
    those in front of it and inside the image."""
    T_base_cam = look_at(printer.to_base(np.array(eye_p)), printer.to_base(np.array(target_p)))
    T_cam_base = np.linalg.inv(T_base_cam)
    px = {}
    for i, (T, edge) in markers.items():
        c = printer.to_base(corners(T, edge)) @ T_cam_base[:3, :3].T + T_cam_base[:3, 3]
        uv = c @ k.T
        uv = uv[:, :2] / uv[:, 2:]
        if (c[:, 2] > 0).all() and (uv >= 0).all() and (uv < size).all():
            px[i] = uv
    return PM.View(T_base_cam, k, NO_DIST, px)


def views(printer: PM.Pose, door_deg: float, plate_shift=(0.0, 0.0, 0.0), frame=FRAME, noise=0.0, rng=None):
    """The three far views of the 45 mm markers and one close view of the plate's, with ``noise`` px on each
    corner."""
    plate = PLATE.copy()
    plate[:3, 3] += plate_shift
    far = {12: (frame, 0.045), 8: (opened(DOOR, door_deg), 0.045),
           HINGE_SIDE_ID: (opened(DOOR_HINGE_SIDE, door_deg), 0.045)}  # fmt: skip
    out = [view(printer, eye, PM.AIM, far) for eye in EYES]
    out.append(view(printer, (0.05, -0.08, 0.52), (-0.25, -0.12, 0.28), {PLATE_ID: (plate, PM.SIZE["plate"])}))
    for v in out:
        v.corners = {i: c + rng.normal(0.0, noise, c.shape) for i, c in v.corners.items()} if noise else v.corners
    return out


def drawn(markers: list[tuple[int, np.ndarray]], size: float = 0.045) -> np.ndarray:
    """An RGB image of ``markers`` (id, pose in the camera's frame) drawn where :data:`K` sees them."""
    import cv2

    side, b = 180, 45
    img = np.full((480, 640), 200, np.uint8)
    for i, T in markers:
        tile = cv2.aruco.generateImageMarker(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50), i, side)
        tile = cv2.copyMakeBorder(tile, b, b, b, b, cv2.BORDER_CONSTANT, value=255)
        # the black square's corners are pixel edges, half a pixel before pixel b's centre
        src = np.array([[b, b], [b + side, b], [b + side, b + side], [b, b + side]], np.float32) - 0.5
        dst = corners(T, size) @ K.T
        H = cv2.getPerspectiveTransform(src, (dst[:, :2] / dst[:, 2:]).astype(np.float32))
        warped = cv2.warpPerspective(tile, H, (640, 480), flags=cv2.INTER_AREA, borderValue=0)
        inside = cv2.warpPerspective(np.full_like(tile, 255), H, (640, 480), flags=cv2.INTER_NEAREST) > 0
        img[inside] = warped[inside]
    return cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)


class TestDetect(unittest.TestCase):
    def test_a_drawn_marker_is_found_where_it_is(self):
        T = face((0.02, -0.01, 0.40), (-0.3, 0.2, -1.0), up=(0.0, -1.0, 0.0))  # 0.4 m out, tilted 20 deg
        got, repeated = PM.detect(drawn([(12, T)]))
        self.assertEqual((sorted(got), repeated), ([12], set()))
        pose, reproj = PM.view_pose(PM.View(np.eye(4), K, NO_DIST, got), 12, 0.045)
        self.assertLess(reproj, 0.5)
        miss = PM.marker_corners(0.045) @ pose[:3, :3].T + pose[:3, 3] - corners(T, 0.045)
        ray = T[:3, 3] / np.linalg.norm(T[:3, 3])
        # a quarter pixel on a 68 px marker 0.4 m out is about 1.5 mm along the line of sight, a tenth of that across
        self.assertLess(np.abs(miss @ ray).max(), 0.002)
        self.assertLess(np.linalg.norm(miss - np.outer(miss @ ray, ray), axis=1).max(), 0.0003)

    def test_a_marker_seen_twice_is_left_out(self):
        facing = {"normal": (0.0, 0.0, -1.0), "up": (0.0, -1.0, 0.0)}
        markers = [(12, face((-0.1, 0.0, 0.45), **facing)), (12, face((0.1, 0.0, 0.45), **facing)),
                   (8, face((0.0, 0.08, 0.45), **facing))]  # fmt: skip
        got, repeated = PM.detect(drawn(markers))
        self.assertEqual((sorted(got), repeated), ([8], {12}))


class TestRegisterLocate(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.at_registration = PM.Pose(0.90, -0.14, -0.021, math.radians(179.8))
        cls.reg = PM.register(views(cls.at_registration, 0.0), cls.at_registration, ROLES)

    def test_registration_keeps_every_marker_where_it_is(self):
        self.assertEqual({k: m["role"] for k, m in self.reg["markers"].items()}, {str(i): r for i, r in ROLES.items()})
        for i, T in ((12, FRAME), (8, DOOR), (HINGE_SIDE_ID, DOOR_HINGE_SIDE), (PLATE_ID, PLATE)):
            m = self.reg["markers"][str(i)]
            np.testing.assert_allclose(m["corners"], corners(T, m["size_m"]), atol=1e-6)

    def check(self, got: PM.Located, want: PM.Pose):
        self.assertLess(math.hypot(got.printer.x - want.x, got.printer.y - want.y), 1e-5)
        self.assertLess(abs(math.remainder(got.printer.yaw - want.yaw, math.tau)), math.radians(0.001))
        self.assertEqual(got.problems, [])

    def test_a_moved_printer_with_the_door_shut(self):
        moved = PM.Pose(0.93, -0.17, -0.021, math.radians(174.0))
        got = PM.locate(views(moved, 0.0), self.reg)
        self.check(got, moved)
        self.assertLess(abs(got.door[""][0]), 0.001)
        self.assertEqual(sorted(got.used), sorted(ROLES))

    def test_the_door_open_and_the_plate_shifted(self):
        moved = PM.Pose(0.88, -0.11, -0.021, math.radians(185.0))
        got = PM.locate(views(moved, 35.0, (0.002, -0.001, 0.0005)), self.reg)
        self.check(got, moved)
        self.assertAlmostEqual(got.door[""][0], 35.0, delta=0.001)
        np.testing.assert_allclose(got.plate_offset_mm, (2.0, -1.0, 0.5), atol=0.01)
        self.assertAlmostEqual(got.plate_top_z_mm, 281.0, delta=0.01)

    def test_a_printer_tilted_past_the_limit_is_refused(self):
        def nose_down(rad):  # about the printer's y
            tilt = np.eye(4)
            c, s = math.cos(rad), math.sin(rad)
            tilt[:3, :3] = np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])
            got = PM.locate(views(self.at_registration, 0.0, frame=tilt @ FRAME), self.reg)
            return any("tilted" in p for p in got.problems), got.problems

        self.assertTrue(*nose_down(math.radians(PM.MAX_TILT_DEG + 1.5)))
        self.assertFalse(*nose_down(math.radians(PM.MAX_TILT_DEG - 1.5)))

    def miss_95(self, door_deg: float) -> np.ndarray:
        """The 95th-percentile miss at the handle and the plate's centre [mm] and of the door angle [deg], over 60
        draws of a quarter pixel of corner noise."""
        rng, truth, miss = np.random.default_rng(7), PM.Pose(0.93, -0.17, -0.021, math.radians(176.0)), []
        for _ in range(60):
            got = PM.locate(views(truth, door_deg, noise=0.25, rng=rng), self.reg)
            p = got.printer
            miss.append([1000 * np.linalg.norm(p.to_base(q)[:2] - truth.to_base(q)[:2]) for q in (HANDLE, PLATE_CENTRE)]
                        + [abs(got.door[""][0] - door_deg)])  # fmt: skip
        return np.percentile(miss, 95, axis=0)

    def test_quarter_pixel_noise_door_shut(self):
        """The module's stated bound with the door shut: the three 45 mm markers place the handle and the plate's
        centre within 0.3 mm."""
        handle, plate, door = self.miss_95(0.0)
        self.assertLess(max(handle, plate), 0.3)
        self.assertLess(door, 0.05)

    def test_quarter_pixel_noise_door_open(self):
        """With the door open only the top bar's marker places the printer: the plate's centre within 2 mm."""
        handle, plate, door = self.miss_95(30.0)
        self.assertLess(handle, 1.0)
        self.assertLess(plate, 2.0)
        self.assertLess(door, 0.1)


K_BASE2 = np.array([[1458.8, 0.0, 956.5], [0.0, 1456.9, 710.5], [0.0, 0.0, 1.0]])  # base2 at 1920 x 1440


def base2(printer: PM.Pose, door_deg: float, calibrated_off: bool) -> PM.View:
    """A fixed camera 1.2 m off the printer's front corner, as base2 stands; with ``calibrated_off`` its view carries
    a pose 10 mm and 0.8 deg from its true one, as ur5-VLA's eye-to-hand calibration is."""
    markers = {12: (FRAME, 0.045), 8: (opened(DOOR, door_deg), 0.045),
               HINGE_SIDE_ID: (opened(DOOR_HINGE_SIDE, door_deg), 0.045)}  # fmt: skip
    v = view(printer, (0.85, -0.75, 0.80), PM.AIM, markers, K_BASE2, (1920, 1440))
    v.camera, v.run = "base2", f"base2_{door_deg:.0f}"
    if calibrated_off:
        c, s = math.cos(math.radians(0.8)), math.sin(math.radians(0.8))
        off = np.eye(4)
        off[:3, :3], off[:3, 3] = [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], (0.006, -0.008, 0.0)
        v.T_base_cam = off @ v.T_base_cam
    return v


class TestBaseCamera(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.at = PM.Pose(0.88, -0.14, -0.021, math.radians(179.8))
        cls.true = base2(cls.at, 0.0, calibrated_off=False).T_base_cam
        cls.reg = PM.register([*views(cls.at, 0.0), base2(cls.at, 0.0, calibrated_off=True)], cls.at, ROLES)

    def test_registration_re_poses_a_base_camera_to_the_markers(self):
        cam = self.reg["cameras"]["base2"]
        T = np.array(cam["T_base_cam"])
        self.assertLess(np.linalg.norm(T[:3, 3] - self.true[:3, 3]), 1e-5)
        self.assertLess(np.abs(T[:3, :3] - self.true[:3, :3]).max(), 1e-5)
        self.assertGreater(cam["moved_mm"], 5.0)

    def test_the_base_camera_alone_reads_the_door_with_the_printer_held(self):
        got = PM.locate([base2(self.at, 40.0, calibrated_off=True)], self.reg)
        self.assertAlmostEqual(got.door["base2_40"][0], 40.0, delta=0.01)
        self.assertEqual(got.printer, PM.Pose(*self.reg["printer"]))
        self.assertEqual(got.problems, [])

    def test_the_base_camera_alone_sees_a_moved_printer(self):
        moved = PM.Pose(self.at.x + 0.01, self.at.y, self.at.z, self.at.yaw)
        v = base2(self.at, 0.0, calibrated_off=False)
        v.corners = {
            i: PM.project(v, moved.to_base(np.array(self.reg["markers"][str(i)]["corners"]))) for i in v.corners
        }
        got = PM.locate([v], self.reg)
        self.assertTrue(any("moved" in p for p in got.problems), got.problems)

    def test_an_unregistered_camera_is_left_out(self):
        other = base2(self.at, 0.0, calibrated_off=False)
        other.camera = "base"
        got = PM.locate([*views(self.at, 0.0), other], self.reg)
        self.assertEqual(got.notes, ["camera base is not registered: not used"])
        self.assertNotIn("base2_0", got.door)


class TestFrames(unittest.TestCase):
    def test_touches_on_the_cad_door_give_the_pose(self):
        want = PM.Pose(0.8831, -0.1374, -0.0225, math.radians(179.81))
        pts = {k: want.to_base(v) for k, v in PM.DOOR.touch_points().items()}
        got, miss = PM.touch_pose(pts)
        self.assertLess(math.hypot(got.x - want.x, got.y - want.y), 1e-9)
        self.assertLess(max(miss.values()), 1e-6)

    def test_the_hand_measured_door_stands_16_5_mm_further_back(self):
        p = PM.Pose(0.8831, -0.1374, -0.0225, math.radians(179.81))
        d = p.from_base(p.in_door_frame(PM.HAND_DOOR).to_base(np.zeros(3)))
        np.testing.assert_allclose(d[:2], (-0.0165, 0.0005), atol=1e-6)


UR5VLA = Path(__file__).resolve().parents[3] / "ur5-VLA"


@unittest.skipUnless((UR5VLA / "src/ur5vla").is_dir(), "needs the ur5-VLA checkout beside this one")
class TestWaypoints(unittest.TestCase):
    def test_five_views_from_printer_view_see_the_markers_from_0_4_m(self):
        import cell

        fk = PM.ur5vla_fk(UR5VLA)
        printer = PM.Pose(0.8831, -0.1374, -0.0225, math.radians(179.81))
        start = np.radians([-19.49, -42.49, -91.12, -72.28, 93.36, -3.33])
        qs = PM.waypoints(printer, start, fk, cell.T_FLANGE_CAM, K)
        self.assertEqual(len(qs), 5)
        eyes = [printer.from_base((fk(q) @ cell.T_FLANGE_CAM)[:3, 3]) for q in qs]
        for e in eyes:
            self.assertAlmostEqual(float(np.linalg.norm(e - PM.AIM)), 0.40, delta=0.002)
        self.assertGreater(eyes[-1][1] - eyes[0][1], 0.2)


if __name__ == "__main__":
    unittest.main()
