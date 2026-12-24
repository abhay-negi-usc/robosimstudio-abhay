# SPDX-License-Identifier: Apache-2.0
"""Where the X1E stands, how far its door is open and where its build plate sits, from ArUco markers the wrist
D415 sees.

The markers (the user's, 2026-12-22) are ``DICT_4X4_50``, sizes being the black squares' edges: id 12, 45 mm, on the
front face of the top bar on the handle side; ids 8 and 9, 45 mm, on the glass's top handle-side and hinge-side
corners; and id 0, 10 mm, on the plate by its cutouts. More 45 mm markers are named with ``--frame-id`` (on the
case) or ``--door-id`` (on the glass). A marker id seen twice in one image is not used: it cannot be told which is
which.

It works over ur5-VLA's ``capture-views`` folders (wrist RGB, joints, hand-eye and intrinsics at each waypoint) and
over stills from the fixed base cameras, which see the door and the plate when the wrist camera cannot:

* ``waypoints``: a ``capture-views`` waypoint file whose views look at the 45 mm markers from 0.4 m, spread
  sideways, the arm clear of the printer.
* ``snap --camera base2``: stills from a base camera at its full 1920 x 1440, posed by ur5-VLA's eye-to-hand
  calibration, in a folder beside ``capture-views``'s. Run it with ur5-VLA's Python, which has the OAK's driver.
* ``register VIEWS... --touch RECORD [--plate-views VIEWS...]``, once: the printer's pose from a ``locate-printer``
  touch record taken without moving the printer, refitted to this door's glass (:data:`DOOR`), and each marker's
  corners in the printer's frame. In ``VIEWS`` the door is shut and the plate seated; ``--plate-views`` (the door
  open) add the plate's marker. The wrist's views place the markers; each base camera is then re-posed to them,
  ur5-VLA's eye-to-hand calibrations being 5 to 11 mm out.
* ``locate VIEWS...``: the printer's ``x``, ``y`` and yaw from the frame markers, and from the door's while it is
  shut; each folder's door angle, from all its door markers; and the plate's offset from where it was registered.

Each marker is fitted to its corners in every view at once (the views' spread places it, where a single view's
depth is poor), and the printer to all its markers' corners. At a quarter pixel of corner noise, three views spread
over 0.24 m place the handle and the plate's centre within 0.3 mm (95th percentile) while the door is shut, its two
markers 0.25 m apart; with it open only the top bar's marker places the printer, and the plate's centre is within
2 mm.

The printer's frame is the CAD's (origin on the table at the case's bottom-front centre, +x out of the front, +y
toward the handle, +z up). ``locate`` also prints the pose in the hand-measured door's frame (:data:`HAND_DOOR`),
which the deployed door policies use: the same glass, 16.5 mm further back from its origin.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent

DICTIONARY = "DICT_4X4_50"
SIZE = {"frame": 0.045, "door": 0.045, "plate": 0.010}
"""Each role's marker edge [m]."""
ROLES = {12: "frame", 8: "door", 9: "door", 0: "plate"}

MAX_VIEW_PX = 1.0
"""A marker whose corners one view's pose of it reprojects worse than this (RMS) is a misdetection: not used."""
MAX_FIT_PX = 3.0
MAX_TILT_DEG = 2.0
MAX_Z_MM = 10.0
"""Locate refuses a printer its markers fit worse than this (one moved since registering), tilted more than this from
its registration, or standing higher or lower. The cell's wrist views agree to 2 px (hand-eye and joint error); 3 px
is a marker moved some 3 mm at the wrist's 0.65 m or the base cameras' 1.5 m."""
SHUT_DEG = 1.0
"""Within this of shut the door's markers also place the printer."""


@dataclass(frozen=True)
class Door:
    """A door model in the printer's frame [m]: the hinge pin, the glass shut and the handle."""

    hinge: tuple[float, float]
    glass_front_x: float
    glass_y: tuple[float, float]
    glass_z: tuple[float, float]
    handle_axis: tuple[float, float]
    handle_r: float
    handle_z: tuple[float, float]

    def touch_points(self) -> dict[str, np.ndarray]:
        """Where each of ``locate-printer``'s six touches lands, by its label."""
        x, (y0, y1), (z0, z1) = self.glass_front_x, self.glass_y, self.glass_z
        hx, hy = self.handle_axis
        return {
            "door_top_hinge": np.array([x, y0, z1]),
            "door_top_handle": np.array([x, y1, z1]),
            "door_bottom_handle": np.array([x, y1, z0]),
            "door_bottom_hinge": np.array([x, y0, z0]),
            "handle_front": np.array([hx + self.handle_r, hy, sum(self.handle_z) / 2]),
            "handle_top": np.array([hx, hy, self.handle_z[1]]),
        }

    def glass_corners(self) -> np.ndarray:
        p = self.touch_points()
        return np.array([p[k] for k in GLASS_CORNERS])


GLASS_CORNERS = ("door_top_hinge", "door_top_handle", "door_bottom_handle", "door_bottom_hinge")

DOOR = Door((-0.0050, -0.1555), -0.0005, (-0.1585, 0.1595), (0.0425, 0.3975), (0.0425, 0.1407), 0.016, (0.2445, 0.279))
"""The user's CAD (2026-12-22), its handle raised 15 mm to their measurement: the sims' door from now on."""
HAND_DOOR = Door((0.008, -0.16), 0.016, (-0.16, 0.16), (0.033, 0.388), (0.052, 0.142), 0.014, (0.229, 0.279))
"""``printer_door.py``'s hand-measured door, which the deployed door policies were trained on."""


@dataclass(frozen=True)
class Pose:
    """The printer in the robot's base frame: the origin at (x, y, z) [m], its +x at ``yaw`` [rad] from base +x."""

    x: float
    y: float
    z: float
    yaw: float

    def to_base(self, p: np.ndarray) -> np.ndarray:
        """Points ``(..., 3)`` from the printer's frame to base."""
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        p = np.asarray(p, float)
        return np.stack([self.x + c * p[..., 0] - s * p[..., 1], self.y + s * p[..., 0] + c * p[..., 1],
                         self.z + p[..., 2]], -1)  # fmt: skip

    def from_base(self, p: np.ndarray) -> np.ndarray:
        """Points ``(..., 3)`` from base to the printer's frame."""
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        d = np.asarray(p, float) - np.array([self.x, self.y, self.z])
        return np.stack([c * d[..., 0] + s * d[..., 1], -s * d[..., 0] + c * d[..., 1], d[..., 2]], -1)

    def in_door_frame(self, door: Door) -> Pose:
        """The same printer in the frame ``door`` is modelled in: the pose that puts its glass where :data:`DOOR`'s
        is."""
        return fit_planar(door.glass_corners(), self.to_base(DOOR.glass_corners()))[0]

    def line(self) -> str:
        """The door backend's ``printer:`` line."""
        return f"printer: {{x: {self.x:.4f}, y: {self.y:.4f}, yaw_deg: {math.degrees(self.yaw) % 360:.2f}}}"


def fit_planar(model: np.ndarray, measured: np.ndarray) -> tuple[Pose, np.ndarray]:
    """The level printer's pose that best carries ``model`` (printer frame) onto ``measured`` (base), both ``(n, 3)``,
    and each point's miss [m]: a rigid fit in the plane and a mean height."""
    m, p = np.asarray(model, float), np.asarray(measured, float)
    mc, pc = m[:, :2] - m[:, :2].mean(0), p[:, :2] - p[:, :2].mean(0)
    yaw = math.atan2(float((mc[:, 0] * pc[:, 1] - mc[:, 1] * pc[:, 0]).sum()), float((mc * pc).sum()))
    c, s = math.cos(yaw), math.sin(yaw)
    xy = p[:, :2].mean(0) - np.array([[c, -s], [s, c]]) @ m[:, :2].mean(0)
    pose = Pose(float(xy[0]), float(xy[1]), float((p[:, 2] - m[:, 2]).mean()), yaw)
    return pose, np.linalg.norm(pose.to_base(m) - p, axis=1)


def opened(shut: np.ndarray, hinge, angle: float) -> np.ndarray:
    """Door-borne points ``(n, 3)`` (printer frame) turned ``angle`` [rad] open about the hinge pin: the handle side
    out, clockwise from above."""
    c, s = math.cos(angle), math.sin(angle)
    d = shut[:, :2] - np.asarray(hinge)
    return np.c_[d @ np.array([[c, -s], [s, c]]) + hinge, shut[:, 2]]


def marker_corners(size: float) -> np.ndarray:
    """A marker's corners in its own frame, in ArUco's order (x right, y up, z out of the face) [m]."""
    h = size / 2
    return np.array([[-h, h, 0.0], [h, h, 0.0], [h, -h, 0.0], [-h, -h, 0.0]])


def normal(corners: np.ndarray) -> np.ndarray:
    """The unit normal of a marker's face from its corners ``(4, 3)`` (ArUco order)."""
    n = np.cross(corners[1] - corners[0], corners[3] - corners[0])
    return n / np.linalg.norm(n)


@dataclass
class View:
    """One waypoint: the camera in base (4x4), its intrinsics and distortion, each marker's pixel corners ``(4, 2)``
    (the median over the waypoint's frames), and the folder it came from (one printer placement, one door angle)."""

    T_base_cam: np.ndarray
    K: np.ndarray
    dist: np.ndarray
    corners: dict[int, np.ndarray] = field(default_factory=dict)
    run: str = ""
    name: str = ""
    camera: str = "wrist"
    """``wrist``, or the fixed camera whose stills these are."""


def detect(rgb: np.ndarray) -> tuple[dict[int, np.ndarray], set[int]]:
    """The markers in an RGB image, id -> ``(4, 2)`` pixel corners, sub-pixel refined; and the ids seen more than
    once, which are left out."""
    import cv2

    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    det = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, DICTIONARY)), params)
    corners, ids, _ = det.detectMarkers(cv2.cvtColor(np.asarray(rgb), cv2.COLOR_RGB2GRAY))
    if ids is None:
        return {}, set()
    ids = [int(i) for i in ids.ravel()]
    repeated = {i for i in ids if ids.count(i) > 1}
    found = {i: np.asarray(c, float).reshape(4, 2) for i, c in zip(ids, corners, strict=True) if i not in repeated}
    return found, repeated


def project(view: View, pts: np.ndarray) -> np.ndarray:
    """Base points ``(n, 3)`` to the view's pixels ``(n, 2)``."""
    import cv2

    T = np.linalg.inv(view.T_base_cam)
    uv, _ = cv2.projectPoints(np.asarray(pts, float).reshape(-1, 3), cv2.Rodrigues(T[:3, :3])[0], T[:3, 3], view.K,
                              view.dist)  # fmt: skip
    return uv.reshape(-1, 2)


def rms_px(residuals: np.ndarray) -> float:
    """The RMS corner miss [px] of a stacked (u, v) residual."""
    return float(np.sqrt(2 * np.mean(np.square(residuals))))


def view_pose(view: View, marker: int, size: float) -> tuple[np.ndarray, float] | None:
    """The marker's pose in base (4x4) from this view alone and its RMS reprojection [px], or None."""
    import cv2

    obj, img = marker_corners(size), view.corners[marker]
    best = None
    # OpenCV 5.0's IPPE_SQUARE can return two wrong poses for a small marker seen upside down (4 px off where SQPNP
    # is exact): every candidate of both is refined, and the one that reprojects best is kept.
    for flags in (cv2.SOLVEPNP_SQPNP, cv2.SOLVEPNP_IPPE_SQUARE):
        n, rvecs, tvecs, _ = cv2.solvePnPGeneric(obj, img, view.K, view.dist, flags=flags)
        for r0, t0 in zip(rvecs[:n], tvecs[:n], strict=True):
            rvec, tvec = cv2.solvePnPRefineLM(obj, img, view.K, view.dist, r0, t0)
            proj, _ = cv2.projectPoints(obj, rvec, tvec, view.K, view.dist)
            err = rms_px(proj.reshape(-1, 2) - img)
            if tvec[2] > 0 and (best is None or err < best[1]):
                T = np.eye(4)
                T[:3, :3], T[:3, 3] = cv2.Rodrigues(rvec)[0], tvec.ravel()
                best = (view.T_base_cam @ T, err)
    return best


def clean(views: list[View], sizes: dict[int, float]) -> list[View]:
    """The views with only the markers of a known size whose pose one view fits (a misdetection does not)."""
    out = []
    for v in views:
        keep = {i: c for i, c in v.corners.items() if i in sizes}
        keep = {i: c for i, c in keep.items() if (p := view_pose(View(v.T_base_cam, v.K, v.dist, keep), i, sizes[i]))
                and p[1] <= MAX_VIEW_PX}  # fmt: skip
        out.append(replace(v, corners=keep))
    return out


def fit_marker(views: list[View], marker: int, size: float) -> tuple[np.ndarray, float, int] | None:
    """The marker's corners in base ``(4, 3)`` fitted to every view that sees it at once, their RMS miss [px] and the
    number of views, or None if none does."""
    from scipy.optimize import least_squares
    from scipy.spatial.transform import Rotation

    seen = [v for v in views if marker in v.corners]
    if not seen:
        return None
    T0 = min((view_pose(v, marker, size) for v in seen), key=lambda p: p[1])[0]
    obj = marker_corners(size)

    def corners(p):
        return obj @ (Rotation.from_rotvec(p[:3]).as_matrix() @ T0[:3, :3]).T + T0[:3, 3] + p[3:]

    def miss(p):
        return np.concatenate([(project(v, corners(p)) - v.corners[marker]).ravel() for v in seen])

    r = least_squares(miss, np.zeros(6), x_scale=[0.01, 0.01, 0.01, 0.001, 0.001, 0.001])
    return corners(r.x), rms_px(r.fun), len(seen)


def fit_printer(seen: list[tuple[View, int, np.ndarray]], p0: Pose) -> tuple[Pose, float]:
    """The level printer fitted to its markers' corners in every view at once (``(view, marker, corners in the
    printer's frame)`` each) from ``p0``, and the RMS miss [px]."""
    from scipy.optimize import least_squares

    def miss(p):
        pose = Pose(*p)
        return np.concatenate([(project(v, pose.to_base(c)) - v.corners[i]).ravel() for v, i, c in seen])

    r = least_squares(miss, [p0.x, p0.y, p0.z, p0.yaw], x_scale=[0.01, 0.01, 0.01, 0.02])
    return Pose(*(float(v) for v in r.x)), rms_px(r.fun)


def fit_door(views: list[View], printer: Pose, shut: dict[int, np.ndarray], hinge) -> tuple[float, float] | None:
    """How far open the door is [deg], from its markers (``shut``: each one's corners in the printer's frame, the door
    shut) in every view at once, and the RMS miss [px]; None if no view sees one."""
    from scipy.optimize import least_squares

    seen = [(v, i) for v in views for i in shut if i in v.corners]
    if not seen:
        return None
    i = seen[0][1]
    first = printer.from_base(fit_marker(views, i, float(np.linalg.norm(shut[i][1] - shut[i][0])))[0])
    a, b = shut[i][:, :2] - hinge, first[:, :2] - hinge
    a0 = -math.atan2(float((a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]).sum()), float((a * b).sum()))

    def miss(p):
        return np.concatenate([(project(v, printer.to_base(opened(shut[i], hinge, p[0]))) - v.corners[i]).ravel()
                               for v, i in seen])  # fmt: skip

    r = least_squares(miss, [a0])
    return math.degrees(r.x[0]), rms_px(r.fun)


def fit_camera(views: list[View], points: dict[int, np.ndarray]) -> tuple[np.ndarray, float] | None:
    """A fixed camera's pose in base (4x4) fitted to its views of markers whose corners in base are known (``points``),
    from the pose its views carry, and the RMS miss [px]; None if it sees none of them."""
    from scipy.optimize import least_squares
    from scipy.spatial.transform import Rotation

    seen = [(v, i) for v in views for i in points if i in v.corners]
    if not seen:
        return None
    T0 = views[0].T_base_cam

    def pose(p):
        T = T0.copy()
        T[:3, :3], T[:3, 3] = Rotation.from_rotvec(p[:3]).as_matrix() @ T0[:3, :3], T0[:3, 3] + p[3:]
        return T

    def miss(p):
        T = pose(p)
        return np.concatenate([(project(View(T, v.K, v.dist), points[i]) - v.corners[i]).ravel() for v, i in seen])

    r = least_squares(miss, np.zeros(6), x_scale=[0.01, 0.01, 0.01, 0.001, 0.001, 0.001])
    return pose(r.x), rms_px(r.fun)


def touch_pose(points: dict[str, np.ndarray]) -> tuple[Pose, dict[str, float]]:
    """The printer's pose from ``locate-printer``'s touches (label -> base point [m]) fitted to :data:`DOOR`'s glass
    corners, and every touch's miss [mm] (the handle's two are checks, not fitted)."""
    model = DOOR.touch_points()
    pose, _ = fit_planar(DOOR.glass_corners(), np.array([points[k] for k in GLASS_CORNERS]))
    miss = {k: 1000 * float(np.linalg.norm(pose.to_base(model[k]) - points[k])) for k in model if k in points}
    return pose, miss


def register(views: list[View], printer: Pose, roles: dict[int, str], plate_views: list[View] = ()) -> dict:
    """Each marker's corners in the printer's frame, for :func:`locate`, from ``views`` (the door shut, the plate
    seated) and, for the plate's, ``plate_views`` too; the wrist's views place them when there are any. Then each
    fixed camera's pose, fitted to the markers so placed."""
    sizes = {i: SIZE[r] for i, r in roles.items()}
    views, plate_views = clean(views, sizes), clean(list(plate_views), sizes)
    markers = {}
    for i, role in roles.items():
        pool = views + plate_views if role == "plate" else views
        if (got := fit_marker([v for v in pool if v.camera == "wrist"] or pool, i, SIZE[role])) is None:
            continue
        corners, rms, n = got
        markers[str(i)] = {"role": role, "size_m": SIZE[role], "corners": printer.from_base(corners).tolist(),
                           "fit_px": rms, "views": n}  # fmt: skip
    if not any(m["role"] == "frame" for m in markers.values()):
        raise ValueError(f"no frame marker ({[i for i, r in roles.items() if r == 'frame']}) is in any view")
    placed = {int(i): printer.to_base(np.array(m["corners"])) for i, m in markers.items()}
    cameras = {}
    for name in dict.fromkeys(v.camera for v in views if v.camera != "wrist"):
        mine = [v for v in views if v.camera == name]
        if (got := fit_camera(mine, placed)) is None:
            continue
        T, rms = got
        turned = np.degrees(np.arccos(np.clip((np.trace(T[:3, :3] @ mine[0].T_base_cam[:3, :3].T) - 1) / 2, -1, 1)))
        cameras[name] = {"T_base_cam": T.tolist(), "fit_px": rms, "turned_deg": float(turned),
                         "moved_mm": 1000 * float(np.linalg.norm(T[:3, 3] - mine[0].T_base_cam[:3, 3]))}  # fmt: skip
    return {"dictionary": DICTIONARY, "hinge": list(DOOR.hinge), "printer": [printer.x, printer.y, printer.z,
            printer.yaw], "markers": markers, "cameras": cameras}  # fmt: skip


@dataclass
class Located:
    printer: Pose
    fit_px: float
    tilt_deg: float
    z_mm: float
    used: list[int]
    door: dict[str, tuple[float, float]] = field(default_factory=dict)
    """Each folder's door: how far open [deg] and its markers' RMS miss [px]."""
    plate_offset_mm: tuple[float, float, float] | None = None
    plate_turn_deg: float | None = None
    plate_top_z_mm: float | None = None
    problems: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


def locate(views: list[View], reg: dict) -> Located:
    """The printer's pose, each folder's door angle and the plate's offset, from the registered markers in
    ``views``. A base camera 1.5 m off cannot place the printer (lowered and slid along its line of sight, it fits as
    well): unless a wrist view sees the frame, the printer is held where it was registered and the frame markers'
    misses there say whether it moved."""
    markers = {int(k): m for k, m in reg["markers"].items()}
    model = {i: np.array(m["corners"]) for i, m in markers.items()}
    cams = reg.get("cameras", {})
    notes = [f"camera {c} is not registered: not used" for c in sorted({v.camera for v in views} - {"wrist", *cams})]
    views = [replace(v, T_base_cam=np.array(cams[v.camera]["T_base_cam"])) if v.camera in cams else v
             for v in views if v.camera == "wrist" or v.camera in cams]  # fmt: skip
    views = clean(views, {i: m["size_m"] for i, m in markers.items()})
    role = {r: [i for i, m in markers.items() if m["role"] == r] for r in SIZE}
    seen = [(v, i, model[i]) for v in views for i in role["frame"] if i in v.corners]
    if not seen:
        raise ValueError(f"no frame marker ({role['frame']}) is in any view")
    held = not any(v.camera == "wrist" for v, _, _ in seen)
    frames = {} if held else {i: g for i in role["frame"] if (g := fit_marker(views, i, SIZE["frame"])) is not None}
    if held:
        printer = Pose(*reg["printer"])
        fit = rms_px(np.concatenate([(project(v, printer.to_base(c)) - v.corners[i]).ravel() for v, i, c in seen]))
        notes.append("no wrist view sees the frame: the printer is held where it was registered")
    else:
        p0, _ = fit_planar(np.concatenate([model[i] for i in frames]), np.concatenate([g[0] for g in frames.values()]))
        printer, fit = fit_printer(seen, p0)
    hinge = np.array(reg["hinge"])
    doors = {i: model[i] for i in role["door"]}
    runs = list(dict.fromkeys(v.run for v in views if any(i in v.corners for i in doors)))

    def door_angles():
        return {run: fit_door([v for v in views if v.run == run], printer, doors, hinge) for run in runs}

    door = door_angles()
    shut = [(v, i, doors[i]) for v in views for i in doors if i in v.corners and abs(door[v.run][0]) < SHUT_DEG]
    if shut and not held:  # the shut door's markers place the printer too
        printer, fit = fit_printer(seen + shut, printer)
        door = door_angles()
    tilt = max((math.degrees(math.acos(np.clip(normal(printer.from_base(g[0])) @ normal(model[i]), -1, 1)))
                for i, g in frames.items()), default=0.0)  # fmt: skip
    used = sorted({i for _, i, _ in seen}) + sorted({i for i in role["door"] if any(i in v.corners for v in views)})
    out = Located(printer, fit, tilt, 1000 * (printer.z - reg["printer"][2]), used, door, notes=notes)
    for i in role["plate"]:
        if (got := fit_marker(views, i, SIZE["plate"])) is None:
            continue
        here, seated = printer.from_base(got[0]), model[i]
        out.plate_offset_mm = tuple(float(v) for v in 1000 * (here.mean(0) - seated.mean(0)))
        a, b = seated[:, :2] - seated[:, :2].mean(0), here[:, :2] - here[:, :2].mean(0)
        out.plate_turn_deg = math.degrees(math.atan2((a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]).sum(), (a * b).sum()))
        out.plate_top_z_mm = 1000 * float(here[:, 2].mean())
        out.used.append(i)
    if fit > MAX_FIT_PX:
        out.problems.append(f"the markers miss their registered places by {fit:.1f} px: has one moved?")
    for run, d in door.items():
        if d is not None and d[1] > MAX_FIT_PX:
            out.problems.append(f"{run}: the door markers miss the door by {d[1]:.1f} px: has one moved?")
    if tilt > MAX_TILT_DEG:
        out.problems.append(f"a frame marker is tilted {tilt:.1f} deg from its registration")
    if abs(out.z_mm) > MAX_Z_MM:
        out.problems.append(f"the printer stands {out.z_mm:+.1f} mm off its registered height")
    return out


def read_markers(images: list[Path], where: str) -> dict[int, np.ndarray]:
    """The markers in frames taken from one standpoint: each one's corners the median over the frames that saw it."""
    from PIL import Image

    seen, repeated = [], set()
    for path in images:
        found, twice = detect(np.asarray(Image.open(path).convert("RGB")))
        seen.append(found)
        repeated |= twice
    if repeated:
        print(f"{where}: markers {sorted(repeated)} are on more than one thing: not used")
    return {i: np.median([f[i] for f in seen if i in f], axis=0) for i in set().union(*seen)}


def load_views(run_dir: Path, ur5vla: Path) -> list[View]:
    """A ``capture-views`` folder, each waypoint's camera posed by the median measured joints and the recorded
    hand-eye; or a :func:`snap` folder, one view posed by the recorded eye-to-hand calibration."""
    meta = json.loads((run_dir / "meta.json").read_text())
    ins = meta.get("intrinsics")
    if not ins:
        raise ValueError(f"{run_dir}: no intrinsics recorded")
    K = np.array([[ins["fx"], 0.0, ins["cx"]], [0.0, ins["fy"], ins["cy"]], [0.0, 0.0, 1.0]])
    dist = np.array(ins.get("distortion") or [0.0] * 5, float)
    if meta.get("kind") == "stills":
        corners = read_markers(sorted(run_dir.glob("still/*.png")), run_dir.name)
        return [View(np.array(meta["T_base_cam"], float), K, dist, corners, run_dir.name, "still", meta["camera"])]
    if not meta.get("hand_eye"):
        raise ValueError(f"{run_dir}: no hand-eye recorded")
    fk = ur5vla_fk(ur5vla)
    T_flange_cam = np.array(meta["hand_eye"]["T_flange_cam"], float)
    views = []
    for wp in sorted(run_dir.glob("wp_*/waypoint.json")):
        frames = json.loads(wp.read_text())["frames"]
        if not frames:
            continue
        q = np.median(np.array([f["q_rad"] for f in frames]), axis=0)
        corners = read_markers([wp.parent / f["rgb"] for f in frames], f"{run_dir.name}/{wp.parent.name}")
        views.append(View(fk(q) @ T_flange_cam, K, dist, corners, run_dir.name, wp.parent.name))
    return views


def snap(camera: str, ur5vla: Path, frames: int = 5, settle_s: float = 2.0) -> Path:
    """Stills from a fixed camera (``base``, ``base2``) at its full resolution after ``settle_s`` of auto exposure,
    posed by ur5-VLA's eye-to-hand calibration and with the focal length it solved, in a new folder beside
    ``capture-views``'s runs."""
    import time

    import yaml
    from PIL import Image

    ur5vla = Path(ur5vla).expanduser().resolve()
    ur5vla_fk(ur5vla)
    from ur5vla import config
    from ur5vla.cameras import build_camera

    cfg = config.load(str(ur5vla / "configs/calibration_hires.yaml"))
    cal = yaml.safe_load((ur5vla / f"configs/calibration/{camera}_eye_to_hand.yaml").read_text())
    cam = build_camera(camera, dict(cfg.cameras[camera]))
    cam.focal_scale = float(cal.get("focal_scale") or 1.0)
    cam.start()
    try:
        got, last, start = [], None, time.monotonic()
        while len(got) < frames:
            if time.monotonic() - start > settle_s + 20:
                raise ValueError(f"camera {camera}: {len(got)} of {frames} frames in {settle_s + 20:.0f} s")
            f = cam.latest()
            if f is None or f.seq == last or time.monotonic() - start < settle_s:
                time.sleep(0.02)
                continue
            got.append(f.rgb.copy())
            last = f.seq
        intr = cam.intrinsics()
    finally:
        cam.stop()
    out = Path(cfg.logging.root) / f"{time.strftime('%Y%m%d-%H%M%S')}_{camera}_stills"
    (out / "still").mkdir(parents=True)
    for k, rgb in enumerate(got):
        Image.fromarray(rgb).save(out / f"still/{k:03d}.png")
    meta = {"kind": "stills", "camera": camera, "time": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "intrinsics": {"fx": intr.fx, "fy": intr.fy, "cx": intr.cx, "cy": intr.cy, "width": intr.width,
                           "height": intr.height, "distortion": list(intr.coeffs)},
            "T_base_cam": cal["T_base_cam"], "eye_to_hand": {"solved_at": str(cal.get("solved_at")), "focal_scale": cam.focal_scale,
                                                             "residuals": cal.get("residuals")}}  # fmt: skip
    (out / "meta.json").write_text(json.dumps(meta, indent=1) + "\n")
    return out


def ur5vla_fk(ur5vla: Path):
    sys.path.insert(0, str(Path(ur5vla).expanduser().resolve() / "src"))
    from ur5vla.robot.kinematics import fk

    return fk


def touch_points(record: dict, ur5vla: Path) -> dict[str, np.ndarray]:
    """A ``locate-printer`` record's touches as base points [m], by ur5-VLA's own fingertip model."""
    ur5vla_fk(ur5vla)
    from ur5vla.printer_pose import spot_points

    tip, model = record["tip"]["length_m"], record["model"]
    pts: dict[str, list] = {}
    for t in record["touches"]:
        pts.setdefault(t["label"], []).append(spot_points([np.array(t["q_rad"])], model[t["label"]]["side_m"], tip)[0])
    return {k: np.mean(v, axis=0) for k, v in pts.items()}


MARKERS_SEEN = ((0.0, 0.08, 0.43), (0.0, 0.125, 0.35), (0.0, -0.12, 0.35))
"""Roughly where the 45 mm markers' centres are, in the printer's frame [m] (the user's photo, 2026-12-22): on the top
bar, and on the glass's two top corners. Each view keeps these, 15 mm either way, inside the image."""
AIM = (0.0, 0.0, 0.38)
"""Where the views look: between the markers."""
PRINTER_BOX = ((-0.45, 0.065), (-0.21, 0.21), (0.0, 0.49))
"""The case with the handle, in the printer's frame [m], which the arm keeps :data:`CLEARANCE` from."""
CLEARANCE = 0.08
TOOL_POINTS = (0.0, 0.13, 0.262)
"""Along the flange's z [m]: the flange, the gripper's body and the closed fingertips (``printer_pose.TIP_M``)."""


def waypoints(printer: Pose, q_start: np.ndarray, fk, T_flange_cam: np.ndarray, K: np.ndarray, n: int = 5,
              distance: float = 0.40, elevation_deg: float = 35.0, spread_deg: float = 20.0) -> list[np.ndarray]:  # fmt: skip
    """Joint waypoints whose wrist camera stands ``distance`` from :data:`AIM`, ``elevation_deg`` above it and
    from ``-spread_deg`` to ``+spread_deg`` around the printer's front, looking at it with the image level, each
    reached from the one before (the first from ``q_start``). Raises if one cannot be reached, loses the markers or
    brings the arm within :data:`CLEARANCE` of the printer or the table, at a waypoint or on the way to it."""
    from scipy.optimize import least_squares

    aim = printer.to_base(np.array(AIM))
    out, q = [], np.asarray(q_start, float)
    for az in np.radians(np.linspace(-spread_deg, spread_deg, n)):
        el = math.radians(elevation_deg)
        eye = printer.to_base(np.array(AIM) + distance * np.array([math.cos(el) * math.cos(az),
                                                                   math.cos(el) * math.sin(az), math.sin(el)]))  # fmt: skip
        look = (aim - eye) / np.linalg.norm(aim - eye)

        def miss(qq, eye=eye, look=look):
            T = fk(qq) @ T_flange_cam
            return np.r_[(T[:3, 3] - eye) / 0.001, np.cross(T[:3, 2], look) / 0.01, T[2, 0] / 0.01]

        r = least_squares(miss, q)
        if np.abs(r.fun).max() > 1.0:
            raise ValueError(f"the view from {np.round(eye, 3)} cannot be reached")
        for qq in np.linspace(q, r.x, 20):
            pts = fk(qq)[:3, :3] @ np.array([[0, 0, d] for d in TOOL_POINTS]).T + fk(qq)[:3, 3:4]
            for p in pts.T:
                local = printer.from_base(p)
                if all(lo - CLEARANCE < v < hi + CLEARANCE for v, (lo, hi) in zip(local, PRINTER_BOX, strict=True)):
                    raise ValueError(
                        f"the arm comes within {CLEARANCE * 1000:.0f} mm of the printer near {np.round(eye, 3)}"
                    )
                if p[2] < printer.z + CLEARANCE:
                    raise ValueError(
                        f"the arm comes within {CLEARANCE * 1000:.0f} mm of the table near {np.round(eye, 3)}"
                    )
        reach = 0.0225 + 0.015
        uv = project(View(fk(r.x) @ T_flange_cam, K, np.zeros(5)), printer.to_base(np.array(
            [np.add(m, (0, dy, dz)) for m in MARKERS_SEEN for dy in (-reach, reach) for dz in (-reach, reach)])))  # fmt: skip
        if (uv < 30).any() or (uv[:, 0] > 2 * K[0, 2] - 30).any() or (uv[:, 1] > 2 * K[1, 2] - 30).any():
            raise ValueError(f"the markers leave the image at {np.round(eye, 3)}")
        out.append(r.x)
        q = r.x
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("action", choices=["waypoints", "snap", "register", "locate"])
    ap.add_argument("views", type=Path, nargs="*", help="register, locate: capture-views and snap folders")
    ap.add_argument("--camera", default="base2", help="snap: the fixed camera (default base2)")
    ap.add_argument("--plate-views", type=Path, nargs="*", default=[], help="register: folders with the door open")
    ap.add_argument("--touch", type=Path, help="waypoints, register: the locate-printer record at this placement")
    ap.add_argument("--plate-id", type=int, help="register: the plate's 10 mm marker (default 0)")
    ap.add_argument("--frame-id", type=int, nargs="*", default=[], help="register: more 45 mm markers on the case")
    ap.add_argument("--door-id", type=int, nargs="*", default=[], help="register: more 45 mm markers on the glass")
    ap.add_argument("--registration", type=Path, help="default: printer_markers.json beside the first views folder")
    ap.add_argument("--out", type=Path, default=Path("printer_marker_views.json"), help="waypoints: the file to write")
    ap.add_argument("--ur5vla", type=Path, default=HERE.parents[2] / "ur5-VLA", help="the ur5-VLA checkout")
    args = ap.parse_args(argv)
    if args.action == "waypoints":
        import cell
        import yaml

        if args.touch is None:
            ap.error("waypoints needs --touch")
        fk = ur5vla_fk(args.ur5vla)
        printer, _ = touch_pose(touch_points(json.loads(args.touch.read_text()), args.ur5vla))
        robot = yaml.safe_load((args.ur5vla / "configs/sections/robot.yaml").read_text())["robot"]
        start = np.radians(robot["start_poses"]["printer_view"])
        c = cell.D415_640
        K = np.array([[c["fx"], 0.0, c["cx"]], [0.0, c["fy"], c["cy"]], [0.0, 0.0, 1.0]])
        qs = waypoints(printer, start, fk, cell.T_FLANGE_CAM, K)
        args.out.write_text(json.dumps([q.tolist() for q in qs]) + "\n")
        for q in qs:
            print(np.round(np.degrees(q), 2).tolist())
        print(f"{len(qs)} views from printer_view, written to {args.out}")
        return 0
    if args.action == "snap":
        out = snap(args.camera, args.ur5vla)
        markers = load_views(out, args.ur5vla)[0].corners
        print(f"{out}: markers {sorted(markers)}")
        return 0
    if not args.views:
        ap.error(f"{args.action} needs a capture-views folder")
    reg_path = args.registration or args.views[0].resolve().parent / "printer_markers.json"
    views = [v for d in args.views for v in load_views(d, args.ur5vla)]
    for v in views:
        print(f"{v.run}/{v.name}: markers {sorted(v.corners)}")
    if args.action == "register":
        if args.touch is None:
            ap.error("register needs --touch")
        roles = {i: r for i, r in ROLES.items() if not (r == "plate" and args.plate_id is not None)}
        roles |= dict.fromkeys(args.frame_id, "frame") | dict.fromkeys(args.door_id, "door")
        roles |= {args.plate_id: "plate"} if args.plate_id is not None else {}
        if unknown := sorted({i for v in views for i in v.corners} - set(roles)):
            print(f"markers {unknown} have no role (--plate-id, --frame-id): not registered")
        printer, miss = touch_pose(touch_points(json.loads(args.touch.read_text()), args.ur5vla))
        print("touch fit, misses [mm]: " + ", ".join(f"{k} {v:.1f}" for k, v in miss.items()))
        plate_views = [v for d in args.plate_views for v in load_views(d, args.ur5vla)]
        reg = register(views, printer, roles, plate_views)
        reg |= {"touch": str(args.touch), "views": [str(d) for d in args.views + args.plate_views]}
        reg_path.write_text(json.dumps(reg, indent=1) + "\n")
        for i, m in reg["markers"].items():
            print(f"marker {i} ({m['role']}): {m['views']} views, fit {m['fit_px']:.2f} px")
        for name, c in reg["cameras"].items():
            print(f"camera {name}: moved {c['moved_mm']:.1f} mm and {c['turned_deg']:.2f} deg from its eye-to-hand "
                  f"calibration, fit {c['fit_px']:.2f} px")  # fmt: skip
        print(f"registered in {reg_path}")
        return 0
    out = locate(views, json.loads(reg_path.read_text()))
    for note in out.notes:
        print(note)
    print(f"markers used {out.used}: fit {out.fit_px:.2f} px, tilt {out.tilt_deg:.1f} deg, height {out.z_mm:+.1f} mm "
          f"from registration")  # fmt: skip
    for run, d in out.door.items():
        print(f"{run}: door {d[0]:.1f} deg open (fit {d[1]:.2f} px)" if d else f"{run}: door marker not fitted")
    if out.plate_offset_mm is not None:
        dx, dy, dz = out.plate_offset_mm
        print(f"plate {dx:+.1f} {dy:+.1f} {dz:+.1f} mm and {out.plate_turn_deg:+.1f} deg from where it was registered; "
              f"its top {out.plate_top_z_mm:.1f} mm over the table")  # fmt: skip
    p = out.printer
    result = {"printer": [p.x, p.y, p.z, p.yaw], "door_deg": {r: d and d[0] for r, d in out.door.items()},
              "plate_offset_mm": out.plate_offset_mm, "plate_top_z_mm": out.plate_top_z_mm, "problems": out.problems}  # fmt: skip
    (args.views[0] / "printer_markers_located.json").write_text(json.dumps(result, indent=1) + "\n")
    for problem in out.problems:
        print("REFUSED:", problem)
    if out.problems:
        return 1
    print(f"{p.line()}   # the CAD door (the sims from now on)")
    print(f"{p.in_door_frame(HAND_DOOR).line()}   # the hand-measured door (the deployed door policies)")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except ValueError as exc:  # a view, record or registration that cannot place the printer
        raise SystemExit(f"REFUSED: {exc}") from None
