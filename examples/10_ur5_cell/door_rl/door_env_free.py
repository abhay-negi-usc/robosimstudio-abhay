# SPDX-License-Identifier: Apache-2.0
"""The printer door with no demo to follow: the policy drives the hand itself (v3).

The worlds, the Axia80 and the staged reward are :mod:`door_env`'s. What changes is the policy's part:

* **The action** is the hand's velocity: 3 linear (up to 0.25 m/s) and 3 angular (up to 60 deg/s), in
  the UR ``base``, and the gripper's command, at 10 Hz. They move a target pose for the TCP, which the
  UR5's DH chain turns into joint targets (three damped least-squares steps from the last ones) and the
  servos track at 50 Hz. There is no demo clock: the clean demo's 95th-percentile speeds are 0.22 m/s
  and 40 deg/s, inside the limits.
* **The target never leads the hand by more than 3 cm or 10 degrees.** A target pushed into the glass
  stops 3 cm in, as a real ``servoL`` with a bounded lead would, instead of winding up behind a blocked
  hand and pressing harder every step.
* **The observation** is what the real cell can give: the joints, the TCP's pose, the handle's place as
  the wrist camera would see the cyan handle (5 mm of noise, fixed for the episode), the target's lead,
  the Axia80 (with its noise), the loads, the gripper's command and opening, the last action. No time.
* **Starts:** most episodes start at the clean demo's first pose (``clean_demo.py``), the arm's joints
  shaken by 0.03 rad each (a few centimetres at the hand). ``demo_start_share`` of them start part-way
  along the clean demo instead -- the whole state of the twin at a moment of its replay, the door at its
  angle then -- so the hook and the drag are practised before the policy has found its own way to them.
  Points are counted from where an episode starts: a start part-way is paid only for what it adds.
* **The printer moves:** every episode stands it up to :data:`PLACE_RANGE` (4 cm in x and y, 6 degrees
  about its own origin) from its measured place, times ``place_scale`` (a training curriculum grows it).
  Each world's case is a MuJoCo mocap body, posed from its fixed joint, so no rebuild. A part-way start
  moves the arm with it (IK on the TCP: the tool is where it was against the door). The policy sees
  the handle where the camera would find it and the printer's turn as it would make it out from the
  door's face (1.5 degrees of noise); the critic sees the true placement.
* **More randomness** (``rand=True``, v4): each episode also draws its own hinge friction (0.6 to 1.6 times
  the fitted 0.32 N m), hinge damping (0.5 to 2 times), magnet pull (4.5 to 10 N; the real door came free
  at 4.7 to 9 N on the Axia80), an Axia80 offset held for the episode (1.5 N and 0.08 N m per axis, what
  a stale tare leaves), and a gain on the hand's commanded speed (0.85 to 1.15, a servo that tracks
  differently). The handle is seen with 8 mm of noise, the printer's turn with 2.5 degrees, and the
  start's joints are shaken by 0.05 rad. The critic sees the drawn dynamics; the policy does not.
"""

from __future__ import annotations

import math
from pathlib import Path

import door_env as E
import numpy as np
import printer_door
from door_env import CTRL_DT, DECIMATION, DoorFleet, _rotvec, fk_frames, tcp_jacobian, tcp_pose

V_MAX = 0.25
W_MAX = math.radians(60.0)
LEAD_MAX = 0.03
ROT_LEAD_MAX = math.radians(10.0)
MAX_STEPS = 550
"""55 s: the clean demo takes 46."""
CLOSE_MAX_STEPS = 400
"""``close``: 40 s, the cap on an episode that has not shut the door (one that has gets :data:`door_env.CLOSE_MAX` more)."""
CLOSE_DOOR_RANGE = (15.0, 100.0)
"""``close``: a fresh start's door angle [deg], uniform: from ajar to the stop. The upper end is ``close_door_max``'s default."""
CLOSE_DOOR_CLEARANCE = 0.05
"""``close``: a fresh start's arm (its capsules, :data:`ARM_CAPSULES`) stands at least this far [m] from the open door's panel
and its handle, or the door's angle is drawn again."""
START_NOISE = 0.03
"""Each arm joint's start, shaken by this much [rad] (normal)."""
HANDLE_NOISE = 0.005
D_REF = 0.75
"""The approach's whole distance [m]: from about where the clean demo starts to the handle."""
WORKSPACE = (np.array([-0.2, -0.75, -0.005]), np.array([1.0, 0.5, 0.9]))
"""The box the TCP's target is held in, ``base`` [m]: above the table, short of the robot's own base."""
Q_STEP_MAX = 0.25
"""The most a joint target moves in one policy step [rad]: past it the IK has jumped a branch."""
PLACE_RANGE = np.array([0.04, 0.04, math.radians(6.0)])
"""Each episode's printer is moved from its measured place by up to this much (uniform, times the
fleet's ``place_scale``): x and y in ``base`` [m], and a turn about its own origin [rad]."""
YAW_NOISE = math.radians(1.5)
"""The printer's turn as the wrist camera would make it out from the door's face [rad] (normal)."""
RAND_FRICTION = (0.6, 1.6)
"""``rand``: the hinge friction, a multiple of :data:`printer_door.DOOR_FRICTION` (uniform)."""
RAND_DAMPING = (0.5, 2.0)
"""``rand``: the hinge damping, a multiple of :data:`printer_door.DOOR_DAMPING` (uniform)."""
RAND_MAGNET = (4.5, 10.0)
"""``rand``: the magnet's pull at the free edge [N] (uniform)."""
RAND_FT_BIAS = (1.5, 0.08)
"""``rand``: the Axia80's offset for the episode, per force [N] and torque [N m] axis (normal)."""
RAND_VGAIN = (0.85, 1.15)
"""``rand``: a gain on the hand's commanded linear and angular speed (uniform)."""
RAND_HANDLE_NOISE = 0.008
RAND_YAW_NOISE = math.radians(2.5)
RAND_START_NOISE = 0.05

# ``aware`` (v5): the door seen as it moves, the printer known, starts that call for other ways, and a grip
# that cannot be counted on.
HANDLE_LOCAL = np.array(
    [
        printer_door.HANDLE_X,
        printer_door.HANDLE_Y,
        printer_door.HANDLE_Z0 + printer_door.HANDLE_H / 2,
    ]
)
"""The handle's middle in the printer frame, the door shut [m]."""
CAM_RANGE = (0.20, 1.20)
"""Where the D415 finds the cyan handle in depth [m], along its view."""
CAM_HALF_TAN = (320.0 / 607.3, 240.0 / 607.2)
"""Half its colour image's width and height over the focal length: a 56 x 43 degree view."""
CAM_DROP = 0.10
"""The share of looks that find nothing even with the handle in view (glare, blur, the fingers)."""
CAM_PX = (320.0 / CAM_HALF_TAN[0], 240.0 / CAM_HALF_TAN[1], 320.0, 240.0)
"""The colour image's focal lengths and centre [px] (fx, fy, cx, cy); it is 640 x 480."""
WRIST_FINGERS = {
    "open": ((0, 350), (30, 330), (90, 304), (165.9, 314), (166, 400), (230, 452), (470, 452), (489.9, 400), (490, 300),
             (612, 304), (640, 330)),
    "closed": ((0, 466), (60, 432), (185, 366), (235.9, 366), (236, 284), (395, 284), (395.1, 362), (440, 362), (560, 402),
               (640, 440)),
}  # fmt: skip
"""``finger_mask``: where the 2F-85's fingers block the wrist camera's image, open and closed: in each column the image is
blocked below this line (pixel x, y, by x), traced on the median of the real D415's frames of the 2026-12-11 door runs."""
LOOK_CONE_DEG = math.degrees(math.atan(min(CAM_HALF_TAN))) - 1.0
"""``look_points``: the handle within this of the wrist camera's axis [deg] is inside its image."""
LOOK_FROM_DEG = 45.0
"""``look_points``: the handle this far off the wrist camera's axis [deg], or further, earns nothing."""
LOOK_FAR = 1.60
"""``look_points``: the handle this far from the wrist camera [m] earns nothing."""
AGE_MAX = 3.0
"""The look's age is told up to this [s]."""
PROX_REACH = 0.25
"""How far the printer is felt from each point on the arm [m]: nearer than this, the vector to it."""
SCATTER_FILE = E.HERE / "starts_scatter.npz"
"""Starts with the door ajar and the hand at it (``make_starts.py``)."""
RELEASE_FILE = E.HERE / "starts_release.npz"
"""Starts at the moment the door has just opened, the hand where it was (``make_release_starts.py``)."""
CLOSE_FILE = E.HERE / "starts_close.npz"
"""``close``: the opener's end states -- the door open, the hand clear in front of it (``make_close_starts.py``)."""
SCATTER_CASING_FILE = E.HERE / "starts_scatter_casing.npz"
"""``casing_starts``: :data:`SCATTER_FILE`'s starts checked and repaired for the fingertip casings, as held in the casing
worlds (``make_casing_starts.py``); those it could not repair are left out."""
DEMO_CASING_FILE = E.HERE / "demo_clean_states_casing.npz"
"""``casing_starts``: the clean demo's states (``clean_demo.py``), the part-way starts among them checked and repaired
for the casings; part-way starts are drawn from its ``valid`` rows alone (``make_casing_starts.py``)."""
DEMOS_DIR = E.HERE / "demos_1217"
"""``demo``: the recorded demos (``demo_from_episode.py``): ``<name>.npz`` and ``<name>_states.npz``."""
DEMO_START_FROM_S = 2.0
"""``demo``: a part-way start is drawn from this far into the demo [s] (the first seconds are the start pose, which a fresh
start already is) ..."""
DEMO_OPEN_END_DEG, DEMO_CLOSE_END_DEG = 80.0, 5.0
"""... to the step the door first passes 80 degrees (an open demo) or first comes down to 5 (a close demo): past those it is
the retreat, which starts nothing the episode could still finish."""
RELEASE_START = 3
"""``start_kind`` of an episode that starts from :data:`RELEASE_FILE` (0 afresh, 1 part-way along the demo, 2 scattered)."""
CLOSE_START = 4
"""``start_kind`` of an episode that starts from :data:`CLOSE_FILE` (the opener's hand-over)."""
AFTER_FILE = E.HERE / "starts_after.npz"
"""``close_after_share``: closing states the step the fingertip is first out with the door shut, the cameras not yet having
confirmed it (``make_after_starts.py``)."""
AFTER_START = 5
"""``start_kind`` of an episode that starts from :data:`AFTER_FILE` (the door shut, the fingertip out)."""
GRIP_RANGE = (0.3, 1.0)
"""Each episode's gripper strength, a multiple of its servo's gains (uniform)."""
SLIP_P = 0.3
"""The share of episodes whose grip gives way once: the gripper opens for a while, whatever is asked."""
SLIP_START = (10, 300)
SLIP_LEN = (5, 30)
"""When it gives way and for how long [policy steps of 0.1 s] (uniform)."""
RAND_GRIP_MU = (0.4, 1.2)
"""``contact_rand``: the gripper's friction (its pads 0.6 to 0.7, its links 1.0), a multiple (uniform)."""
RAND_HANDLE_MU = (0.3, 1.0)
RAND_GLASS_MU = (0.3, 1.0)
"""``contact_rand``: the handle's and the glass's friction (1.0 each), multiples (uniform)."""
# ``actuation``: the arm as the real one answers a command, and what it does between commands.
SERVO_SMOOTH = (0.03, 0.08)
"""The real arm's own smoothing of its command, a first-order lag [s] drawn per episode (uniform). Episodes
8 and 9 (125 Hz, ur5-VLA's servo settings) are fitted best by a 56 ms delay and 50 ms of smoothing: 0.23 to
0.25 mm median, against 0.7 to 0.8 mm for the best pure delay (104 to 112 ms). The twin's position servo
trails a moving target by its kd / ke (0.2 s, measured 180 ms), so the smoothed command's velocity leads its
target by that much, which leaves it none of its own (measured 0 ms): what is left is the real arm's."""
JOINT_V_MAX = math.radians(180.0)
"""``actuation``: the most any joint's command moves [rad/s] -- the UR5's rated 180 deg/s."""
JOINT_A_MAX = 15.0
"""``actuation``: the most any joint's commanded speed changes [rad/s^2], about 860 deg/s^2: twice the
hardest the real arm accelerated in episodes 8 and 9 (99.5th percentile 101 to 425 deg/s^2 by joint), so
it leaves a real motion be and stops the step a whip needs. (The twin's joints otherwise have no torque or
speed limit at all, so the lead, asked for a wrist turned at full speed and back, whipped it.)"""
ACT_DELAY = (2, 4)
"""And each episode's commands reach the servo this many control steps (20 ms) late (uniform, inclusive):
40 to 80 ms, about the real arm's 56."""
OU_SIGMA = 0.001
OU_TAU = 0.08
"""Execution noise on every joint's target: a wandering offset of about this size [rad] (times 0.5 to 2 per
episode) that forgets itself over this long [s]. After its lag the real arm was within 0.8 mm (median) and
0.03 to 0.06 degrees of its command, decorrelating in 64 ms."""
PUSH_P = 0.01
PUSH_N = (5.0, 20.0)
PUSH_STEPS = (1, 3)
"""A push on the hand: started with this chance each policy step, of this force [N] in a random direction,
for this many policy steps (0.1 s each)."""
# ``door_kicks``: the real door jerks away from the hand, and bounces back into it, while it swings.
KICK_RATE = 0.4
"""Kicks per second while the door is between 2 and 88 degrees, times 0.5 to 2 per episode. Episode 8's
Axia80 (its tool's weight fitted off and taken away) loses firm contact (over 3 N, under 1 N for 40 ms or
more) and finds it again 3 to 8 times over its 20 s swing, by where the lines are drawn: 0.2 to 0.4 a
second; the losses last 0.1 to 2 s. The policy's swing takes about 5 s: one or two kicks."""
KICK_TAU = (0.5, 1.5)
"""A kick's twist on the door [N m], against the hinge's 0.32 of friction: for 20 to 60 ms it puts the free
edge about 5 mm off a hand pushing it at 0.1 m/s for about 0.1 s."""
KICK_STEPS = (1, 3)
"""How many control steps (20 ms) a kick lasts (uniform, inclusive)."""
KICK_TOUCH_N = 0.5
"""``close``: a door is kicked only while the tool presses on it with more than this [N] (the last policy step's peak): the kicks
are the stick-slip of a hand swinging it, and a door left open stands still (the hinge's friction holds it)."""
KICK_AWAY = 2.0 / 3.0
"""The share of kicks that jerk the door open, away from the hand; the rest bounce it back into it."""
# ``base_cam``: the cell's base camera (OAK-D, colour 640x480) looks for the handle too.
BASE_CAM_T = np.array([
    [0.32392, -0.57986, 0.74755, -0.51952],
    [-0.94609, -0.19853, 0.25594, -0.57632],
    [0.0, -0.79015, -0.61291, 1.06823],
    [0.0, 0.0, 0.0, 1.0],
])  # fmt: skip
"""The base camera in the UR base frame, OpenCV axes (+z forward, +y down): ur5-VLA's teleop overlay camera
(configs/sections/sim.yaml), set by hand over the live view; about 4 degrees off by a check of the shut
handle. Good enough for when the camera can see the handle; fusing real detections needs a calibration."""
BASE_CAM_HALF_TAN = (320.0 / 514.68, 240.0 / 514.68)
BASE_CAM_RANGE = (0.30, 2.50)
BASE_CAM_DROP = 0.30
"""The share of base looks that find nothing with the handle in view: it is about 5 px wide at 1.6 m."""
BASE_HANDLE_NOISE = 0.010
BASE_CAM_JITTER = 0.03
"""Each episode's base camera stands up to this far [m] from the pose above (its error)."""
ARM_CAPSULES = ((1, 2, 0.065), (2, 3, 0.055), (3, 4, 0.05), (4, 5, 0.05), (5, 6, 0.05), (6, 7, 0.05))
"""What of the robot can block the base camera's view: segments between DH frame origins (7: the TCP) and
their radii [m] -- the upper arm, the forearm, the wrists, and the tool stack out to the fingertips."""
AWARE_OBS = 29
AWARE_CRITIC = 2
ABS_OBS = 75
"""``abs_obs``: the actor's input as absolute quantities, positions in ``base`` [m]: the joints (6) and their speeds (6, rad/s), the
hand (3) and its x and y axes (6), ``handle_seen`` (3), the target (3) and its x and y axes (6), the wrench (6), its peaks over the
last step (2), the running peak (1), the gripper's command (1) and closure (1), the last action (7), the printer's turn seen (1),
``handle_live`` (3), the door's angle seen (1), the door glass's middle at that angle about the printer known (3), the sighting's
age (1), and five points on the arm (15: the TCP, the flange, the wrist, the middle of the forearm, the elbow)."""

# ``ring_scale`` / ``start_spread`` (v9): the robot in the middle of the table, the printer anywhere around it. The UR5,
# gravity, the tool and the wrist camera are symmetric about base z, so the printer's azimuth is a frame change at
# deployment; what varies in the canonical frame (the printer on its nominal azimuth ray) is below.
RING_RADIAL = (-0.25, 0.05)
"""The printer's offset along the ray from the base's origin to its nominal origin (xy only) [m], times ``ring_scale``
(uniform), on top of ``PLACE_RANGE * place_scale``."""
RING_YAW = math.radians(30.0)
"""Its extra turn about its own origin [rad], +-, times ``ring_scale`` (uniform)."""
CAM_AZIMUTH = math.pi
"""``base_cam`` with ``ring_scale``: the base camera's pose (BASE_CAM_T and its jitter) is turned about base z by
-phi, phi uniform in +-this, times ``ring_scale``, per episode: it is fixed in the room, and the printer is not."""
START_PAN_MAX = math.radians(90.0)
"""``start_spread``: a fresh start's shoulder pan is offset by up to this [rad], +-, times ``start_spread`` (uniform)."""
START_JOINT_MAX = 0.3
"""``start_spread``: and joints 2-6 by up to this each [rad]."""
START_TRIES = 10
"""A spread start that is invalid is drawn again this many times in all; then the unspread start stands."""
START_CLEARANCE = 0.05
"""Valid: no DH frame origin or the TCP lower than this over the table, and no wrist origin or the TCP nearer than this
to the printer's case or AMS [m]."""
SELF_PAIR_GAP = 3
"""Valid: no two arm capsules (:data:`ARM_CAPSULES`) at least this many apart in the list overlap."""
RING_RADIUS = (0.2, 1.05)
"""With ``ring_scale``, ``start_spread`` or ``wide_place``, the TCP target is held between these distances from the base's axis
[m] (an annulus, in place of :data:`WORKSPACE`'s x and y limits); its z limits stay. The outer radius was 1.0 until the wide
range: the arm opens the door at placements whose TCP reaches 1.05 m (``make_wide_place.py``'s ``ring_need``: 67.6% of the wide
range at 1.0, 71.8% at 1.05, none more beyond), within the real cell's joint limits."""
WIDE_FILE = E.HERE / "place_wide_z.npz"
"""``wide_place``: the printer placements the arm can open the door at (``make_wide_place.py``): a grid of the origin's offset
from the nominal in ``base`` x and y (a disc), the yaw's and the height's (``dx``, ``dy`` [m], ``dyaw`` [rad], ``dz`` [m]) and
which cells are reachable."""


def canonical_place(d: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Printer placements ``d [k, 4]`` (the origin's offset from the nominal in ``base`` x and y [m], the yaw's [rad], up [m]) as
    the policy's world has them, turned about the base's z by their azimuth ``theta`` (``door_policy_runtime.AzimuthFrame``): the
    origin on the nominal origin's ray, nearer or further, and the yaw less ``theta``. Returns ``(place [k, 4], theta [k])``."""
    o0 = printer_door.placement()[0][:2]
    o = o0 + d[:, :2]
    theta = np.arctan2(o[:, 1], o[:, 0]) - math.atan2(o0[1], o0[0])
    radial = np.linalg.norm(o, axis=1) - np.linalg.norm(o0)
    ray = o0 / np.linalg.norm(o0)
    return np.c_[radial[:, None] * ray, d[:, 2] - theta, d[:, 3]], theta


def _load_starts(path: Path) -> dict[str, np.ndarray]:
    """A saved starts file; one saved before the printer had a height (three numbers a place) stood it on the table."""
    z = dict(np.load(path))
    if z["place"].shape[1] == 3:
        z["place"] = np.c_[z["place"], np.zeros(len(z["place"]))]
    return z


def _expmap(w: np.ndarray) -> np.ndarray:
    """Rotation matrices ``[N, 3, 3]`` of rotation vectors ``[N, 3]``."""
    th = np.linalg.norm(w, axis=1)
    k = w / np.maximum(th, 1e-12)[:, None]
    K = np.zeros((len(w), 3, 3))
    K[:, 0, 1], K[:, 0, 2], K[:, 1, 0] = -k[:, 2], k[:, 1], k[:, 2]
    K[:, 1, 2], K[:, 2, 0], K[:, 2, 1] = -k[:, 0], -k[:, 1], k[:, 0]
    s, c = np.sin(th)[:, None, None], np.cos(th)[:, None, None]
    return np.eye(3)[None] + s * K + (1 - c) * (K @ K)


def ik_pose(q: np.ndarray, p_goal: np.ndarray, R_goal: np.ndarray, iters: int = 3, damping: float = 0.02) -> np.ndarray:
    """Joints near ``q`` that put the TCP at ``p_goal``, ``R_goal`` (damped least squares)."""
    q = q.copy()
    eye = np.eye(6) * damping**2
    for _ in range(iters):
        J, p, R = tcp_jacobian(q)
        e = np.concatenate([p_goal - p, _rotvec(R_goal @ np.transpose(R, (0, 2, 1)))], 1)
        JT = np.transpose(J, (0, 2, 1))
        q = q + np.einsum("nij,nj->ni", JT, np.linalg.solve(J @ JT + eye, e[..., None])[..., 0])
    return q


def _seg_seg_dist(p1: np.ndarray, q1: np.ndarray, p2: np.ndarray, q2: np.ndarray) -> np.ndarray:
    """The least distance between segments ``p1-q1`` and ``p2-q2`` ``[k, 3]`` each (clamped closest points)."""
    d1, d2, r = q1 - p1, q2 - p2, p1 - p2
    a, e = np.einsum("ki,ki->k", d1, d1), np.einsum("ki,ki->k", d2, d2)
    b, c, f = np.einsum("ki,ki->k", d1, d2), np.einsum("ki,ki->k", d1, r), np.einsum("ki,ki->k", d2, r)
    den = a * e - b * b
    s = np.where(den > 1e-12, np.clip((b * f - c * e) / np.maximum(den, 1e-12), 0.0, 1.0), 0.0)
    t = (b * s + f) / np.maximum(e, 1e-12)
    s = np.where(
        t < 0.0,
        np.clip(-c / np.maximum(a, 1e-12), 0.0, 1.0),
        np.where(t > 1.0, np.clip((b - c) / np.maximum(a, 1e-12), 0.0, 1.0), s),
    )
    t = np.clip(t, 0.0, 1.0)
    return np.linalg.norm((p1 + s[:, None] * d1) - (p2 + t[:, None] * d2), axis=1)


def _seg_box_hit(a: np.ndarray, b: np.ndarray, lo, hi) -> np.ndarray:
    """Whether segments ``a-b`` ``[k, 3]`` pass through an axis-aligned box (slab test)."""
    lo, hi = np.asarray(lo, dtype=float), np.asarray(hi, dtype=float)
    d = b - a
    inv = 1.0 / np.where(np.abs(d) < 1e-12, 1e-12, d)
    t0, t1 = (lo - a) * inv, (hi - a) * inv
    enter = np.minimum(t0, t1).max(1)
    leave = np.maximum(t0, t1).min(1)
    return (enter <= leave) & (leave >= 0.0) & (enter <= 1.0)


class FreeDoorFleet(DoorFleet):
    """The fleet with the hand the policy's to drive; ``step(actions)`` takes ``[N, 7]`` in ``[-1, 1]``."""

    ACT_DIM = 7
    OBS_DIM = 39
    CRITIC_DIM = OBS_DIM + 4
    UPEAK_COL = 29

    def __init__(
        self,
        num_worlds: int = 1024,
        seed: int = 0,
        demo_start_share: float = 0.3,
        place_scale: float = 0.0,
        place_obs: bool = True,
        rand: bool = False,
        self_collide: bool = True,
        aware: bool = False,
        scatter_share: float = 0.0,
        contact_rand: bool = False,
        actuation: bool = False,
        speed_reward: bool = False,
        jerk_penalty: bool = False,
        nongrip_half: bool = False,
        door_kicks: bool = False,
        self_half: bool = False,
        over_penalty: bool = False,
        over_half: bool = False,
        case_half: bool = False,
        tool_load: bool = False,
        joint_penalty: bool = False,
        base_cam: bool = False,
        tip_only: bool = False,
        tip_casing: bool = False,
        release: bool = False,
        release_decay: float = 0.0,
        release_start_share: float = 0.0,
        grip_comp: bool = False,
        ring_scale: float = 0.0,
        start_spread: float = 0.0,
        casing_starts: bool = False,
        table_press: bool = False,
        table_clear: float = 0.0,
        square_table: float = 0.0,
        casing_foam: bool = False,
        upeak_cap: float = 0.0,
        wide_place: float = 0.0,
        place_up: float = 0.0,
        view_start_share: float = 0.0,
        ring_radius: tuple[float, float] = RING_RADIUS,
        close: bool = False,
        close_start_share: float = 0.0,
        close_after_share: float = 0.0,
        close_door_max: float = CLOSE_DOOR_RANGE[1],
        shut_input: bool = False,
        abs_obs: bool = False,
        closed_deg: float = E.SHUT_DEG,
        confirm_sightings: int = 0,
        confirm_deg: float | None = None,
        step_points: float = 0.0,
        shut_points: float = 0.0,
        look_points: float = 0.0,
        press_free_n: float = E.DOOR_FREE_N,
        press_points: float = 0.0,
        press_pay_n: tuple[float, float] = E.PRESS_BAND_N,
        wrist_near: float = CAM_RANGE[0],
        finger_mask: bool = False,
        demo: str | None = None,
    ) -> None:
        if shut_input and not close:
            raise ValueError("shut_input needs close")
        if casing_foam and not tip_casing:
            raise ValueError("casing_foam needs tip_casing")
        if demo is not None and not demo.startswith(("open", "close")):
            raise ValueError(f"demo {demo!r} is neither an open nor a close demo (its name starts with open or close)")
        if demo is not None and demo.startswith("close") != bool(close):
            raise ValueError(f"demo {demo!r} does not match close={close}")
        if close and (
            release or release_start_share > 0 or (demo_start_share > 0 and demo is None) or scatter_share > 0
        ):
            raise ValueError(
                "close starts are fresh (the door open to a random angle), from the opener's hand-over or, with a close "
                "demo, part-way along it: no release, release starts, scattered starts or the clean demo's"
            )
        if not 0.0 <= close_start_share <= 1.0 or (close_start_share > 0 and not close):
            raise ValueError(f"close_start_share {close_start_share} is outside [0, 1], or close is off")
        if not CLOSE_DOOR_RANGE[0] < close_door_max <= CLOSE_DOOR_RANGE[1]:
            raise ValueError(
                f"close_door_max {close_door_max} is outside ({CLOSE_DOOR_RANGE[0]}, {CLOSE_DOOR_RANGE[1]}]"
            )
        for name, v in (("ring_scale", ring_scale), ("start_spread", start_spread), ("wide_place", wide_place)):
            if not 0.0 <= v <= 1.0:
                raise ValueError(f"{name} {v} is outside [0, 1]")
        self.ring_scale = float(ring_scale)
        """How much of :data:`RING_RADIAL`, :data:`RING_YAW` and :data:`CAM_AZIMUTH` each episode draws (a curriculum
        grows it); 0 leaves the printer, the base camera and the workspace as they were."""
        self.start_spread = float(start_spread)
        """How much of :data:`START_PAN_MAX` and :data:`START_JOINT_MAX` a fresh start's arm is moved by (a curriculum
        grows it); 0 leaves the starts as they were."""
        self.wide_place = float(wide_place)
        """Over 0: each episode's printer is a reachable placement of :data:`WIDE_FILE` (uniform over its cells and within each)
        whose origin is within this share of the file's disc of the nominal and whose yaw is within this share of its yaw range,
        in the policy's world (:func:`canonical_place`), with the base camera at a random azimuth as the ring's; it takes the
        place of the ring's and :data:`PLACE_RANGE`'s draws. A curriculum grows it to 1, the whole range."""
        self._wide: dict | None = None
        if not 0.0 <= place_up <= 0.05:
            raise ValueError(f"place_up {place_up} is outside [0, 0.05] (make_wide_place.UP_M)")
        self.place_up = float(place_up)
        """Each episode's printer is raised off the table by up to this, uniformly [m] (it stands on something), the policy
        told of it only through the handle it is given; 0: on the table. With ``wide_place`` the placement is one reachable at
        that height, and the height is drawn within that same share of this (its curriculum grows both together)."""
        self.ring_radius = (float(ring_radius[0]), float(ring_radius[1]))
        """The annulus [m] :meth:`_clamp_target` holds the target to (:data:`RING_RADIUS`; a checkpoint from before the wide range
        trained with 1.0 outside: its settings' ``RING_RADIUS``)."""
        if not 0.0 <= view_start_share <= 1.0:
            raise ValueError(f"view_start_share {view_start_share} is outside [0, 1]")
        self.view_start_share = float(view_start_share)
        """With ``wide_place``, the share of fresh starts at the real cell's start: the canonical start where the robot is, the
        printer turned about the base by ``theta`` (in the policy's world the pan is the canonical start's less ``theta``), with
        the start noise and no spread. The real run finds the printer from there and does not move before the policy's first
        step."""
        self.demo_start_share = float(demo_start_share)
        self.release_start_share = float(release_start_share)
        """The share of episodes that start at the moment the door has just opened (:data:`RELEASE_FILE`), in
        their release phase from step 0: practice for the release alone. They are not fresh openings."""
        if self.release_start_share > 0 and not release:
            raise ValueError("release_start_share needs release")
        if demo_start_share + scatter_share + self.release_start_share > 1.0 + 1e-9:
            raise ValueError("demo_start_share + scatter_share + release_start_share is over 1")
        if casing_starts and not tip_casing:
            raise ValueError("casing_starts needs tip_casing")
        self.casing_starts = bool(casing_starts)
        """The part-way and scattered starts are those made for the fingertip casings (:data:`DEMO_CASING_FILE`,
        :data:`SCATTER_CASING_FILE`): the stored ones put the casing up to 12 mm inside the glass, the handle or a post."""
        self.place_scale = float(place_scale)
        """How much of :data:`PLACE_RANGE` each episode's printer is moved by (a curriculum grows it)."""
        self.place_obs = bool(place_obs)
        """Whether the policy sees the printer's turn (and the critic its true place): v3's first run did not."""
        self.OBS_DIM = 40 if self.place_obs else 39
        self.rand = bool(rand)
        """Whether each episode draws its own dynamics, sensor offset and speed gain (v4)."""
        self.aware = bool(aware)
        """v5: the door seen live by the wrist camera, the printer felt from the arm, the gripper unreliable,
        and the touch and approach door-neutral (any part of the door, its free edge)."""
        self.CRITIC_DIM = self.OBS_DIM + 4 + (3 if self.place_obs else 0) + (4 if self.rand else 0)
        if self.aware:
            self.OBS_DIM += AWARE_OBS
            self.CRITIC_DIM += AWARE_OBS + AWARE_CRITIC
        self.shut_input = bool(shut_input)
        """``close``: the actor's last input says the door is shut (at or under :data:`door_env.SHUT_DEG`), as a wired door switch
        read by the arm's controller would; the critic's input is built from the actor's, so it takes it too."""
        if self.shut_input:
            self.OBS_DIM += 1
            self.CRITIC_DIM += 1
        self.abs_obs = bool(abs_obs)
        """The actor's input as absolute positions (:data:`ABS_OBS`) in place of the hand-relative ones and the
        distances to the printer; the critic's input is the relative form's, as before."""
        if self.abs_obs:
            if not (self.aware and self.place_obs) or self.shut_input:
                raise ValueError("abs_obs needs aware and place_obs, and not shut_input")
            self.OBS_DIM = ABS_OBS
        self._shut_rng = np.random.default_rng(seed + 32452843)
        """Draws which episodes read the switch one step late, apart from ``rng`` so that off it takes nothing."""
        self._shut_lag = np.zeros(num_worlds, dtype=bool)
        """``shut_input``: this episode's switch shows the door as it was one policy step ago (half of them)."""
        self.scatter_share = float(scatter_share)
        self.contact_rand = bool(contact_rand)
        self.actuation = bool(actuation)
        self.door_kicks = bool(door_kicks)
        self.base_cam = bool(base_cam)
        """The base camera looks for the handle as well as the wrist camera (``_look_base``)."""
        """The door is kicked now and then while it swings (:data:`KICK_RATE`)."""
        self.kick_blend = 1.0
        """How much of the kick rate is in (a training ramp grows it from 0)."""
        self.act_blend = 1.0
        """How much of the actuation model is in (a training ramp grows it from 0, the twin's bare servo, to 1):
        the servo's target is this mix of the policy's own and the modelled one, and the pushes are scaled."""
        """The arm's lag and the noise between commands (a delay, a wandering execution error, pushes); the
        policy's inputs are as they were."""
        """Each episode draws its own friction on the gripper, the handle and the glass; neither the policy nor
        the critic is told (so a run without it can be resumed with it)."""
        self.scatter = (
            dict(np.load(SCATTER_CASING_FILE if self.casing_starts else SCATTER_FILE))
            if self.scatter_share > 0
            else None
        )
        self.close_start_share = float(close_start_share)
        """``close``: the share of episodes that start where the opener hands over (:data:`CLOSE_FILE`: the door open, the hand
        clear in front of it); the rest start fresh, the door open to a random angle (:data:`CLOSE_DOOR_RANGE`)."""
        self.release_starts = _load_starts(RELEASE_FILE) if self.release_start_share > 0 else None
        self.close_door_max = float(close_door_max)
        """``close``: the most a fresh start's door is open [deg] (:data:`CLOSE_DOOR_RANGE`'s upper end by default)."""
        self.close_starts = _load_starts(CLOSE_FILE) if self.close_start_share > 0 else None
        if not 0.0 <= close_after_share <= 1.0 or (close_after_share > 0 and not close):
            raise ValueError(f"close_after_share {close_after_share} is outside [0, 1], or close is off")
        self.close_after_share = float(close_after_share)
        """``close``: the share of episodes that start with the door shut and the fingertip out (:data:`AFTER_FILE`), so that
        only the look and the finish are left; the hand-over's share is of the rest."""
        self.after_starts = _load_starts(AFTER_FILE) if self.close_after_share > 0 else None
        self._door_rng = np.random.default_rng(seed + 15485863)
        """``close``: the fresh starts' door angles, apart from ``rng``."""
        self._ring_rng = np.random.default_rng(seed + 104729)
        self._spread_rng = np.random.default_rng(seed + 130873)
        """The ring's and the spread's draws, apart from ``rng`` so that off they take nothing."""
        self._rs_rng = np.random.default_rng(seed + 7919)
        self._up_rng = np.random.default_rng(seed + 179426549)
        """The printer's height draws, apart from ``rng`` so that off they take nothing."""
        """Draws which episodes start from a release start, apart from ``rng`` so that off it takes nothing."""
        self.start_noise = RAND_START_NOISE if self.rand else START_NOISE
        self.handle_noise = RAND_HANDLE_NOISE if self.rand else HANDLE_NOISE
        self.yaw_noise = RAND_YAW_NOISE if self.rand else YAW_NOISE
        self.demo_name = demo
        """The recorded demo the expert and the part-way starts use (``demos_1217/<name>_states.npz``); None is the clean demo."""
        if demo is not None:
            clean = np.load(DEMOS_DIR / f"{demo}_states.npz")
        else:
            clean = np.load(DEMO_CASING_FILE if self.casing_starts else E.HERE / "demo_clean_states.npz")
        self.clean_t = clean["t"]
        self.clean_q = clean["joint_q"]
        self.clean_qd = clean["joint_qd"]
        self.clean_cmd = clean["q_cmd"]
        self.clean_g = clean["g_cmd"]
        self.clean_door = clean["door_deg"]
        self.clean_touched = np.maximum.accumulate(clean["handle_dist"] < 0.05)
        super().__init__(
            num_worlds=num_worlds,
            seed=seed,
            reward="staged",
            self_collide=self_collide,
            neutral=self.aware,
            case_counts=self.aware,
            speed_reward=speed_reward,
            jerk_penalty=jerk_penalty,
            nongrip_half=nongrip_half,
            joint_penalty=joint_penalty,
            self_half=self_half,
            over_penalty=over_penalty,
            over_half=over_half,
            case_half=case_half,
            tool_load=tool_load,
            tip_only=tip_only,
            tip_casing=tip_casing,
            release=release,
            release_decay=release_decay,
            grip_comp=grip_comp,
            table_press=table_press,
            table_clear=table_clear,
            square_table=square_table,
            casing_foam=casing_foam,
            upeak_cap=upeak_cap,
            close=close,
            closed_deg=closed_deg,
            confirm_sightings=confirm_sightings,
            confirm_deg=confirm_deg,
            step_points=step_points,
            shut_points=shut_points,
            look_points=look_points,
            press_free_n=press_free_n,
            press_points=press_points,
            press_pay_n=press_pay_n,
        )
        if (self.confirm_sightings > 0 or self.look_points > 0) and not self.aware:
            raise ValueError("confirm_sightings and look_points need aware (the cameras)")
        if not 0.05 <= wrist_near < CAM_RANGE[1]:
            raise ValueError(f"wrist_near {wrist_near} is outside [0.05, {CAM_RANGE[1]})")
        self.wrist_near = float(wrist_near)
        """The nearest the wrist camera finds the handle [m, along its view]; :data:`CAM_RANGE`'s by default. The real
        detector found it down to 0.17 m, the fingertip at the handle (the 2026-12-11 door runs)."""
        self.finger_mask = bool(finger_mask)
        """The wrist camera misses the handle where the gripper's fingers block its image (:data:`WRIST_FINGERS`)."""
        self._finger_line = {k: np.interp(np.arange(640), *np.array(v).T) for k, v in WRIST_FINGERS.items()}
        n = self.n
        self.d0 = D_REF
        self.q_tgt = np.zeros((n, 6))
        self.q_prev_tgt = np.zeros((n, 6))
        self.p_tgt = np.zeros((n, 3))
        self.R_tgt = np.tile(np.eye(3), (n, 1, 1))
        self.g_cmd = np.zeros(n)
        self.handle_seen = np.tile(printer_door.handle_centre(), (n, 1))
        self.yaw_seen = np.zeros(n)
        self.start_k = np.zeros(n, dtype=int)
        """Where along the clean demo each world's episode started (its control step; 0 is the start)."""
        self.last_action = np.zeros((n, self.ACT_DIM))
        self.ft_bias = np.zeros((n, 6))
        """Each world's Axia80 offset for the episode (``rand``)."""
        self.vgain = np.ones(n)
        """Each world's gain on the commanded hand speed (``rand``)."""
        k_lo, k_hi = int(8.0 / CTRL_DT), len(self.clean_t) - int(5.0 / CTRL_DT)
        if demo is not None:
            k_lo = int(DEMO_START_FROM_S / CTRL_DT)
            deg = self.clean_door
            past = (
                deg >= DEMO_OPEN_END_DEG
                if not close
                else (np.arange(len(deg)) > np.argmax(deg)) & (deg <= DEMO_CLOSE_END_DEG)
            )
            k_hi = int(np.argmax(past)) if past.any() else len(deg)
        self._demo_range = (k_lo, k_hi)
        self._demo_ks = np.arange(k_lo, k_hi)
        """The clean demo's rows a part-way start is drawn from: the range, or its valid rows (``casing_starts``)."""
        if (self.casing_starts or demo is not None) and "valid" in clean:
            self._demo_ks = self._demo_ks[clean["valid"][k_lo:k_hi]]
        from cell import T_FLANGE_CAM

        self.T_flange_cam = T_FLANGE_CAM
        self.handle_live = self.handle_seen.copy()
        """The handle where the wrist camera last found it, ``base`` [m]."""
        self.cam_age = np.zeros(n)
        """How long ago that was [s]."""
        self._cam_meas = self.handle_seen.copy()
        self._cam_ok = np.zeros(n, dtype=bool)
        self._cam_door = np.zeros(n)
        """The door's true angle when the look in flight (``_cam_meas``) was taken [deg]."""
        self.start_kind = np.zeros(n, dtype=int)
        self.start_sub = np.full(n, -1)
        """For a scattered start, its kind in the library (0 outside the edge, 1 behind the glass, 2 beside the
        edge, 3 the edge caged in the open gripper); -1 otherwise."""
        """How each world's episode started: 0 afresh, 1 part-way along the clean demo, 2 scattered."""
        # States stored before the handle had its bearing lack its coordinate: it goes in at 0.
        if self.handle_spin is not None:

            def fit(rows: np.ndarray, width: int, at: int) -> np.ndarray:
                return np.insert(rows, at, 0.0, axis=1) if rows.shape[1] == width - 1 else rows

            self.clean_q = fit(self.clean_q, self.cpw, self.handle_spin)
            self.clean_qd = fit(self.clean_qd, self.dpw, self.handle_spin_dof)
            if self.scatter is not None:
                self.scatter["joint_q"] = fit(self.scatter["joint_q"], self.cpw, self.handle_spin)
        for starts, file in (
            (self.release_starts, RELEASE_FILE),
            (self.close_starts, CLOSE_FILE),
            (self.after_starts, AFTER_FILE),
        ):
            if starts is not None:
                for name, width in (("joint_q", self.cpw), ("joint_qd", self.dpw)):
                    if starts[name].shape[1] != width:
                        raise ValueError(
                            f"{file.name} {name} rows are {starts[name].shape[1]} wide, the worlds' {width}"
                        )
        for name, rows, width in (("clean_q", self.clean_q, self.cpw), ("clean_qd", self.clean_qd, self.dpw)):
            if rows.shape[1] != width:
                raise ValueError(f"{name} rows are {rows.shape[1]} wide, the worlds' {width}")
        ke = self.model.joint_target_ke.numpy()[self.arm_dof]
        kd = self.model.joint_target_kd.numpy()[self.arm_dof]
        self._lead_tau = kd / np.maximum(ke, 1e-9)
        b = ACT_DELAY[1] + 1
        self._act_buf = np.zeros((b, n, 6))
        self._act_head = 0
        self._qf = np.zeros((n, 6))
        self._vf = np.zeros((n, 6))
        self._ou = np.zeros((n, 6))
        self.delay_steps = np.full(n, ACT_DELAY[0])
        self.ou_sigma = np.full(n, OU_SIGMA)
        self.servo_tau = np.full(n, float(np.mean(SERVO_SMOOTH)))
        """Each episode's smoothing of the command [s] (:data:`SERVO_SMOOTH`)."""
        self._push_vec = np.zeros((n, 3))
        self._push_left = np.zeros(n, dtype=int)
        self.base_cam_pos = np.tile(BASE_CAM_T[:3, 3], (n, 1))
        """Each episode's base camera position [m, base] (jittered about BASE_CAM_T's)."""
        self.base_cam_R = np.tile(BASE_CAM_T[:3, :3], (n, 1, 1))
        """Each episode's base camera's axes in ``base`` (BASE_CAM_T's, turned about z by -phi with ``ring_scale``)."""
        self.cam_phi = np.zeros(n)
        self.ep_radial = np.zeros(n)
        self.ep_turn = np.zeros(n)
        self.ep_world = np.full((n, 4), np.nan)
        self.ep_theta = np.zeros(n)
        """``wide_place``: each episode's printer's azimuth from the nominal about the base [rad] (the policy's world is turned by
        it); 0 for the other draws."""
        self.ep_view = np.zeros(n, dtype=bool)
        """Whether the episode started at the real cell's start (``view_start_share``)."""
        """``wide_place``: each episode's printer as drawn, its offset from the nominal in ``base`` (nan for the other draws)."""
        self.ep_pan = np.zeros(n)
        self.ep_fell_back = np.zeros(n, dtype=bool)
        """Each episode's printer's offset along the ray [m], its turn [rad], its start's pan offset [rad] and whether its
        spread start fell back to the unspread one."""
        self.stats = dict.fromkeys(
            (
                "demo_tried",
                "demo_fell",
                "scatter_tried",
                "scatter_fell",
                "spread_tried",
                "spread_fell",
                "door_tried",
                "door_fell",
            ),
            0,
        )
        """Cumulative counts: starts held at the printer (part-way along the demo, scattered) and those whose IK did not
        follow the printer (they start afresh); fresh starts spread and those that fell back."""
        self.seen_wrist = np.zeros(n)
        self.seen_base = np.zeros(n)
        self.looks = np.zeros(n)
        """This episode's policy steps with a fresh look from the wrist camera, the base camera, and in all."""
        self.kick_rate = np.full(n, KICK_RATE)
        self.kicks = np.zeros(n, dtype=int)
        """How many kicks this episode has had."""
        self.slip_start = np.full(n, -1)
        self.slip_len = np.zeros(n, dtype=int)
        self.slipping = np.zeros(n, dtype=bool)

    # ------------------------------------------------------------ resets
    def _reset_worlds(self, worlds: np.ndarray) -> None:
        if not len(worlds):
            return
        from robosimstudio.core.streams import reading

        worlds = np.asarray(worlds, dtype=int)
        k_n = len(worlds)
        if hasattr(self, "joint_q"):
            self.recover(worlds[~np.isfinite(self.joint_q[worlds]).all(1)])
        place = np.c_[self.rng.uniform(-1.0, 1.0, (k_n, 3)) * PLACE_RANGE * self.place_scale, np.zeros(k_n)]
        if self.place_up > 0:
            place[:, 3] = self._up_rng.uniform(0.0, self.place_up * (self.wide_place or 1.0), k_n)
        self.ep_world[worlds] = np.nan
        self.ep_theta[worlds] = 0.0
        if self.wide_place > 0:  # the printer anywhere in the wide range the arm reaches, in the policy's world
            d = self._wide_draw(place[:, 3])
            place, self.ep_theta[worlds] = canonical_place(d)
            self.ep_world[worlds] = d
        elif self.ring_scale > 0:  # the printer nearer or further along its ray from the base, and turned
            ray = printer_door.placement()[0][:2]
            ray = ray / np.linalg.norm(ray)
            radial = self._ring_rng.uniform(RING_RADIAL[0], RING_RADIAL[1], k_n) * self.ring_scale
            place[:, :2] += radial[:, None] * ray
            place[:, 2] += self._ring_rng.uniform(-RING_YAW, RING_YAW, k_n) * self.ring_scale
        rs = np.zeros(k_n, dtype=bool)
        saved, share = (
            (self.close_starts, self.close_start_share)
            if self.close
            else (self.release_starts, self.release_start_share)
        )
        if (
            saved is not None
        ):  # which episodes start at the open door (the release's, the opener's hand-over), and from which state
            rs = self._rs_rng.random(k_n) < share
            pool = np.arange(len(saved["door_deg"]))
            # a hand-over whose printer is within the wide range drawn so far
            if self.wide_place > 0 and "world" in saved:
                pool = self._within_wide(saved["world"])
            rj = pool[self._rs_rng.integers(0, len(pool), size=k_n)]
            place[rs] = saved["place"][rj[rs]]
            self.ep_world[worlds[rs]] = saved["world"][rj[rs]] if "world" in saved else np.nan
            self.ep_theta[worlds[rs]] = 0.0  # the saved state is in the sim's world already
        ra = np.zeros(k_n, dtype=bool)
        if self.after_starts is not None:  # the door shut and the fingertip out, the printer where it stood
            ra = self._rs_rng.random(k_n) < self.close_after_share
            rs &= ~ra
            ja = self._rs_rng.integers(0, len(self.after_starts["door_deg"]), size=k_n)
            place[ra] = self.after_starts["place"][ja[ra]]
        self.place_printer(worlds, place)
        ray = printer_door.placement()[0][:2]
        self.ep_radial[worlds] = place[:, :2] @ (ray / np.linalg.norm(ray))
        self.ep_turn[worlds] = place[:, 2]
        if self.rand or self.aware:
            nominal = np.ones(k_n)
            self.set_dynamics(
                worlds,
                (self.rng.uniform(*RAND_FRICTION, k_n) if self.rand else nominal) * printer_door.DOOR_FRICTION,
                (self.rng.uniform(*RAND_DAMPING, k_n) if self.rand else nominal) * printer_door.DOOR_DAMPING,
                self.rng.uniform(*RAND_MAGNET, k_n) if self.rand else nominal * printer_door.MAGNET_FORCE,
                self.rng.uniform(*GRIP_RANGE, k_n) if self.aware else None,
            )
        if self.rand:
            self.ft_bias[worlds] = (
                self.rng.normal(0.0, 1.0, (k_n, 6)) * np.r_[[RAND_FT_BIAS[0]] * 3, [RAND_FT_BIAS[1]] * 3]
            )
            self.vgain[worlds] = self.rng.uniform(*RAND_VGAIN, k_n)
        if self.contact_rand:
            self.set_contact_friction(
                worlds,
                np.stack(
                    [
                        self.rng.uniform(*RAND_GRIP_MU, k_n),
                        self.rng.uniform(*RAND_HANDLE_MU, k_n),
                        self.rng.uniform(*RAND_GLASS_MU, k_n),
                    ],
                    1,
                ),
            )
        if self.door_kicks:
            self.kick_rate[worlds] = KICK_RATE * np.exp(self.rng.uniform(np.log(0.5), np.log(2.0), k_n))
            self.kicks[worlds] = 0
        if self.aware:
            slip = self.rng.random(k_n) < SLIP_P
            self.slip_start[worlds] = np.where(slip, self.rng.integers(*SLIP_START, size=k_n), -1)
            self.slip_len[worlds] = self.rng.integers(*SLIP_LEN, size=k_n)
            self.slipping[worlds] = False
        with reading():
            jq = self.pipeline.state_0.joint_q.numpy().copy()
            jqd = self.pipeline.state_0.joint_qd.numpy().copy()
        # Three kinds of start: afresh at the clean demo's first pose; part-way along the clean demo; or
        # scattered, the door ajar and the hand at it (open or shut) where the demo's way does not apply.
        u = self.rng.random(k_n)
        # (the release starts take their share first; the others' thresholds are over what is left)
        left = max(1.0 - share, 1e-9)
        part_way = (u < self.demo_start_share / left) & ~(rs | ra)
        scattered = (
            (~part_way) & (u < (self.demo_start_share + self.scatter_share) / left) & ~(rs | ra)
            if self.scatter is not None
            else np.zeros(k_n, dtype=bool)
        )
        ks = np.where(part_way, self._demo_ks[self.rng.integers(0, len(self._demo_ks), size=k_n)], 0)
        js = np.where(
            scattered, self.rng.integers(0, len(self.scatter["door_deg"]), size=k_n) if scattered.any() else 0, 0
        )
        rows = self.clean_q[ks].astype(np.float64)
        q_arm = rows[:, self.arm].copy()
        q_cmd = self.clean_cmd[ks].astype(np.float64)
        g0 = np.where(part_way, self.clean_g[ks], 0.0)
        door0 = np.where(part_way, self.clean_door[ks], 0.0)
        vel = np.where(part_way[:, None], self.clean_qd[ks], 0.0)
        if scattered.any():
            sc = np.flatnonzero(scattered)
            rows[sc] = self.scatter["joint_q"][js[sc]]
            q_arm[sc] = rows[sc][:, self.arm]
            q_cmd[sc] = self.scatter["q_cmd"][js[sc]]
            g0[sc] = self.scatter["g"][js[sc]]
            door0[sc] = self.scatter["door_deg"][js[sc]]
            vel[sc] = 0.0
        if rs.any():  # the moment the door opened (the opener handed over): the whole state, the printer where it stood
            r = np.flatnonzero(rs)
            rows[r] = saved["joint_q"][rj[r]]
            q_arm[r] = rows[r][:, self.arm]
            q_cmd[r] = saved["q_cmd"][rj[r]]
            g0[r] = saved["g"][rj[r]]
            door0[r] = saved["door_deg"][rj[r]]
            vel[r] = saved["joint_qd"][rj[r]]
        if ra.any():
            r = np.flatnonzero(ra)
            rows[r] = self.after_starts["joint_q"][ja[r]]
            q_arm[r] = rows[r][:, self.arm]
            q_cmd[r] = self.after_starts["q_cmd"][ja[r]]
            g0[r] = self.after_starts["g"][ja[r]]
            door0[r] = self.after_starts["door_deg"][ja[r]]
            vel[r] = self.after_starts["joint_qd"][ja[r]]
        # A start at the door has the arm moved along with the printer (by IK on the TCP: the tool is where
        # it was against the door). Where the IK falls short, the world starts afresh.
        held = np.flatnonzero(part_way | scattered)
        if len(held):
            qa, ok_a = self._follow_printer(q_arm[held], worlds[held])
            qc, ok_c = self._follow_printer(q_cmd[held], worlds[held])
            ok = ok_a & ok_c
            for kind, sel in (("demo", part_way[held]), ("scatter", scattered[held])):
                self.stats[f"{kind}_tried"] += int(sel.sum())
                self.stats[f"{kind}_fell"] += int((sel & ~ok).sum())
            q_arm[held[ok]], q_cmd[held[ok]] = qa[ok], qc[ok]
            bad = held[~ok]
            part_way[bad] = False
            scattered[bad] = False
            ks[bad] = 0
            rows[bad] = self.clean_q[0]
            q_arm[bad] = self.clean_q[0][self.arm]
            g0[bad], door0[bad], vel[bad] = 0.0, 0.0, 0.0
        fresh = ~(part_way | scattered | rs | ra)
        q_arm[fresh] += self.rng.normal(0.0, self.start_noise, (int(fresh.sum()), 6))
        self.ep_pan[worlds] = 0.0
        self.ep_fell_back[worlds] = False
        view = np.zeros(k_n, dtype=bool)
        if self.wide_place > 0:
            view = fresh & (self._spread_rng.random(k_n) < self.view_start_share)
        q_arm[view, 0] -= self.ep_theta[worlds[view]]  # the arm where the real one stands: not turned with the printer
        self.ep_pan[worlds[view]] = -self.ep_theta[worlds[view]]
        self.ep_view[worlds] = view
        if self.start_spread > 0 and (fresh & ~view).any():
            f = np.flatnonzero(fresh & ~view)
            q_arm[f], self.ep_pan[worlds[f]], fell = self._spread_start(q_arm[f], worlds[f])
            self.ep_fell_back[worlds[f]] = fell
            self.stats["spread_tried"] += len(f)
            self.stats["spread_fell"] += int(fell.sum())
        if self.close and fresh.any():  # the door open to a random angle the arm does not stand in
            f = np.flatnonzero(fresh)
            door0[f], fell = self._open_door_start(q_arm[f], worlds[f])
            self.stats["door_tried"] += len(f)
            self.stats["door_fell"] += int(fell.sum())
        if self.aware:  # a fresh start's gripper may be shut already
            g0 = np.where(fresh, (self.rng.random(k_n) < 0.5).astype(float), g0)
        rows[:, self.arm] = q_arm
        rows[:, self.door] = np.radians(door0)
        vel[:, self.arm_dof] = 0.0
        jq.reshape(self.n, self.cpw)[worlds] = rows
        jqd.reshape(self.n, self.dpw)[worlds] = vel
        self._write_state(jq, jqd)
        self.start_k[worlds] = ks
        self.start_kind[worlds] = np.where(
            ra,
            AFTER_START,
            np.where(
                rs, CLOSE_START if self.close else RELEASE_START, np.where(part_way, 1, np.where(scattered, 2, 0))
            ),
        )
        self.start_sub[worlds] = np.where(scattered, self.scatter["kind"][js] if self.scatter is not None else -1, -1)
        q = q_arm
        # A start at the door keeps its own target: the hand pressing where the replay (or the hold) pressed.
        q_tgt = np.where((part_way | scattered | rs | ra)[:, None], q_cmd, q)
        self.q_tgt[worlds] = q_tgt
        self.q_prev_tgt[worlds] = q_tgt
        p, R = tcp_pose(q_tgt)
        self.p_tgt[worlds], self.R_tgt[worlds] = p, R
        self.g_cmd[worlds] = g0
        self.handle_seen[worlds] = self.handle_pos[worlds] + self.rng.normal(0.0, self.handle_noise, (k_n, 3))
        self.yaw_seen[worlds] = self.place[worlds, 2] + self.rng.normal(0.0, self.yaw_noise, k_n)
        self._write_arm_targets(q_tgt, self.g_cmd[worlds], worlds)
        if self.actuation:
            self._act_buf[:, worlds] = q_tgt[None]
            self._qf[worlds] = q_tgt
            self._vf[worlds] = 0.0
            self._ou[worlds] = 0.0
            self.delay_steps[worlds] = self.rng.integers(ACT_DELAY[0], ACT_DELAY[1] + 1, size=k_n)
            self.ou_sigma[worlds] = OU_SIGMA * self.rng.uniform(0.5, 2.0, k_n)
            self.servo_tau[worlds] = self.rng.uniform(*SERVO_SMOOTH, k_n)
            self._push_left[worlds] = 0
        # The episode's bookkeeping, its points counted from where it starts.
        for name in (
            "u_peak",
            "peak_f",
            "peak_t",
            "arm_peak",
            "self_peak",
            "case_peak",
            "qd_peak",
            "jerk_sum",
            "f_sum",
            "collected",
            "points",
            "door_prev",
        ):
            getattr(self, name)[worlds] = 0.0
        self.nongrip_hit[worlds] = False
        self._reset_tracking(worlds)
        self.steps[worlds] = 0
        self.last_action[worlds] = 0.0
        self.wrench[worlds] = 0.0
        self.u_period[worlds] = 0.0
        self.door_deg[worlds] = door0
        self.door_prev[worlds] = door0
        if self.shut_input:
            self._shut_lag[worlds] = self._shut_rng.random(len(worlds)) < 0.5
        self.best_door[worlds] = np.maximum(door0, 0.0)
        self.touched[worlds] = np.where(part_way, self.clean_touched[ks], rs)
        p_now, _ = tcp_pose(q)
        d = self.approach_distance(p_now, worlds)
        appr = np.clip((D_REF - d) / (D_REF - E.NEAR), 0.0, 1.0) * E.STAGE_APPROACH
        self.approach[worlds] = np.where(self.touched[worlds], E.STAGE_APPROACH, appr)
        self.phi[worlds] = (
            self.approach[worlds]
            + E.STAGE_TOUCH * self.touched[worlds]
            + E.STAGE_OPEN * np.clip(self.best_door[worlds] / E.SUCCESS_DEG, 0.0, 1.0)
        )
        if (
            self.close
        ):  # nothing is earned yet: the approach is measured from where the hand starts, the door from where it is
            self.touched[worlds] = False
            self.door0[worlds] = door0
            self.best_door[worlds] = door0
            self.d_start[worlds] = np.maximum(d, E.NEAR + 0.05)
            self.approach[worlds] = 0.0
            self.phi[worlds] = 0.0
            self.slam_dps[worlds] = np.nan
            self.slam_peak_dps[worlds] = 0.0
            self.reopened[worlds] = False
        if ra.any():  # shut and out already: the approach, touch, closing, retreat and shut points are behind it
            a = worlds[ra]
            self.touched[a] = True
            self.approach[a] = E.STAGE_APPROACH
            self.door0[a] = CLOSE_DOOR_RANGE[1]  # the closing stage's span, which the shut door has covered
            self.opened[a] = True
            self.t_open[a] = 0
            self.s_open[a] = self.front_s(q_arm[ra], a)
            self.retreat[a] = 1.0
            self.slam_dps[a] = 0.0
            self.phi[a] = E.STAGE_APPROACH + E.STAGE_TOUCH + E.STAGE_SHUT + E.STAGE_RETREAT + self.shut_points
        if rs.any() and not self.close:
            # In the release phase from step 0: opened, at this step, the fingertip where it is. The baseline above
            # is the approach, the touch and the whole opening; the retreat starts from 0, and is all it earns.
            r = np.flatnonzero(rs)
            self.opened[worlds[r]] = True
            self.t_open[worlds[r]] = 0
            self.s_open[worlds[r]] = self.front_s(q_arm[r], worlds[r])
        if self.base_cam:
            self.base_cam_pos[worlds] = BASE_CAM_T[:3, 3] + self.rng.uniform(-1.0, 1.0, (k_n, 3)) * BASE_CAM_JITTER
            self.base_cam_R[worlds] = BASE_CAM_T[:3, :3]
            self.cam_phi[worlds] = 0.0
            # fixed in the room, so at a random azimuth in the printer's frame
            if self.ring_scale > 0 or self.wide_place > 0:
                phi = self._ring_rng.uniform(-CAM_AZIMUTH, CAM_AZIMUTH, k_n) * (
                    1.0 if self.wide_place > 0 else self.ring_scale
                )
                c, s_ = np.cos(phi), np.sin(phi)
                Rz = np.zeros((k_n, 3, 3))  # about z by -phi
                Rz[:, 0, 0], Rz[:, 0, 1], Rz[:, 1, 0], Rz[:, 1, 1], Rz[:, 2, 2] = c, s_, -s_, c, 1.0
                self.base_cam_pos[worlds] = np.einsum("kij,kj->ki", Rz, self.base_cam_pos[worlds])
                self.base_cam_R[worlds] = Rz @ BASE_CAM_T[:3, :3]
                self.cam_phi[worlds] = phi
        self.seen_wrist[worlds] = 0.0
        self.seen_base[worlds] = 0.0
        self.looks[worlds] = 0.0
        if self.aware:
            # The episode's first look, taken before it starts: what the cameras find now, or nothing.
            meas, ok = self._look_both(worlds, q, door0)
            self.handle_live[worlds] = np.where(ok[:, None], meas, self.handle_seen[worlds])
            self.cam_age[worlds] = np.where(ok, 0.0, AGE_MAX)
            self._cam_ok[worlds] = False

    # ------------------------------------------------------------ what the policy is told of the printer
    def _look(self, worlds: np.ndarray, q: np.ndarray, door_deg: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The wrist camera's look for the cyan handle: where it finds it (``base``, with noise) and whether.

        In view if in front of the D415, within its 56 x 43 degree image and :data:`CAM_RANGE` of it; and
        then found but for :data:`CAM_DROP` of looks. The camera's pose is the hand-eye solve on the flange.
        """
        h, _, in_view, hidden = self._wrist_view(worlds, q, door_deg)
        ok = in_view & ~hidden & (self.rng.random(len(worlds)) >= CAM_DROP)
        return h + self.rng.normal(0.0, self.handle_noise, (len(worlds), 3)), ok

    def _wrist_view(
        self, worlds: np.ndarray, q: np.ndarray, door_deg: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """The handle (``base``) and in the wrist camera's axes; whether it is in the camera's image and range
        (:attr:`wrist_near` to :data:`CAM_RANGE`'s far end); and, with :attr:`finger_mask`, whether the fingers hide any of it."""
        T = fk_frames(q)[-1] @ self.T_flange_cam
        h = self.door_to_base(np.tile(HANDLE_LOCAL, (len(worlds), 1)), np.radians(door_deg), worlds)
        c = np.einsum("kji,kj->ki", T[:, :3, :3], h - T[:, :3, 3])  # the handle in the camera's axes
        z = c[:, 2]
        in_view = (
            (z > self.wrist_near)
            & (z < CAM_RANGE[1])
            & (np.abs(c[:, 0]) < CAM_HALF_TAN[0] * z)
            & (np.abs(c[:, 1]) < CAM_HALF_TAN[1] * z)
        )
        hidden = np.zeros(len(worlds), dtype=bool)
        if self.finger_mask:
            fx, fy, cx, cy = CAM_PX
            half = T[:, 2, :3] * (printer_door.HANDLE_H / 2)  # half the upright handle, in the camera's axes
            ends = np.stack([c + half, c - half])
            v_low = (fy * ends[..., 1] / np.maximum(ends[..., 2], 1e-6) + cy).max(0)
            u = np.clip(np.rint(fx * c[:, 0] / np.maximum(z, 1e-6) + cx), 0, 639).astype(int)
            closed = self.g_cmd[worlds] >= 0.5  # the gripper as commanded (at a reset, before it has moved)
            hidden = v_low > np.where(closed, self._finger_line["closed"][u], self._finger_line["open"][u])
        return h, c, in_view, hidden

    def _look_aim(self) -> np.ndarray:
        """How squarely the wrist camera faces the handle (the sim's), 0 to 1. 1: the handle within :data:`LOOK_CONE_DEG` of the
        camera's axis, at a distance the camera's whole image takes in, and clear of the fingers; the camera then finds it but
        for :data:`CAM_DROP`. Falling linearly to 0 at :data:`LOOK_FROM_DEG` off the axis, at the camera, and :data:`LOOK_FAR`
        out; and a quarter less while the fingers hide it."""
        _, c, _, hidden = self._wrist_view(np.arange(self.n), self.joint_q[:, self.arm], self.door_deg)
        off = np.degrees(np.arctan2(np.hypot(c[:, 0], c[:, 1]), c[:, 2]))
        d = np.linalg.norm(c, axis=1)
        near = self.wrist_near / math.cos(math.radians(LOOK_CONE_DEG)) + 0.005
        far = CAM_RANGE[1] - 0.10
        aim = np.clip((LOOK_FROM_DEG - off) / (LOOK_FROM_DEG - LOOK_CONE_DEG), 0.0, 1.0)
        reach = np.clip(np.minimum(d / near, (LOOK_FAR - d) / (LOOK_FAR - far)), 0.0, 1.0)
        return aim * reach * np.where(hidden, 0.75, 1.0)

    def _look_base(self, worlds: np.ndarray, q: np.ndarray, door_deg: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The base camera's look for the handle: in its image and range, the line of sight clear of the arm
        and the tool (capsules) and of the printer's case and AMS (the glass is clear), then found but for
        :data:`BASE_CAM_DROP`; with :data:`BASE_HANDLE_NOISE`."""
        k = len(worlds)
        h = self.door_to_base(np.tile(HANDLE_LOCAL, (k, 1)), np.radians(door_deg), worlds)
        cam = self.base_cam_pos[worlds]
        # the handle in the camera's axes (each world's own with ``ring_scale`` or ``wide_place``)
        c = (
            np.einsum("ki,kij->kj", h - cam, self.base_cam_R[worlds])
            if self.ring_scale > 0 or self.wide_place > 0
            else (h - cam) @ BASE_CAM_T[:3, :3]
        )
        z = c[:, 2]
        ok = (
            (z > BASE_CAM_RANGE[0])
            & (z < BASE_CAM_RANGE[1])
            & (np.abs(c[:, 0]) < BASE_CAM_HALF_TAN[0] * z)
            & (np.abs(c[:, 1]) < BASE_CAM_HALF_TAN[1] * z)
        )
        # The line of sight, short of the handle itself (3 cm), against each capsule and box exactly.
        span = h - cam
        p1 = cam + span * np.maximum(1.0 - 0.03 / np.maximum(np.linalg.norm(span, axis=1), 1e-6), 0.0)[:, None]
        frames = fk_frames(q)
        origins = [f[:, :3, 3] for f in frames] + [tcp_pose(q)[0]]
        blocked = np.zeros(k, dtype=bool)
        for i, j, r in ARM_CAPSULES:
            blocked |= _seg_seg_dist(cam, p1, origins[i], origins[j]) < r
        # The printer's case and AMS, in the printer's own (true) frame.
        _, yaw0 = printer_door.placement()
        yaw = yaw0 + self.place[worlds, 2]
        cy, sy = np.cos(yaw), np.sin(yaw)
        org = self.handle_pos[worlds] - np.stack(
            [
                cy * HANDLE_LOCAL[0] - sy * HANDLE_LOCAL[1],
                sy * HANDLE_LOCAL[0] + cy * HANDLE_LOCAL[1],
                np.full(k, HANDLE_LOCAL[2]),
            ],
            1,
        )

        def local(p):
            d = p - org
            return np.stack([cy * d[:, 0] + sy * d[:, 1], -sy * d[:, 0] + cy * d[:, 1], d[:, 2]], 1)

        a, b = local(cam), local(p1)
        dep, wid, hgt = printer_door.CASE
        ams = printer_door.AMS
        blocked |= _seg_box_hit(a, b, (-dep, -wid / 2, 0.0), (0.0, wid / 2, hgt))
        blocked |= _seg_box_hit(
            a, b, (-(dep + ams[0]) / 2, -ams[1] / 2, hgt), (-(dep - ams[0]) / 2, ams[1] / 2, hgt + ams[2])
        )
        ok &= ~blocked & (self.rng.random(k) >= BASE_CAM_DROP)
        return h + self.rng.normal(0.0, BASE_HANDLE_NOISE, (k, 3)), ok

    def _look_both(self, worlds: np.ndarray, q: np.ndarray, door_deg: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The cameras' look: the wrist camera's find, or else the base camera's; and whether either found it."""
        meas, ok = self._look(worlds, q, door_deg)
        self.seen_wrist[worlds] += ok
        if self.base_cam:
            meas_b, ok_b = self._look_base(worlds, q, door_deg)
            self.seen_base[worlds] += ok_b
            meas = np.where(ok[:, None], meas, meas_b)
            ok = ok | ok_b
        self.looks[worlds] += ok
        return meas, ok

    def _read(self) -> None:
        super()._read()
        if not self.aware or not hasattr(self, "_cam_ok"):
            return
        # Last step's look arrives now (100 ms late), and this step's is taken.
        dt = CTRL_DT * DECIMATION
        got = self._cam_ok
        self.handle_live = np.where(got[:, None], self._cam_meas, self.handle_live)
        self.cam_age = np.where(got, dt, self.cam_age + dt)
        if (
            self.confirm_sightings > 0
        ):  # a sighting that reads the door closed, of a door that was: one more towards the finish
            est = self._door_est(*self._printer_est())
            seen = got & (est >= -10.0) & (est <= self.confirm_deg) & (self._cam_door <= self.closed_deg)
            self.confirm_n = np.where(self.door_deg > self.closed_deg, 0, self.confirm_n + seen)
        everyone = np.arange(self.n)
        self._cam_meas, self._cam_ok = self._look_both(everyone, self.joint_q[:, self.arm], self.door_deg)
        self._cam_door = self.door_deg.copy()

    def _printer_est(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The printer frame as the policy can know it: from the handle seen at the start and the turn seen."""
        _, yaw0 = printer_door.placement()
        yaw = yaw0 + self.yaw_seen
        c, s = np.cos(yaw), np.sin(yaw)
        hl = HANDLE_LOCAL
        origin = self.handle_seen - np.stack([c * hl[0] - s * hl[1], s * hl[0] + c * hl[1], np.full(self.n, hl[2])], 1)
        return origin, c, s

    @staticmethod
    def _box_near(p: np.ndarray, lo, hi) -> tuple[np.ndarray, np.ndarray]:
        """From points ``[..., 3]`` to the nearest point of a box's surface: the vector and the signed distance."""
        lo, hi = np.asarray(lo, dtype=float), np.asarray(hi, dtype=float)
        v = np.clip(p, lo, hi) - p
        d = np.linalg.norm(v, axis=-1)
        to_lo, to_hi = p - lo, hi - p
        m = np.minimum(to_lo, to_hi)
        ax = np.argmin(m, -1)[..., None]
        depth = np.take_along_axis(m, ax, -1)[..., 0]
        sign = np.where(
            np.take_along_axis(to_lo, ax, -1)[..., 0] < np.take_along_axis(to_hi, ax, -1)[..., 0], -1.0, 1.0
        )
        v_in = np.zeros_like(p)
        np.put_along_axis(v_in, ax, (sign * depth)[..., None], -1)
        inside = d < 1e-9
        return np.where(inside[..., None], v_in, v), np.where(inside, -depth, d)

    def _door_est(self, origin, c, s) -> np.ndarray:
        """The door's angle [deg] from where the handle was last seen, about the hinge of the printer known."""
        d = self.handle_live - origin
        x, y = c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1]
        hx, hy = printer_door.HINGE
        a_live = np.arctan2(y - hy, x - hx)
        a_shut = math.atan2(HANDLE_LOCAL[1] - hy, HANDLE_LOCAL[0] - hx)
        return np.degrees(np.angle(np.exp(1j * (a_shut - a_live))))  # opening turns about -z

    def _aware_obs(self, q: np.ndarray, p_tcp: np.ndarray) -> np.ndarray:
        """The door seen live, and the printer felt from five points on the arm (all in ``base``)."""
        origin, c, s = self._printer_est()
        door = self._door_est(origin, c, s)
        frames = fk_frames(q)
        pts = np.stack(
            [
                p_tcp,
                frames[6][:, :3, 3],
                frames[4][:, :3, 3],
                (frames[2][:, :3, 3] + frames[3][:, :3, 3]) / 2,
                frames[2][:, :3, 3],
            ],
            1,
        )  # [n, 5, 3]
        d = pts - origin[:, None, :]
        cc, ss = c[:, None], s[:, None]
        local = np.stack([cc * d[..., 0] + ss * d[..., 1], -ss * d[..., 0] + cc * d[..., 1], d[..., 2]], -1)
        dep, wid, hgt = printer_door.CASE
        ams = printer_door.AMS
        v1, s1 = self._box_near(local, (-dep, -wid / 2, 0.0), (0.0, wid / 2, hgt))
        v2, s2 = self._box_near(
            local, (-(dep + ams[0]) / 2, -ams[1] / 2, hgt), (-(dep - ams[0]) / 2, ams[1] / 2, hgt + ams[2])
        )
        pick = (s2 < s1)[..., None]
        v, sd = np.where(pick, v2, v1), np.minimum(s1, s2)
        # The door's panel, at the angle seen, from the TCP.
        hx, hy = printer_door.HINGE
        th = np.radians(door)
        ct, st = np.cos(th), np.sin(th)
        rx, ry = local[:, 0, 0] - hx, local[:, 0, 1] - hy
        in_door = np.stack([hx + ct * rx - st * ry, hy + st * rx + ct * ry, local[:, 0, 2]], 1)
        gx, _, gh = printer_door.GLASS
        x0, z0 = printer_door.GLASS_X0, printer_door.GLASS_Z0
        y0, y1 = printer_door.GLASS_Y0, printer_door.GLASS_Y1
        vd, sdd = self._box_near(in_door, (x0, y0, z0), (x0 + gx, y1, z0 + gh))
        vd = np.stack([ct * vd[:, 0] + st * vd[:, 1], -st * vd[:, 0] + ct * vd[:, 1], vd[:, 2]], 1)  # door -> printer
        v = np.concatenate([v, vd[:, None, :]], 1)
        sd = np.concatenate([sd, sdd[:, None]], 1)
        v = np.stack([cc * v[..., 0] - ss * v[..., 1], ss * v[..., 0] + cc * v[..., 1], v[..., 2]], -1)  # -> base
        size = np.linalg.norm(v, axis=-1, keepdims=True)
        v = v * np.minimum(1.0, PROX_REACH / np.maximum(size, 1e-9)) / PROX_REACH
        sd = np.clip(sd, -0.05, PROX_REACH) / PROX_REACH
        return np.concatenate(
            [
                (p_tcp - self.handle_live) * 5.0,
                (door / E.SUCCESS_DEG)[:, None],
                (np.minimum(self.cam_age, AGE_MAX) / AGE_MAX)[:, None],
                np.concatenate([v, sd[..., None]], -1).reshape(self.n, -1),
            ],
            1,
        )

    def _start_checks(self, q: np.ndarray, worlds: np.ndarray) -> dict[str, np.ndarray]:
        """Which of ``q [k, 6]`` break each rule of a valid start, against each world's printer: ``low`` (a DH frame
        origin or the TCP under :data:`START_CLEARANCE` over the table), ``case`` (the TCP or a wrist origin within
        :data:`START_CLEARANCE` of the case or AMS box) and ``self`` (two arm capsules overlap)."""
        frames = fk_frames(q)
        origins = [f[:, :3, 3] for f in frames] + [tcp_pose(q)[0]]  # base, frames 1-6, TCP
        pts = np.stack(origins[1:], 1)
        low = (pts[..., 2] < printer_door.TABLE_Z_IN_BASE + START_CLEARANCE).any(1)
        _, yaw0 = printer_door.placement()
        yaw = yaw0 + self.place[worlds, 2]
        d = np.stack(origins[4:], 1) - self.place_origin(worlds)[:, None]  # frames 4-6, TCP
        c, s = np.cos(yaw)[:, None], np.sin(yaw)[:, None]
        local = np.stack([c * d[..., 0] + s * d[..., 1], -s * d[..., 0] + c * d[..., 1], d[..., 2]], -1)
        dep, wid, hgt = printer_door.CASE
        ams = printer_door.AMS
        g = START_CLEARANCE
        boxes = (
            ((-dep, -wid / 2, 0.0), (0.0, wid / 2, hgt)),
            ((-(dep + ams[0]) / 2, -ams[1] / 2, hgt), (-(dep - ams[0]) / 2, ams[1] / 2, hgt + ams[2])),
        )
        case = np.zeros(len(worlds), dtype=bool)
        for lo, hi in boxes:
            case |= ((local > np.asarray(lo) - g) & (local < np.asarray(hi) + g)).all(-1).any(1)
        self_hit = np.zeros(len(worlds), dtype=bool)
        for a in range(len(ARM_CAPSULES)):
            for b in range(a + SELF_PAIR_GAP, len(ARM_CAPSULES)):
                (i, j, ra), (m, n_, rb) = ARM_CAPSULES[a], ARM_CAPSULES[b]
                self_hit |= _seg_seg_dist(origins[i], origins[j], origins[m], origins[n_]) < ra + rb
        return {"low": low, "case": case, "self": self_hit}

    def _door_clearance(self, q: np.ndarray, worlds: np.ndarray, door_deg: np.ndarray) -> np.ndarray:
        """The arm's least clearance [m] from the door's panel and handle, the door at ``door_deg``: the capsules
        (:data:`ARM_CAPSULES`, sampled five points each, less their radii) against the panel's box, the handle's standoff included."""
        frames = fk_frames(q)
        origins = [f[:, :3, 3] for f in frames] + [tcp_pose(q)[0]]
        tip = frames[6][:, :3, 3] + frames[6][:, :3, 2] * E.RELEASE_TIP
        pts, radii = [], []
        for i, j, r in ARM_CAPSULES:
            end = tip if j == 7 else origins[j]
            for t in (0.0, 0.25, 0.5, 0.75, 1.0):
                pts.append(origins[i] * (1 - t) + end * t)
                radii.append(r)
        P = np.stack(pts, 1)  # [k, m, 3]
        _, yaw0 = printer_door.placement()
        yaw = yaw0 + self.place[worlds, 2]
        d = P - self.place_origin(worlds)[:, None]
        c, s = np.cos(yaw)[:, None], np.sin(yaw)[:, None]
        hx, hy = printer_door.HINGE
        rx, ry = (
            c * d[..., 0] + s * d[..., 1] - hx,
            -s * d[..., 0] + c * d[..., 1] - hy,
        )  # the printer's frame, from the hinge
        th = np.radians(door_deg)[:, None]
        ct, st = np.cos(th), np.sin(th)
        in_door = np.stack([hx + ct * rx - st * ry, hy + st * rx + ct * ry, d[..., 2]], -1)
        _, _, gh = printer_door.GLASS
        x0, z0 = printer_door.GLASS_X0, printer_door.GLASS_Z0
        reach = printer_door.HANDLE_X + printer_door.HANDLE_R - x0
        _, sd = self._box_near(in_door, (x0, printer_door.GLASS_Y0, z0), (x0 + reach, printer_door.GLASS_Y1, z0 + gh))
        return (sd - np.array(radii)[None]).min(1)

    def _open_door_start(self, q: np.ndarray, worlds: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """``close``: a door angle [deg] for each fresh start ``q [k, 6]``, uniform from :data:`CLOSE_DOOR_RANGE`'s lower end to
        ``close_door_max`` and drawn again (up to :data:`START_TRIES` times) where the arm stands within
        :data:`CLOSE_DOOR_CLEARANCE` of the door; then the least angle. Returns them and which fell back."""
        k = len(worlds)
        out = np.full(k, CLOSE_DOOR_RANGE[0])
        todo = np.arange(k)
        for _ in range(START_TRIES):
            if not len(todo):
                break
            cand = self._door_rng.uniform(CLOSE_DOOR_RANGE[0], self.close_door_max, len(todo))
            good = self._door_clearance(q[todo], worlds[todo], cand) >= CLOSE_DOOR_CLEARANCE
            out[todo[good]] = cand[good]
            todo = todo[~good]
        fell = np.zeros(k, dtype=bool)
        fell[todo] = True
        return out, fell

    def _spread_start(self, q: np.ndarray, worlds: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Fresh starts ``q [k, 6]`` with the pan and joints 2-6 offset by up to ``start_spread`` of
        :data:`START_PAN_MAX` and :data:`START_JOINT_MAX`, drawn again where invalid (:meth:`_start_checks`, up to
        :data:`START_TRIES` draws); then the start as given. Returns them, the pan offsets used [rad] and which fell back."""
        k = len(worlds)
        out, pan = q.copy(), np.zeros(k)
        todo = np.arange(k)
        for _ in range(START_TRIES):
            if not len(todo):
                break
            off = np.zeros((len(todo), 6))
            off[:, 0] = self._spread_rng.uniform(-START_PAN_MAX, START_PAN_MAX, len(todo))
            off[:, 1:] = self._spread_rng.uniform(-START_JOINT_MAX, START_JOINT_MAX, (len(todo), 5))
            cand = q[todo] + off * self.start_spread
            good = ~np.any(list(self._start_checks(cand, worlds[todo]).values()), axis=0)
            out[todo[good]] = cand[good]
            pan[todo[good]] = off[good, 0] * self.start_spread
            todo = todo[~good]
        fell = np.zeros(k, dtype=bool)
        fell[todo] = True
        return out, pan, fell

    def _episode_info(self) -> dict:
        return {
            "ring_radial": self.ep_radial.copy(),
            "ring_turn": self.ep_turn.copy(),
            "start_pan": self.ep_pan.copy(),
            "start_fell_back": self.ep_fell_back.copy(),
            "cam_phi": self.cam_phi.copy(),
            "start_kind": self.start_kind.copy(),
            "world_dx": self.ep_world[:, 0].copy(),
            "world_dy": self.ep_world[:, 1].copy(),
            "world_dyaw": self.ep_world[:, 2].copy(),
            "world_dz": self.ep_world[:, 3].copy(),
            "view_start": self.ep_view.copy(),
        }

    def _wide_grid(self) -> dict:
        """:data:`WIDE_FILE`'s reachable cells by height, its grid step, and its disc [m] and yaw [rad] range."""
        if self._wide is None:
            z = np.load(WIDE_FILE)
            X, Y, A = np.meshgrid(z["dx"], z["dy"], z["dyaw"], indexing="ij")
            self._wide = {
                "cells": [np.stack([X[r], Y[r], A[r]], 1) for r in np.moveaxis(z["reach"], -1, 0)],  # by height
                "dz": z["dz"],
                "step": np.array([z["dx"][1] - z["dx"][0], z["dy"][1] - z["dy"][0], z["dyaw"][1] - z["dyaw"][0]]),
                "disc": float(z["dx"][-1]),
                "yaw": float(z["dyaw"][-1]),
            }
        return self._wide

    def _within_wide(self, world: np.ndarray) -> np.ndarray:
        """The rows of placements ``world [k, 4]`` (offsets from the nominal in ``base``) within the share ``wide_place`` of
        the wide range and of ``place_up`` -- or, where none is, those nearest it."""
        w = self._wide_grid()
        need = np.maximum(np.hypot(world[:, 0], world[:, 1]) / w["disc"], np.abs(world[:, 2]) / w["yaw"])
        if self.place_up > 0:
            need = np.maximum(need, world[:, 3] / self.place_up)
        return np.flatnonzero(need <= max(self.wide_place, float(need.min())) + 1e-9)

    def _wide_draw(self, up: np.ndarray) -> np.ndarray:
        """Placements ``[k, 4]`` (offsets from the nominal in ``base``) of printers raised by ``up [k]`` [m]: a cell of
        :data:`WIDE_FILE` reachable at the height on its grid nearest each, within ``wide_place`` of its range, uniformly, and a
        point uniformly within the cell; the cell's centre where that point is past the range (``door_policy_runtime.WideRange``
        refuses it)."""
        w = self._wide_grid()
        level = np.abs(np.asarray(up)[:, None] - w["dz"][None]).argmin(1)
        d = np.c_[np.zeros((len(level), 3)), up]
        for i, c in enumerate(w["cells"]):
            rows = np.flatnonzero(level == i)
            if not len(rows):
                continue
            near = (np.hypot(c[:, 0], c[:, 1]) <= self.wide_place * w["disc"] + 1e-9) & (
                np.abs(c[:, 2]) <= self.wide_place * w["yaw"] + 1e-9
            )
            pick = c[near][self._ring_rng.integers(0, int(near.sum()), size=len(rows))]
            x = pick + self._ring_rng.uniform(-0.5, 0.5, (len(rows), 3)) * w["step"]
            past = (np.hypot(x[:, 0], x[:, 1]) > self.wide_place * w["disc"]) | (
                np.abs(x[:, 2]) > self.wide_place * w["yaw"]
            )
            x[past] = pick[past]
            d[rows, :3] = x
        return d

    def _clamp_target(self, p: np.ndarray) -> np.ndarray:
        """The TCP target held to the workspace: the box, or with ``ring_scale``, ``start_spread`` or ``wide_place`` the annulus
        :attr:`ring_radius` about the base's axis and the box's z limits. (The box's x >= -0.2 keeps the hand off the
        robot's own base; the annulus's inner radius does that for every azimuth. Its y limits are covered by the radius.)"""
        if not (self.ring_scale > 0 or self.start_spread > 0 or self.wide_place > 0):
            return np.clip(p, *WORKSPACE)
        r = np.linalg.norm(p[:, :2], axis=1)
        u = np.where((r > 1e-9)[:, None], p[:, :2] / np.maximum(r, 1e-9)[:, None], np.array([1.0, 0.0]))
        return np.concatenate(
            [u * np.clip(r, *self.ring_radius)[:, None], np.clip(p[:, 2:], WORKSPACE[0][2], WORKSPACE[1][2])], 1
        )

    def _follow_printer(self, q: np.ndarray, worlds: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Arm joints ``q [k, 6]`` set against the nominal printer, moved with each world's; and which held."""
        p, R = tcp_pose(q)
        p_goal = self.place_map(p, worlds)
        R_goal = self.place_rot(worlds) @ R
        q2 = ik_pose(q, p_goal, R_goal, iters=10)
        p2, R2 = tcp_pose(q2)
        err_p = np.linalg.norm(p2 - p_goal, axis=1)
        err_r = np.linalg.norm(_rotvec(R_goal @ np.transpose(R2, (0, 2, 1))), axis=1)
        ok = (err_p < 0.002) & (err_r < math.radians(1.0)) & (np.abs(q2 - q).max(1) < 0.6)
        return q2, ok

    def _hold_done(self) -> np.ndarray:
        return self.steps >= (CLOSE_MAX_STEPS if self.close else MAX_STEPS)

    # ------------------------------------------------------------ the step
    def step(self, actions: np.ndarray):
        a = np.clip(np.asarray(actions, dtype=np.float64), -1.0, 1.0)
        dt = CTRL_DT * DECIMATION
        p_meas, R_meas = tcp_pose(self.joint_q[:, self.arm])
        gain = self.vgain[:, None]
        p = self.p_tgt + a[:, :3] * gain * V_MAX * dt
        lead = p - p_meas
        size = np.linalg.norm(lead, axis=1, keepdims=True)
        p = self._clamp_target(p_meas + lead * np.minimum(1.0, LEAD_MAX / np.maximum(size, 1e-9)))
        R = _expmap(a[:, 3:6] * gain * W_MAX * dt) @ self.R_tgt
        rlead = _rotvec(R @ np.transpose(R_meas, (0, 2, 1)))
        rsize = np.linalg.norm(rlead, axis=1, keepdims=True)
        R = _expmap(rlead * np.minimum(1.0, ROT_LEAD_MAX / np.maximum(rsize, 1e-9))) @ R_meas
        q_new = ik_pose(self.q_tgt, p, R)
        q_new = self.q_tgt + np.clip(q_new - self.q_tgt, -Q_STEP_MAX, Q_STEP_MAX)
        q_new = np.clip(q_new, -2 * np.pi, 2 * np.pi)
        self.q_prev_tgt, self.q_tgt = self.q_tgt, q_new
        self.p_tgt, self.R_tgt = tcp_pose(q_new)  # what the joints reach, so the IK's residue does not pile up
        self.g_cmd = (a[:, 6] + 1.0) / 2.0
        # A grip that gives way: for a while the gripper opens, whatever the policy asks (it sees the opening).
        self.slipping = (
            (self.slip_start >= 0) & (self.steps >= self.slip_start) & (self.steps < self.slip_start + self.slip_len)
        )
        g_out = np.where(self.slipping, 0.0, self.g_cmd)
        self._f_max.zero_()
        self._t_max.zero_()
        self._f_sum.zero_()
        self._arm_max.zero_()
        self._self_max.zero_()
        self._case_max.zero_()
        self._door_max.zero_()
        self._hand_max.zero_()
        self._zero_real()
        self._qd_max.zero_()
        self._zero_door_closing()
        self._regained.zero_()
        self._parts.zero_()
        self._touch.zero_()
        v = (self.q_tgt - self.q_prev_tgt) / dt
        if self.actuation:
            self._pushes()
        kick = None
        if self.door_kicks:  # which worlds' doors are kicked this policy step: when, how hard, how long
            swinging = (self.door_deg > 2.0) & (self.door_deg < 88.0)
            if (
                self.close
            ):  # the opener's door is only ever swung by the hand; a closing door at rest is kicked by nothing
                swinging &= self.door_period > KICK_TOUCH_N
            go = swinging & (self.rng.random(self.n) < self.kick_rate * self.kick_blend * dt)
            if go.any():
                k0 = self.rng.integers(0, DECIMATION, self.n)
                k1 = k0 + self.rng.integers(KICK_STEPS[0], KICK_STEPS[1] + 1, self.n)
                away = 1.0 if self.close else -1.0  # opening is about -z; away from a hand that closes the door is shut
                sign = np.where(self.rng.random(self.n) < KICK_AWAY, away, -away)
                kick = (k0, k1, np.where(go, sign * self.rng.uniform(*KICK_TAU, self.n), 0.0))
                self.kicks += go
        for k in range(DECIMATION):
            f = (k + 1) / DECIMATION
            q_k = self.q_prev_tgt + f * (self.q_tgt - self.q_prev_tgt)
            if kick is not None:
                self._kick_t.assign(np.where((kick[0] <= k) & (k < kick[1]), kick[2], 0.0).astype(np.float32))
            self._write_arm_targets(self._actuate(q_k, v) if self.actuation else q_k, g_out)
            self.sim.step_teleop()
            self._sense()
        if kick is not None:
            self._kick_t.zero_()
        # How much the motion commands changed since the last step (not on an episode's first).
        d = a[:, :6] - self.last_action[:, :6]
        self.jerk_period = np.where(self.steps > 0, np.einsum("ij,ij->i", d, d), 0.0)
        self.steps += 1
        self.last_action = a
        return self._after_step()

    def _actuate(self, q: np.ndarray, v: np.ndarray) -> np.ndarray:
        """The joint targets the servo is given for the policy's ``q [n, 6]`` this control step: smoothed and
        delayed as the real arm's command is, led past the twin's servo's own lag, and wandering by the real
        arm's execution noise."""
        del v
        a = (CTRL_DT / (self.servo_tau + CTRL_DT))[:, None]
        v = a * (q - self._qf) / CTRL_DT  # the smoothed command's speed, then held to the joints' limits
        v = np.clip(v, self._vf - JOINT_A_MAX * CTRL_DT, self._vf + JOINT_A_MAX * CTRL_DT)
        v = np.clip(v, -JOINT_V_MAX, JOINT_V_MAX)
        self._vf = v
        self._qf += v * CTRL_DT
        b = len(self._act_buf)
        self._act_buf[self._act_head] = self._qf + self._lead_tau[None, :] * v
        out = self._act_buf[(self._act_head - self.delay_steps) % b, np.arange(self.n)]
        self._act_head = (self._act_head + 1) % b
        decay = math.exp(-CTRL_DT / OU_TAU)
        self._ou = self._ou * decay + self.ou_sigma[:, None] * math.sqrt(1 - decay**2) * self.rng.normal(
            0.0, 1.0, self._ou.shape
        )
        lam = self.act_blend
        return (1.0 - lam) * q + lam * (out + self._ou)

    def _pushes(self) -> None:
        """Start, carry on and end the pushes on the hand, for this policy step."""
        start = (self._push_left <= 0) & (self.rng.random(self.n) < PUSH_P)
        k = int(start.sum())
        if k:
            d = self.rng.normal(0.0, 1.0, (k, 3))
            d /= np.linalg.norm(d, axis=1, keepdims=True)
            self._push_vec[start] = d * self.rng.uniform(*PUSH_N, (k, 1))
            self._push_left[start] = self.rng.integers(PUSH_STEPS[0], PUSH_STEPS[1] + 1, size=k)
        on = self._push_left > 0
        self._push_f.assign((np.where(on[:, None], self._push_vec, 0.0) * self.act_blend).astype(np.float32))
        self._push_left -= on

    def _shut_switch(self) -> np.ndarray:
        """``shut_input``: 1 where the door is at or under :data:`door_env.SHUT_DEG`, 0 elsewhere; an episode drawn to lag shows
        the door as it was at the last policy step (an episode's first observation shows the start)."""
        now = self.door_deg <= E.SHUT_DEG
        late = self._shut_lag & (self.steps > 0)
        return np.where(late, self.door_prev <= E.SHUT_DEG, now).astype(np.float64)

    def _observe(self) -> tuple[np.ndarray, np.ndarray]:
        q = self.joint_q[:, self.arm]
        p, R = tcp_pose(q)
        w = (
            self.wrench
            + self.ft_bias
            + self.rng.normal(0.0, 1.0, self.wrench.shape) * np.r_[[E.F_NOISE] * 3, [E.TAU_NOISE] * 3]
        )
        opening = self.joint_q[:, self.drivers[0]] / self.grip_closed
        obs = np.concatenate(
            [
                q,
                (p - self.handle_seen) * 5.0,
                R[:, :, 0],
                R[:, :, 1],
                self.handle_seen,
                (self.p_tgt - p) / LEAD_MAX,
                w[:, :3] / 20.0,
                w[:, 3:] / 2.0,
                self.u_period,
                self.u_peak[:, None],
                self.g_cmd[:, None],
                opening[:, None],
                self.last_action,
            ]
            + ([(self.yaw_seen / PLACE_RANGE[2])[:, None]] if self.place_obs else [])
            + ([self._aware_obs(q, p)] if self.aware else [])
            + ([self._shut_switch()[:, None]] if self.shut_input else []),
            1,
        ).astype(np.float32)
        door_rate = self.joint_qd[:, self.door_dof]
        critic = np.concatenate(
            [
                obs,
                (self.door_deg / E.SUCCESS_DEG)[:, None],
                door_rate[:, None],
                (self.collected / 10.0)[:, None],
                self.touched[:, None],
            ]
            + ([self.place[:, :3] / PLACE_RANGE] if self.place_obs else [])
            + (
                [
                    np.c_[
                        self.hinge_friction / printer_door.DOOR_FRICTION - 1.0,
                        self.hinge_damping / printer_door.DOOR_DAMPING - 1.0,
                        (self.magnet_pull - printer_door.MAGNET_FORCE) / 3.0,
                        (self.vgain - 1.0) / 0.15,
                    ]
                ]
                if self.rand
                else []
            )
            + ([np.c_[self.slipping.astype(float), (self.grip - 0.65) / 0.35]] if self.aware else []),
            1,
        ).astype(np.float32)
        obs = self._cap_actor_upeak(obs)
        if self.abs_obs:
            self.rel_obs = obs
            """The relative form this step's absolute one was made from (a policy trained on it can be run alongside)."""
            return self._abs_obs(obs, q, p, R), critic
        return obs, critic

    def _abs_obs(self, obs: np.ndarray, q: np.ndarray, p: np.ndarray, R: np.ndarray) -> np.ndarray:
        """``abs_obs``: :data:`ABS_OBS`'s input from the relative form ``obs`` (its sensed values, as drawn) and the state."""
        origin, c, s = self._printer_est()
        door = obs[:, 43] * E.SUCCESS_DEG
        gx, _, gh = printer_door.GLASS
        hx, hy = printer_door.HINGE
        rx, ry = printer_door.GLASS_X0 + gx / 2 - hx, (printer_door.GLASS_Y0 + printer_door.GLASS_Y1) / 2 - hy
        th = -np.radians(door)  # opening turns about -z
        gpx = hx + np.cos(th) * rx - np.sin(th) * ry
        gpy = hy + np.sin(th) * rx + np.cos(th) * ry
        glass = origin + np.stack(
            [c * gpx - s * gpy, s * gpx + c * gpy, np.full(self.n, printer_door.GLASS_Z0 + gh / 2)], 1
        )
        frames = fk_frames(q)
        points = [
            p,
            frames[6][:, :3, 3],
            frames[4][:, :3, 3],
            (frames[2][:, :3, 3] + frames[3][:, :3, 3]) / 2,
            frames[2][:, :3, 3],
        ]
        return np.concatenate(
            [
                obs[:, 0:6],
                self.joint_qd[:, self.arm_dof],
                p,
                R[:, :, 0],
                R[:, :, 1],
                self.handle_seen,
                self.p_tgt,
                self.R_tgt[:, :, 0],
                self.R_tgt[:, :, 1],
                obs[
                    :, 21:39
                ],  # the wrench, its peaks, the running peak, the gripper's command and closure, the last action
                obs[:, 39:40],
                self.handle_live,
                obs[:, 43:44],
                glass,
                obs[:, 44:45],
                *points,
            ],
            1,
        ).astype(np.float32)

    # ------------------------------------------------------------ the demonstrator
    def expert(self, tau: np.ndarray) -> np.ndarray:
        """The action that tracks the clean demo, each world at its own time ``tau`` along it [s]."""
        dt = CTRL_DT * DECIMATION
        k = np.minimum(np.round((tau + dt) / CTRL_DT).astype(int), len(self.clean_t) - 1)
        p_des, R_des = tcp_pose(self.clean_cmd[k])
        everyone = np.arange(self.n)
        p_des, R_des = self.place_map(p_des, everyone), self.place_rot(everyone) @ R_des
        v = (p_des - self.p_tgt) / dt / V_MAX
        w = _rotvec(R_des @ np.transpose(self.R_tgt, (0, 2, 1))) / dt / W_MAX
        g = self.clean_g[k] * 2.0 - 1.0
        return np.clip(np.concatenate([v, w, g[:, None]], 1), -1.0, 1.0)
