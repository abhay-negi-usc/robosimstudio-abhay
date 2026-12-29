# Running the printer-door policy on the real cell

What the policy trained in `examples/10_ur5_cell/door_rl` (RoboSimStudio) needs in order to run on the
real UR5 cell. It runs as one policy backend class, `door_backend.py:DoorBackend`, which ur5-VLA loads. Everything here is taken
from the training code; where this document and the code disagree, the code is right, and the functions
are named so they can be read or imported.

Source files (all in `examples/10_ur5_cell/`):

| File | What it holds |
|---|---|
| `door_rl/door_env_free.py` | `FreeDoorFleet`: the observation (`_observe`, `_aware_obs`, `_look`, `_printer_est`, `_door_est`, `_box_near`), the action-to-joints chain (`step`, `ik_pose`, `_expmap`), the constants |
| `door_rl/door_env.py` | UR5 kinematics (`fk_frames`, `tcp_pose`, `tcp_jacobian`, `_rotvec`, `DH_*`, `TCP`), limits (`F_LIMIT`, `TAU_LIMIT`), the Axia80 reading in the sim |
| `door_rl/train_door.py` | `ActorCritic`, `Normaliser`: the network and how its input is normalised |
| `printer_door.py` | the printer's geometry (`HINGE`, `GLASS*`, `HANDLE_*`, `CASE`, `AMS`, `placement()`) |
| `axia_twin.py` | the Axia80's frame and sign convention, `SENSOR_OFFSET`, `compensate()` (the tool-weight fit for real logs) |
| `cell.py` | the wrist camera's hand-eye transform `T_FLANGE_CAM` and intrinsics `D415_640` |

## 0. One pipeline: the `DoorBackend` class

The user's split (2026-12-14):

* **ur5-VLA is the hardware layer.** It serves the plain `Observation` (images, joints, gripper, `ft`, `ft_min`/`ft_max`,
  `held`) and each camera's calibration (intrinsics, and the camera's pose on the flange or in the base). It applies
  the generic safety (joint, speed and force limits, the user's safety box). It does not know the printer.
* **This repo owns everything about the door**, in `door_rl/door_backend.py` (`DoorBackend`, a ur5-VLA `PolicyBackend`) over
  `door_rl/door_policy_runtime.py` (`Runner`, numpy and torch only): the handle's detector on the raw images (hue, blob size,
  image-edge cut-off), the range, off-path and jump checks, the door estimate, the tool-weight compensation, the 69 inputs,
  the network, the action chain, each checkpoint's finish rule (`PolicyDone(reason)`) and the release backstop, the undo of a
  refused chunk (`chunk_refused`), and the printer-clearance check (`guards()`, which ur5-VLA's safety layer runs every tick).
* **The config** is one ur5-VLA policy yaml for every printer model (`configs/policy/printer_rl.yaml`), the file the user runs
  with. ur5-VLA passes its keys to `DoorBackend(**keys)`; the class parses them itself (section 13: every key, its default, its
  source); an unknown key raises. Every key is shared by every model but `tasks`, which names each model's checkpoint; the
  run's prompt (`--prompt door_open`) picks the task, and a prompt that names none ends the episode before any motion
  (`unknown_task`). The setup and calibration commands (touch measurement, hand-eye, tags) stay in ur5-VLA.

```yaml
backend: <this repo, absolute>/examples/10_ur5_cell/door_rl/door_backend.py:DoorBackend
printer: auto-markers                                      # or {x, y, yaw_deg}, measured by touch
printer_markers: /data/ur5VLA-data/printer_markers.json
cameras:
  wrist: {detector: {hue_deg: [185, 212], min_pixels: 40}}
  base:  {fuse: false, detector: {hue_deg: [176, 194], sat_min: 0.40, val_min: 0.45, min_pixels: 15, max_blobs: 10}}
tasks:
  door_open:  {checkpoint: .../runs/ppo_door_up_v1/candidate_03200.pt}
  door_close: {checkpoint: .../runs/ppo_door_c9_press/ckpt_04000.pt}
```

`DoorBackend` imports only ur5-VLA's documented interface (`ur5vla.policy.base`, `.types`, `.control.safety`, `.config`) and
its sibling `door_policy_runtime.py`, by path. `ur5-VLA` calls `attach(ctx)`, `connect()`, `guards()`, then per episode
`reset()` and `infer(obs)`, and `chunk_refused()` after a chunk it refused. In `infer`: a finish reason raises
`PolicyDone(reason)` before any target is computed.

Tests, in this folder (the first three need the GPU; the replay and the checks without a simulator run on the CPU):

| Test | What it holds |
|---|---|
| `test_runtime_parity.py <ckpt>` (`PARITY OK`) | through `DoorBackend.sight`/`infer`: inputs, actions and joint targets are the training's |
| `test_finish_parity.py <ckpt> [worlds] [episodes]` (`FINISH OK`) | `PolicyDone` at the simulator's own episode end (oracle feeds 100%), the camera feed's offsets, and the backstop (nothing runs past `release_late_s`) |
| `test_backend_guard.py <ckpt>` (`GUARD OK`) | true sightings are not rejected, false ones are, the gate reopens, the guard's time |
| `test_pose_check.py` (`POSE CHECK OK`) | the two-sighting finish and the printer-pose checks (section 15): the hold, its clock and inputs, the verdicts, the keys, the four real runs accepted and the shadow run rejected; CPU only |
| `sweep_pose_error.py`, `sweep_start_stat.py` | section 15's tables: what a wrong printer pose does to 26400 in the simulator, and what the start check measures for it (GPU) |
| `test_real_replay.py` | the recorded real runs through the detector and estimator, against what ur5-VLA logged |
| `test_offline_baseline.py` (`OFFLINE BASELINE OK`) | the old ur5-VLA `door` backend's offline replay of real run 220954: with the old rules ours gives its `x` and `a` exactly (249 steps); then what our defaults change |
| `measure_after_clear.py` | what the hand does after the true clear (the backstop's reason) |

The training-side classes (`Policy`, `PrinterPose`, `Observer`, `Chain`, `ToolWeight`, `watchdog_clearance`, `released`) stay in the
runtime; the older description of them follows in the sections below.

## 1. The policy in one paragraph

Every **0.1 s (10 Hz)** the policy reads **69 numbers** (section 4) and returns **7 numbers in [-1, 1]**
(section 5): a hand velocity (3 linear, 3 angular, in the UR base frame) and a gripper command. Its own
pure-numpy code turns the velocity into a joint target (damped-least-squares IK on the UR5's DH chain) once
a step. The backend interpolates those 10 Hz joint targets to the **125 Hz `servoJ` stream**, with the
same servo settings the training's arm model was measured from (lookahead 0.1 s, gain 300). The policy
needs no simulator: only numpy and torch.

## 2. The checkpoint

`torch.load(path, map_location="cpu", weights_only=False)` gives a dict; the policy is `ck["model"]`, a
state dict of `train_door.ActorCritic`:

* `obs_norm.mean`, `obs_norm.var` (69 each): the input normaliser. Normalised input =
  `clamp((obs - mean) / sqrt(var + 1e-8), -10, 10)`.
* `actor.*`: an MLP 69 -> 256 -> 256 -> 128 -> 7, ELU between layers, linear output.
* The action is `clip(actor(normalised obs), -1, 1)`: the **mean**, no sampling (ignore `log_std`).
* `critic.*`, `critic_norm.*`, `log_std`: training only, unused here.
* `ck["settings"]`: every constant the run trained with, `ck["iter"]`: its update.

Simplest is to import `ActorCritic` from `train_door.py` (or copy its 40 lines) and load the state dict.
**The checkpoint to deploy: `runs/ppo_door_v5_aware/deploy.pt`** (a copy of `ckpt_15900.pt`, update 15900,
2026-12-10; sha256 begins `39a88cc1206fca0e`). Chosen by scoring every 300th checkpoint with mean actions under
the full arm model and every training randomisation, from the real start pose (the arm at the printer view):
on 1024 fresh starts it opened the door to 90 deg in 97.0%, within every limit in 32.6%, and failed in 3.0%
(the runners-up 23.9-27.1% within limits). It is not `best.pt`, which ranks by the noisy training rate.

Know before running it: **wrist 2 passes through 180 deg** (the wrist singularity) in about 99% of episodes,
at about 42 deg of door, peaking near 234 deg (202-250) for about 2 s; wrist 1 and wrist 3 stay at a median
33 deg/s through it (173 deg/s at most, which the 120 deg/s chain limit caps). A joint limit of +-180 deg on
wrist 2 in the safety layer would stop it mid-swing: the user decides whether the cables take ~250 deg.

**The next checkpoint to run (the user's choice, 2026-12-14): `runs/ppo_door_v9_ring/candidate_26400.pt`** (a copy
of `ckpt_26400.pt`, sha256 begins `e2de23da68635421`). `deploy.pt` stays 15900 until the user says to swap it. The
interface is the same (69 in, 7 out); `door_policy_runtime` reads what changed from the checkpoint, and
`test_runtime_parity.py` passes on it. What is new since 15900:

* The episode does not end at 90 deg. The hand lets go and backs out the front of the printer; `DoorBackend` ends the
  episode with the simulator's end test (`released()`: gripper open, door at 85 deg or more, the fingertip 10 cm in front
  of the door), on its own door estimate (section 8).
* The twin's Axia80 reading includes the tool's weight and inertia from ur5-VLA's tare pose, as the real sensor
  reads after its tare.
* Fingertip casings with their foam are modelled, and only the casing pads count as gripper.
* `Policy.act` caps the actor's `u_peak` input at 0.9, as in training.
* It trained with the printer anywhere around a 2 m square table, the base camera fixed in the room: the printer origin
  0.65 to 1.03 m from the base axis, turned up to 36 deg about itself from facing the robot, at any azimuth. `DoorBackend`
  turns the world about the base by the measured origin's azimuth (`AzimuthFrame.from_printer`), so the policy sees the
  printer on its training ray wherever it stands; it warns when the printer is turned about itself past the training's range.

Scores, 512 starts each, mean actions, seed 2024: at the usual placement it clears the door in 99.6%, stays within
the real stop in 91.8% and fails in 0.2%; with the printer anywhere, 96.7%, 89.1% and 2.1%. Its release and
back-away have not yet run on the real arm: run it first at the usual placement.

**The wide-placement opener (2026-12-23): `runs/ppo_door_wide_v1/candidate_02500.pt`** (a copy of `ckpt_02500.pt`, sha256
begins `b6785e7403e95759`; 75 inputs, the 12-22 CAD door, warm-started from `ppo_door_fn_open_c/ckpt_02000.pt`). It trained
with the printer origin anywhere within 0.30 m of nominal and turned up to +-30 deg from it, wherever the arm can reach the
handle (`place_wide.npz`: 71.8% of that disc and turn; the arm runs out of reach past about 0.10 m beyond nominal along
the base-to-printer line, and on large + turns). Half its episodes started at `printer_view`, not turned with the printer,
as the real runs do. `door_policy_runtime` knows it by its settings (`wide_place`) and refuses a printer outside that set
before any motion (`printer_out_of_range`, section 4). Scores, 512 placements over the set, every start at `printer_view`,
mean actions, seed 53001:

| Opener | Released | Within limits | Failed | Timeout | 0.2-0.3 m out: released | Turned 20-30 deg: released |
|---|---|---|---|---|---|---|
| `wide_v1` 2500 | 99.6 | 97.5 | 0.2 | 0.2 | 99.3 | 98.9 |
| `fn_open_c` 2000 (its warm start) | 88.3 | 85.7 | 2.0 | 9.8 | 84.0 | 79.7 |
| `hs_open_c` 1500 | 66.2 | 49.8 | 9.8 | 24.0 | 62.5 | 62.1 |

"Within limits" is released with the real wrist's force under 100 N and torque under 5 N m. Its two misses were both at
the disc's edge (0.29 m): one arm contact at 76 deg of door, one that never reached the handle. `test_runtime_parity.py`
passes on it. It has not run on the real arm.

**The height-trained opener (2026-12-25): `runs/ppo_door_up_v1/candidate_03200.pt`** (a copy of `ckpt_03200.pt`, sha256
begins `1b14937c74902ac5`; 75 inputs, warm-started from `wide_v1` 2500). It trained over `wide_v1`'s placements with
the printer also raised 0 to 50 mm off the table. The raise moves the printer itself; the error in what the policy is
told is unchanged (8 mm per axis on `handle_seen`, 2.5 deg on `yaw_seen`). Its reach set, `place_wide_z.npz`, adds a
height axis in 12.5 mm steps: 71.8% of the placements are reachable at 0 mm and 66.7% at 50 mm. The checkpoint's settings
name that file (`WIDE_FILE`) and its sha256, and `door_policy_runtime` checks a printer against the height step nearest
its measured height. A printer from -10 to 0 mm or from 50 to 60 mm is checked at the nearest step; one outside -10 to
60 mm is refused (`height_m`, for every checkpoint: `door_policy_runtime.HEIGHT_RANGE`, the user's of 2026-12-26). Scores, 512
placements over the set raised 0 to 50 mm, every start at `printer_view`, mean actions, seed 53002:

| Opener | Released | Within limits | Failed | Timeout | Raised 0-17 mm: released / within | Raised 34-50 mm: released / within |
|---|---|---|---|---|---|---|
| `up_v1` 3200 | 99.0 | 96.3 | 0.6 | 0.4 | 100 / 97.3 | 99.3 / 95.4 |
| `wide_v1` 2500 | 95.5 | 63.1 | 4.3 | 0.2 | 98.9 / 94.5 | 87.5 / 19.1 |

Its three failures were the arm touching the door or the case, at 45 to 76 deg of door; its two timeouts held the door
at 90 deg without letting go. `test_runtime_parity.py` passes on it. It has not run on the real arm.

## 3. Frames, units and fixed numbers

* **Base:** the UR controller's base frame (the DH base), metres and radians. Everything the policy sees
  and commands is in it.
* **Flange:** DH frame 6 (`tool0`), +z out of the flange. **TCP** = flange origin + 0.215 m along flange z
  (`door_env.TCP`, the 2F-85's fingertips). Hand pose = `door_env.tcp_pose(q)` from the **measured joints**
  through the code's own DH chain (`DH_D`, `DH_A`, `DH_ALPHA`), not the controller's TCP.
* **Printer frame:** origin on the table under the printer's front face, +x out of the front (towards the
  door), z up. The nominal printer is `printer_door.placement()`: origin (0.9179, -0.1958, -0.0173) m in
  base, yaw 171.43 deg. The geometry is the user's SolidWorks model (`printer_door.py`). The door hinges at
  (x, y) = `HINGE` = (-0.0050, -0.1555) m about a vertical axis (the frame's 3 mm pin holes, 3 mm in from the glass's hinge-side edge) and
  opens about -z; its free edge is at y = +0.1595 m (shut). The cyan handle's centre (door shut) is
  `HANDLE_LOCAL` = (0.0425, 0.1407, 0.2618) m in the printer frame, 0.300 m from the hinge.
* **Wrench:** the Axia80's reading as the training sees it (`axia_twin` docstring): the force the world puts
  **on the tool** [N] and its moment [N m] about the sensor's tool-side face, 53.4 mm along the flange axis
  (`SENSOR_OFFSET`), in the flange's axes; **contact only** (no tool weight, no inertia).

## 4. The observation: 69 numbers, in this order

`p, R = tcp_pose(q)` (hand position [3], rotation [3x3]) from the measured joints `q`.

| Index | Count | Quantity | Scale | Real source |
|---|---|---|---|---|
| 0-5 | 6 | joint angles `q` [rad] | as is | RTDE actual joints |
| 6-8 | 3 | `p - handle_seen` [m] | x 5 | hand pose; `handle_seen` below |
| 9-14 | 6 | `R[:, 0]`, then `R[:, 1]` (hand's x and y axes in base) | as is | hand pose |
| 15-17 | 3 | `handle_seen` [m, base] | as is | printer pose, measured once (below) |
| 18-20 | 3 | `p_tgt - p` [m] (how far the hand's target leads it) | / 0.03 | the backend's own target state (section 5) |
| 21-23 | 3 | contact force [N], flange axes | / 20 | Axia80, compensated (section 6) |
| 24-26 | 3 | contact torque [N m], flange axes | / 2 | Axia80, compensated |
| 27-28 | 2 | `u_period`: [max over the last 0.1 s of max\|F_axis\| / 100, same for \|tau_axis\| / 5] | as is | Axia80 stream (all samples in the period) |
| 29 | 1 | `u_peak`: max of `max(u_period)` since the episode started | as is | running max |
| 30 | 1 | `g_cmd`: the gripper command the policy last gave, 0 open .. 1 shut | as is | last action |
| 31 | 1 | `opening`: measured gripper closure, 0 open .. ~1 shut (0.98 = shut on nothing) | as is | Robotiq position, calibrated (section 6) |
| 32-38 | 7 | the last action (clipped to [-1, 1]); zeros on the first step | as is | the backend |
| 39 | 1 | `yaw_seen` / 0.10472: the printer's yaw from nominal [rad] / 6 deg | as is | printer pose |
| 40-42 | 3 | `p - handle_live` [m] | x 5 | camera (section 7) |
| 43 | 1 | door angle estimate [deg] / 90 | as is | `_door_est` on `handle_live` |
| 44 | 1 | `min(age, 3) / 3`, age [s] of `handle_live` | as is | camera timestamps |
| 45-64 | 20 | arm near the printer: for TCP, flange (DH frame 6 origin), wrist (frame 4 origin), mid-forearm (mean of frames 2 and 3 origins), elbow (frame 2 origin): `[vx, vy, vz, sd]` to the nearest of the case box and the AMS box | v: capped to 0.25 m then / 0.25; sd: clip [-0.05, 0.25] / 0.25 | geometry: `_aware_obs` |
| 65-68 | 4 | TCP to the door's glass panel at the estimated door angle: `[vx, vy, vz, sd]` | same | geometry: `_aware_obs` |

The exact code for every row is `FreeDoorFleet._observe` (rows 0-39) and `FreeDoorFleet._aware_obs`
(rows 40-68); `_printer_est`, `_door_est` and `_box_near` are short and pure numpy. **The order and the
scales must be exactly these**; the network has no names for its inputs.

How much the policy leans on these, measured (inputs replaced by their training averages): without rows
27-29 (load peaks) its success within the force limits falls from 44 to 3 percent; without rows 45-64
(distances to the printer) it reaches the door's 90 degrees in 1 percent of episodes, against 97; without
rows 65-68, 0 percent stay in the limits. Rows 21-26 matter little (44 -> 41 percent): it uses the peaks.
So rows 27-29 and 45-68 are as important as the joints.

### Printer pose (measured once per session, before episodes)

The printer does not move during a run. Measure its frame in base -- origin (x, y) and yaw -- once, by
touching three points of its front with the TCP or from an AprilTag on its case, and derive:

* `yaw_seen` = measured yaw - 171.43 deg (in rad),
* `handle_seen` = origin + Rz(measured yaw) @ HANDLE_LOCAL (the handle's centre with the door shut).

The policy trained with the printer anywhere within +-4 cm and +-6 deg of nominal, its yaw known to 2.5 deg
(noise): measured to about 0.5 deg and a few mm is better than training assumed.

**`printer: auto-markers`** finds the pose at the start of each run instead, from ArUco markers. (`auto-obj`, finding the
printer by object recognition, is a known value that is not built yet: the backend refuses it as a config error.) Before the first policy step the backend holds the
arm and reads the ArUco markers (`../printer_markers.py`) in `detect_frames` still wrist frames, places the printer with
the registration file (`printer_markers`), and builds the runner there. It refuses before any motion, with the reason in
the episode's end: `printer_not_found` (too few still frames, or no frame marker seen, in `detect_timeout_s`),
`printer_markers_off` (the markers miss their registered places or the door by more than 3 px, or the frame marker reads
tilted over 5 deg: a marker or the printer has moved), and `printer_out_of_range` (outside what the checkpoint trained
for, or a printer measured more than 10 mm below the table's nominal height or more than 60 mm above it). An open door is not
refused: every model but the opener starts with it open, and the frame marker alone then places the printer. Nor is a
printer off its registered height inside that band: the height is measured and goes to the runner. The real printer on
the table measures 3-6 mm below the nominal height from the five registration views. The first
chunk's info records the detected pose, its fit and the door angle. It needs OpenCV's `aruco` and scipy in the running
environment, and checks for both when it connects.

## 5. The action and the command chain (every 0.1 s)

`a = clip(policy(obs), -1, 1)`; `dt = 0.1`. The backend keeps a target state `q_tgt` (joints), `p_tgt`,
`R_tgt` (its TCP pose) between steps. Port `FreeDoorFleet.step` without the simulator parts:

```
p_meas, R_meas = tcp_pose(q_measured)
p = p_tgt + a[0:3] * 0.25 * dt                       # V_MAX 0.25 m/s, base frame
lead = p - p_meas;  if |lead| > 0.03: p = p_meas + lead * 0.03 / |lead|      # LEAD_MAX
p = clip(p, [-0.2, -0.75, -0.005], [1.0, 0.5, 0.9])  # WORKSPACE, base frame
R = expmap(a[3:6] * radians(60) * dt) @ R_tgt        # W_MAX 60 deg/s, rotation vector in base, left-multiplied
rlead = rotvec(R @ R_meas.T);  if |rlead| > radians(10): rlead *= radians(10) / |rlead|   # ROT_LEAD_MAX
R = expmap(rlead) @ R_meas
q_new = ik_pose(q_tgt, p, R)                         # 3 damped-LS steps, damping 0.02, from the last target
q_new = q_tgt + clip(q_new - q_tgt, -0.25, 0.25)     # Q_STEP_MAX: a jump past it is an IK branch change
q_new = clip(q_new, -2 pi, 2 pi)
q_prev_tgt, q_tgt = q_tgt, q_new
p_tgt, R_tgt = tcp_pose(q_new)                       # the target the joints reach, not the asked one
g = (a[6] + 1) / 2                                   # gripper: 0 open .. 1 shut
```

Then the joints go **linearly from `q_prev_tgt` to `q_tgt` over the 0.1 s**, streamed at 125 Hz by `servoJ`
with **lookahead 0.1 s and gain 300** (ur5-VLA's `robot.servoj`; the training's arm model was measured
with these). In ur5-VLA's terms: `Chain.chunk` returns an `ActionChunk` of H = 4 at dt = 0.1 from `t_obs`:
step 0 `q_prev_tgt` (where the arm is headed now), step 1 `q_tgt`, steps 2-3 **held** at `q_tgt` (used
only if the next chunk is late; holding is safer than extrapolating a velocity into the door), with
`control: {refill_fraction: 0.5, crossfade_steps: 0}`, which asks again about every 0.1 s.

**Joint limits live in the chain:** ur5-VLA refuses (does not clip) a target over 0.02 rad per 8 ms
(143 deg/s) and has no acceleration limit, so `Chain` holds every joint's motion over a step to
**120 deg/s and 15 rad/s^2** (`JOINT_V_MAX`, `JOINT_A_MAX`): 0.0168 rad a tick, which survives late ticks
up to 9.5 ms. The policy trained with 180 deg/s; its joints peak around 57-87 deg/s, so this rarely binds. ur5-VLA's own refusal stays as the backstop.

**After a hold** (ur5-VLA resets its buffer to the measured joints), the chain must start again from the
measured joints, or its next chunk jumps the arm by the lag it had: call `chain.reset(q)` when the backend
learns of a hold. Until ur5-VLA tells the backend, `Chain` starts again by itself when any joint's target
is over 0.3 rad from the measured one (`REANCHOR_RAD`).

At the start of an episode: `q_tgt = q_measured`, `p_tgt, R_tgt = tcp_pose(q_measured)`, the last action =
0, `g_cmd` = the gripper's state (0 if open), `u_peak = 0`.

Do **not** port the training's arm model (`_actuate`: the lag lead, the delay, the smoothing, the execution
noise, the pushes): it makes the twin answer like the real arm; the real arm does that itself.

The gripper: `g` is the policy's command. In the training a command of 1 drives the 2F-85 to its fully shut
position (it stops on whatever is between the pads); map `g` linearly onto the Robotiq's position range
(0 open .. 255 shut) at a fixed speed and a modest force. The training's grip squeezes 15-48 N; the real
2F-85 can be set from about 20 to 235 N, so set it low (the policy does not clamp the door; it pushes it).

## 6. Real sensors, processed as the training saw them

**Axia80.** The training reads the contact wrench only. The real sensor also reads the tool stack's
weight (1.32 kg fitted on episode 8, turning through its axes as the wrist turns) and its inertia. So:

1. **Subtract the tool's weight** (`ToolWeight`): the sensor is zeroed at ur5-VLA's tare pose with the
   weight in it, so the reading carries `m (g(q) - g(q_tare))` and its moment `c x` that, with g gravity in
   the flange's axes. Fitted on episode 8's free motion: **m = 1.324 kg, centre of mass
   c = (2.0, -2.6, 54.9) mm** from the sensor's torque origin, flange axes; it takes the free motion's force
   from 3.28 N to 0.71 N (median) and its torque from 0.162 to 0.049 N m. Inertia (m a) is left in: about
   1 N at the arm's accelerations. Refit if anything on the tool changes.
2. **Frame: the flange's (tool0) axes, as the sensor reports them.** The same fit with a separate gain per
   axis gives +1.32, +1.27, +1.39 kg: no axis is flipped, so the 180-degree turn of the Axia mesh in the CAD
   is not in the readings. The torque is about the sensor's own origin (the training's: its tool-side face,
   53.4 mm along z). Sign: the force the world puts on the tool.
3. Rows 21-26: the latest compensated reading (the mean of the last tick is fine). Rows 27-29 need the
   **largest absolute component among all samples since the last policy step** -- `max over samples of
   max(|Fx|, |Fy|, |Fz|)` for force, the same for torque, after compensation -- as the training reads every
   2 ms. ur5-VLA averages a tick's samples today: give the backend each window's **per-axis minimum and
   maximum of the raw samples** (6 + 6 numbers); `ToolWeight.peaks` compensates them exactly (the weight's
   offset barely moves in 0.1 s). `Observer.build` keeps the episode's running maximum itself.

The training adds 0.7 N and 0.05 N m of noise per sample and a per-episode offset of up to 1.5 N and
0.08 N m per axis, which covers the compensation's leftovers.

**Joints:** the RTDE actual joint angles at the policy step.

**Gripper:** map the Robotiq's position feedback so that open reads 0 and shut on nothing reads 0.98
(row 31); the training's `opening` is the driver angle over 0.8 rad.

## 7. The wrist camera: where the handle is, live

The policy expects a measurement of the **handle's centre** (the cylinder's axis at mid-height, in base)
whenever the camera can see it, with its age:

* Training's model (`FreeDoorFleet._look`): visible when in front of the D415 (pose = flange pose @
  `T_FLANGE_CAM`, the hand-eye solve), inside its 640x480 image (focal length 607 px), 0.2 to 1.2 m away;
  then found in 90 percent of looks; 8 mm of noise per axis; **arriving 100 ms after it was taken**.
* On the real cell: find the cyan cylinder in the colour image (it is the only cyan thing at the door),
  take its centroid's ray through `T_FLANGE_CAM` and `D415_640`, and intersect it with the circle the
  handle's centre travels: radius 0.300 m about the hinge axis of the measured printer, at height 0.262 m
  over the table. That needs no depth (unreliable on glass) and gives the door angle with it. Reject a
  detection more than 1-2 cm off that circle.
* Row 40-42 is the last detection; row 44 its age [s] (time since the image was taken), capped at 3 s. At
  the start, before any detection: `handle_live = handle_seen`, age 3. Take ages on one clock (ur5-VLA's
  host-monotonic `t_capture` and `obs.t`).
* The policy copes with the handle unseen for up to 3 s (the age tells it), so ur5-VLA holding the arm on a
  frame older than 0.1 s is a safety choice, not something the policy needs.
* Row 43 is the door angle from `handle_live` about the measured printer's hinge (`_door_est`).

**The checks a sighting passes** (`DoorBackend._look_in`, then `Runner.look`; all ours, each reject has a reason in the chunk's
`info["looks"]`). Per camera frame, once per `seq`: the cyan blobs, largest first up to `max_blobs`, each cast until one is
accepted: `edge` (the blob touches the image's edge: cut off, its centroid is not the handle's), then `no_hit` (the ray never
meets the handle's plane), `out_of_range` (the **camera-frame depth** z of the hit outside `range_m`: the wrist 0.20-1.20 m,
the base 0.30-2.50 m, the training's `CAM_RANGE` and `BASE_CAM_RANGE`), `off_circle` (the ray passes over `max_off_circle_m` =
0.03 m from the circle; the 4 real 21900 runs on 2026-12-11 had the accepted sightings a median 2 mm and p95 10.6 mm off, the real
handle at 18-27 mm, false blobs over 100 mm, and with the nominal printer pose instead of the measured one every sighting at
24 mm), `out_of_door_range` (the door outside -10..130 deg), `stale` (older than the last accepted), `too_fast` (the
**jump gate**: the door angle moved more than `jump_rate_deg_s` x the time since the last accepted sighting + `jump_slack_deg`;
at the start the reference is the shut door as of the episode's first observation, so it always reopens, after an occlusion
or after a wrong accept). A camera with `fuse: false` is judged and logged, never fed to the policy. The sighting's time is
the frame's `t_capture`, and the arm's pose for a wrist camera is the observation's joints back-dated by `qd` x
(`obs.t - t_capture`), at most 0.2 s.

A wrong sighting the gate cannot tell from the door is still accepted: on-path and a plausible jump after a gap (0.8 s or more
without one). The policy's inputs take it, as trained, but no finish rule does: they use the lower of the last two accepted
sightings from distinct frames (`confirm_sightings`, section 15), so one false sighting cannot end an episode; the base camera is logged only because it sees handle-coloured blobs on the arm (ur5-VLA issue #11).

A wrist camera that sees the handle in about half the steps (none while the hand is at it) is what the
policy trained with. A base camera (OAK-D) could add detections the same way once it is calibrated to the
base; the policy cannot tell which camera saw it.

## 8. An episode

* **Start pose:** the clean demo's first pose, joints (-19.49, -42.49, -91.12, -72.28, 93.36, -3.33) deg,
  gripper open (it trained with it shut half the time too), door shut. The policy trained with each joint
  of the start shaken by 0.05 rad; that pose need not be exact.
* **Run** at 10 Hz until `DoorBackend.infer` raises `PolicyDone(reason)`. The reason is picked from the checkpoint's own
  `settings["args"]`, on the door estimate (`Finish`, in `door_policy_runtime.py`), checked on each observation before any target
  is computed; the clock is the policy's (host time / `time_scale`, from the episode's first observation):

  | Checkpoint (`args`) | Reasons | Rule |
  |---|---|---|
  | `ppo_door_v5_aware/deploy.pt` (15900), `ppo_door_v5_half/ckpt_21900.pt` (no `release`) | `opened`, `timeout` | `opened` at the first step the **confirmed** door angle reaches 90 deg (`SUCCESS_DEG`): the lower of the last two accepted sightings, from distinct frames (section 15). There is no time hold (it kept the real arm pushing on the door) and no age limit; `timeout` at `timeout_s` (55 s, `MAX_STEPS` 550, counted from the first policy step, after the start check) with the door never at 90 |
  | `ppo_door_v9_ring/candidate_26400.pt` (`release`) | `released`, `release_late`, `timeout` | `released` when `released()` holds on the confirmed door angle (gripper open, door 85 deg or more, fingertip 0.10 m out past the door's outermost point), after the door first reached 90; `release_late` `release_late_s` after the door first reached 90 (the BACKSTOP: default 3 s, the training's was 15); `timeout` as above |
  | `ppo_door_c2_shut` (the closer; `close`, 70 inputs) | none | not run: it needs a door-shut switch that does not exist yet; loading it raises a `ConfigError` saying so |

  A refused chunk (`chunk_refused`) puts back the last action, the gripper command and the chain, not the finish latch: that
  describes the world, not the command.
* The **backstop** (`release_late_s`) is measured, not trained. It is there for a `released` that never fires, for example from a stale or biased door estimate. After the true clear the hand comes back inside the clear line 1.5 s at the earliest (median 2.4 s), grips again at 4.3 s and pushes the door at 6.4 s (`measure_after_clear.py`, seeds 777 and 778, camera feed), so the backstop must end the run before that. From the door estimate's first 90 deg to the true clear, over 1269 simulated 26400 episodes on the camera feed (new seeds 9101 and 9102, 256 worlds): min 0.4 s, median 1.7, p90 2.0, p99 2.3, p99.5 2.4, max 20.3 s; 1265 clear within 2.5 s, and four took 3.7, 8.5, 11.0 and 20.3 s. The default is **3 s**: it ends those four (0.3%) early, and an early end only stops the arm. `test_finish_parity.py` on `oracle:grip` (the gripper held shut, never clears) shows `release_late` at the backstop and nothing running past it.
* On a reason, ur5-VLA stops the episode and holds. Do not stop at 90 degrees with a `release` checkpoint: the release is
  part of the episode.
* **Log** every step: the 69 inputs, the 7 outputs, the streamed targets, the raw and compensated wrench,
  the gripper, the camera detections with timestamps. The training side can then replay a real episode in
  the twin and compare.

## 9. Safety, independent of the policy

ur5-VLA's safety layer is the guardrail that holds the policy; it knows nothing of the printer except through the one guard below.

* **ur5-VLA's, generic:** the force and torque stop (on the raw sensor reading; the compensated one is `ToolWeight.compensate`
  if it wants it: stop on any \|F_axis\| > 100 N or \|tau_axis\| > 5 N m, the training's limits; start the first real runs lower),
  the joint and TCP limits, the joint speed and acceleration limits of section 5, the user's safety box, the UR's own
  configuration and the e-stop. The policy has never seen a protective stop: on one, end the episode.
* **Ours, handed to ur5-VLA through `DoorBackend.guards()`:** the **printer clearance**. Nothing but the gripper's hand
  (the flange, **the D415** at flange pose @ `T_FLANGE_CAM`, the wrist, mid-forearm and elbow) within `clearance_m` (0.02 m) of the
  printer's case, its AMS or the door's glass. ur5-VLA's safety layer calls it every tick on the measured joints and on every
  target, on its execution thread; a `Violation("clearance", ...)` stops the episode. The door is checked at every angle it may be
  at (`door_policy_runtime.DoorSpan`). The door has friction and moves only when the arm moves it: the tool pushes it out of its
  way (the glass and the handle cannot pass through the tool's solid parts: the coupler and Axia80, the D415, the hand's housing
  and the casings' cores), or the fingers drag it by the handle's bar held between them. Each step, `infer` follows the measured
  joints and closure since the last observation in moves of at most 1 cm of any corner of the tool's bounds (plus the fingers'
  own travel), yielding the GIL between moves so the guard's tick waits under 1 ms, narrows the angles by each accepted
  sighting (its angle +- 3 deg, plus `guard_rate_deg_s` x the frame's age), and plans the guard's angles: every angle the door may
  take while the arm runs the new chunk, the gripper held or going to its command, widened by `POSE_ERR_DEG` (5 deg) for the
  printer pose's error. An opener starts with the door within 3 deg of shut; a closer anywhere from 0 to 106 deg (the
  door's stop, `DOOR_STOP_DEG`) until it is seen. The tool's shapes are boxes in the flange frame, held to the twin's posed
  2F-85 by `test_hand_table.py` (0.05 mm).
  The guard reads one array of angles that `infer` replaces whole, so it never reads half of an update. Its `Violation` gives
  the angles as `door_may_deg` ranges and their hull as `door_band_deg`. The training fails an episode when anything but the
  2F-85's hand presses the printer over 10 N; this check is why the policy's own rows 45-64, which leave the D415 out, are not
  enough. Cost, from `test_backend_guard.py`: the guard at most 0.35 ms a call over 400 random poses (a tick is 8 ms);
  `infer`'s follow and plan, the hand on a straight line to 30 mm before the handle at 25 mm a step, worst 17 ms (a step is
  100 ms). With follow and plan running every 50 ms on the infer thread, an 8 ms tick of two guard calls started at most
  0.9 ms late and took at most 2 ms.

## 10. Bring-up, in order (the arm moves only with the user's go)

1. **Offline:** run recorded episodes 8 and 9 (`live/twins/printer_door/ref/ticks_ep00{8,9}.npz` and the
   wrist clips) through the observation builder and the camera pipeline. Compare rows 0-31 with the twin
   replaying the same joints; check the wrench sign and scale.
2. **Shadow mode:** the arm still (or teleoperated); the policy runs on live sensors; its targets are
   logged, not sent. They should be smooth (the training penalises jerky commands) and stay inside every
   box.
3. **Slow, no door:** the approach only, speeds scaled down, the force stop low.
4. **The door,** supervised, the e-stop in hand, everything logged.

## 11. What the training side provides and will change

* The next checkpoint to run: `runs/ppo_door_v9_ring/candidate_26400.pt` (section 2).
* One config for every model, the prompt picking the task (sections 0 and 13).
* The wide-placement opener, the printer within 0.30 m and +-30 deg: `runs/ppo_door_wide_v1/candidate_02500.pt` (section 2).
* The height-trained opener, the same placements raised 0-50 mm: `runs/ppo_door_up_v1/candidate_03200.pt` (section 2).
* The closing policy, 70 inputs, waiting on a door switch: `runs/ppo_door_c2_shut/candidate_02000.pt` (section 12).
* The checkpoint to deploy: `runs/ppo_door_v5_aware/deploy.pt` (section 2), with its `settings`. Its
  training added a joint penalty and a halving of an episode's points when the robot presses on itself; neither
  changes the observation or the action, so this document's interface is unchanged.
* If the observation or the action changes in a later run, this document changes with it; the checkpoint's
  `settings` and the first layer's width (69) say which version it is.
* On request: a small sim-free module with the observation builder and the action chain cut out of
  `door_env_free.py` (numpy only), so the backend imports it instead of porting it, and the two cannot drift.

## 12. The closing policy

`DoorBackend` runs a closer as the `door_close` task: 75 inputs, the finish `closed` (camera only) or `timeout`, no start check,
so the arm moves from the first step. The one run on the real arm (2026-12-16) was `runs/ppo_door_c9_press/ckpt_04000.pt`. It
trained on the hand-measured door with the printer anywhere around the base, never raised; a closer trained over the opener's
range on the CAD door is not made yet. The rest of this section is the older switch closer, which the backend still refuses.

`runs/ppo_door_c2_shut/candidate_02000.pt` (sha256 18ff0ef20536b183...) shuts the open door and backs the hand out
the front. It starts where the opener hands over (door 90-100 deg, gripper open), or from any pose with the door open
15-90 deg. It is a separate policy with **70 inputs**: the opener's 69 in the same order, then a **door-shut switch**,
1 when the door is at or under 0.75 deg, else 0. `DoorBackend` refuses it with a clear error; nothing on the
real side has changed.

Scores at 512 episodes on starts it never trained on, full placement range, mean action:

| Start | Cleared | Within the real stop | Failed | Timed out | Median time |
|---|---|---|---|---|---|
| After the opener (new hand-over starts) | 98.0% | 94.3% | 1.2% | 0.4% | 9.9 s |
| Any pose, door 15-90 deg | 97.9% | 92.0% | 1.0% | 0.2% | 9.8 s |
| Same starts, the best closer without the switch (c1 1100) | 88-89% | 69-79% | 1-2% | 10% | 11-12 s |

What the switch must do (256 episodes a cell): read shut at **0.75 deg or less** (at 1.5 deg the policy clears 67%,
at 3 deg 7%); reach the policy within **0.2 s** (0.3 s: within-stop 81%; 0.5 s: 74%). A switch that never reads shut
leaves 29% of episodes pressing the shut door until the 15 s limit, worse than no switch at all: the backend must
detect a dead switch. The source (a switch on a UR digital input, or the X1E's own door sensor) is the user's call.

The episode's end test: the switch reads shut and the fingertip (0.25 m along the flange z) is at least 0.10 m in
front of the shut door's outermost point (the handle's front) along the printer's front normal; 15 s after the shut
is the limit. To check before a real run: the gripper command after the shut (the head start taught it about 0.5).

The closer is not wired into `DoorBackend`: `Finish.for_settings` raises for a checkpoint whose settings say `close` or
`shut_input`. When the switch exists, its end rule (above) goes into `Finish` and the switch into the `Observation` ur5-VLA serves.

## 13. The config: every key, its default, its source

ur5-VLA's policy yaml (`-p configs/policy/printer_rl.yaml`) is the one file the user runs with, for every model. Its keys reach
`DoorBackend(**keys)` (all but `backend`, `compliance` and `control`); the class takes the ones below and **raises on any other
key**, on a missing required one, and on a bad value, naming the key. Defaults are in `door_backend.py` (`DoorConfig`,
`TaskConfig`, `CameraConfig`, `DetectorConfig`) and `door_policy_runtime.py` (`RuntimeConfig`). Every key but `tasks` applies to
every model; the run's prompt names the task.

| Key | Default | What it is, and where the value comes from |
|---|---|---|
| `tasks: {name: {checkpoint}}` | required | one entry per model, named as the prompt names it (`door_open`, `door_close`); `checkpoint` is the training checkpoint, whose `settings` pick the finish rule. Every checkpoint is loaded at connect. A task holds no other key |
| `printer: {x, y, yaw_deg, z?}`, `auto-markers` or `auto-obj` | required | the printer frame in base, measured by touch (ur5-VLA's `locate-printer`), `z` the table under it; `auto-markers` reads it from the markers at the start of each run (section 4); `auto-obj` (object recognition) is not built yet and is refused |
| `printer_markers` | none | `printer: auto-markers` only, and then required: the `printer_markers.py register` file |
| `detect_frames`, `detect_timeout_s`, `detect_still_rad_s` | 5, 5.0, 0.02 | `printer: auto-*`: still wrist frames to read, how long to wait for them [s], and the joint speed a frame counts as still under [rad/s] |
| `cameras.<name>.detector` | hue 185-212, sat 0.35, val 0.20, `min_pixels` 40, `max_blobs` 4, `edge_margin_px` 2 | the handle's colour and blob; tuned on the 2026-11-06 demo (wrist), the base's own gate in the sample yaml |
| `cameras.<name>.fuse` | true | false: judged and logged, never given to the policy. A camera is fused only if this is true AND ur5-VLA says its pose is `calibrated` (the base camera is an estimate today) |
| `gripper_open_reading`, `gripper_shut_reading` | 0.012, 0.906 | the Robotiq's reading open and shut on nothing (episodes 8, 9); mapped to 0 .. 0.98 |
| `clearance_m` | 0.02 | the printer-clearance guard; null turns it off |
| `guard_rate_deg_s` | 50 | how fast the door may move while a camera frame travels: an accepted sighting holds the guard's door within its angle +- (3 deg + this x the frame's age) |
| `horizon` | 4 | chunk steps (0.1 s apart) |
| `time_scale` | 1 | 2 = half speed: each policy step takes 0.2 s, the policy clock runs slower; scale `control.max_episode_s` with it |
| `torch_threads`, `device` | 1, `cpu` | the policy shares the process with the 125 Hz execution thread |
| `max_off_circle_m` | 0.03 | off-path tolerance: the real handle sat 18-27 mm off with the measured pose |
| `range_m: {camera: [near, far]}` | wrist 0.20-1.20, base 0.30-2.50 | camera-frame depth the hit must lie in: the training's `CAM_RANGE`, `BASE_CAM_RANGE`; a camera name needs an entry |
| `jump_rate_deg_s`, `jump_slack_deg` | 100, 10 | the jump gate: the training's door brief kicks reach 95 deg/s; slack is the estimate's noise (1-2 deg) |
| `sighting_door_range_deg` | [-10, 130] | a sighting putting the door outside this is rejected |
| `release_late_s` | 3 | `release` checkpoints: the backstop (section 8) |
| `timeout_s` | the checkpoint's | the episode's length if it does not finish, from the first policy step: 55 s for an opener (`MAX_STEPS` 550), 40 s for a closer. A value here applies to every task |
| `confirm_sightings` | 2 | every finish rule uses the lowest door angle of the last this-many accepted sightings (distinct frames); until then only `timeout` ends the episode. 1 is the old rule |
| `start_check`, `running_check` | true, false | the printer-pose checks (section 15); the running check is off by default: on real data its verdict depends on the frame rate |
| `start_offset_max_m` | 0.025 | the start check's limit on the shut handle's offset from where the configured pose puts it |
| `start_sightings`, `start_timeout_s` | 3, 1.5 | frames the start check waits for, and the host seconds it waits at most |
| `running_off_circle_max_m`, `running_window` | 0.020, 10 | the running check (only with `running_check`): the median off-circle distance of the last 10 accepted sightings |

## 14. Changes on ur5-VLA's side

What ur5-VLA must change for `DoorBackend`; nothing else:

1. **The loader accepts a file path:** `backend: /abs/path/door_backend.py:DoorBackend`. (`DoorBackend` imports its sibling `door_policy_runtime.py` by path.)
2. **`BackendContext` and `CameraPose`**, as ur5-VLA fixed them. `DoorBackend` reads exactly these and never `ctx.cfg`:

   | Field | Type | Meaning |
   |---|---|---|
   | `ctx.intrinsics` | `dict[str, CameraIntrinsics \| None]` | by logical camera name; a camera we use with `None` raises `ConfigError` |
   | `ctx.camera_poses` | `dict[str, CameraPose]` | only cameras with a calibration; a camera named in our `cameras:` without one raises `ConfigError` |
   | `ctx.ft_tare_q` | `ndarray (6,)` rad \| None | the joints the F/T sensor was zeroed at |
   | `ctx.tool_mass_kg` | `float \| None` | the tool's mass |
   | `ctx.tool_com_m` | `ndarray (3,)` m \| None | its centre of mass from the F/T sensor's torque origin, in the flange's axes (passed unchanged to `ToolWeight(com=...)`); always set when there is a sensor |
   | `CameraPose.T_flange_cam` | `(4,4) \| None` | the camera frame (OpenCV: x right, y down, z forward) in the flange frame (UR tool0, no TCP); set for a camera on the arm |
   | `CameraPose.T_base_cam` | `(4,4) \| None` | the camera frame in the robot base frame; set for a fixed camera |
   | `CameraPose.calibrated` | `bool` | false for an estimate: the camera's sightings are judged and logged, never fused |
   | `CameraPose.source` | `str` | the calibration file, for the log |

   (`CameraPose.on_arm` is not read; `T_flange_cam is not None` says the same.) Without an F/T sensor all three F/T fields are None; with one, `ft_tare_q` is None until the tare pose is set and `tool_mass_kg` only when set to null. Any None among `ft_tare_q`, `tool_mass_kg`, `tool_com_m` raises a `ConfigError` naming it at `connect()`; there is no default.
   Calibration and intrinsics are ur5-VLA's run config, not our yaml section. `DoorBackend` warns when `T_flange_cam` differs from the
   runtime's `T_FLANGE_CAM`. The tests build the context from ur5-VLA's recorded calibrations (`backend_testlib.context`, `test_real_replay.py`).
3. **The yaml:** `backend:` becomes the path line above. Keys the class no longer reads, which now **raise** (the class parses its own
   keys): `runtime` (the class finds its runtime itself), `success_deg` and `success_hold_s` (the finish rule is ours, per checkpoint:
   no 1 s hold), `door_max_age_s` (the 0.5 s door-age limit is gone), `door_rate_deg_s` (now `guard_rate_deg_s` for the guard and
   `jump_rate_deg_s` for the gate), `door_range_deg` (the guard's 0-106 is the door's travel, `DOOR_STOP_DEG`; the gate has
   `sighting_door_range_deg`), `cameras.*.calibration` and `cameras.*.intrinsics` (ur5-VLA's run config now), `tool` (its `ft_sensor` section), `cameras.*.detector.max_off_circle_m` and
   `.range_m` (now the top-level `max_off_circle_m` and `range_m`). The `compliance`, `control` and `max_episode_s` keys stay ur5-VLA's.
   Add `release_late_s` only to change the backstop.
4. **`Observation.held` and `chunk_refused()`** are used as they are (the class restarts its chain on `held`, and rolls back the last action,
   the gripper command and the chain on a refusal).
5. **Delete `policy/door.py`** once the user okays it: nothing of it is left that `DoorBackend` does not do. Its `door` entry in `BACKENDS`
   and `cli.py`'s uses (`door_estimates`, `from .policy.door import DoorBackend, HandleDetectorConfig, load_runtime` in `calibrate-basecam`,
   `locate-printer` and `tag-printer`, which read `load_runtime`) then need `door_backend`'s `find_blobs` and `door_policy_runtime` imported by path instead.
6. The setup and calibration commands (touch measurement, hand-eye, tags) stay in ur5-VLA for now.
7. **The start check's hold** (section 15) is a normal chunk at the normal cadence: `q_targets` all equal to `obs.q`, `gripper` all equal to `obs.gripper`, the usual `horizon` and `dt`, with `info["hold"]` true; it happens only at the episode's first
   observations, from a resting arm (never mid-run: a mid-run end is `PolicyDone`, never a hold). The check ends in `PolicyDone` whose text is
   the reason alone (`printer_pose_off`, `handle_not_seen`); the exception is a `DoorDone` (a `PolicyDone` subclass) with `.reason` and `.detail`
   (the measured offset, the looks) for the log. The policy's episode clock starts at its first real step, after the check.

## 15. Two sightings to finish, and a printer pose that is wrong

Two rules the user asked for (2026-12-14), both in `door_policy_runtime.py` and configured by keys (section 13).

### Success needs two sightings

"It is preferable to have more than a single observation for task success. Two observations should be sufficient though. The 1 second
hold was causing the robot to keep pushing on the door and exceed force limits in real trials." So there is no time hold. Every finish
rule (`opened` at 90 deg for 15900 and 21900, the 90 deg latch that starts 26400's release timer, and `released()`'s door test) reads
the **confirmed door angle**: the lowest of the last two accepted sightings, from different camera frames (different `t_capture`).
A rejected sighting does not count, and a second blob of the same frame is not a second sighting. Until two exist nothing finishes
(only `timeout`). The policy's inputs keep the latest sighting, as trained. `confirm_sightings: 1` is the old rule.

The cost is one policy step (0.1 s) of the arm still moving after the door crosses 90 deg: `test_finish_parity.py` (oracle feeds) now counts
episodes that end at the simulator's own step and episodes that end exactly one step later; any later one fails it. Oracle feeds, 512 episodes, 256 worlds: 26400 released at the same step 511, one later 0 (1 a sim failure); 26400's `release_late` rollout 85 same, 410 one later; 21900 opened 0 same, 509 one later; 15900 0 same, 507 one later (the rest are the safety layer's own failures); a held arm times out at the same step in all. A single false high
sighting after a gap cannot end an episode and two consecutive true ones do (`test_pose_check.py`).

### What a wrong printer pose does

The pose in the yaml (`printer: {x, y, yaw_deg}`, by touch) is the policy's whole knowledge of the printer. It feeds the inputs `handle_seen`
(rows 15-17: the shut handle's place; the training told it with 8 mm of noise per axis) and `yaw_seen` (row 39; 1.5-2.5 deg), the door
angle from every sighting (the ray meets the circle about the configured hinge), the proximity inputs (rows 45-64), `released()`'s clear
line, and the clearance guard's box. A pose that is off makes the policy aim, and sense the door, from the wrong place. Simulator, 26400,
`sweep_pose_error.py` (256 episodes per row, one per world, new seeds, the printer within the training's +-4 cm and +-6 deg of nominal; the error is put into
`handle_seen` / `yaw_seen`, the camera still finds the handle where it is, so these rows are what the policy does with a wrong pose,
before any check). "Opened" is the door at 90 deg, "within limits" opened with no force or torque axis over 100 N or 5 N m:

| Error | along the camera's line of sight: opened / within limits | across it: opened / within limits | yaw: opened / within limits |
|---|---|---|---|
| 0 | 1.000 / 0.949 | 1.000 / 0.945 | 0.992 / 0.918 (0 deg) |
| 1 cm, 2 deg | 0.992 / 0.941 | 1.000 / 0.945 | 0.996 / 0.930 |
| 2 cm, 4 deg | 0.996 / 0.906 | 0.996 / 0.852 | 0.988 / 0.848 |
| 3 cm, 6 deg | 0.980 / 0.875 | 0.973 / 0.730 | 0.988 / 0.824 |
| 4 cm, 9 deg | 0.895 / 0.801 | 0.941 / 0.516 | 0.926 / 0.664 |
| 6 cm | 0.516 / 0.406 | 0.617 / 0.152 | |

So the policy shrugs off 1-2 cm, loses 10-20 points of within-limits at 3 cm and fails clearly from 4 cm. A yaw error alone matters less than
its shift of the handle (the config's yaw turns the handle about the printer's origin by 2.6 mm per degree, which the along and across rows cover).

### What the checks measure and reject

* **Start check** (`start_check`). On an episode's first observations the arm is **held**: each `infer` returns a normal chunk (same horizon and `dt`) whose
  targets equal the measured joints and whose gripper is the measured one (`info["hold"]`), until `start_sightings` (3) camera frames have a
  candidate blob or `start_timeout_s` (1.5 s, host time) passes. For each frame the statistic is its smallest *offset*: the camera ray through a blob,
  cut at the handle's height, to where the configured pose puts the shut handle, horizontally (`PrinterPose.shut_offset`). It sees an
  error along the line of sight as well as across it (the circle test, `off_circle`, mostly sees only across: an error along the sight
  moves the hit along the door's arc, which is door angle). The recordings hold colour images only, no depth, so the height is the config's.
  The median over the frames against `start_offset_max_m` (25 mm): beyond it `PolicyDone("printer_pose_off")` before any motion, the measured
  offset in the log line, `DoorDone.detail["pose"]` and each hold chunk's `info["checks"]["pose"]`; no frame with a blob in the depth range by the timeout:
  `handle_not_seen`. Fewer than 3 frames at the timeout are judged as they are. The policy's first step then starts from the observation after the check
  (its chain from those joints, the finish's clock and `timeout_s` from that step; nothing the policy saw in training is changed: its first step is
  identical to a backend with no check at that observation, `test_pose_check.py`).
* **Running check** (`running_check`). The median off-circle distance of the last `running_window` (10) accepted sightings against
  `running_off_circle_max_m` (20 mm): `printer_pose_off` (a printer moved mid-run, or a slowly drifting calibration). It ends the episode; it never holds the arm.
  **Off by default.** On real run 220954, with the pose measured by touch, the wrist camera put the handle 22-24 mm off the circle in every frame
  for a second (9-10 s into the run). Fed every 0.1 s, the window filled with those sightings, its median reached 23 mm and the check ended the run;
  fed at ur5-VLA's real 0.2 s, two of them reached the window and its median stayed at 10 mm. The run with the wrong (nominal) pose sat at 24 mm.
  So the verdict depends on the frame rate and does not separate a good pose from a wrong one (`test_offline_baseline.py` rows B and C end at
  9.5 s with it on). The start check is what rejects a wrong pose.

What the start statistic reads, simulator (`sweep_start_stat.py`, 512 episodes per row; the median of 3 frames, in mm; "clean": the config exactly right before the
error is put in and 3 mm of look noise, like the recordings' 2-3 mm frame to frame; share over the 25 mm limit):

| Error | along: median / over 25 mm | across: median / over 25 mm | yaw: median / over 25 mm |
|---|---|---|---|
| 0 | 5.0 / 0% | 4.9 / 0% | 5.1 / 0% |
| 1 cm, 2 deg | 10.4 / 0% | 11.2 / 0% | 6.5 / 0% |
| 2 cm, 4 deg | 20.2 / 10% | 20.5 / 2% | 10.8 / 0% |
| 3 cm, 6 deg | 30.1 / 93% | 30.5 / 100% | 16.2 / 1% |
| 4 cm, 9 deg | 40.0 / 100% | 40.4 / 100% | 24.2 / 39% |
| 6 cm | 59.8 / 100% | 60.2 / 100% | |

Real runs (2026-12-11, 21900, wrist camera, the recorded frames and joints through `DoorBackend`; `test_pose_check.py`): the four runs with the pose measured by
touch read 15.7, 16.1, 17.0 and 13.3 mm and pass after 0.39-0.40 s (2 holds at the recordings' 0.2 s cadence, `time_scale` 2; at `time_scale` 1 and 10 Hz it is 0.2 s); their running median
peaks at 5.2, 7.1, 16.1 and 15.3 mm at that cadence (23 mm on 220954 at 0.1 s: the running check above). The shadow run, with the training's nominal pose (every sighting 24 mm off the circle), reads 33.9 mm and is rejected after 0.2 s
(three frames at 10 Hz), without moving.

**Limits, said plainly.** (1) The four good runs read 13-17 mm, not 0, and it is a fixed bias, not noise: on each run's first frame, the arm at rest, the offset
is +16.6 to +17.6 mm along the camera's line of sight and +1.2 to +2.5 mm across it (the four agree within 1 mm). That fits the cyan patch sitting about
11 mm above the handle's modelled centre, or the printer's height (`printer.z`) off by that much; neither is measured yet. So the headroom depends on the
direction: along the line of sight, an error that adds to the bias is rejected from about 8 mm and one that cancels it passes up to about 42 mm;
across it, about 18 mm passes. The policy tolerates an error along the line of sight best (4 cm: within limits 0.80, the table above). Measuring the
patch's height, or the printer's, and putting it in the model would centre the check. The 25 mm limit sits between the good runs' 13-17 mm and the shadow run's 34 mm. (2) The statistic is
horizontal at the config's handle height: a wrong table height (`printer.z`) reads as an error along the line of sight (about 1.5 mm of offset per mm of height, the camera looking down 34 deg). (3) A yaw error shows only through
its shift of the handle (2.6 mm per degree): about 9 deg or more reads over the limit, while the policy is already unreliable at 6 deg. (4) Under the training's own, wider look noise (the
simulator's feed) a limit of 20 mm on the running median would end about a third of the camera-feed episodes: both checks are tuned on the real camera, and `test_finish_parity.py` runs
the simulated feeds with them off, except for one rollout that counts it.
