# Opening the printer's door: a force-aware policy, trained in the twin

The scene is the live twin `examples/live/twins/printer_door` (its `REPORT.md` says what it matches
and where it departs): the cell's UR5 CB3 as it ships, the X1E with its hinged, magnet-held door
(`../printer_door.py`, hinge friction fitted to the demo's Axia80), built 1024 times into one model
and stepped together on the GPU.

**The printer is the user's SolidWorks model** (`../printer_door.py`: the case's collision boxes, and the door of their updated
CAD, 2026-12-22: the 3.2 mm glass set into the frame, the hinge pin 5 mm behind the frame's face, the 32 mm handle 0.300 m from the hinge,
34.5 mm tall). The checkpoints v1 to v9 and the `fn_` runs were trained on the earlier hand-measured printer (a 28 mm handle, 8 mm glass,
the hinge on the glass's back edge, the handle 0.305 m from the hinge); they run on this one zero-shot, and `demos_1217/` is placed at `demo_from_episode.KEPT_POSE`. The door's friction, damping, magnet force and mass are the fitted ones.

| file | what |
| --- | --- |
| `door_env.py` | `DoorFleet`: the worlds, the batched Axia80, the residual action, the observation, both rewards |
| `door_env_free.py` | `FreeDoorFleet` (v3): the policy drives the hand by velocity, no demo clock; starts part-way along the clean demo; the demonstrator |
| `clean_demo.py` | episode 8 with the operator's wander (4 to 13 s) replaced by one minimum-jerk move: `demo_clean.npz`, and its states in the twin, `demo_clean_states.npz` |
| `bc_door.py` | the free policy's warm start: behaviour cloning of the clean demo's tracker, with DART noise |
| `train_door.py` | PPO (asymmetric actor-critic, GAE, adaptive step); writes `runs/<name>/` |
| `eval_door.py` | a checkpoint run deterministically, scored against the true limits; writes the episode the twin's `policy_replay` routine plays |
| `check_replay.py` | the fleet replaying the demo against the live page's single-world replay |
| `probe_fleet.py` | how a replicated build is laid out, and how fast it steps |

```
# v2: a residual on the demo's path
uv run python examples/10_ur5_cell/door_rl/train_door.py --worlds 1024 --minibatches 8 --reward staged --name my_run
# v3: the policy drives the hand, warm-started from the clean demo
uv run python examples/10_ur5_cell/door_rl/clean_demo.py
uv run python examples/10_ur5_cell/door_rl/bc_door.py --name bc_v3
uv run python examples/10_ur5_cell/door_rl/train_door.py --env free --worlds 1024 --minibatches 8 \
    --init-actor examples/10_ur5_cell/door_rl/runs/bc_v3/bc.pt --init-std 0.3 --critic-warmup 10 --name my_free_run
# v4: carry a v3 policy on with more randomness (dynamics, sensor offset, speed gain, noise)
uv run python examples/10_ur5_cell/door_rl/train_door.py --env free --rand --worlds 1024 --minibatches 8 \
    --init-from examples/10_ur5_cell/door_rl/runs/ppo_door_v3_gripper/latest.pt --place-scale -1 \
    --critic-warmup 10 --set-std 0.15 --name my_rand_run
# either: score a checkpoint, then press policy_replay on the twin's page to watch its best episode
uv run python examples/10_ur5_cell/door_rl/eval_door.py examples/10_ur5_cell/door_rl/runs/my_run/latest.pt
```

## The policy

A residual on the real demo (episode 8 of `20261106-031031_demo`). At 10 Hz it moves an offset of
the TCP from where the demo's joints put it -- up to 50 mm in x, y, z of the UR `base` and 15 degrees
about its z -- and sets the pace the demo's path is played at, 0.5 to 1.5 times. The offset becomes
joint targets through the UR5's DH chain (two damped least-squares steps about the demo's joints);
the servos track them at 50 Hz.

It sees only what the real cell can give it: the joints and their distance from the demo's, the TCP
relative to the handle's (fixed) place, its own offset, the Axia80's wrench (with the real sensor's
noise), the largest load of the last 0.1 s and of the episode, the demo's clock and gripper, and its
last action. The critic also sees the door's angle and rate, the reward so far and whether the
handle has been touched.

## The free policy (v3)

`--env free`: no demo to follow. At 10 Hz the policy sets the TCP's velocity (up to 0.25 m/s and
60 deg/s, in `base`) and the gripper's command; a target pose integrates them, held within 3 cm and
10 degrees of the measured TCP (a blocked hand stops pushing, as a bounded `servoL` lead would), and
three damped least-squares steps turn it into joint targets. It sees the joints, the TCP's pose, the
handle's place as the wrist camera would find the cyan handle (5 mm of noise), the target's lead, the
Axia80, the loads, the gripper and its last action -- no time. Most episodes start at the clean demo's
first pose with each joint shaken by 0.03 rad; 30 percent start part-way along the clean demo, the
twin's whole state at that moment (the door at its angle then), and are paid only for what they add.

The warm start: the clean demo tracked through that same action (it opens the door to 84.5 degrees,
87 N and 16.5 N m), recorded with noise on the executed actions, an actor fitted to it (held-out mean
squared error 0.014). Alone, the clone reaches the handle but does not open the door (no clock: the
demo visits the handle twice, once passing behind it and once hooking the edge); PPO takes it from
there, its critic trained alone for the first 10 updates.

### The printer moved (v3, placed)

`runs/ppo_door_v3_place`: the same, with the printer stood somewhere new each episode -- up to 4 cm in x
and y of `base` and 6 degrees about its own origin, uniform, from its measured place. The case is a
MuJoCo mocap body: each world's is posed from its fixed joint (`DoorFleet.place_printer`), no rebuild.
The policy also sees the printer's turn as the wrist camera would estimate it from the door's face (1.5
degrees of noise); the critic sees the true placement. A part-way start moves the arm with the printer.
It starts from v3's best checkpoint, its networks widened for the new inputs (`--init-from`, new
weights zero), and a curriculum moves the printer further each time the true success rate of the last
256 episodes reaches 80 percent: a quarter of the range, a half, three quarters, all of it.

```
uv run python examples/10_ur5_cell/door_rl/train_door.py --env free --worlds 1024 --minibatches 8 \
    --init-from examples/10_ur5_cell/door_rl/runs/ppo_door_v3_free/best.pt --lr 1e-4 --critic-warmup 5 \
    --place-scale 0.25 --name my_placed_run
uv run python examples/10_ur5_cell/door_rl/eval_door.py examples/10_ur5_cell/door_rl/runs/my_placed_run/best.pt --place-scale 1
```

`eval_door.py --place-scale` sets how far the printer is moved while scoring (1, all of the range, by
default); the episode it writes carries the placement, and the twin's `policy_replay` stands its
printer there before it plays.

| v3 at the measured place, best.pt (update 1610), 64 episodes, by the first rules | true success 100 %, median peak 6.3 N and 1.26 N m, door at 90 degrees in 10.4 s |
| --- | --- |
| the same checkpoint, the printer moved by up to 4 cm, 6 degrees, 128 episodes (update 1740) | true success 8 %: it had learned the one place |
| update 1740 at the measured place, by the rules below (gripper only, 500 Hz) | true success 0 %: every episode pressed the forearm on the glass, median 865 N; the wrist itself peaked at 22.6 N and 4.2 N m |

### Only the gripper touches the printer

v3's first run "opened the door at 3 N" by prying it 20 degrees with the fingertips and sweeping the
rest with the forearm, at 100 to 860 N, which the wrist sensor never feels. Since then:

* **Any part of the robot short of the Axia80** (arm, wrist, camera) pressing on the printer -- case
  or door -- with more than `ARM_LIMIT` (10 N, summed over its contacts) fails the episode; less still
  counts, in newtons, against the force score. True success also needs it.
* **The Axia80 and those contacts are read after every substep (500 Hz)**, by a `post_solve` stage the
  fleet adds to the pipeline (captured in its CUDA graph), not once a control step: the tug that frees
  the magnet lasts a few milliseconds, and the 50 Hz read put it at 3.9 N where it was over 20.
* The clean demo's path meets the printer with the gripper only (0 N on the arm in 64 episodes).
* The twin's `axia_twin.AxiaTwin` reports the same press, `arm_press`, at its own (control) rate.

`runs/ppo_door_v3_gripper` retrains from v3's best checkpoint under these rules, the printer at its
measured place until the true success rate reaches 80 percent, then moved further each time, as above.

### The robot collides with itself

The cell's UR5 spec (`cell.py`) imports with `enable_self_collisions=False`, which filters **every** pair
of the robot's own shapes. v3's policies used that: replayed against a model with the pairs live, their
episodes fold the hand 70 mm into the forearm (wrist 3 against the forearm, from about 7 s; wrist 2
against it 17 mm, from about 2.5 s), while the home pose and the whole clean demo touch nothing.

* **The fleet and the twin's page build the UR5 with `enable_self_collisions=True`** (`DoorFleet(...,
  self_collide=True)`, the default now). MuJoCo still filters links that share a joint, and the gripper's
  own parts stay filtered against each other except its pads, which now meet when it closes on nothing (it
  stops at 0.783 of the driver's 0.8 rad, as the real 2F-85's pads touch). A pose through the robot's own
  links can no longer be reached: the servo presses link on link instead.
* **Pressing on itself past `SELF_LIMIT` (10 N) fails the episode**, read at 500 Hz by the same probe as the
  arm's press on the printer; less counts against the force score. The gripper's own parts meeting is not
  counted; the hand on the arm is. True success needs it.
* The clean demo: 0 N on itself, the door to 84.8 degrees (84.5 before). v3's best: every episode fails at
  2.6 s, pressing 1600 N (median) wrist on forearm.
* The cell's other scenes (the cube, the USB cord) keep the spec as it was.

`runs/ppo_door_v4_rand` (the randomness, without self-collision) was stopped at update 3391 for this;
`runs/ppo_door_v4_self` carries its last checkpoint on with both.

### Seeing the door, knowing the printer, and more than one way to open it (v5)

`--aware` (with `--rand`; `--scatter-share` for the starts below) keeps one policy and gives it what it needs to
choose between ways of opening the door:

* **The door seen as it moves.** Before, the handle was told once, as the camera saw it at the start with
  the door shut, and never again: once the door moved the policy knew where it was only by feel. Now the
  D415 looks for the cyan handle every step, from its hand-eye pose on the flange: found when in front of
  it, inside its 56 x 43 degree image and 0.2 to 1.2 m away, and then for 90 percent of looks, with the
  run's handle noise, and arriving 100 ms late. The policy is told where it was last found, the door's
  angle that puts it there (about the hinge of the printer it knows), and how old that look is. Along the
  clean demo the camera has the handle in 47 percent of steps (91 percent at the start, none while the
  hand is at it), and the angle it gives is within 0.8 degrees (median) of the door's.
* **The printer known.** From the printer it knows (the handle seen at the start and the turn seen), the
  vector and signed distance from five points on the arm -- the TCP, the flange, the wrist, the middle of
  the forearm and the elbow -- to the nearest of the case and the AMS, within 25 cm, and from the TCP to
  the door's panel at the angle seen. All of it is what the real cell can compute from the camera, the
  printer's measured shape and the UR5's joints.
* **A touch and an approach that favour no way.** The touch is the gripper on any part of the door
  (glass, edge or handle); the approach is to the door's free edge, its whole height, at its angle now.
  The points are as they were.
* **The case counts.** The gripper's press on the printer's case (anything but the door: the frame's posts
  above all) is a load in the force score as the wrist's is, and past `CASE_LIMIT` (100 N) fails the
  episode. The clean demo's hook presses the handle-side post at about 70 N, so a 10 N limit would fail
  the very way the policy knows; at 100 N the post costs points, and missing it pays.
* **Starts that call for other ways** (`make_starts.py`, `starts_scatter.npz`): 3000 states with the door
  at 10 to 58 degrees and the hand outside its free edge, behind the glass (the whole hand clear of it, 4
  to 9 cm behind the demo's own drag grip) or beside the edge, the gripper shut in 42 percent; each held
  0.5 s in the twin and kept only if nothing presses on the robot or the case, the wrist reads under 15 N,
  and the door stays put. With `--scatter-share 0.3 --demo-start-share 0.2`, half the episodes start afresh
  (their gripper shut or open at random), a fifth part-way along the clean demo, and the rest scattered.
* **A grip that cannot be counted on.** Each episode's gripper has its own strength (0.3 to 1 times its
  servo's gains), and in 30 percent of episodes it gives way once, 1 to 30 s in, opening for 0.5 to 3 s
  whatever is asked: the policy sees its opening differ from its command and has to carry on with an open
  hand. The critic is told both; the policy is not.

The policy is told 69 numbers (40 before) and the critic 82; `--init-from` starts the new ones at zero
weight. `DoorFleet.recover` clears MuJoCo's own state for a world that blew up (a NaN otherwise stays in
it, and in the generator's case spread to every world through the shared contact buffers).

`runs/ppo_door_v5_aware` carries `runs/ppo_door_v4_self`'s update-709 checkpoint on with all of it.

**Friction that varies** (`--contact-rand`): each episode draws its own sliding friction on the gripper (0.4 to
1.2 times its own: the pads 0.6 to 0.7, its links 1.0), the handle and the glass (0.3 to 1.0 times their 1.0),
through `DoorFleet.set_contact_friction` -- the model's per-shape friction, which the solver publishes to each
world's MuJoCo geoms (0.2 ms a reset). MuJoCo takes the larger of a contact's two, so the pad on the handle
grips as the grippier of the two. Neither the policy nor the critic is told, so the run was resumed with it
in place from its update-1000 snapshot (`best_before_friction.pt` keeps the best before it). The clean
demo's hook does not depend on it: 84.8 degrees at every friction drawn.

**The handle turns on a bearing** (`printer_door.HANDLE_*`): the cyan cylinder is a body of its own on a
free revolute joint about its axis (damping 1e-4 N m s/rad, an added inertia of 2e-5 kg m^2 so it steps at
2 ms; its foot stays the door's). One finger pushing across it spins it rather than dragging the door;
squeezed between two, the pushes would turn it opposite ways, cancel, and friction holds -- the real one's
behaviour, from the joint alone. It adds one coordinate to each world (the last); states stored before it
(the clean demo's, `starts_scatter.npz`) gain it at 0 when loaded. Along the clean demo the handle turns up
to 112 degrees (median) and the door still reaches 84.8. v5's update-850 policy, which had leant on the
handle's grip, kept reaching 90 degrees (94 percent) but stayed in the limits in 36 percent of episodes
against 92 (its torque went over 5 N m); the run was resumed in place with the bearing from update 1020
(`best_before_bearing.pt` keeps the best before it).

**The arm as the real one answers a command** (`--actuation`, `door_env_free.SERVO_SMOOTH`, `ACT_DELAY`, `OU_*`,
`PUSH_*`). Measured on episodes 8 and 9 (125 Hz, ur5-VLA's servo settings): the real UR5's response to its
command is fitted best by a 56 ms delay and 50 ms of first-order smoothing -- 0.23 to 0.25 mm median, against
0.7 to 0.8 mm for the best pure delay (104 to 112 ms) -- its joints within 0.03 to 0.06 degrees, the leftover
decorrelating in 64 ms. The twin's position servo (position-only: the asset has no velocity actuators) trails
by its kd / ke, 0.2 s (measured 180 ms), and that lag had been filtering the policy's commands. So the twin is
made to answer as the real arm does:

* the servo's own lag is led away (its target + 0.2 s times the commanded velocity: measured 0 ms left);
* the command is smoothed and delayed as the real one is, per episode: 30 to 80 ms of smoothing, 40 to 80 ms
  of delay (fitted back off the twin at 60 + 50: 80 ms + 20 ms, about 100 ms in all, 0.58 mm median, against
  the real arm's 106);
* every joint's target wanders by a correlated execution error (about 0.001 rad times 0.5 to 2 per episode,
  forgetting itself over 80 ms);
* and the hand is pushed now and then (1 percent of policy steps start one: 5 to 20 N, 0.1 to 0.3 s), on the
  arm's side of the Axia80.

Nothing is added to the controller: the real cell sends the policy's targets as they are, through the same
servo settings the response was measured with (changed settings mean measuring it again). v5's update-1120
policy, trained behind the sluggish servo, under the model: 17 to 34 percent reach 90 degrees and 44 to 55
percent fail on self-contact -- its own targets pass through the wrist folded into the forearm, which the old
lag never let the joints reach. So it is not one to run on the real arm. The model is ramped in over 1500
updates (`--act-ramp`: the servo's target is a mix of the policy's own and the modelled one, `act_blend` in
`progress.csv`), with the exploration raised to 0.18 and floored at 0.08 (`--set-std` on a resume,
`--std-floor`); `runs/switch_actuation.sh` resumes v5 so once it has recovered from the bearing.

### More randomness (v4)

`--rand` gives each episode its own world, drawn when it starts (`door_env_free.RAND_*`):

| What | Drawn from | Why |
|---|---|---|
| Hinge friction | 0.6 to 1.6 x the fitted 0.32 N m | the fit is to one drag on one day |
| Hinge damping | 0.5 to 2 x 0.3 N m s/rad | |
| Magnet pull | 4.5 to 10 N at the free edge | the real door came free at 4.7 to 9 N |
| Axia80 offset, held for the episode | 1.5 N, 0.08 N m per axis (normal) | a stale tare |
| Gain on the commanded hand speed | 0.85 to 1.15 | a servo that tracks differently |
| Handle seen, printer's turn seen | 8 mm, 2.5 degrees of noise (was 5 mm, 1.5) | the wrist camera's detection |
| Start's joints | 0.05 rad of noise (was 0.03) | |

The hinge's friction and damping are each world's own rows of the model's per-dof arrays, which the
MuJoCo solver publishes per world (`DoorFleet.set_dynamics`); the magnet's pull is a per-world array its
kernel reads (`MagnetPrinter.pull`), both inside the captured graph. The critic sees the drawn dynamics
(four more inputs, which `--init-from` starts at zero weight); the policy does not, so it has to feel
them through the Axia80. `--place-scale -1` carries on the placement curriculum from where the
checkpoint's run had got to. From v4 on, `best.pt` is the furthest placement stage first, then its true
success rate: a later stage is harder, and its rate is not comparable with an earlier one's.

`runs/ppo_door_v4_rand` carried `runs/ppo_door_v3_gripper`'s last checkpoint on (`runs/chain_v4.sh` started
it when v3 finished) until the self-collision fix above; `runs/ppo_door_v4_self` goes on from it. `eval_door.py` scores a v4 checkpoint with the
randomness on (its outputs tagged `.rand`); `--rand 0` scores it without.

## The rewards

`--reward staged` (the default), the points schema:

| stage | points | paid |
| --- | --- | --- |
| the hand from its start (12 s into the demo, 53 cm away) to 3 cm from the handle | 10 | as the best distance so far improves |
| touching the handle (its cylinder or foot) | 10 | once |
| the door 0 to 90 degrees | 200 | as its best angle so far improves |
| the door at 90 degrees | 200 | once; the episode ends there |

Every stage is best-so-far, so nothing is paid twice: closing the door and opening it again earns
nothing until it passes its old best, and nothing past 90 degrees is paid. Each gain is multiplied
by the **force factor** of the load it was made under, `F` = the largest force axis or 20 x the
largest torque axis (so 5 N m counts as 100 N): `10 / (10 + F)` up to 100 N, falling as `1 / F^2`
past it. The 200 for finishing takes the episode's peak load. An episode ends at 5 times the
limits (500 N, 25 N m), as a protective stop would. PPO sees the points over 100.

`--reward strict`, the first rule: success at 90 degrees paid `10 * (1 + (1 - u))` (`u` the peak load
over the limit), any force axis past 100 N or torque axis past 5 N m fails the episode and zeroes its
return, and the door's opening is paid on the way (5 for 90 degrees). A curriculum starts the limits
at 10 times and tightens them as the policy succeeds (`--limit-scale`, `--tighten-at`).

**True success**, in both: the door at 90 degrees with no force axis ever past 100 N and no torque
axis past 5 N m.

## What it costs

On the RTX 3060: 1024 worlds step at about 870 simulated seconds per second moving freely, and an
update of PPO (32 policy steps of every world, 32768 samples) takes about 7 s with the hand on the
door. The GPU is the limit (one process, one core of the CPU busy; a second process on the same GPU
slows both about three times). 256 worlds ran at 2.6 s per update of 8192 samples.
