# A real UR5 cell

A CB3 UR5 with an ATI Axia80-M8, a wrist RealSense D415 and a Robotiq 2F-85,
picking a 60 mm black cube and a USB cord, by the cord or by its plug: its twin here, and for
each object one graph that runs on both.

<!-- examples:start: written by scripts/example_readmes.py from each script's docstring -->

## UR5 cell: pick and place, in the twin

![UR5 cell: pick and place, in the twin](media/00_sim_pick_place.webp)

The real cell's CB3 UR5, Axia80, wrist D415 and 2F-85 pick a 60 mm black cube
and set it down on the place spot, scored as the benchmark scores it.

`pick_cube/` sees through the wrist camera alone (`privileged=False`: no
`sim.*` tool), and every pose it asks for reaches the arm as one `moveJ` at
the speed the real arm is driven at (`twin.MoveJFacade`). So a pass here has
been tried on the commands `run_real.py` sends the hardware. The
cell's numbers -- the hand-eye calibration, the camera's intrinsics, the gripper
mount, the table under the base -- are in `cell.py` with where each was
measured. Needs the `[gap]` extra.

```bash
uv run --extra gap examples/10_ur5_cell/00_sim_pick_place.py
```

Source: [`00_sim_pick_place.py`](00_sim_pick_place.py)

## UR5 cell: a USB cord, in the twin

![UR5 cell: a USB cord, in the twin](media/01_sim_usb_pick_place.webp)

The same cell moves McMaster-Carr's 4974T135 USB cord so its plug lands on the
place spot: picked by the cord 45 mm behind the plug (the default), or by the
plug's housing (`--grasp plug`).

`pick_usb/` finds the plug in one wrist RGB-D frame: the black cord cast
onto the table and opened wider than its 5.5 mm leaves the two moulded
housings, and depth says the plug's is the lower (8 mm against the socket's 10).
The cable grasp follows the cord out of the plug's back and closes across it;
the plug grasp closes across the housing's 16 mm. Every size is off McMaster's
STEP model (`usb_cord.py`), and the housings are built the way the grasp's
pull runs: moulded into the SuperDex cord when the cord is taken (the twin's
jaws hold it with the rod's own node pin, `usb_cord.CordJaws`), and rigid
MuJoCo bodies the jaws pinch as they do the cube when the plug is. It runs through the same
`twin.MoveJFacade` as the cube, so `run_real.py --object usb` sends the
hardware these commands. Needs the `[gap]` extra, and needs `[superdex]` for
the cord.

```bash
uv run --extra gap --extra superdex examples/10_ur5_cell/01_sim_usb_pick_place.py
```

Source: [`01_sim_usb_pick_place.py`](01_sim_usb_pick_place.py)

<!-- examples:end -->

## What is here

| File | What |
| --- | --- |
| `cell.py` | The cell, measured: the table, the robot (`ur5_cb3_cell`), the wrist camera rig (`ur5_wrist@v1`), the cube and the task. Every number says where it was measured. |
| `assets/` | The UR5's MJCF: the CB3's DH chain (its flange is UR's `tool0` to 0.0 mm), the published link masses, the tool stack as primitives. UR5 meshes from ros-industrial, BSD. |
| `pick_cube/` | The graph: look, find the cube in one wrist RGB-D frame, pick across two faces, check the jaws stopped on it, set it down. No `sim.*` tool. |
| `usb_cord.py` | McMaster-Carr 4974T135 off its STEP model: the cord as a SuperDex rod, the housings built for the grasp, the twin's jaws on the cord (`CordJaws`), and the task. |
| `pick_usb/` | The default graph: look, find the plug's housing in one wrist RGB-D frame, follow the cord out of it, take the cord 45 mm along, check, drag the plug onto the spot. No `sim.*` tool. |
| `pick_usb_plug/` | The same by the plug's housing, across its width (its scripts are `pick_usb/`'s). |
| `twin.py` | `MoveJFacade`: every pose the graph asks for reaches the arm as one `moveJ`, at a capped joint speed, inside the real joint box. `CellGraph` runs a graph through it. |
| `real.py` | `RealFacade`: the same, onto the hardware, through ur5-VLA's drivers. |
| `run_real.py` | Either graph on the real arm (`--object cube` or `usb`); a dry run unless `--execute`. Not a numbered example: it needs the cell, so no take can film it. |

## Frames

The work-surface origin is the table under the middle of ur5-VLA's cube search
patch: `(0.525, -0.20, -0.0173)` m in the UR `base` frame, with the same axes.
A pendant reading `(x, y, z)` is `(x - 0.525, y + 0.20, z + 0.0173)` here
(`cell.base_to_work`). The twin's world is the work frame raised by the table's
0.75 m.

## What the measurements are

| Fact | Value | From |
| --- | --- | --- |
| Arm kinematics | CB3 UR5 DH | checked against ur5-VLA's `fk` over random postures: 0.0 mm |
| Gripper mount | 81.55 mm along the flange, half a turn | ur5-workspace's tool CAD; pinch point 237.4 mm vs 233.9 mm measured |
| Wrist camera | hand-eye `T_flange_cam` | ur5-VLA `configs/calibration/wrist_handeye.yaml`, 52 views, 1.5 mm rms |
| D415 intrinsics | fx 607.30, fy 607.15, cx 324.58, cy 233.71 | read off the device (serial 234422064578) |
| Table height | -0.0173 m in `base` | `locate.py` on 40 recorded wrist frames: 3.3 mm under ur5-VLA's -0.014 |
| Joint box | `engineered.yaml` `safety.joint_*_deg` | where ur5-VLA's cube skill was proven, cables included |
| Held cube | gripper 0.337 closed (0.66 open) | 60 recorded scripted picks |
| Contact stop | 25 N on the Axia80 | a scripted pick peaks at 11 to 13 N; an empty hand stays under 2.5 N |

## The USB cord

McMaster-Carr 4974T135, a USB-A plug to USB-A socket extension, measured off
McMaster's STEP model (`~/Downloads/4974T135_USB Cord.STEP`, each solid's
bounding box):

| Part | Size [mm] | In the twin |
| --- | --- | --- |
| Cord | 5.5 across, 858.6 between the housings | SuperDex rod, 116 elements |
| Plug housing | 36.0 x 16.0 x 8.0 | rigid body, 8 g (estimated) |
| Plug metal (USB-A) | 14.0 x 12.0 x 4.5 | left out |
| Socket housing | 36.8 x 17.3 x 10.0 | rigid body, 10 g (estimated) |
| Socket metal | 14.7 x 14.7 x 7.0 | left out |

### Two grasps

| `--grasp` | Graph | Takes | The plug lands |
| --- | --- | --- | --- |
| `cable` (default) | `pick_usb/` | the cord, 45 mm behind the plug's housing, jaws across it | where it trails: 2 to 29 mm from the spot |
| `plug` | `pick_usb_plug/` | the plug's housing, jaws across its 16 mm | on the spot, within 1.0 mm |

Each pulls the other way, so the twin builds the housings the way the pull
runs (`usb_cord.lay`):

- **By the cord**, the hand pulls the cord and the cord pulls the plug: the
  housings are rigid-core SuperDex bodies with the cord's last 18 mm moulded
  into each (`RodSpec.joins`), so the pull runs both ways in one engine. The
  twin's MuJoCo jaws close straight through a SuperDex cord, so on the cord
  they hold it with the rod's own node pin, carried on the hand, and are held
  at the cord's 5.5 mm (`usb_cord.CordJaws`): where the real jaws stall.
- **By the plug**, the hand pulls the plug and the plug pulls the cord: the
  housings are rigid MuJoCo boxes the jaws pinch as they do the cube (a
  SuperDex housing could not be pinched: its push reaches the position-driven
  jaws a control step late through a capped wrench, and they closed straight
  through it, 0.00 open), and the cord's end nodes ride them (`Moulding`).

Both find the plug the same way (`pick_usb/scripts/locate_plug.py`): a 1 mm
top-down mask of the cord, opened with an 11 mm disk, which removes the 5.5 mm
cord and keeps the housings, and each housing's top from depth. The plug's is
the lower: 8.0 mm against the socket's 10.0 in the twin. With both in view it
refuses a frame whose two tops differ by under 1 mm; with one, one over 9 mm.
The cable grasp then follows the cord out of the plug's back in 5 mm steps
and takes it 45 mm along (`plan_cable.py`), and the place step sets the hand
down by the plug's offset from the grasp, so the plug, dragged rather than
swung (the lift is 50 mm), lands near the spot.

In the twin, from five starts -- `(-0.03, -0.07)` heading 0, `(0.05, -0.10)` at
60 (both housings in view), `(-0.06, 0.00)` at -45, `(0.00, -0.12)` at 150 and
`(0.00, -0.06)` at 90:

| Start | By the cord | By the plug |
| --- | --- | --- |
| heading 0 | lands 2.3 mm off | 0.2 mm |
| at 60 | 25 mm | 0.4 mm |
| at -45 | 25 mm | 1.0 mm |
| at 150 | 29 mm | 0.4 mm |
| at 90 | 27 mm | refused: `wrist_3 to 74.5 deg, outside [-81, 63]` |

The plug grasp closes across the housing, so only two headings exist, half a
turn apart, and wrist 3 lands near the plug's heading minus 15 degrees (mod
180): the cables' box (-81 to 63) leaves out a plug lying within about 18
degrees of the base's y axis. The cable grasp may close up to 25 degrees off
square across the 5.5 mm cord, which covers that band (at 90 it turned the
wrist 65 degrees).

### On the real cell

Read-only dry runs from `cube_look`, the cord in an S on the MDF. Depth there is
too coarse to draw the plug by -- the table reads with 1.35 mm of noise and the
cord smears into a 10 to 15 mm hump -- so the footprint is the dark pixels
(black on light MDF), plus anything over 6.5 mm, cast onto the table, and depth
gives only the heights. On five live frames the one housing in the patch read
at (35.2 +/- 0.2, 39.0 +/- 0.2) mm, axis -151 +/- 1 degrees, 41 to 42 mm long,
top 7.7 to 8.5 mm by the median (the CAD's 8.0), taken for the plug -- and it
was the plug, the operator confirmed. The cord was followed 102 mm out of its
back on every frame, along the cord in the picture, and the cable grasp's point
45 mm down it held to 0.4 mm across frames. The plug grasp's dry run planned a
29 degree wrist turn and ended at the grip check, as a dry run does.

Both grasps put the tool centre 17 mm over the table (`above_table` in each
`workflow.json`, or `run_real.py --above-table MM`). The twin's pads just reach
the table there (-0.06 mm on the housing, -0.1 on the cord).

**The real cable grasp, recorded (2026-11-19).** At 17 mm the jaws came down
centred on the cord (the wrist frame before the close shows it running between
the open fingers) and closed to 0.90 -- where they stop on air -- with no
contact flag; the Axia80 stayed under 0.5 N until the jaws were 0.80 closed
and rose to 4 to 5.7 N by 0.90, and the frame after shows the cord under the
shut fingers: the fingertips came down on top of the cord and pressed it into
the table. At 19 mm the force stayed flat and the cord did not move at all: the
jaws closed over it. The real fingertips stop higher than the twin's, so the
cable grasp wants the hand lower than 17: try `--above-table 15`, recording
(`--record`). A grasp that takes the cord stops short of 0.90 with "contact
while closing"; the force should stay low until the pads meet the cord. Too low,
the fingertips stall on the table, which the Robotiq also reports as contact,
so check the frame after the close. The plug grasp has not yet been tried on the
real cell.

**The robot's safety plane is in the way.** At 15 mm the UR protective-stopped
the descent 0.9 mm short of its target, with no contact (1.2 N): the
controller keeps the tool centre (233.9 mm out, ur5-VLA's
`safety.tcp_offset_m`) above base z = 0, which is 17.3 mm over the table, and
the target was at +0.1 mm. So the cord sits between the plane (no lower than
about 15 mm) and where the fingertips stop on it (17 mm). `real.Hardware` now
refuses a target under a 1 mm floor above that plane before moving
(`--tcp-floor-mm`), so a run is refused with a message instead of stopped. To
reach the cord, the plane on the pendant has to come down a few millimetres,
with `--tcp-floor-mm` lowered to match.

## Perception on real frames

`pick_cube/scripts/locate.py`, unchanged, on the first wrist frame of 79
scripted-collection episodes (`/data/ur5VLA-data/20261113-{125019,142018}_collect_loop_s10{1,2}`),
posed by the logged joints and the hand-eye solve, against where the previous
episode set the cube down: all 79 found, from depth; position error median
3.7 and 4.1 mm, worst 10.4 mm; yaw within 15 degrees, which the jaws square up
on closing.

## Running it

The twin, from the repository root:

```bash
uv run --extra gap examples/10_ur5_cell/00_sim_pick_place.py --at -0.04 -0.06 --yaw 30
uv run --extra gap --extra superdex examples/10_ur5_cell/01_sim_usb_pick_place.py --at 0.05 -0.10 --heading 60
uv run --extra gap --extra superdex examples/10_ur5_cell/01_sim_usb_pick_place.py --grasp plug
```

The real arm needs ur5-VLA's checkout (beside this repository by default,
`--ur5vla` otherwise) and its device libraries:

```bash
uv run --extra gap --with ur_rtde==1.6.5 --with pyrealsense2==2.59.1.11053 \
  --with minimalmodbus --with pyserial --with pyyaml \
  examples/10_ur5_cell/run_real.py                    # dry run: to cube_look, then only printed
# ... --execute                                           # asks before every moveJ
# ... --execute --yes                                     # asks once
# ... --no-look                                           # a dry run that moves nothing at all
# ... --record                                            # also save what the run saw and did
# ... --above-table 15                                    # the grasp's tool-centre height over the table [mm]
# ... --execute --auto                                    # asks nothing, unless the arm starts >30 deg from cube_look
```

`--record` writes `outputs/ur5_cell/<time>/record/` beside the graph's trace
(`real.Recorder`): every wrist frame the graph looked at, one just before and
after every gripper motion (the D415 sees the fingers over what they close on),
each `moveJ` with the joints and the Axia80 wrench sampled through it, and the
Robotiq's readings through each grip, all in order in `events.jsonl`.

Each `move? [Y/n]` takes Enter (or `y`) to move; anything else refuses it.

For the cord, add `--extra superdex` and `--object usb`; it takes the cord, or the plug's
housing with `--grasp plug`.

Before the real run:

1. Arm powered, brakes released, no External Control program running.
2. The 2F-85 on its USB/RS-485 adapter with 24 V, not wired through the tool
   connector; Axia80Monitor closed.
3. The cube, or the cord's plug, inside the search patch and nothing else near
   it. For the cord: the plug lying flat, not on its side (seen edge-on it
   stands 12 mm, and on its side plug and socket stand alike, so it is
   refused), and the socket either outside the patch or lying flat. By the
   plug, not along the base's y axis.
4. The run first takes the arm to ur5-VLA's `cube_look` pose, asked, unless it
   is there already -- on a dry run too, because the camera sees from wherever
   the arm is (`--no-look` skips it; then a frame from elsewhere is refused,
   since its most common height is not the table).
5. Run the dry run first, and read every `[dry run] would moveJ` line. In a dry
   run the twin's hand closes on air, so it ends at the grip check: expected.
6. Keep the pendant's stop in reach.

What stops a real motion: ur5-VLA's `SafetyLayer` before it (the joint box, the
workspace box swept along the `moveJ`, the robot's state); during it, a
protective or emergency stop, or more than 25 N on the Axia80, which issues a
`stopJ` and fails the node; and a refused confirmation.
