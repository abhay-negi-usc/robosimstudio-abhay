"""Scratch: what a replicated printer-door scene holds, and how its targets are laid out."""

import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import warp as wp

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import cell  # noqa
import printer_door

import robosimstudio as rss
from robosimstudio.robots.registry import get_embodiment

N = int(sys.argv[1]) if len(sys.argv) > 1 else 4
z = dict(np.load(HERE.parent.parent / "live/twins/printer_door/ref/ticks_ep008.npz"))
ur5 = get_embodiment("ur5_cb3_cell")
UR5 = replace(ur5, arms=(replace(ur5.arms[0], home_q=tuple(float(v) for v in z["q"][0])),))
scene = rss.Scene(cell="ur5_table", physics=rss.MUJOCO_500HZ, name="door_fleet")
scene.add(rss.robot(UR5))
scene.add(printer_door.printer())
t0 = time.time()
sim = scene.build(num_worlds=N, control_mode="joint_position")
print("built", N, "worlds in", round(time.time() - t0, 1), "s")
m = sim.model
ctl = sim.pipeline.control
st = sim.state
print(
    "coords",
    m.joint_coord_count,
    "dofs",
    m.joint_dof_count,
    "bodies",
    m.body_count,
    "target_q",
    ctl.joint_target_q.shape,
)
w = sim.scene.worlds
print(
    "per world: coords",
    w.coords_per_world,
    "dofs",
    w.dofs_per_world,
    "bodies",
    w.bodies_per_world,
    "shapes",
    w.shapes_per_world,
)
jl = list(m.joint_label)[: w.joints_per_world]
qs = m.joint_q_start.numpy()[: w.joints_per_world + 1]
ds = m.joint_qd_start.numpy()[: w.joints_per_world + 1]
for j, l in enumerate(jl):
    print(j, str(l).rsplit("/", 1)[-1], "q", qs[j], "dof", ds[j], "type", int(m.joint_type.numpy()[j]))
before = ctl.joint_target_q.numpy().copy()
a = np.r_[z["q"][0] + 0.01, 0.7].astype(np.float32)
sim.apply_action(a, "joint_position")
after = ctl.joint_target_q.numpy()
ch = np.flatnonzero(np.abs(after - before) > 1e-7)
print("apply_action changed", ch, after[ch])
solver = sim.scene.program.mujoco_solver
d = solver.mjw_data
print("contact capacity", d.contact.geom.shape, "nworld", d.nworld, "has worldid", hasattr(d.contact, "worldid"))
print("geom_to_shape", solver.mjc_geom_to_newton_shape.numpy().shape)
t0 = time.time()
for _ in range(100):
    sim.step_teleop()
wp.synchronize()
dt = (time.time() - t0) / 100
print(f"step_teleop: {dt * 1e3:.1f} ms per control step for {N} worlds -> {N * 0.02 / dt:.1f} world-seconds per second")
print("nacon", int(d.nacon.numpy()[0]))
