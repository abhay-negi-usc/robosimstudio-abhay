# SPDX-License-Identifier: Apache-2.0
"""The Axia80 in the twin: the wrench the world puts on everything mounted past the sensor.

The real ATI Axia80-M8 sits between the UR5's flange and the tool stack (its
mounting flanges, the D415 and its bracket, the Robotiq 2F-85). What it reads is
whatever loads that stack: the stack's own weight and inertia, and every contact
on it. ur5-VLA tares it once at a fixed pose, so its log carries the gripper's
weight turning through its axes as the wrist turns.

This reads the part a policy needs and the twin can be trusted with -- the
**contact wrench**: the sum of the MuJoCo contact forces on the tool-side shapes,
and their moments about the sensor, in the flange's axes. The real log is put
into the same quantity by :func:`compensate`, which fits the stack's weight off
the free motion of a recording and subtracts it. On episode 8 of the door demos
the fit leaves 0.8 to 1.1 N rms (the sensor's noise and the cable's tug).

Conventions, shared by both:

* **Frame:** UR ``tool0`` (the flange; the twin's ``wrist_3_link``): +z out of the
  flange. The Axia80 is mounted with its axes on the flange's to within the 5
  degrees the gravity fit can see, so its own readings are in this frame.
* **Sign:** the force the world puts *on the tool* [N], and its moment [N m]
  about the sensor's tool-side face, 53.4 mm along the flange axis. A pull on a
  door handle reads as a force towards the door.

Contacts are read once per control step, from the solver's last substep, as the
contact probe reads them.
"""

from __future__ import annotations

import numpy as np
import warp as wp

from robosimstudio.core import mjdata

__all__ = ["SENSOR_OFFSET", "AxiaTwin", "compensate"]

SENSOR_OFFSET = 0.0534
"""The Axia80's tool-side face along the flange axis [m]: ``axia80`` in the cell's MJCF is centred at
40.7 mm and 12.7 mm half-thick."""

TOOL_SIDE_GEOMS = ("axia_flangemount", "realsense_flangemount", "robotiq_mount", "d415")
"""``wrist_3_link`` shapes past the sensor, by their MJCF names."""


def _quat_mat(q):
    x, y, z, w = q
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


class AxiaTwin:
    """Read the contact wrench on the tool stack of a built cell.

    Args:
        sim: A built :class:`robosimstudio.Sim` (or ``Env``) with the cell's robot
            in a MuJoCo island (``rss.MUJOCO_500HZ``).
        arm: The arm's name.
    """

    def __init__(self, sim, arm: str = "right") -> None:
        import mujoco_warp as mjw

        self._mjw = mjw
        self.sim = sim
        solver = sim.scene.program.mujoco_solver
        if solver is None:
            raise RuntimeError("the Axia80 twin reads MuJoCo's contacts: build the cell with rss.MUJOCO_500HZ")
        self.solver = solver
        self.model = sim.model
        self._host = mjdata.host_side(solver)
        self.geom_to_shape = solver.mjc_geom_to_newton_shape.numpy()[0]
        labels = list(self.model.shape_label)
        bodies = list(self.model.body_label)
        shape_body = self.model.shape_body.numpy()
        del arm  # one arm: its flange is the body the cell's MJCF names wrist_3_link
        self.flange = next(i for i, b in enumerate(bodies) if str(b).endswith("wrist_3_link"))
        gripper_bodies = self._gripper_bodies(bodies)
        tool = set()
        for s, (label, body) in enumerate(zip(labels, shape_body, strict=True)):
            name = str(label).rsplit("/", 1)[-1]
            if int(body) in gripper_bodies or (
                int(body) == self.flange and any(name.startswith(g) for g in TOOL_SIDE_GEOMS)
            ):
                tool.add(s)
        if not tool:
            raise RuntimeError("the Axia80 twin found no tool-side shape")
        self.tool_shapes = np.array(sorted(tool), dtype=np.int32)
        self._is_tool = np.zeros(len(labels), dtype=bool)
        self._is_tool[self.tool_shapes] = True
        # The robot short of the sensor: every body of its tree, less the tool side.
        parent = self.model.joint_parent.numpy()
        child = self.model.joint_child.numpy()
        up = {int(c): int(p) for p, c in zip(parent, child, strict=True)}
        root = self.flange
        while up.get(root, -1) != -1:
            root = up[root]
        robot, stack = {root}, [root]
        while stack:
            b = stack.pop()
            for p, c in zip(parent, child, strict=True):
                if int(p) == b and int(c) not in robot:
                    robot.add(int(c))
                    stack.append(int(c))
        self._is_robot = np.array([int(b) in robot for b in shape_body])
        # The arm's press on the world is anything of the robot's but the hand itself: the mounts, the D415 and
        # its bracket past the sensor count with the arm (the fleet's rule).
        self._is_grip = np.array([int(b) in gripper_bodies for b in shape_body])
        self._is_arm = self._is_robot & ~self._is_grip
        self._shape_body = shape_body
        n = 0 if self._host else int(solver.mjw_data.contact.geom.shape[0])
        self._ids = wp.array(np.arange(n, dtype=np.int32), dtype=wp.int32, device=self.model.device)
        self._force = wp.zeros(n, dtype=wp.spatial_vector, device=self.model.device)
        self.last = np.zeros(6)
        self.last_world = np.zeros(6)
        """The same wrench in the world's axes."""
        self.flange_pose = (np.zeros(3), np.eye(3))
        self.touching: list[str] = []
        self.arm_press = 0.0
        self.self_press = 0.0
        """The robot pressing on itself at the last read [N]: link on link, or the hand on the arm (the
        gripper's own parts meeting is not counted). Zero unless the robot was built to collide with itself."""
        """This control step's press of the robot short of the sensor (arm, wrist, camera) on anything but
        the robot and the static bench, summed over its contacts [N]: what the Axia80 cannot feel."""

    def _gripper_bodies(self, bodies) -> set[int]:
        """Every body below the flange in the kinematic tree: the gripper's links and fingers."""
        parent = self.model.joint_parent.numpy()
        child = self.model.joint_child.numpy()
        kids: dict[int, list[int]] = {}
        for p, c in zip(parent, child, strict=True):
            kids.setdefault(int(p), []).append(int(c))
        out, stack = set(), list(kids.get(self.flange, []))
        while stack:
            b = stack.pop()
            if b not in out:
                out.add(b)
                stack.extend(kids.get(b, []))
        del bodies
        return out

    def _contacts(self):
        if self._host:
            geoms, forces, _ = mjdata.contacts(self.solver)
            d = self.solver.mj_data
            pos = np.array([d.contact[i].pos for i in range(len(geoms))]) if len(geoms) else np.zeros((0, 3))
            return geoms, forces, pos
        data = self.solver.mjw_data
        n = min(int(data.nacon.numpy()[0]), len(self._ids))
        if n == 0:
            return np.zeros((0, 2), np.int32), np.zeros((0, 3)), np.zeros((0, 3))
        with wp.ScopedDevice(self.model.device):
            self._mjw.contact_force(self.solver.mjw_model, data, self._ids[:n], True, self._force[:n])
        return (
            np.asarray(data.contact.geom.numpy()[:n], np.int32),
            self._force.numpy()[:n, :3].astype(np.float64),
            np.asarray(data.contact.pos.numpy()[:n], np.float64),
        )

    def read(self) -> np.ndarray:
        """This control step's contact wrench on the tool, ``[fx, fy, fz, tx, ty, tz]`` in the flange's axes."""
        geoms, forces, pos = self._contacts()
        body_q = self.sim.state.body_q.numpy()[self.flange]
        R = _quat_mat(body_q[3:7])
        origin = body_q[:3] + R[:, 2] * SENSOR_OFFSET
        f_w, t_w = np.zeros(3), np.zeros(3)
        labels = self.model.shape_label
        touching = set()
        arm = 0.0
        self_press = 0.0
        for (g0, g1), f, p in zip(geoms, forces, pos, strict=True):
            s0, s1 = int(self.geom_to_shape[g0]), int(self.geom_to_shape[g1])
            if (
                s0 >= 0
                and s1 >= 0
                and self._is_robot[s0]
                and self._is_robot[s1]
                and not (self._is_tool[s0] and self._is_tool[s1])
            ):
                self_press += float(np.linalg.norm(f))
            for a, o in ((s0, s1), (s1, s0)):
                if a >= 0 and self._is_arm[a] and o >= 0 and not self._is_robot[o] and int(self._shape_body[o]) >= 0:
                    arm += float(np.linalg.norm(f))
            t0 = s0 >= 0 and self._is_tool[s0]
            t1 = s1 >= 0 and self._is_tool[s1]
            if t0 == t1:
                continue
            # MuJoCo's force acts on the pair's second geom; the first takes it reversed.
            on_tool = f if t1 else -f
            f_w += on_tool
            t_w += np.cross(p - origin, on_tool)
            other = s0 if t1 else s1
            if other >= 0:
                touching.add(str(labels[other]).rsplit("/", 1)[-1])
        self.touching = sorted(touching)
        self.arm_press = arm
        self.self_press = self_press
        self.last = np.concatenate([R.T @ f_w, R.T @ t_w])
        self.last_world = np.concatenate([f_w, t_w])
        self.flange_pose = (body_q[:3].copy(), R.copy())
        return self.last.copy()


def compensate(ft: np.ndarray, tcp_rotvec: np.ndarray, free: np.ndarray) -> tuple[np.ndarray, dict]:
    """A real Axia80 log as the twin reads its sensor: the tool stack's weight fitted out.

    Fits ``ft = M (R_tcp^T g) + b`` -- the stack's weight in the tool frame, and the
    tare's offset -- by least squares over the samples ``free`` marks (the hand
    touching nothing), and returns ``ft`` less that, and the fit.

    Args:
        ft: ``[n, 6]`` raw readings, the sensor's frame (the flange's, see above).
        tcp_rotvec: ``[n, 3]`` the UR's TCP orientation in ``base``, axis-angle
            (``tcp_pose[:, 3:]``); the TCP's axes are the flange's.
        free: ``[n]`` bool, samples to fit on.
    """
    from scipy.spatial.transform import Rotation

    g_tool = Rotation.from_rotvec(tcp_rotvec).inv().apply(np.tile([0.0, 0.0, -1.0], (len(ft), 1)))
    X = np.c_[g_tool, np.ones(len(ft))]
    coef = np.linalg.lstsq(X[free], ft[free], rcond=None)[0]
    out = ft - X @ coef
    rms = out[free].std(0)
    return out, {
        "coef": coef.tolist(),
        "free_rms_force": rms[:3].tolist(),
        "free_rms_torque": rms[3:].tolist(),
        "stack_weight_n": float(np.linalg.norm(coef[:3, :3], axis=0).mean()),
    }
