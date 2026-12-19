# SPDX-License-Identifier: Apache-2.0
"""The clearance guard's tool shapes (``door_policy_runtime``: ``FINGERS``, ``TOOL_SOLID``, ``TOOL_ENVELOPE``) against the
twin's own 2F-85 with its foam casings, posed in MuJoCo: each finger's core and bounds at the table's closures within 1 mm,
the housing's solid boxes inside its mesh, and its bounds around it.

    uv run python test_hand_table.py
"""

from __future__ import annotations

import sys

import door_env as E
import door_policy_runtime as RT
import mujoco
import numpy as np
import trimesh

RESULT: list[bool] = []
RF, PF = np.diag([-1.0, -1.0, 1.0]), np.array([0.0, 0.0, 0.08155])  # the hand's frame in the flange's: a half turn, out


def check(name: str, cond: bool, detail: str = "") -> None:
    RESULT.append(bool(cond))
    print(f"  {'ok  ' if cond else 'FAIL'} {name}  {detail}")


def vertices(m: mujoco.MjModel, d: mujoco.MjData, g: int) -> np.ndarray:
    """Geom ``g``'s vertices (a box's corners) in the flange frame."""
    R, p = d.geom_xmat[g].reshape(3, 3), d.geom_xpos[g]
    if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
        a, n = m.mesh_vertadr[m.geom_dataid[g]], m.mesh_vertnum[m.geom_dataid[g]]
        v = m.mesh_vert[a : a + n]
    else:
        v = np.array([[i, j, k] for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)]) * m.geom_size[g]
    return (v @ R.T + p) @ RF.T + PF


def main() -> None:
    m = mujoco.MjModel.from_xml_path(str(E.CELL / "assets" / "2f85_casing_foam.xml"))
    m.opt.gravity[:] = 0.0
    d = mujoco.MjData(m)
    driver = m.joint("right_driver_joint").qposadr[0]
    solid = [g for g in range(m.ngeom) if m.geom_contype[g] or m.geom_conaffinity[g]]
    name = {g: m.geom(g).name or m.body(m.geom_bodyid[g]).name for g in solid}
    right = [g for g in solid if name[g].startswith("right")]

    def pose(ctrl: float) -> float:
        mujoco.mj_resetData(m, d)
        d.ctrl[0] = ctrl
        for _ in range(3000):
            mujoco.mj_step(m, d)
        return d.qpos[driver] / 0.8

    print("each finger's core (its casing's rigid box) and bounds (its links and casing), at the table's closures:")
    sweep = np.array([(pose(c), c) for c in np.linspace(0.0, 255.0, 52)])
    worst = 0.0
    for row in RT.FINGERS:
        closure = pose(float(np.interp(row[0], sweep[:, 0], sweep[:, 1])))
        core = vertices(m, d, m.geom("right_casing").id)
        bounds = np.concatenate([vertices(m, d, g) for g in right])
        got = [f(v[:, i]) for v in (core, bounds) for i in (0, 2) for f in (np.min, np.max)]
        err = np.abs(np.array(got) - row[1:]).max()
        worst = max(worst, err)
        y_ok = np.abs(core[:, 1]).max() <= RT.CORE_Y + 1e-4 and np.abs(bounds[:, 1]).max() <= RT.FINGER_Y + 1e-4
        check(f"closure {row[0]:.2f} (posed {closure:.3f})", err < 0.001 and y_ok, f"{1e3 * err:.2f} mm")
    print(f"  worst {1e3 * worst:.2f} mm")

    print("the housing: its solid boxes inside its mesh, its bounds around it:")
    mujoco.mj_resetData(m, d)
    mujoco.mj_forward(m, d)
    for body in ("base", "base_mount"):
        g = next(g for g in solid if m.body(m.geom_bodyid[g]).name == body)
        v = vertices(m, d, g)
        lo, hi = RT.TOOL_ENVELOPE[3]
        check(f"{body} is inside the housing's bounds", np.all((v >= lo - 1e-4) & (v <= hi + 1e-4)))
        if body == "base":
            fa, fn = m.mesh_faceadr[m.geom_dataid[g]], m.mesh_facenum[m.geom_dataid[g]]
            mesh = trimesh.Trimesh(v, m.mesh_face[fa : fa + fn], process=True)
            for lo, hi in RT.TOOL_SOLID[2:4]:  # its round foot and its plate
                grid = np.stack(np.meshgrid(*(np.linspace(lo[i], hi[i], 7) for i in range(3)), indexing="ij"), -1)
                inside = mesh.contains(grid.reshape(-1, 3))
                check(
                    f"solid box {np.round(lo, 3)}..{np.round(hi, 3)} is inside it", inside.all(), f"{inside.mean():.0%}"
                )
    print("HAND TABLE", "OK" if all(RESULT) else "FAILED")


if __name__ == "__main__":
    E.casing_gripper(foam=True)  # writes the foam-casing hand's MJCF beside the cell's assets
    main()
    sys.exit(0 if all(RESULT) else 1)
