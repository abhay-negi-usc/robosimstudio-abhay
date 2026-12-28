# SPDX-License-Identifier: Apache-2.0
"""The D415 and its bracket as the cell's collision shapes, from the as-built tool CAD.

    uv run python examples/10_ur5_cell/tool_meshes.py <the CAD's tool folder: realsense_flangemount.stl, d415.stl>

Writes ``assets/tool/realsense_flangemount_{disc,arm,cradle}.stl`` and ``assets/tool/d415.stl``: convex pieces in the flange
frame (UR's ``tool0``), as the CAD's exports already are, in metres. The bracket is a disc on the flange, an arm out from it,
and a sloped cradle the camera is screwed to; each is one convex piece: the disc a cylinder, the arm and the cradle the
convex hulls of the part's material on their side of :data:`CRADLE_Y` (on a 0.5 mm voxel grid). They fill the cradle's slot
and the corner between the arm and the disc, so they stand up to 12 mm outside the part there, and nowhere past its outline.
The camera is convex as it is: its hull. Until 2026-12-28 the bracket was its bounding box, 223 cm3 against the part's 51,
standing 55 mm past it on the side away from the camera. The script prints each piece's fit.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import trimesh

HERE = Path(__file__).resolve().parent
OUT = HERE / "assets" / "tool"
DISC = (0.0375, 0.0698, 0.0803)
"""The bracket's disc: radius, and its bottom and top along the flange's axis [m]."""
CRADLE_Y = -0.037
"""The cradle is the bracket's material below this y [m]; the arm the rest outside the disc."""


def hull_on_grid(points: np.ndarray, grid: float) -> trimesh.Trimesh:
    """The convex hull of ``points`` snapped to a grid [m]: a few hundred faces at most, at most half a cell out."""
    return trimesh.convex.convex_hull(np.unique(np.round(points / grid).astype(np.int64), axis=0) * grid)


def report(name: str, piece: trimesh.Trimesh, part: trimesh.Trimesh) -> None:
    """How far the piece's surface stands outside the part [mm]: the 99th percentile and the most, at 40k samples."""
    d = np.clip(-trimesh.proximity.ProximityQuery(part).signed_distance(piece.sample(40000)), 0.0, None) * 1000.0
    fit = f"outside the part p99 {np.percentile(d, 99):.1f} mm, most {d.max():.1f} mm"
    print(f"{name}: {len(piece.faces)} faces, {piece.volume * 1e6:.1f} cm3, {fit}")


def main() -> None:
    src = Path(sys.argv[1])
    OUT.mkdir(parents=True, exist_ok=True)
    bracket = trimesh.load(src / "realsense_flangemount.stl")
    pts = bracket.voxelized(0.0005).fill().points
    r, y = np.hypot(pts[:, 0], pts[:, 1]), pts[:, 1]
    radius, z0, z1 = DISC
    disc = trimesh.creation.cylinder(radius=radius, height=z1 - z0, sections=32)
    disc.apply_translation((0.0, 0.0, 0.5 * (z0 + z1)))
    pieces = {
        "disc": disc,
        "arm": hull_on_grid(pts[(r > radius + 0.0005) & (y > CRADLE_Y)], 0.001),
        "cradle": hull_on_grid(pts[y <= CRADLE_Y], 0.001),
    }
    for old in OUT.glob("realsense_flangemount_*.stl"):
        old.unlink()
    for name, piece in pieces.items():
        piece.export(OUT / f"realsense_flangemount_{name}.stl")
        report(f"realsense_flangemount_{name}", piece, bracket)
    d415 = trimesh.load(src / "d415.stl")
    hull = hull_on_grid(d415.convex_hull.vertices, 0.001)
    hull.export(OUT / "d415.stl")
    report("d415", hull, d415)


if __name__ == "__main__":
    main()
