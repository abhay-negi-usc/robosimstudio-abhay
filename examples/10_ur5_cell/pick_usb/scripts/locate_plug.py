# SPDX-License-Identifier: Apache-2.0
"""The USB cord's plug, from one wrist RGB-D frame taken at the look pose.

The footprint comes from colour and the heights from depth, because on the real
D415 from the look pose (0.54 m up) depth is too coarse to draw a 16 mm part
by: the table reads with 1.35 mm of noise in bands, and the 5.5 mm cord smears
into a hump 10 to 15 mm wide (measured on live frames). Colour is sharp there:
a black cord on light MDF.

1. The table is the most common height, as for the cube, and a frame whose
   table is not where the cell puts it is refused (the arm is not at the look
   pose).
2. The dark pixels -- darker than ``dark`` of the table's median brightness --
   with depth within ``near_table`` of the table (not the fingers, which are in
   view and far above it), and any pixel standing more than ``raised`` over it,
   are cast as rays onto the plane ``mid`` over the table and drawn into a
   top-down mask, ``cell`` on a side, over the search ``patch``. The second set
   fills a highlight on a housing's top; ``raised`` is over the cord's smeared
   6 mm and the plug metal's 6.25, under the housings' 8 and 10, and 4.8 times
   the real table's 1.35 mm noise.
3. An opening ``wide`` across removes everything narrower: the 5.5 mm cord
   goes, the moulded housings (16 and 17.3 mm across) stay, and the metal ends
   are not dark to begin with.
4. Each blob of a housing's size gives a centre, a long axis (its principal
   direction) and a top: the ``top_q`` quantile of the depth heights of the
   pixels in its core. The median: on five live frames of the real plug it read
   7.8 to 8.5 mm (8.0 in the CAD), where the 90th percentile rode the noise up
   to 9.4 to 10.5. A blob under ``least_top`` is flat -- a shadow, a mark --
   and is dropped.

The plug's housing is 8 mm thick and the socket's 10, so with both in view the
plug is the lower one, and a frame where they differ by less than ``tell`` is
refused rather than guessed. With one in view, it is taken for the plug only if
its top is under ``plug_top``; one over ``on_side`` is a housing on its side
(the real plug read 12 mm so), where plug and socket stand alike (16 and 17.3
mm), and is refused with that said.

Last, the cord is followed out of the plug's back for ``trace``: the back is the
end of the housing the dark mask goes on past, and each 5 mm step moves to the
middle of the dark cells ahead (``cord``, from the housing outward, in the work
frame). ``axis_deg`` points from the cord to the plug's metal.
"""

import math
from typing import TypedDict

import numpy as np
from gap import NodeContext
from scipy import ndimage


class Output(TypedDict):
    plug: dict
    axis_deg: float
    top_mm: float
    housings: list
    table_z: float
    cord: list


def _rotation(cam: dict) -> np.ndarray:
    w, x, y, z = (float(cam["pose"]["rotation"][k]) for k in "wxyz")
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])  # fmt: skip


def _disk(diameter_cells: float) -> np.ndarray:
    r = diameter_cells / 2
    n = int(math.ceil(r))
    y, x = np.mgrid[-n : n + 1, -n : n + 1]
    return x * x + y * y <= r * r


def _trace(drawn: np.ndarray, start: np.ndarray, heading: np.ndarray, *, step: float, reach: float, cone: float):
    """Follow the cord through ``drawn`` (cells) from ``start`` along ``heading``.

    Each step takes the drawn cells ``step`` (+/- 1) away within ``cone`` degrees
    of the way it was going, and moves to their middle. Stops after ``reach``
    cells, or where the cord leaves the mask (out of view, under a finger).
    """
    cells = np.argwhere(drawn).astype(np.float64)
    path, here, way = [start.copy()], start.copy(), heading / np.linalg.norm(heading)
    walked = 0.0
    while walked < reach:
        rel = cells - here
        dist = np.linalg.norm(rel, axis=1)
        ring = (np.abs(dist - step) <= 1.0) & ((rel @ way) >= math.cos(math.radians(cone)) * dist)
        if not ring.any():
            break
        ahead = cells[ring].mean(axis=0)
        way = (ahead - here) / max(np.linalg.norm(ahead - here), 1e-9)
        walked += float(np.linalg.norm(ahead - here))
        here = ahead
        path.append(here.copy())
    return np.asarray(path)


def run(
    ctx: NodeContext,
    cameras: list,
    camera: str = "wrist",
    table: float = 0.75,
    table_tol: float = 0.03,
    patch: tuple = (-0.12, -0.19, 0.12, 0.19),
    cell: float = 0.001,
    dark: float = 0.45,
    near_table: float = 0.03,
    mid: float = 0.004,
    raised: float = 0.0065,
    wide: float = 0.011,
    area: tuple = (250e-6, 1100e-6),
    top_q: float = 50.0,
    least_top: float = 0.004,
    plug_top: float = 0.009,
    on_side: float = 0.0115,
    tell: float = 0.001,
    trace: float = 0.10,
) -> Output:
    cam = next(c for c in cameras if c["name"] == camera)
    depth = np.asarray(cam["depth"], dtype=np.float64).reshape(np.shape(cam["depth"])[:2])
    t = cam["pose"]["position"]
    origin = np.array([float(t["x"]), float(t["y"]), float(t["z"])])
    v, u = np.mgrid[0 : depth.shape[0], 0 : depth.shape[1]]
    ok = np.isfinite(depth) & (depth > 0.0)
    if ok.sum() < 1000:
        raise RuntimeError(f"the {camera} camera returned almost no depth ({int(ok.sum())} pixels)")
    K = np.asarray(cam["intrinsics"], dtype=np.float64).reshape(3, 3)
    local = np.stack([(u[ok] - K[0, 2]) / K[0, 0], (v[ok] - K[1, 2]) / K[1, 1], np.ones(int(ok.sum()))], axis=1)
    points = origin + (local @ _rotation(cam).T) * depth[ok][:, None]

    hist, edges = np.histogram(points[:, 2], bins=np.arange(points[:, 2].min(), points[:, 2].max() + 0.002, 0.002))
    peak = int(np.argmax(hist))
    near = np.abs(points[:, 2] - (edges[peak] + 0.001)) < 0.004
    measured = float(np.median(points[near, 2]))
    if abs(measured - table) > table_tol:
        raise RuntimeError(
            f"the most common height in view is {measured:.3f} m, not the table's {table:.3f} m: "
            "is the arm at the look pose?"
        )
    table = measured

    # The footprint: dark pixels near the table's height, cast onto the plane ``mid`` over it.
    h = np.full(depth.shape, np.nan)
    h[ok] = points[:, 2] - table
    lum = np.asarray(cam["rgb"], dtype=np.float64)[..., :3].mean(axis=2)
    flat = np.abs(h) < 0.004
    hh = np.nan_to_num(h, nan=1.0)
    mask = (lum < dark * float(np.median(lum[flat]))) & (np.abs(hh) < near_table)
    # And whatever stands over ``raised``, dark or not: a highlight on a housing's
    # top split one in two in the twin, and moulded PVC shines on the bench too.
    mask |= (hh > raised) & (hh < near_table)
    rays = np.stack([(u[mask] - K[0, 2]) / K[0, 0], (v[mask] - K[1, 2]) / K[1, 1], np.ones(int(mask.sum()))], axis=1)
    rays = rays @ _rotation(cam).T
    on = origin + rays * ((table + mid - origin[2]) / rays[:, 2])[:, None]
    x0, y0, x1, y1 = patch
    nx, ny = int(round((x1 - x0) / cell)), int(round((y1 - y0) / cell))
    inside = (on[:, 0] >= x0) & (on[:, 0] < x1) & (on[:, 1] >= y0) & (on[:, 1] < y1)
    ix = ((on[inside, 0] - x0) / cell).astype(int).clip(0, nx - 1)
    iy = ((on[inside, 1] - y0) / cell).astype(int).clip(0, ny - 1)
    heights = h[mask][inside]
    drawn = np.zeros((nx, ny), dtype=bool)
    drawn[ix, iy] = True
    # A cell is 1 mm and a pixel here about 0.9 mm: close the gaps between samples first.
    drawn = ndimage.binary_closing(drawn, structure=np.ones((3, 3)))
    solid = ndimage.binary_opening(drawn, structure=_disk(wide / cell))
    labels, count = ndimage.label(solid)

    housings, others = [], []
    for k in range(1, count + 1):
        blob = labels == k
        a = float(blob.sum()) * cell * cell
        bx, by = np.nonzero(blob)
        xy = np.stack([x0 + (bx + 0.5) * cell, y0 + (by + 0.5) * cell], axis=1)
        centre = xy.mean(axis=0)
        if not (area[0] <= a <= area[1]):
            others.append(f"{a * 1e6:.0f} mm2 at ({centre[0]:+.3f}, {centre[1]:+.3f})")
            continue
        w, vecs = np.linalg.eigh(np.cov((xy - centre).T))
        major = vecs[:, int(np.argmax(w))]
        along = (xy - centre) @ major
        across = (xy - centre) @ np.array([-major[1], major[0]])
        core = ndimage.binary_erosion(blob, structure=_disk(4.0 / (cell * 1000)))
        core = core if core.any() else blob
        sampled = heights[core[ix, iy]]
        sampled = sampled[np.isfinite(sampled)]
        top = float(np.percentile(sampled, top_q)) if len(sampled) else 0.0
        if top < least_top:
            others.append(f"flat ({top * 1000:.1f} mm) at ({centre[0]:+.3f}, {centre[1]:+.3f})")
            continue
        housings.append(
            {
                "x": float(centre[0]),
                "y": float(centre[1]),
                "axis_deg": math.degrees(math.atan2(major[1], major[0])),
                "length_mm": float(np.ptp(along) * 1000 + cell * 1000),
                "width_mm": float(np.ptp(across) * 1000 + cell * 1000),
                "top_mm": top * 1000,
                "area_mm2": a * 1e6,
                "_blob": blob,
                "_length": float(np.ptp(along)),
                "_major": major,
            }
        )
    if not housings:
        raise RuntimeError(
            f"no housing in the patch: {count} dark blobs wider than {wide * 1000:.1f} mm, "
            f"none a raised housing's size: {'; '.join(others)}"
        )
    housings.sort(key=lambda b: b["top_mm"])
    if len(housings) > 2:
        raise RuntimeError(f"{len(housings)} housing-sized blobs in the patch, one cord has two: {housings}")
    if len(housings) == 2 and housings[1]["top_mm"] - housings[0]["top_mm"] < tell * 1000:
        raise RuntimeError(
            f"the two housings' tops are {housings[0]['top_mm']:.1f} and {housings[1]['top_mm']:.1f} mm: "
            "too close to tell the plug from the socket"
        )
    plug = housings[0]
    if len(housings) == 1 and plug["top_mm"] > on_side * 1000:
        raise RuntimeError(
            f"the one housing in view stands {plug['top_mm']:.1f} mm tall, taller than either lies flat "
            "(8 and 10 mm): it is on its side, where the plug and socket stand alike -- lay it flat"
        )
    if len(housings) == 1 and plug["top_mm"] > plug_top * 1000:
        raise RuntimeError(f"the one housing in view is {plug['top_mm']:.1f} mm tall: the socket, not the plug")
    # The cord leaves the plug's back: the end of its long axis the dark mask
    # goes on past (the metal end is not dark, and lower than ``raised``).
    housing_cells = np.zeros_like(drawn)
    for b in housings:
        housing_cells |= b["_blob"]
    loose = drawn & ~ndimage.binary_dilation(housing_cells, structure=_disk(3.0))
    centre = np.array([(plug["x"] - x0) / cell - 0.5, (plug["y"] - y0) / cell - 0.5])
    major = plug["_major"]
    half = plug["_length"] / 2 / cell
    cells = np.argwhere(loose).astype(np.float64)

    def beyond(sign: float) -> int:
        probe = centre + sign * major * (half + 5.0)
        return int((np.linalg.norm(cells - probe, axis=1) <= 4.0).sum()) if len(cells) else 0

    back = 1.0 if beyond(1.0) >= beyond(-1.0) else -1.0
    path = _trace(loose, centre + back * major * (half + 4.0), back * major, step=5.0, reach=trace / cell, cone=60.0)
    cord = [[float(x0 + (i + 0.5) * cell), float(y0 + (j + 0.5) * cell)] for i, j in path]
    metal = -back * major  # the axis is reported pointing from the cord to the metal
    plug["axis_deg"] = math.degrees(math.atan2(metal[1], metal[0]))
    for b in housings:
        for key in ("_blob", "_length", "_major"):
            b.pop(key)
    yaw = math.radians(plug["axis_deg"])
    pose = {
        "position": {"x": plug["x"], "y": plug["y"], "z": table + plug["top_mm"] / 2000},
        "rotation": {"w": math.cos(yaw / 2), "x": 0.0, "y": 0.0, "z": math.sin(yaw / 2)},
    }
    return {
        "plug": pose,
        "axis_deg": plug["axis_deg"],
        "top_mm": plug["top_mm"],
        "housings": housings,
        "table_z": table,
        "cord": cord,
    }
