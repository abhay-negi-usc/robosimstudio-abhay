# SPDX-License-Identifier: Apache-2.0
"""What a magnetic build plate and its bed are, as data.

Every number here is a placeholder until the real plate's measurements and CAD arrive. The magnet's
``pressure`` and ``decay`` were chosen to reproduce one observation made with the leader arm: the
plate could not be lifted from the middle of its front edge within 100 N / 5 N m at the wrist
force sensor, but could from a corner. In the Foppl-von Karman reference's P0 x l sweep (33
elements, clamped patch, tool horizontal) 10 kPa with 0.30 mm is the smallest law in range for
which the middle peaks at 5.2 N m (over the limit) and the corner at 2.4 N m (within). 4 kPa does
not. Replace both when the measured values arrive.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from robosimstudio.specs.params import LIVE, REBUILD, ui

__all__ = ["MagnetSpec", "PlateSpec", "Rect", "inside_outline"]

Rect = tuple[float, float, float, float]
"""A rectangle ``(x0, x1, y0, y1)`` in the plate's frame [m]."""


def inside_outline(rects: tuple[Rect, ...], x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Which of the points ``(x, y)`` lie in the union of ``rects`` (edges included)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    hit = np.zeros(np.broadcast(x, y).shape, bool)
    for x0, x1, y0, y1 in rects:
        hit |= (x >= x0) & (x <= x1) & (y >= y0) & (y <= y1)
    return hit


@dataclass(frozen=True, kw_only=True)
class MagnetSpec:
    """The bed's magnet: a contact pressure that decays with the gap, laid down per cell.

    ``pressure * exp(-gap / decay)`` acts on the plate's bottom surface wherever the gap is under
    ``reach`` and the cell lies over the magnet's rectangle. The coating (a printed sheet, a PEI
    layer) holds the plate off the steel by ``coating_gap``, which scales the pressure by
    ``exp(-coating_gap / decay)``. The ``*_range`` fields are per-world multipliers drawn at reset;
    ``(1, 1)`` draws nothing.

    Attributes:
        pressure: Pressure at zero gap, P0 [Pa]. PLACEHOLDER, see the module docstring.
        decay: Decay length of the pressure with the gap, l [m]. PLACEHOLDER.
        reach: Gap beyond which the magnet is off [m].
        coating_gap: Distance the coating holds the plate off the magnet [m].
        temperature_factor: Magnet strength at the working temperature relative to cold.
        rect: The magnet's rectangle ``(x0, x1, y0, y1)`` in the bed's frame [m], which is the bed's pad: past it the
            sheet rests on nothing. ``None`` is the plate's footprint.
        pressure_range: Per-world multiplier on the pressure, drawn uniformly at reset.
        decay_range: Per-world multiplier on the decay length.
        coating_range: Per-world multiplier on the coating gap.
        temperature_range: Per-world multiplier on the temperature factor.
    """

    pressure: float = field(
        default=10.0e3, metadata=ui(tier=LIVE, unit="Pa", log=True, range=(5.0e2, 5.0e4), group="magnet")
    )
    decay: float = field(
        default=0.30e-3, metadata=ui(tier=LIVE, unit="m", log=True, range=(5.0e-5, 2.0e-3), group="magnet")
    )
    reach: float = field(default=6.0e-3, metadata=ui(tier=LIVE, unit="m", range=(5.0e-4, 2.0e-2), group="magnet"))
    coating_gap: float = field(default=0.0, metadata=ui(tier=LIVE, unit="m", range=(0.0, 1.0e-3), group="magnet"))
    temperature_factor: float = field(default=1.0, metadata=ui(tier=LIVE, range=(0.2, 1.5), group="magnet"))
    rect: tuple[float, float, float, float] | None = field(default=None, metadata=ui(tier=LIVE, group="magnet"))
    pressure_range: tuple[float, float] = field(default=(1.0, 1.0), metadata=ui(tier=REBUILD, group="randomize"))
    decay_range: tuple[float, float] = field(default=(1.0, 1.0), metadata=ui(tier=REBUILD, group="randomize"))
    coating_range: tuple[float, float] = field(default=(1.0, 1.0), metadata=ui(tier=REBUILD, group="randomize"))
    temperature_range: tuple[float, float] = field(default=(1.0, 1.0), metadata=ui(tier=REBUILD, group="randomize"))

    def __post_init__(self) -> None:
        if self.pressure <= 0.0 or self.decay <= 0.0 or self.reach <= 0.0:
            raise ValueError("magnet pressure, decay and reach must be positive")
        if self.coating_gap < 0.0 or self.temperature_factor <= 0.0:
            raise ValueError("magnet coating_gap cannot be negative and temperature_factor must be positive")
        for name in ("pressure_range", "decay_range", "coating_range", "temperature_range"):
            lo, hi = getattr(self, name)
            if not 0.0 <= lo <= hi:
                raise ValueError(f"magnet {name} must be an ordered pair of non-negative multipliers, got {(lo, hi)}")

    @property
    def effective_pressure(self) -> float:
        """The pressure at zero gap with the coating and temperature applied [Pa]."""
        from math import exp

        return self.pressure * self.temperature_factor * exp(-self.coating_gap / self.decay)


@dataclass(frozen=True, kw_only=True)
class PlateSpec:
    """A thin constant-thickness plate: a sheet of nodes that move freely in 3D, at the steel's own mass.

    Each node carries its share of the steel's mass. The sheet's cells keep their area (a Green-strain membrane)
    and bend like a Kirchhoff plate (``bending_stiffness``), so the sheet's own physics gives its rigid motion, its
    bending and what it asks of whatever holds it; nothing else stands in for the plate.

    The plate's frame has its origin at the main square's centre and +x toward the plate's front, where the
    gripper takes it. With no ``outline`` the plate is that square. With one it is the union of the outline's
    rectangles: the plate weighs steel times their area, and the grid keeps the main square's spacing and grows
    by whole cells outside the square wherever a cell's centre lies in the outline, so a lip or a tab is a part of
    the same sheet.

    Attributes:
        side: Side of the main square, which is the nodes x nodes grid [m]. PLACEHOLDER: 257 mm.
        outline: The plate's true shape as non-overlapping rectangles ``(x0, x1, y0, y1)`` in the plate's frame [m]
            that cover the main square to within under one cell. ``None`` is the square.
        thickness: Thickness of the steel [m], which sets the bending stiffness, the membrane stiffness, the
            weight and the time step. PLACEHOLDER.
        coating: What a coating (PEI, a printed sheet) adds to the steel's thickness [m]. It is geometry only: the
            height at which the sheet's faces touch the bed and the fingers.
        youngs_modulus: E [Pa]. PLACEHOLDER (steel).
        poisson_ratio: nu.
        density: rho [kg/m^3].
        nodes: Nodes along each side of the main square. Measured against the 33-element Foppl-von Karman reference's
            clamped middle and corner pinches (force and moment, 0.5 to 20 mm of lift): 25 nodes within 6%, 17 within 15%.
        front_spacing: Spacing of the columns at the plate's front edge, where the gripper takes it [m]; 0 keeps the
            main square's spacing there too. Rows only, along x: the columns grade from this spacing to ``spacing``
            over about ``front_span``, each a fixed ratio wider than the one before. A finer front costs steps: the
            smallest cell sets the membrane's and the bending's time step for the whole sheet.
        front_span: How far from the front edge the grading reaches, to the nearest whole cell [m].
    """

    side: float = field(default=0.257, metadata=ui(tier=REBUILD, unit="m", range=(0.05, 0.6), group="plate"))
    outline: tuple[Rect, ...] | None = field(default=None, metadata=ui(tier=REBUILD, group="plate"))
    thickness: float = field(
        default=0.5e-3, metadata=ui(tier=REBUILD, unit="m", log=True, range=(1.0e-4, 2.0e-3), group="plate")
    )
    coating: float = field(default=0.0, metadata=ui(tier=REBUILD, unit="m", range=(0.0, 1.0e-3), group="plate"))
    youngs_modulus: float = field(
        default=200.0e9, metadata=ui(tier=REBUILD, unit="Pa", log=True, range=(1.0e9, 4.0e11), group="plate")
    )
    poisson_ratio: float = field(default=0.3, metadata=ui(tier=REBUILD, range=(0.0, 0.45), group="plate"))
    density: float = field(
        default=7850.0, metadata=ui(tier=REBUILD, unit="kg/m^3", range=(1.0e3, 1.0e4), group="plate")
    )
    nodes: int = field(default=25, metadata=ui(tier=REBUILD, range=(9, 36), group="numerics"))
    front_spacing: float = field(default=0.0, metadata=ui(tier=REBUILD, unit="m", range=(0.0, 0.02), group="numerics"))
    front_span: float = field(default=0.02, metadata=ui(tier=REBUILD, unit="m", range=(0.0, 0.06), group="numerics"))

    def __post_init__(self) -> None:
        if self.nodes < 5:
            raise ValueError(f"plate needs at least 5 nodes a side, got {self.nodes}")
        if self.side <= 0.0 or self.thickness <= 0.0 or self.density <= 0.0 or self.youngs_modulus <= 0.0:
            raise ValueError("plate side, thickness, density and youngs_modulus must be positive")
        if not 0.0 <= self.poisson_ratio < 0.5:
            raise ValueError("plate poisson_ratio must be in [0, 0.5)")
        if self.coating < 0.0:
            raise ValueError("plate coating cannot be negative")
        if self.front_spacing < 0.0 or self.front_spacing > self.spacing:
            raise ValueError(f"plate front_spacing must be in [0, spacing {self.spacing:g}], got {self.front_spacing}")
        if self.outline is not None:
            object.__setattr__(self, "outline", tuple(tuple(float(v) for v in r) for r in self.outline))
            self._check_outline()

    def _check_outline(self) -> None:
        rects = self.outline
        if not rects or any(len(r) != 4 or not r[0] < r[1] or not r[2] < r[3] for r in rects):
            raise ValueError(f"plate outline needs rectangles (x0, x1, y0, y1) with x0 < x1 and y0 < y1, got {rects}")
        for k, a in enumerate(rects):
            for b in rects[k + 1 :]:
                if min(a[1], b[1]) - max(a[0], b[0]) > 1.0e-9 and min(a[3], b[3]) - max(a[2], b[2]) > 1.0e-9:
                    raise ValueError(f"plate outline rectangles must not overlap, but {a} and {b} do")
        h = self.spacing
        c = (np.arange(self.nodes - 1) + 0.5) * h - 0.5 * self.side
        X, Y = np.meshgrid(c, c)
        bare = ~inside_outline(rects, X, Y)
        if bare.any():
            raise ValueError(
                f"plate outline must cover the {self.side} m main square to within under one cell ({h:.4f} m): "
                f"{int(bare.sum())} of its cells have their centre outside it"
            )

    @property
    def rectangles(self) -> tuple[Rect, ...]:
        """The plate as rectangles: its outline, or the main square."""
        half = 0.5 * self.side
        return self.outline or ((-half, half, -half, half),)

    @property
    def area(self) -> float:
        """The plate's area [m^2]: the rectangles' total, which do not overlap."""
        return sum((x1 - x0) * (y1 - y0) for x0, x1, y0, y1 in self.rectangles)

    @property
    def mass(self) -> float:
        """The steel's mass [kg]."""
        return self.density * self.thickness * self.area

    @property
    def contact_thickness(self) -> float:
        """The steel and its coating [m]: what a finger or the bed touches."""
        return self.thickness + self.coating

    @property
    def bending_stiffness(self) -> float:
        """D = E t^3 / (12 (1 - nu^2)) [N m]."""
        return self.youngs_modulus * self.thickness**3 / (12.0 * (1.0 - self.poisson_ratio**2))

    @property
    def spacing(self) -> float:
        """Node spacing [m]."""
        return self.side / (self.nodes - 1)
