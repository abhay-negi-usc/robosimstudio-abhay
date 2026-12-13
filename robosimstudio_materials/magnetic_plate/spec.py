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

from robosimstudio.specs.params import LIVE, REBUILD, ui

__all__ = ["MagnetSpec", "PlateSpec"]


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
        rect: The magnet's rectangle ``(x0, x1, y0, y1)`` in the bed's frame [m]. ``None`` is the plate's footprint.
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
    """A thin constant-thickness plate, solved as a Kirchhoff plate on a node grid.

    The in-plane stress of the Foppl-von Karman plate is carried by an Airy stress function on the
    same grid (``membrane``), with traction-free edges. ``nodes`` and ``mass_scale`` are the
    numerics, chosen by measurement: ``mass_scale`` multiplies the FE's own inertia (never its
    weight) so that an explicit step at the physics rate is stable and fast, ``damping`` is its
    viscous rate.

    Attributes:
        side: Side of the square plate [m]. PLACEHOLDER: 257 mm.
        thickness: Thickness [m]. PLACEHOLDER.
        youngs_modulus: E [Pa]. PLACEHOLDER (steel).
        poisson_ratio: nu.
        density: rho [kg/m^3].
        nodes: Nodes along each side. Measured against the 33-element Foppl-von Karman reference's clamped middle and
            corner pinches (force and moment, 0.5 to 20 mm of lift): 25 nodes within 6%, 17 within 15%.
        mass_scale: Multiplier on the FE's inertia; weight and statics are unchanged. Measured in the example's 64
            worlds at 25 nodes and a 2.6 kg proxy: 30 holds a 235 N pinch, and a 60 or 100 N one only at 10 with 12
            membrane cycles, which costs 1.7 ms more a 2 ms step at 1024 gripped worlds.
        damping: Viscous rate on the FE's own motion [1/s].
        membrane: Carry the Foppl-von Karman membrane stress. Off is linear Kirchhoff bending.
        membrane_cycles: Times a physics step the stress function is solved, for the middle of the interval it is
            frozen over. Measured at 25 nodes, 30x mass and 2 ms steps: 4 and 8 match the reference alike; 8 kept 64
            randomly gripped worlds finite at 235 N, 4 lost two.
        membrane_stride: The Airy stress function lives on every this-many-th node (it is smooth, and its solve
            costs the cube of the grid's side).
        friction: Coulomb coefficient of the attached nodes on the bed.
    """

    side: float = field(default=0.257, metadata=ui(tier=REBUILD, unit="m", range=(0.05, 0.6), group="plate"))
    thickness: float = field(
        default=0.5e-3, metadata=ui(tier=REBUILD, unit="m", log=True, range=(1.0e-4, 2.0e-3), group="plate")
    )
    youngs_modulus: float = field(
        default=200.0e9, metadata=ui(tier=REBUILD, unit="Pa", log=True, range=(1.0e9, 4.0e11), group="plate")
    )
    poisson_ratio: float = field(default=0.3, metadata=ui(tier=REBUILD, range=(0.0, 0.45), group="plate"))
    density: float = field(
        default=7850.0, metadata=ui(tier=REBUILD, unit="kg/m^3", range=(1.0e3, 1.0e4), group="plate")
    )
    nodes: int = field(default=25, metadata=ui(tier=REBUILD, range=(9, 36), group="numerics"))
    mass_scale: float = field(default=30.0, metadata=ui(tier=REBUILD, log=True, range=(1.0, 300.0), group="numerics"))
    damping: float = field(default=12.0, metadata=ui(tier=LIVE, unit="1/s", range=(0.0, 400.0), group="numerics"))
    membrane: bool = field(default=True, metadata=ui(tier=REBUILD, group="numerics"))
    membrane_stride: int = field(default=1, metadata=ui(tier=REBUILD, range=(1, 4), group="numerics"))
    membrane_cycles: int = field(default=8, metadata=ui(tier=REBUILD, range=(1, 32), group="numerics"))
    friction: float = field(default=0.5, metadata=ui(tier=LIVE, range=(0.0, 2.0), group="plate"))

    def __post_init__(self) -> None:
        if self.nodes < 5:
            raise ValueError(f"plate needs at least 5 nodes a side, got {self.nodes}")
        if self.side <= 0.0 or self.thickness <= 0.0 or self.density <= 0.0 or self.youngs_modulus <= 0.0:
            raise ValueError("plate side, thickness, density and youngs_modulus must be positive")
        if not 0.0 <= self.poisson_ratio < 0.5:
            raise ValueError("plate poisson_ratio must be in [0, 0.5)")
        if self.mass_scale < 1.0 or self.damping < 0.0:
            raise ValueError("plate mass_scale must be at least 1 and damping cannot be negative")

    @property
    def bending_stiffness(self) -> float:
        """D = E t^3 / (12 (1 - nu^2)) [N m]."""
        return self.youngs_modulus * self.thickness**3 / (12.0 * (1.0 - self.poisson_ratio**2))

    @property
    def spacing(self) -> float:
        """Node spacing [m]."""
        return self.side / (self.nodes - 1)
