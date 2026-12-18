# SPDX-License-Identifier: Apache-2.0
"""The X1E's magnetic spring-steel build plate: a thin plate on a magnetic bed that a gripper peels off.

``spec`` is the data (``MagnetSpec``, ``PlateSpec``, whose optional outline is the plate's true shape), ``grid`` the node
grid that grows to hold an outline, ``fe`` the finite-element core (Warp kernels, several launches per physics step
across all worlds), ``entity`` the proxy body, the mode machine and the registration. See the package's README for the
model and what is still a placeholder.
"""

from __future__ import annotations

from robosimstudio_materials.magnetic_plate.entity import EntityMagneticPlate, MagneticPlateSpec, magnetic_plate
from robosimstudio_materials.magnetic_plate.spec import MagnetSpec, PlateSpec

__all__ = ["EntityMagneticPlate", "MagnetSpec", "MagneticPlateSpec", "PlateSpec", "magnetic_plate"]
