# SPDX-License-Identifier: Apache-2.0
"""The X1E's magnetic spring-steel build plate: a thin plate on a magnetic bed that a gripper peels off.

``spec`` is the data (``MagnetSpec``, ``PlateSpec``, whose optional outline is the plate's true shape), ``grid`` the node
grid that grows to hold an outline, ``shell`` the mesh (one CUDA block a world, every node a free point mass at the steel's real mass), ``entity`` its
place in a scene (the fingers' pair, the shapes it touches, the registration). See the package's README for the model
and what is still a placeholder.
"""

from __future__ import annotations

from robosimstudio_materials.magnetic_plate.entity import (
    EntityMagneticPlate,
    MagneticPlateSpec,
    PadFace,
    magnetic_plate,
)
from robosimstudio_materials.magnetic_plate.spec import MagnetSpec, PlateSpec

__all__ = ["EntityMagneticPlate", "MagnetSpec", "MagneticPlateSpec", "PadFace", "PlateSpec", "magnetic_plate"]
