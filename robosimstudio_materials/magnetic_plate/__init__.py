# SPDX-License-Identifier: Apache-2.0
"""The X1E's magnetic spring-steel build plate: a thin plate on a magnetic bed that a gripper peels off.

``spec`` is the data (``MagnetSpec``, ``PlateSpec``), ``fe`` the finite-element core (Warp kernels, one
fused launch per world), ``entity`` the proxy body, the mode machine and the registration. See the
package's README for the model and what is still a placeholder.
"""

from __future__ import annotations

from robosimstudio_materials.magnetic_plate.spec import MagnetSpec, PlateSpec

__all__ = ["MagnetSpec", "PlateSpec"]
