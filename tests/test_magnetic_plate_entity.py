# SPDX-License-Identifier: Apache-2.0
"""The magnetic plate as a scene object: its constructor and its registration.

Nothing here needs a GPU. What the plate does once the scene runs is in ``test_magnetic_plate_scene``.
"""

from __future__ import annotations

import unittest

TIER = "fast"


class TestConstructor(unittest.TestCase):
    def test_the_sheet_weighs_what_its_size_and_density_say(self):
        import robosimstudio as rss

        spec = rss.magnetic_plate(name="p", at=(0.0, 0.0, 0.06))
        self.assertAlmostEqual(0.257**2 * 0.5e-3 * 7850.0, spec.mass, places=6)
        self.assertEqual("magnetic_plate", spec.entity)

    def test_the_grip_names_its_fingers(self):
        import robosimstudio as rss

        self.assertEqual(("a", "b"), rss.magnetic_plate(name="p", fingers=("a", "b")).fingers)

    def test_the_spec_says_what_a_change_to_its_own_fields_costs(self):
        import dataclasses

        from robosimstudio.specs.asset import ObjectSpec
        from robosimstudio.specs.params import undescribed
        from robosimstudio_materials.magnetic_plate import MagneticPlateSpec

        inherited = {f.name for f in dataclasses.fields(ObjectSpec)}
        self.assertEqual((), tuple(n for n in undescribed(MagneticPlateSpec) if n not in inherited))

    def test_the_entity_is_registered_and_per_world(self):
        from robosimstudio.scene.registry import get_entity
        from robosimstudio_materials.magnetic_plate import EntityMagneticPlate

        self.assertIs(EntityMagneticPlate, get_entity("magnetic_plate"))
        self.assertTrue(EntityMagneticPlate.world_aware)


if __name__ == "__main__":
    unittest.main()
