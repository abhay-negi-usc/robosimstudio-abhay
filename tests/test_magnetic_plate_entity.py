# SPDX-License-Identifier: Apache-2.0
"""The magnetic plate as a scene object: its constructor, its registration and its mode machine.

The mode machine is one Warp function, called here from Python, so nothing needs a GPU.
"""

from __future__ import annotations

import unittest

TIER = "fast"


def _run(
    pinched, attached, steps, *, touching=0, flat=0, state=(0, 0, 0, 0, 0), entry=5, release=10, carry=20, floor=0.01
):
    from robosimstudio_materials.magnetic_plate.modes import next_mode

    mode, pinch_run, free_run, bare_run, flat_run = state
    for _ in range(steps):
        mode, pinch_run, free_run, bare_run, flat_run = next_mode(
            mode,
            pinch_run,
            free_run,
            bare_run,
            flat_run,
            pinched,
            touching,
            attached,
            flat,
            entry,
            release,
            carry,
            floor,
        )
    return mode, pinch_run, free_run, bare_run, flat_run


class TestModes(unittest.TestCase):
    def test_a_pinch_grips_only_after_it_has_held_for_the_entry_steps(self):
        self.assertEqual(0, _run(1, 0.5, 4)[0])
        self.assertEqual(1, _run(1, 0.5, 5)[0])

    def test_a_broken_pinch_restarts_the_count(self):
        state = _run(1, 0.5, 4)
        state = _run(0, 0.5, 1, state=state)
        self.assertEqual(0, _run(1, 0.5, 4, state=state)[0])

    def test_letting_go_over_the_bed_releases_the_plate(self):
        state = _run(1, 0.5, 5)
        self.assertEqual(1, _run(0, 0.5, 9, state=state)[0])
        self.assertEqual(5, _run(0, 0.5, 10, state=state)[0])

    def test_a_plate_let_go_over_the_bed_stays_gripped_until_the_free_pad_is_off_it(self):
        state = _run(0, 0.5, 30, touching=1, state=_run(1, 0.5, 5))
        self.assertEqual(1, state[0])
        self.assertEqual(5, _run(0, 0.5, 1, state=state)[0])

    def test_a_plate_let_go_off_the_bed_falls_even_with_a_pad_on_it(self):
        state = _run(1, 0.0, 5, carry=50)
        self.assertEqual(2, _run(0, 0.0, 10, touching=1, state=state, carry=50)[0])

    def test_a_released_plate_is_seated_once_it_has_lain_flat_for_the_release_steps(self):
        released = _run(0, 0.5, 10, state=_run(1, 0.5, 5))
        self.assertEqual(5, _run(0, 0.5, 30, state=released)[0], "still peeled: it stays released")
        self.assertEqual(5, _run(0, 0.5, 9, flat=1, state=released)[0])
        self.assertEqual(0, _run(0, 0.5, 10, flat=1, state=released)[0])

    def test_a_peel_that_lifts_again_restarts_the_count_to_seated(self):
        released = _run(0, 0.5, 10, state=_run(1, 0.5, 5))
        state = _run(0, 0.5, 9, flat=1, state=released)
        state = _run(0, 0.5, 1, state=state)
        self.assertEqual(5, _run(0, 0.5, 9, flat=1, state=state)[0])

    def test_a_new_pinch_grips_a_released_plate_again(self):
        released = _run(0, 0.5, 1, state=_run(0, 0.5, 10, state=_run(1, 0.5, 5)))
        self.assertEqual(5, _run(1, 0.5, 4, state=released)[0])
        self.assertEqual(1, _run(1, 0.5, 5, state=released)[0])

    def test_the_sheet_springing_against_the_opening_pad_does_not_grip_it_again(self):
        released = _run(0, 0.5, 10, state=_run(1, 0.5, 5))
        self.assertEqual(5, released[0])
        pressed = _run(1, 0.5, 50, state=released)
        self.assertEqual(5, pressed[0], "the pinch it was let go from has not let go yet")
        self.assertEqual(1, _run(1, 0.5, 5, state=_run(0, 0.5, 1, state=pressed))[0])

    def test_a_released_plate_lifted_wholly_off_the_bed_falls(self):
        released = _run(0, 0.5, 10, state=_run(1, 0.5, 5))
        self.assertEqual(5, _run(0, 0.0, 19, state=released)[0])
        self.assertEqual(2, _run(0, 0.0, 20, state=released)[0])

    def test_a_released_plate_lifted_off_the_bed_on_a_pad_stays_until_the_jaws_close_on_it(self):
        released = _run(0, 0.5, 10, state=_run(1, 0.5, 5))
        resting = _run(0, 0.0, 50, touching=1, state=released)
        self.assertEqual(5, resting[0], "the pad under it holds it up")
        self.assertEqual(1, _run(1, 0.0, 5, touching=1, state=resting)[0], "the jaws close on it there")
        self.assertEqual(2, _run(0, 0.0, 1, state=resting)[0], "the pad gone, it falls")

    def test_a_plate_with_nothing_on_the_bed_is_carried_after_the_carry_steps(self):
        state = _run(1, 0.5, 5)
        self.assertEqual(1, _run(1, 0.0, 19, state=state)[0])
        self.assertEqual(4, _run(1, 0.0, 20, state=state)[0])

    def test_a_touch_of_the_bed_restarts_the_carry_count(self):
        state = _run(1, 0.5, 5)
        state = _run(1, 0.0, 19, state=state)
        state = _run(1, 0.5, 1, state=state)
        self.assertEqual(1, _run(1, 0.0, 19, state=state)[0])

    def test_letting_go_of_a_carried_plate_drops_it(self):
        state = _run(1, 0.0, 25)
        self.assertEqual(4, state[0])
        self.assertEqual(2, _run(0, 0.0, 10, state=state)[0])

    def test_a_dropped_plate_stays_dropped(self):
        state = _run(1, 0.0, 25)
        state = _run(0, 0.0, 10, state=state)
        self.assertEqual(2, _run(1, 0.0, 50, state=state)[0])


class TestConstructor(unittest.TestCase):
    def test_the_sheet_weighs_what_its_size_and_density_say(self):
        import robosimstudio as rss

        spec = rss.magnetic_plate(name="p", at=(0.0, 0.0, 0.06))
        self.assertAlmostEqual(0.257**2 * 0.5e-3 * 7850.0, spec.mass, places=6)
        self.assertEqual("magnetic_plate", spec.entity)
        self.assertEqual((0.1285, 0.1285, 0.00025), tuple(spec.shape.half_extents))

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
