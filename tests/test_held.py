import json
import pathlib
import sys
import unittest

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "tools"))
from bot import fight
import held_table

AOKO, AKIHA, NOBODY = 15, 2, 31
OLD = ['no button', 'A', 'B', 'C', 'shield', 'A+B', 'B+C', 'A+shield', 'C+shield', 'hold A', 'hold B', 'hold C', 'hold D',
       '236A', '236B', '236C', '214A', '214B', '214C', '623A', '623B', '623C', '22A', '22B', '22C', 'dash', 'back-dash',
       'block high', 'block low', 'heat', '236B+C', 'last arc', 'moon charge', 'super jump']
name = fight.NAMES_OF_BUTTONS.index


def frames(character, slot, facing_right=True, after=3):
    """The inputs, frame by frame, when the held move `slot` is chosen once and then plain A is chosen."""
    commit, out = fight.Commit(), []
    choices = [(0, name(f"held {slot}"))] + [(0, name("A"))] * 40
    for direction, button in choices:
        d, b = commit.take(0, direction, button, character)
        out += fight.ENCODED[int(facing_right), d, b].tolist()
    return out


def down(inputs, buttons):
    return [bool(mbenv_buttons(i) & buttons) for i in inputs]


def mbenv_buttons(value):
    return int(value) >> 20


class HeldTests(unittest.TestCase):
    def test_new_choices_come_after_the_old_ones(self):
        self.assertEqual(fight.NAMES_OF_BUTTONS[:len(OLD)], OLD)
        self.assertEqual(fight.NAMES_OF_BUTTONS[len(OLD):], ["421A", "421B", "421C"] + [f"held {i}" for i in range(1, fight.HELD_SLOTS + 1)])

    def test_floating_starmine_is_the_motion_then_the_button_kept_down_long_enough(self):
        slot = 1 + [row[0] for row in fight.HELD[AOKO]].index("214A")
        got = frames(AOKO, slot)
        pressed = down(got, fight.A)
        first = pressed.index(True)
        self.assertEqual([int(v) & 0xFFFFF for v in got[:first + 1]][-3:], [2, 1, 4])     # 214, the button on its end
        held = pressed[first:].index(False)
        self.assertGreaterEqual(held, 45)               # what discovery found it needs
        self.assertLess(held, 45 + 12)

    def test_a_character_without_that_many_held_moves_does_nothing_with_the_slot(self):
        got = frames(AKIHA, fight.HELD_SLOTS)
        self.assertEqual(got[:fight.REPEAT], fight.ENCODED[1, 0, 0].tolist())
        self.assertNotIn(NOBODY, fight.HELD)

    def test_every_character_has_a_long_moon_charge(self):
        for character in fight.HELD:
            self.assertEqual(fight.HELD[character][-1][:2], ["moon charge", "moon charge"])

    def test_the_table_comes_from_what_discovery_found(self):
        rows = [{"input": "214A", "plain": [[228], [44]], "held": [{"hold": 45}]},
                {"input": "5C", "plain": [[3, 24], [12]], "held": [{"hold": 20}]},
                {"input": "236B+C", "plain": [[203], []], "held": [{"hold": 6}]},           # meter moves: left out
                {"input": "2 (moon charge)A+B", "plain": [[5, 14], []], "held": [{"hold": 6}]},
                {"input": "41236B", "plain": [[201], []], "held": [{"hold": 30}]},           # the same as 236B
                {"input": "623A", "plain": [[262], []], "held": []}]
        table = held_table.build(rows)
        self.assertEqual(table, [["214A", "hold A", held_table.decisions(45, True)], ["hold C", "hold C", held_table.decisions(20, False)],
                                 ["moon charge", "moon charge", held_table.decisions(30, False)]])
        self.assertEqual(held_table.decisions(45, True), 12)       # the motion's own 2 frames, then 4 a decision, one more
        self.assertEqual(held_table.decisions(20, False), 5)


if __name__ == "__main__":
    unittest.main()
