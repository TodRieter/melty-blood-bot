import unittest

from bot import fight
from mbenv import pad

A, B, C, D = 1, 2, 4, 8
OLD = [0, A, B, C, D, A | B, B | C, A | D, C | D]
RIGHT = [5, 6, 3, 2, 1, 4, 7, 8, 9]
LEFT = [5, 4, 1, 2, 3, 6, 9, 8, 7]


def index(name):
    return fight.NAMES_OF_BUTTONS.index(name)


class MovesTests(unittest.TestCase):
    def test_old_choices_are_unchanged(self):
        for right, ways in ((True, RIGHT), (False, LEFT)):
            for d in range(9):
                for b, buttons in enumerate(OLD):
                    self.assertEqual(fight.encode(right, d, b), [pad(ways[d], buttons * on) for on in (1, 1, 1, 0)])

    def test_quarter_circle(self):
        self.assertEqual(index("236A"), 13)
        for d in range(9):          # the chosen direction does not matter
            self.assertEqual(fight.encode(True, d, 13), [pad(2), pad(3), pad(6, A), pad(6, A)])
            self.assertEqual(fight.encode(False, d, 13), [pad(2), pad(1), pad(4, A), pad(4, A)])

    def test_other_motions(self):
        self.assertEqual(fight.encode(True, 0, index("214B")), [pad(2), pad(1), pad(4, B), pad(4, B)])
        self.assertEqual(fight.encode(True, 0, index("623C")), [pad(6), pad(2), pad(3, C), pad(3, C)])
        self.assertEqual(fight.encode(False, 0, index("623C")), [pad(4), pad(2), pad(1, C), pad(1, C)])
        self.assertEqual(fight.encode(False, 0, index("22A")), [pad(2), pad(5), pad(2, A), pad(2, A)])
        self.assertEqual(fight.encode(True, 0, index("dash")), [pad(6), pad(5), pad(6), pad(6)])
        self.assertEqual(fight.encode(True, 0, index("back-dash")), [pad(4), pad(5), pad(4), pad(4)])
        self.assertEqual(fight.encode(False, 0, index("back-dash")), [pad(6), pad(5), pad(6), pad(6)])

    def test_hold_stays_down(self):
        for name, button in zip("ABCD", (A, B, C, D)):
            self.assertEqual(fight.encode(True, 3, index(f"hold {name}")) * 2, [pad(2, button)] * 8)

    def test_a_press_after_a_hold_lets_go(self):
        frames = fight.encode(True, 0, index("hold A")) + fight.encode(True, 0, 1)
        self.assertTrue(any(not frame >> 20 & A for frame in frames))

    def test_sizes(self):
        self.assertEqual(len(fight.BUTTONS), 45)
        self.assertEqual(len(fight.NAMES_OF_BUTTONS), 45)
        self.assertEqual(fight.OBS, 1308)           # older networks must still fit
        self.assertEqual(fight.ENCODED.shape, (2, 9, 45, 4))


if __name__ == "__main__":
    unittest.main()
