import timeit
import unittest

import numpy as np

from bot import moves
from bot.moves import FEATURES, LENGTH, MoveList

STAND, BLOCK, HURT, SHIELD = 0, 17, 606, 80
VALID, MINE, AGO, SOON, DISTANCE, HEIGHT, HIT, BLOCKED, SHIELDED = range(9)


class ListTests(unittest.TestCase):
    def setUp(self):
        self.list = MoveList()

    def see(self, one, two, lives=(100, 100), shields=(0, 0), gap=0.3, heights=(0, 0)):
        self.list.add((one, two), lives, shields, gap, heights)

    def rows(self, side):
        """(own, theirs) as [(move, features)], newest first."""
        features, numbers = self.list.read((0, 15))
        own = [(int(n) % 1024, f) for n, f in zip(numbers[side], features[side]) if f[VALID]]
        return [row for row in own if row[1][MINE]], [row for row in own if not row[1][MINE]]

    def test_shapes_and_empty(self):
        features, numbers = self.list.read((0, 15))
        self.assertEqual(features.shape, (2, 2 * LENGTH, FEATURES))
        self.assertEqual(numbers.shape, (2, 2 * LENGTH))
        self.assertFalse(features.any())

    def test_hit(self):
        self.see(STAND, STAND); self.see(1, STAND); self.see(1, HURT, (100, 90)); self.see(STAND, HURT, (100, 90))
        own, theirs = self.rows(0)
        self.assertEqual([m for m, _ in own], [1])
        self.assertEqual(list(own[0][1][[HIT, BLOCKED, SHIELDED]]), [1, 0, 0])
        self.assertEqual(len(theirs), 1)            # being hit is one entry
        # The other player sees the same thing from their side.
        own, theirs = self.rows(1)
        self.assertEqual([m for m, _ in theirs], [1])
        self.assertEqual(theirs[0][1][HIT], 1)

    def test_blocked_with_chip_damage(self):
        self.see(200, STAND); self.see(200, BLOCK, (100, 99))
        self.assertEqual(list(self.rows(0)[0][0][1][[HIT, BLOCKED, SHIELDED]]), [0, 1, 0])

    def test_shielded(self):
        self.see(1, SHIELD); self.see(1, SHIELD, shields=(0, 1)); self.see(1, SHIELD, shields=(0, 1))
        self.assertEqual(list(self.rows(0)[0][0][1][[HIT, BLOCKED, SHIELDED]]), [0, 0, 1])

    def test_missed(self):
        self.see(1, STAND); self.see(STAND, STAND)
        self.assertEqual(list(self.rows(0)[0][0][1][[HIT, BLOCKED, SHIELDED]]), [0, 0, 0])

    def test_standing_and_crouching_take_no_room(self):
        for move in (0, 10, 11, 12, 13, 14, 0, 24):
            self.see(move, 0)
        self.assertEqual(self.rows(0)[0], [])

    def test_one_jump_or_dash_is_one_entry(self):
        for move in (35, 38, 20, 21, 0, 10, 43, 44, 0, 46, 47, 0, 35, 38, 9, 26, 21, 0, 590, 593, 0):
            self.see(move, 0)
        self.assertEqual([m for m, _ in self.rows(0)[0]][::-1], [35, 43, 46, 35, 9, 590])

    def test_same_move_twice_is_two_entries_when_it_restarts(self):
        for move in (1, 0, 1, 0):
            self.see(move, 0)
        self.assertEqual([m for m, _ in self.rows(0)[0]], [1, 1])

    def test_newest_first_with_time_and_place(self):
        self.see(1, 0, gap=0.5); self.see(0, 0)
        self.see(2, 0, gap=0.2, heights=(-0.4, 0)); self.see(0, 0)
        own = self.rows(0)[0]
        self.assertEqual([m for m, _ in own], [2, 1])
        self.assertLess(own[0][1][AGO], own[1][1][AGO])
        self.assertAlmostEqual(float(own[0][1][DISTANCE]), 0.2, places=5)
        self.assertAlmostEqual(float(own[0][1][HEIGHT]), -0.4, places=5)

    def test_full_list_drops_the_oldest(self):
        for i in range(LENGTH + 5):
            self.see(100 + i, 0)
        own = self.rows(0)[0]
        self.assertEqual(len(own), LENGTH)
        self.assertEqual(own[0][0], 100 + LENGTH + 4)

    def test_numbers_hold_the_character(self):
        self.see(1, 2)
        _, numbers = self.list.read((3, 15))
        self.assertEqual((numbers[0][0], numbers[0][LENGTH]), (3 * 1024 + 1, 15 * 1024 + 2))
        self.assertEqual((numbers[1][0], numbers[1][LENGTH]), (15 * 1024 + 2, 3 * 1024 + 1))

    def test_clear_and_copy(self):
        self.see(1, 0)
        kept = self.list.copy()
        self.list.clear()
        self.assertEqual(self.rows(0)[0], [])
        self.list = kept
        self.assertEqual(len(self.rows(0)[0]), 1)

    def test_a_copy_stays_as_it_was_and_is_cheap(self):
        for i in range(LENGTH):
            self.see(100 + i, 0)
        kept = self.list.copy()
        before = kept.read((0, 15))[0].copy()
        self.see(100 + LENGTH - 1, HURT, (100, 90))     # marks the newest entry as a hit
        self.see(1, HURT, (100, 90))
        np.testing.assert_array_equal(kept.read((0, 15))[0], before)
        self.assertLess(min(timeit.repeat(self.list.copy, number=100, repeat=5)) / 100, 2e-5)

    def test_numbers_stay_small(self):
        for i in range(900):
            self.see(1 + i % 2, 606, (100, 100 - i / 10))
        self.assertLessEqual(np.abs(self.list.read((0, 0))[0]).max(), 2)


if __name__ == "__main__":
    unittest.main()
