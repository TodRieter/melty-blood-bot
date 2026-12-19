import unittest
from unittest import mock

import numpy as np

from bot import train


def rounds(*lengths):
    """Place of every row in its round, rounds one after the other."""
    return np.concatenate([np.arange(n) for n in lengths])


class StretchTests(unittest.TestCase):
    def test_longer_stretches_learn_through_more_of_a_round_in_one_piece(self):
        with mock.patch.object(train, "STRETCH", train.STRETCH), mock.patch.object(train, "TOGETHER", train.TOGETHER):
            train.set_stretch(512)
            self.assertEqual(train.STRETCH, 512)
            self.assertEqual(train.TOGETHER, 4096)          # still 8 pieces side by side in a batch
            at = rounds(900, 300, 1500, 700)
            seen = []
            for rows, place, shape, first in train.stretches(at, np.random.default_rng(0)):
                self.assertLessEqual(shape[0], 512)
                self.assertEqual(len(first), shape[1])
                seen.extend(rows)
            self.assertEqual(sorted(seen), list(range(len(at))))     # every row once
            lengths = np.diff(np.append(np.flatnonzero(at % 512 == 0), len(at)))
            self.assertEqual(lengths.max(), 512)

    def test_the_usual_stretch_is_unchanged(self):
        with mock.patch.object(train, "STRETCH", train.STRETCH), mock.patch.object(train, "TOGETHER", train.TOGETHER):
            train.set_stretch(128)
            self.assertEqual((train.STRETCH, train.TOGETHER), (128, 2048))


if __name__ == "__main__":
    unittest.main()
