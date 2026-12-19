"""A batch must not end in the middle of a block: the block's reward would be cut off."""
import unittest
from unittest import mock

import numpy as np

from bot import fight, train


class FakeNet:
    def act(self, obs, frames, rng):
        return np.zeros(2, int), np.full(2, fight.BLOCKS[0]), np.zeros(2), np.zeros(2)

    def __call__(self, obs, frames):
        return None, None, np.zeros(2)


class BatchTests(unittest.TestCase):
    def test_a_block_is_finished_before_the_batch_ends(self):
        for want in (1, 2, 3):
            c = train.Collector.__new__(train.Collector)
            c.fresh, c.sides, c.opponent, c.rng = False, [0], None, None
            c.obs = np.zeros((2, 4)); c.frames = np.zeros((2, 4))
            c.game = mock.Mock(commit=fight.Commit(), record=lambda: np.zeros(2 * fight.WORDS, np.int32))

            def advance(actions):
                for side in (0, 1):
                    c.game.commit.take(side, *actions[side])
                return c.obs, c.frames, [1.0, 1.0], False, {}

            c.advance = advance
            got = []
            c.finish = lambda track, last, data, *_: got.extend(track)
            c.collect(FakeNet(), None, want)
            self.assertEqual([row[6] for row in got], [float(fight.BLOCK_FOR)] * want)


if __name__ == "__main__":
    unittest.main()
