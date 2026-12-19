import unittest

import numpy as np

from bot import fight, grow_moves
from bot.compare import winner
from bot.model import Fast
from tests.test_grow_moves import old_network, to_new


class CompareTests(unittest.TestCase):
    def test_clear_cpu_result_decides(self):
        self.assertEqual(winner(((.5, .03), (.2, .03)), (-.4, .03)), 0)
        self.assertEqual(winner(((.2, .03), (.5, .03)), (.4, .03)), 1)

    def test_duel_decides_when_cpu_cannot(self):
        self.assertEqual(winner(((.5, .03), (.48, .03)), (-.4, .03)), 1)

    def test_odds_give_the_share(self):
        rng = np.random.default_rng(0)
        net = grow_moves.grow(old_network(), -20)
        rows = to_new(rng.normal(size=(500, grow_moves.old_obs(9))).astype(np.float32))
        frames = rng.integers(0, fight.FRAMES, (500, 2))
        net["button.bias"][9:] = grow_moves.odds(net, rows, frames, 0.10)
        picks = Fast(net).act(np.tile(rows, (40, 1)), np.tile(frames, (40, 1)), rng)[1]
        self.assertAlmostEqual((picks >= 9).mean(), 0.10, delta=0.01)


if __name__ == "__main__":
    unittest.main()
