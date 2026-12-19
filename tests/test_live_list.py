import unittest
from unittest import mock

import numpy as np

from bot import fight, play, watch


def filled(game):
    game.moves = fight.moves.MoveList()
    game.moves.add((1, 606), (9, 9), (0, 0), 0.1, (0, 0))
    game.history, game.life = np.ones((2, 1, 1)), lambda side: 10
    return game


class LiveListTests(unittest.TestCase):
    def test_play_starts_every_round_with_an_empty_list(self):
        game = filled(play.Game.__new__(play.Game))
        game.commit = fight.Commit()
        game.new_round()
        self.assertEqual(game.moves.entries, ([], []))

    def test_watch_starts_every_fight_with_an_empty_list(self):
        game = filled(watch.Live.__new__(watch.Live))
        game.env, game.take, game.observe = mock.Mock(), lambda: None, lambda: None
        game.reset()
        self.assertEqual(game.moves.entries, ([], []))


if __name__ == "__main__":
    unittest.main()
