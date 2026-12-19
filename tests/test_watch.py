"""Watching two bots: both players are given inputs, each from its own network."""
import unittest
from unittest import mock

import numpy as np

import mbenv
from bot import fight, play


def game_at(x0, x1):
    game = play.Game.__new__(play.Game)
    game.env, game.frame, game.commit = mock.Mock(), 100, fight.Commit()
    game._record = np.zeros(2 * fight.WORDS, np.int32)
    game._record[fight.X], game._record[fight.WORDS + fight.X] = x0, x1
    game.history = np.zeros((2, fight.HISTORY, fight.HISTORY_ROW), np.float32)
    game.decisions, game.max_decisions = 0, 900
    game.take = mock.Mock()
    return game


class ActTests(unittest.TestCase):
    def given(self, game):
        return game.env.give.call_args[0][1]

    def test_against_you_player_1_gets_nothing(self):
        game = game_at(0, 1000)
        game.act({play.BOT: (1, 1)})
        self.assertTrue((self.given(game)[:, 0] == mbenv.pad()).all())
        self.assertTrue((self.given(game)[:, 1] == fight.ENCODED[0, 1, 1]).all())

    def test_two_bots_each_face_the_other(self):
        for x0, x1, right in ((0, 1000, (1, 0)), (1000, 0, (0, 1))):
            game = game_at(x0, x1)
            game.act({0: (1, 1), 1: (1, 2)})
            self.assertTrue((self.given(game)[:, 0] == fight.ENCODED[right[0], 1, 1]).all())
            self.assertTrue((self.given(game)[:, 1] == fight.ENCODED[right[1], 1, 2]).all())


class SwitchTests(unittest.TestCase):
    def test_ctrl_0_is_the_switch(self):
        self.assertTrue(play.watch_key(lambda key: key in {play.CTRL, ord("0")}, True))
        self.assertTrue(play.watch_key(lambda key: key in {play.CTRL, play.NUMPAD}, True))
        self.assertFalse(play.watch_key(lambda key: key == ord("0"), True))
        self.assertFalse(play.watch_key(lambda key: True, False))

    def test_players_the_bots_have(self):
        self.assertEqual(play.seats(False), (1,))
        self.assertEqual(play.seats(True), (0, 1))


if __name__ == "__main__":
    unittest.main()
