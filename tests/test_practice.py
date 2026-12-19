"""Practice for throws and heat: an opponent that blocks, starts with a full meter, and a small bonus that fades."""
import unittest
from unittest import mock

import numpy as np

import mbenv
from bot import fight, styles, train


class TurtleTests(unittest.TestCase):
    def choices(self, distance, height=0.0):
        rng, player = np.random.default_rng(0), None
        obs = np.zeros(fight.OBS, np.float32)
        obs[styles.DISTANCE], obs[styles.DISTANCE + 1] = distance, height
        player = styles.Turtle(rng)
        return [fight.NAMES_OF_BUTTONS[player(obs, rng)[1]] for _ in range(400)]

    def test_blocks_most_of_the_time_low_on_the_ground_high_against_jumps(self):
        self.assertGreater(self.choices(0.1).count("block low") / 400, 0.6)
        self.assertGreater(self.choices(0.1, 0.5).count("block high") / 400, 0.6)
        self.assertGreater(self.choices(0.1, -0.5).count("block high") / 400, 0.6)

    def test_now_and_then_attacks_so_standing_next_to_it_is_not_free(self):
        self.assertGreater(sum(name in "ABC" for name in self.choices(0.1)), 10)


class MeterTests(unittest.TestCase):
    def test_both_players_get_a_meter_for_heat_and_the_view_is_renewed(self):
        game = object.__new__(fight.Fight)
        game.rng, game.env, game._peek, game._shift = np.random.default_rng(0), mock.Mock(), mock.Mock(), 0
        for _ in range(20):
            game.fill_meters()
        at = {call.args[0] for call in game._peek.write.call_args_list}
        self.assertEqual(at, {mbenv.PLAYER + s * mbenv.PLAYER_BYTES + a for s in (0, 1) for a in (0xA0, 0xA4)})
        values = [int.from_bytes(call.args[1], "little") for call in game._peek.write.call_args_list]
        self.assertTrue(all(10000 <= v <= 40000 for v in values))
        self.assertEqual(game.env.view.call_count, 20)


class BonusTests(unittest.TestCase):
    def test_once_when_a_throw_lands_or_heat_starts(self):
        bonus = train.Bonus()
        got = [bonus.give((move, 0)) for move in (0, 55, 56, 57, 57, 0, 75, 76, 0, 56)]
        self.assertEqual([row[0] > 0 for row in got], [False, False, True, False, False, False, True, False, False, True])
        self.assertTrue(all(row[1] == 0 for row in got))

    def test_fades_to_nothing_before_the_end(self):
        self.assertEqual(train.fade(0), 1)
        self.assertAlmostEqual(train.fade(0.3), 0.5)
        self.assertEqual([train.fade(x) for x in (0.6, 0.8, 1.0)], [0, 0, 0])


class ShareTests(unittest.TestCase):
    def test_the_practice_opponent_only_appears_when_asked_for(self):
        rng = np.random.default_rng(0)
        names = lambda **k: [train.choose_opponent(rng, ["p"], None, False, ["a"], **k)[0] for _ in range(20000)]
        self.assertNotIn("turtle", names())
        self.assertAlmostEqual(names(practice=True).count("turtle") / 20000, 0.12, delta=0.01)


if __name__ == "__main__":
    unittest.main()
