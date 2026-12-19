"""Throw drill: short exchanges right next to an opponent that blocks."""
import unittest
from unittest import mock

import numpy as np
import torch

import mbenv
from bot import fight, styles, train
from tools import drill


class StartTests(unittest.TestCase):
    def game(self):
        game = object.__new__(fight.Fight)
        game.env, game.rng = mock.Mock(), np.random.default_rng(0)
        game.middles, game.middle_chance, game.meter_chance = [8], 0.4, 0.0
        game.with_cpu, game.commit, game.history = False, fight.Commit(), np.zeros((2, 4, 40))
        game.max_decisions, game.full = 900, [100, 100]
        for name in ("hush", "mend", "observe"):
            setattr(game, name, mock.Mock(return_value=None))
        game.life = lambda side: 100
        return game

    def test_starts_close_and_is_short(self):
        game = self.game()
        for _ in range(20):
            game.reset(close=True)
            self.assertIn(game.env.load.call_args.args[0], fight.CLOSE)
            self.assertEqual(game.limit, fight.DRILL)
        game.reset(middle=False)
        self.assertEqual((game.env.load.call_args.args[0], game.limit), (fight.START, 900))

    def test_the_slots_are_nobody_elses(self):
        self.assertFalse(set(fight.CLOSE) & ({fight.START, 62} | set(fight.MIDDLES)))

    def test_time_up_in_a_drill_is_a_cut_not_a_win(self):
        for limit, done_at, cut in ((3, 3, True), (900, 900, False)):
            game = self.game()
            game.limit, game.decisions, game.lives, game.inputs = limit, limit - 1, [100, 100], np.zeros((4, 2), np.uint32)
            game.max_decisions, game.played = 900, []
            game.env.run.return_value = (None, 0)
            game.record = lambda: np.zeros(2 * fight.WORDS, np.int32)
            game.life = lambda side: (100, 90)[side]
            _, reward, done, info = game.step([(0, 0), (0, 0)])
            self.assertTrue(done)
            self.assertEqual(info["cut"], cut)
            self.assertAlmostEqual(reward[0], 0.1 if cut else 0.4)
            self.assertEqual(info["winner"], None if cut else 0)


class CollectTests(unittest.TestCase):
    def test_several_exchanges_in_a_row_against_the_blocker(self):
        game = mock.Mock(notes=None)
        game.reset.return_value = (0, 0)
        c = train.Collector(game, np.random.default_rng(0))
        c.practice = True
        with mock.patch.object(train, "choose_opponent", return_value=("turtle", "t")) as choose:
            for _ in range(train.EXCHANGES):
                c.start([], None)
        self.assertEqual(choose.call_count, 1)
        self.assertTrue(all(call.kwargs["close"] for call in game.reset.call_args_list))
        with mock.patch.object(train, "choose_opponent", return_value=("self", None)):
            c.start([], None)
        self.assertFalse(game.reset.call_args.kwargs["close"])

    def test_a_cut_fight_goes_on_in_the_value(self):
        class Net:
            act = lambda self, *a: (np.zeros(2, int), np.zeros(2, int), np.zeros(2), np.zeros(2))
            __call__ = lambda self, *a: (None, None, np.array([0.7, 0.7]))
        for cut, value in ((True, 0.7), (False, 0.0)):
            c = train.Collector.__new__(train.Collector)
            c.fresh, c.sides, c.side, c.opponent, c.rng, c.name = False, [0], 0, None, None, "x"
            c.obs = c.frames = np.zeros((2, 4)); c.start_lives = c.full = [1, 1]
            c.game = mock.Mock(commit=fight.Commit())
            c.advance = lambda a: (c.obs, c.frames, [0, 0], True, {"cut": cut, "winner": None, "ko": False, "decisions": 1, "lives": [1, 1]})
            got = []
            c.finish = lambda track, last, data, *_: got.append(last)
            c.collect(Net(), None, 1)
            self.assertEqual(got, [value])


class OddsTests(unittest.TestCase):
    def test_share_only_where_it_works_and_never_less_than_now(self):
        odds = np.full((3, len(fight.BUTTONS)), 1 / len(fight.BUTTONS))
        odds[2] = 0
        odds[2, drill.THROW], odds[2, 0] = 0.9, 0.1
        got = drill.wanted(odds, np.array([True, False, True]), np.array([False, True, False]))
        np.testing.assert_allclose(got.sum(1), 1)
        self.assertAlmostEqual(got[0, drill.THROW], 0.20)
        self.assertAlmostEqual(got[1, drill.HEAT], 0.05)
        self.assertAlmostEqual(got[1, drill.THROW], odds[1, drill.THROW] * 0.95 / (1 - 1 / len(fight.BUTTONS)))
        np.testing.assert_allclose(got[2], odds[2])

    def test_the_network_learns_the_moments_and_keeps_the_rest(self):
        from bot.model import Policy
        torch.manual_seed(0)
        rng = np.random.default_rng(0)
        policy = Policy(reads_list=False).state_dict()
        obs = rng.normal(0, 1, (4000, fight.OBS)).astype(np.float32)
        throw = rng.random(4000) < 0.2
        obs[throw, :20] += 2           # real moments differ in many values at once
        _, report = drill.teach(policy, obs, np.zeros((4000, 2), np.int64), throw, np.zeros(4000, bool), steps=400)
        there, elsewhere = report["throw odds where it works"][1], report["throw odds elsewhere"][1]
        self.assertGreater(there, 2.5 * elsewhere)
        self.assertLess(report["other choices changed"], 0.1)

    def test_trying_leaves_the_fight_as_it_was(self):
        game = mock.Mock(lives=[5, 6], decisions=7, history=np.ones(3), seen=[1], played=[1, 2], inputs=np.zeros(2))
        game.commit = fight.Commit()
        game.commit.going, game.commit.left = [(0, 27), None], [2, 0]
        record = np.zeros(2 * fight.WORDS, np.int32)
        game.record = lambda: record

        def step(actions):
            game.lives, game.decisions = [1, 1], 99
            game.history += 1
            game.commit.left[0] = 0
            game.played.append(3)
            record[fight.PATTERN] = 56
        game.step = step
        self.assertTrue(drill.works(game, 0, drill.THROW, (0, 28), train.THROWN))
        self.assertEqual((game.lives, game.decisions, game.history.tolist(), game.commit.left, game.played),
                         ([5, 6], 7, [1, 1, 1], [2, 0], [1, 2]))
        game.env.load.assert_called_once_with(drill.TRY)


class FadeTests(unittest.TestCase):
    def test_the_bonus_can_stay_for_a_first_part(self):
        self.assertEqual(train.fade(0.9, steady=True), 1)
        self.assertEqual(train.fade(0.9), 0)


if __name__ == "__main__":
    unittest.main()
