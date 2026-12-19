"""Blocking as one choice that lasts, and starting fights under pressure."""
import unittest

import numpy as np
import torch

import mbenv
from bot import fight, grow_moves, styles, train
from bot.model import Fast, Policy

HIGH, LOW = (fight.NAMES_OF_BUTTONS.index(name) for name in ("block high", "block low"))


class ChoiceTests(unittest.TestCase):
    def test_holds_back_with_no_button_whatever_the_direction(self):
        for right, back, low in ((1, 4, 1), (0, 6, 3)):
            for direction in range(fight.DIRECTIONS):
                self.assertEqual(list(fight.ENCODED[right, direction, HIGH]), [mbenv.pad(back)] * 4)
                self.assertEqual(list(fight.ENCODED[right, direction, LOW]), [mbenv.pad(low)] * 4)

    def test_old_choices_keep_their_numbers(self):
        self.assertEqual((HIGH, LOW), (27, 28))


class GaugeTests(unittest.TestCase):
    def test_meter_and_moon_of_both_players(self):
        rows = np.zeros((2, fight.WORDS), np.int32)
        rows[0, fight.METER], rows[1, fight.METER], rows[1, fight.MOON] = 12000, 30000, 10000
        own, other = fight.gauges(rows, 0)[:5], fight.gauges(rows, 0)[5:]
        np.testing.assert_allclose(own, [1.2, 1, 0, 0, 0])
        np.testing.assert_allclose(other, [3, 1, 1, 1, 1])
        np.testing.assert_allclose(fight.gauges(rows, 1), [*other, *own])


class CommitTests(unittest.TestCase):
    def setUp(self):
        self.hold = fight.Commit()

    def test_a_block_lasts_and_ignores_other_choices(self):
        done = [self.hold.take(0, 0, LOW)] + [self.hold.take(0, 1, 3) for _ in range(fight.BLOCK_FOR)]
        self.assertEqual([b for _, b in done], [LOW] * fight.BLOCK_FOR + [3])

    def test_the_other_player_stays_free(self):
        self.hold.take(0, 0, HIGH)
        self.assertEqual((self.hold.free(0), self.hold.free(1)), (False, True))
        self.assertEqual(self.hold.take(1, 2, 5), (2, 5))

    def test_clear(self):
        self.hold.take(0, 0, HIGH)
        self.hold.clear()
        self.assertTrue(self.hold.free(0))


class GrowTests(unittest.TestCase):
    def old(self, buttons):
        inputs = grow_moves.old_obs(buttons)
        torch.manual_seed(0)
        state = Policy(inputs, (32, 16), False).state_dict()
        state["button.weight"], state["button.bias"] = torch.randn(buttons, 16), torch.randn(buttons)
        return state

    def test_a_27_choice_network_plays_the_same(self):
        old = self.old(27)
        new = grow_moves.grow(old, -20)
        target = grow_moves.columns(27).numpy()
        rng = np.random.default_rng(0)
        x = np.zeros((5, fight.OBS), np.float32)
        x[:, target] = rng.normal(size=(5, len(target)))
        frames = np.zeros((5, 2), np.int64)
        before, after = Fast(old)(x[:, target], frames), Fast(new)(x, frames)
        np.testing.assert_allclose(before[0], after[0], atol=1e-4)
        np.testing.assert_allclose(before[1], after[1][:, :27], atol=1e-4)
        self.assertTrue((after[1][:, 27:] == -20).all())


class PressureTests(unittest.TestCase):
    def record(self, one, two, gap):
        rows = np.zeros((2, fight.WORDS), np.int32)
        rows[:, fight.PATTERN] = one, two
        rows[1, fight.X] = gap
        return rows.ravel()

    def test_attacked_up_close_or_getting_up(self):
        self.assertTrue(fight.pressure(self.record(0, 5, 15000)))
        self.assertTrue(fight.pressure(self.record(251, 13, 15000)))
        self.assertTrue(fight.pressure(self.record(0, 593, 30000)))
        self.assertTrue(fight.pressure(self.record(17, 250, 15000)))

    def test_not_from_far_or_while_both_stand(self):
        self.assertFalse(fight.pressure(self.record(0, 5, 70000)))
        self.assertFalse(fight.pressure(self.record(0, 0, 15000)))


class StringTests(unittest.TestCase):
    def test_comes_close_then_attacks_in_a_row(self):
        rng = np.random.default_rng(0)
        obs = np.zeros(fight.OBS, np.float32)
        player = styles.Strings(rng)
        obs[styles.DISTANCE] = 0.8
        self.assertIn(player(obs, rng)[1], (0, fight.NAMES_OF_BUTTONS.index("dash")))
        obs[styles.DISTANCE] = 0.1
        pressed = [player(obs, rng)[1] for _ in range(60)]
        self.assertGreater(sum(b > 0 for b in pressed), 30)


class FakeGame:
    """Counts decisions; player 1 blocks for four of them. The reward is 1 a decision."""
    notes, full, lives = None, (1, 1), (1, 1)

    def __init__(self):
        self.commit, self.decisions, self.middles = fight.Commit(), 0, []

    def cpu(self, on):
        pass

    def reset(self, **_):
        self.decisions = 0
        self.commit.clear()
        return self.look()

    def look(self):
        return np.full((2, 3), self.decisions, np.float32), np.zeros((2, 2), np.int64)

    def record(self):
        return np.zeros(2 * fight.WORDS, np.int32)

    def under_pressure(self):
        return False

    def step(self, actions):
        for side, (d, b) in enumerate(actions):
            self.commit.take(side, d, b)
        self.decisions += 1
        return self.look(), (1.0, 1.0), False, None


class FakeNet:
    def act(self, obs, frames, rng):
        return np.zeros(2, int), np.array([LOW, 3]), np.zeros(2, np.float32), np.zeros(2, np.float32)

    def __call__(self, obs, frames):
        return None, None, np.zeros(2)


class CollectTests(unittest.TestCase):
    def test_a_block_is_one_choice_with_all_its_reward(self):
        kept = {}
        class Collector(train.Collector):
            def finish(self, track, last, data, *_):
                kept[len(kept)] = track
        collector = Collector(FakeGame(), np.random.default_rng(0))
        collector.start = lambda pool, net: (setattr(collector, "opponent", None), setattr(collector, "sides", (0, 1)),
                                             setattr(collector, "fresh", False), setattr(collector, "name", "self"),
                                             [setattr(collector, k, v) for k, v in zip(("obs", "frames"), collector.game.reset())])
        collector.collect(FakeNet(), [], 20)        # 4 decisions: 1 choice for the blocker, 4 for the other
        blocker, other = kept[0], kept[1]
        self.assertEqual([row[6] for row in blocker[:3]], [4.0, 4.0, 4.0])
        self.assertEqual([row[0][0] for row in blocker[:3]], [0, 4, 8])
        self.assertTrue(all(row[6] == 1.0 for row in other))


if __name__ == "__main__":
    unittest.main()
