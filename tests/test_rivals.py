"""The opponents and inputs added for the bot that starts anew (2026-12-17)."""
import pathlib
import sys
import unittest

import numpy as np

from bot import fight, styles, train
from bot.model import Fast, Policy, more_buttons, widen

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "tools"))
import learn_player as you

AT = {name: at for at, name in enumerate(fight.NAMES_OF_BUTTONS)}


class Still:
    """A network that always walks."""
    def act(self, obs, frames, rng, lean=None):
        return np.array([1]), np.array([0]), np.zeros(1), np.zeros(1)


def record(apart=15000, mine=0, other=0, height=0):
    rows = np.zeros((2, fight.WORDS), np.int32)
    rows[1, fight.X], rows[0, fight.PATTERN], rows[1, fight.PATTERN], rows[1, fight.Y] = apart, mine, other, height
    return rows.ravel()


class PunisherTests(unittest.TestCase):
    def player(self, careful=1.0):
        one = styles.Punisher(Still(), np.random.default_rng(0), 0)
        one.late, one.careful, one.shields, one.waits = 2, careful, 0.0, 0.0
        return one

    def go(self, one, *args, **more):
        return one(np.zeros(1), np.zeros(2, int), record(*args, **more), np.random.default_rng(0))

    def test_it_blocks_then_hits_back(self):
        one = self.player()
        self.assertEqual(self.go(one, other=200), (1, 0))                       # not seen yet
        self.assertEqual(self.go(one, other=200)[1], AT["block low"])
        self.assertIn(self.go(one, other=200)[1], [AT[n] for _, n in one.STARTS])  # it missed: now hit
        self.assertTrue(one.open)

    def test_high_for_attacks_from_the_air(self):
        one = self.player()
        self.go(one, other=8, height=-5000)
        self.assertEqual(self.go(one, other=8, height=-5000)[1], AT["block high"])

    def test_it_learns_which_attack_reaches(self):
        styles.Punisher.tries = {}
        one, good, chosen = self.player(), 4, []
        for _ in range(400):
            at = one.pick(12, 1)
            rows = one.tries[12, 1]
            rows[at][1] += 1
            rows[at][0] += at == good
            chosen.append(at)
        self.assertGreater(np.mean(np.array(chosen[-100:]) == good), 0.6)
        styles.Punisher.tries = {}

    def test_nobody_attacks_so_the_network_plays(self):
        self.assertEqual(self.go(self.player()), (1, 0))


class MixTests(unittest.TestCase):
    def test_you_only_play_your_character(self):
        rng, rivals = np.random.default_rng(0), {"bot": ("bot", None), "you": ("you", 15)}
        for _ in range(300):
            name, player, seat = train.choose_rival(rng, ["old"], None, rivals, 1.0, [12, 15])
            self.assertEqual(seat, 1 if name in ("you", "cpu") else None)
        self.assertNotIn("you", {train.choose_rival(rng, [], None, rivals, 1.0, [12, 20])[0] for _ in range(300)})

    def test_shares_add_up(self):
        for mix in (train.EARLY, train.LATER):
            self.assertAlmostEqual(sum(mix.values()), 1.0)
        self.assertEqual(set(train.EARLY), set(train.LATER))


class NetworkTests(unittest.TestCase):
    def test_an_older_network_plays_the_same_with_more_to_see_and_do(self):
        import torch
        torch.manual_seed(0)
        old = Policy(fight.OBS, reads_list=False, buttons=31).state_dict()
        obs = np.random.default_rng(0).normal(size=(50, fight.OBS + fight.NOTES + fight.MORE)).astype(np.float32)
        frames = np.zeros((50, 2), int)
        grown = more_buttons(widen(old, obs.shape[1]), -20)
        a, b = Fast(old)(obs, frames), Fast(grown)(obs, frames)
        np.testing.assert_allclose(a[0], b[0], atol=1e-4)
        np.testing.assert_allclose(a[1], b[1][:, :31], atol=1e-4)
        self.assertEqual(Policy.like(old).button.out_features, 31)

    def test_heat_and_four_bars_are_seen(self):
        rows = np.zeros((2, fight.WORDS), np.int32)
        rows[1, fight.HEAT_LEFT], rows[0, fight.METER], rows[0, fight.HEALTH_KEPT], rows[0, fight.HEALTH] = 5000, 40000, 9000, 8000
        np.testing.assert_allclose(fight.more(rows, 0), [0, 1, 0.1, 0.5, 0, 0], atol=1e-6)
        np.testing.assert_allclose(fight.more(rows, 1), [0.5, 0, 0, 0, 1, 0.1], atol=1e-6)


class YouTests(unittest.TestCase):
    CONTROLS = {0: fight.A, 1: fight.B, 6: fight.D, 11: fight.B | fight.C}

    def read(self, inputs, other=0, right=True):
        """inputs: (direction, raw) a frame, the first 16 before the only decision."""
        rows = np.zeros((1, 2, fight.WORDS), np.int32)
        rows[0, 1, fight.X], rows[0, 1, fight.PATTERN] = 10000 if right else -10000, other
        pads = [(i, d, raw) for i, (d, raw) in enumerate(inputs + [inputs[-1]] * 12)]
        direction, button = you.choices(np.array(pads), [len(inputs) - 5], rows, self.CONTROLS)[0]
        return direction, fight.NAMES_OF_BUTTONS[button]

    def test_what_was_pressed(self):
        rest = [(5, 0)] * 16
        self.assertEqual(self.read(rest + [(5, 0), (5, 1), (5, 1), (5, 0)])[1], "A")
        self.assertEqual(self.read(rest + [(2, 2)] * 4), (3, "hold B"))
        self.assertEqual(self.read(rest + [(6, 0), (6, 2048), (6, 2048), (6, 0)]), (1, "B+C"))
        self.assertEqual(self.read(rest[:10] + [(2, 0)] * 2 + [(3, 0)] * 2 + [(6, 0)] * 2 + [(6, 1), (6, 1), (6, 0), (6, 0)])[1], "236A")

    def test_blocking_needs_an_attack(self):
        back = [(5, 0)] * 16 + [(1, 0)] * 4
        self.assertEqual(self.read(back, other=200)[1], "block low")
        self.assertEqual(self.read(back)[1], "no button")

    def test_facing_left(self):
        self.assertEqual(self.read([(5, 0)] * 16 + [(4, 0)] * 4, right=False)[0], 1)      # forward


if __name__ == "__main__":
    unittest.main()
