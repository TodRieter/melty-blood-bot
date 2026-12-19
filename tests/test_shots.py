import unittest

import numpy as np

from bot import fight
from bot.model import Fast, Policy, widen

F = fight.SHOT_FEATURES


def players(x0, x1, y0=0, y1=0):
    rows = np.zeros((2, fight.WORDS), np.int32)
    rows[:, fight.X] = x0, x1
    rows[:, fight.Y] = y0, y1
    return rows


def slot(out, i):
    return out[i * F:(i + 1) * F]


class ShotTests(unittest.TestCase):
    def test_the_other_players_attacks_come_first_then_the_nearest_of_theirs_then_own(self):
        # (owner, pattern, x, y, vx, vy, attack, frames out)
        objects = [(1, 20, 1000, 0, 0, 0, 0, 5),            # their harmless effect, right next to player 0
                   (1, 216, 90000, 0, -3000, 0, 1, 12),     # their beam, far away but an attack
                   (0, 300, 20000, 0, 2000, 0, 1, 3),       # player 0's own shot
                   (1, 21, 50000, 0, 0, 0, 0, 200)]         # another harmless one of theirs
        out = fight.shots(objects, players(0, 100000), 0, (5, 15))
        self.assertEqual(len(out), fight.SHOTS)
        beam = slot(out, 0)
        np.testing.assert_allclose(beam[:8], [1, 1, 0.9, 0, -3.0, 0, 0.2, 0.9], atol=1e-6)
        np.testing.assert_allclose(slot(out, 1)[:4], [1, 0, 0.01, 0])
        np.testing.assert_allclose(slot(out, 2)[:4], [1, 0, 0.5, 0])
        self.assertEqual(slot(out, 2)[6], 2.0)               # frames out capped at 120
        self.assertEqual(float(np.abs(slot(out, 3)).sum()), 0.0)
        own = slot(out, fight.THEIRS)
        np.testing.assert_allclose(own[:8], [1, 1, 0.2, 0, 2.0, 0, 0.05, 0.2])
        self.assertEqual(float(np.abs(slot(out, fight.THEIRS + 1)).sum()), 0.0)

    def test_seen_from_the_other_side_it_is_mirrored(self):
        objects = [(0, 300, 20000, 1000, 2000, 500, 1, 3)]
        out = fight.shots(objects, players(0, 100000, 0, 0), 1, (5, 15))
        np.testing.assert_allclose(slot(out, 0)[:8], [1, 1, 0.8, 0.01, -2.0, 0.5, 0.05, np.hypot(80000, 1000) / fight.POSITION])

    def test_every_shot_of_every_character_has_its_own_code(self):
        a = fight.shot_code(15, 216)
        self.assertEqual(len(a), fight.CODE)
        np.testing.assert_array_equal(a, fight.shot_code(15, 216))
        self.assertFalse(np.array_equal(a, fight.shot_code(15, 217)))
        self.assertFalse(np.array_equal(a, fight.shot_code(2, 216)))
        out = fight.shots([(1, 216, 9000, 0, 0, 0, 1, 1)], players(0, 100000), 0, (2, 15))
        np.testing.assert_array_equal(slot(out, 0)[F - fight.CODE:], a)

    def test_a_network_from_before_plays_the_same_and_a_widened_one_starts_out_the_same(self):
        old_size = fight.OBS + fight.NOTES + fight.MORE + fight.TIMING
        state = Policy(old_size, (32, 16), False, memory=8).state_dict()
        obs = np.random.default_rng(0).normal(size=(2, old_size + fight.SHOTS)).astype(np.float32)
        obs[:, fight.OBS - 1] = (0, 1)
        frames = np.zeros((2, 2), np.int64)
        before = Fast(state)(obs[:, :old_size], frames)
        for net in (Fast(state), Fast(widen(state, old_size + fight.SHOTS))):
            for a, b in zip(before, net(obs, frames)):
                np.testing.assert_allclose(a, b, atol=1e-5)

    def test_zoning_is_a_shot_attacking_from_a_distance(self):
        beam = (1, 216, 60000, 0, 0, 0, 1, 10)
        effect = (1, 20, 60000, 0, 0, 0, 0, 10)
        far, close = players(0, 100000).reshape(-1), players(0, 20000).reshape(-1)
        self.assertTrue(fight.zoning([effect, beam], far))
        self.assertFalse(fight.zoning([effect], far))
        self.assertFalse(fight.zoning([beam], close))


if __name__ == "__main__":
    unittest.main()
