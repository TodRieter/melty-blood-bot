import unittest

import numpy as np
import torch

from bot import fight
from bot.model import Fast, Policy, widen


class TimingTests(unittest.TestCase):
    def test_stun_hitstop_and_frames_into_the_move_for_both_players_own_first(self):
        players = np.zeros((2, fight.WORDS), np.int32)
        players[0, [fight.STUN, fight.FREEZE, fight.IN_MOVE]] = 18, 10, 300       # being hit: long past the cap of 120
        players[1, fight.IN_MOVE] = 30
        np.testing.assert_allclose(fight.timing(players, 0), [0.6, 10 / 15, 2.0, 0, 0, 0.5])
        np.testing.assert_allclose(fight.timing(players, 1), [0, 0, 0.5, 0.6, 10 / 15, 2.0])

    def test_a_network_from_before_plays_the_same_and_a_widened_one_starts_out_the_same(self):
        old_size = fight.OBS + fight.NOTES + fight.MORE
        state = Policy(old_size, (32, 16), False, memory=8).state_dict()
        obs = np.random.default_rng(0).normal(size=(2, old_size + fight.TIMING)).astype(np.float32)
        obs[:, fight.OBS - 1] = (0, 1)
        frames = np.zeros((2, 2), np.int64)
        before = Fast(state)(obs[:, :old_size], frames)
        for net in (Fast(state), Fast(widen(state, old_size + fight.TIMING))):
            for a, b in zip(before, net(obs, frames)):
                np.testing.assert_allclose(a, b, atol=1e-5)


if __name__ == "__main__":
    unittest.main()
