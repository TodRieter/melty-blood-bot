"""Looking further ahead in training."""
import unittest

import numpy as np

from bot import fight, train
from bot.model import Policy


class AheadTests(unittest.TestCase):
    def credit(self, *sight):
        """What a choice is credited with for a round won 10 seconds later, if no position is expected to win."""
        data = {key: [] for key in ("obs", "frames", "direction", "button", "logp", "adv", "ret", "value")}
        train.Collector.finish([[0, 0, 0, 0, 0, 0.0, 1.0 * (i == 150)] for i in range(151)], 0.0, data, *sight)
        return data["adv"][0]

    def test_it_is_credited_for_what_comes_later(self):
        self.assertLess(self.credit(), 0.001)
        self.assertGreater(self.credit(train.AHEAD_GAMMA, train.AHEAD_LAMBDA), 0.03)

    def test_warming_up_changes_the_worth_but_no_choice(self):
        import torch
        torch.manual_seed(0)
        policy, rng = Policy(fight.OBS, reads_list=False), np.random.default_rng(0)
        obs, frames = rng.normal(size=(3000, fight.OBS)).astype(np.float32), np.zeros((3000, 2), int)
        look = lambda: [part.detach() for part in policy(torch.as_tensor(obs), torch.as_tensor(frames))]
        before = look()
        data = {"obs": obs, "frames": frames, "ret": np.full(3000, 2.0, np.float32), "value": before[2].numpy()}
        for _ in range(8):
            train.warm_up(policy, data)
        after = look()
        self.assertTrue(torch.equal(before[0], after[0]) and torch.equal(before[1], after[1]))
        self.assertLess(abs(float(after[2].mean()) - 2), 0.3)


if __name__ == "__main__":
    unittest.main()
