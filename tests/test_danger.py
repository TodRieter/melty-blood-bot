import pathlib
import tempfile
import unittest

import numpy as np
import torch

from bot import fight, reads, train
from bot.model import Fast, Policy, with_danger

SIZE = fight.OBS + fight.NOTES + fight.MORE + fight.TIMING + fight.SHOTS
STAND, HIT, BLOCK = 0, 600, 17


class LabelTests(unittest.TestCase):
    def test_an_attack_reaching_it_soon_hit_or_blocked(self):
        moves = [STAND] * 12 + [HIT, HIT, STAND, STAND, BLOCK, BLOCK] + [STAND] * 12
        got = reads.danger(moves, over=False)
        self.assertEqual(got[12 - reads.DANGER:12], [1] * reads.DANGER)       # the last DANGER decisions before the hit
        self.assertEqual(got[0:12 - reads.DANGER], [0] * (12 - reads.DANGER))
        self.assertEqual(got[12:16], [1, 1, 1, 1])                           # the block follows within DANGER
        self.assertEqual(got[-reads.DANGER:], [-1] * reads.DANGER)            # cut off: nobody knows
        self.assertEqual(reads.danger(moves, over=True)[-reads.DANGER:], [0] * reads.DANGER)


class HeadTests(unittest.TestCase):
    def test_an_older_network_gets_the_head_and_plays_the_same(self):
        state = Policy(SIZE, (32, 16), False, memory=8).state_dict()
        self.assertNotIn("danger.weight", state)
        grown = with_danger(state)
        policy = Policy.like(grown)
        policy.load_state_dict(grown)
        self.assertEqual(policy.danger.weight.shape, (1, 16))
        obs = np.random.default_rng(0).normal(size=(3, SIZE)).astype(np.float32)
        obs[:, fight.OBS - 1] = (0, 1, 0)
        frames = np.zeros((3, 2), np.int64)
        for a, b in zip(Fast(state)(obs, frames), Fast(grown)(obs, frames)):
            np.testing.assert_allclose(a, b, atol=1e-6)
        Policy.like(state).load_state_dict(state)          # without it, as before

    def test_it_learns_to_see_an_attack_coming(self):
        torch.manual_seed(0)
        rng = np.random.default_rng(0)
        policy = Policy.like(with_danger(Policy(SIZE, (32, 16), False, memory=8).state_dict()))
        optimizer = torch.optim.Adam(policy.parameters(), lr=1e-3)
        n = 2048
        obs = rng.normal(size=(n, SIZE)).astype(np.float32)
        coming = (obs[:, SIZE - fight.SHOTS + 1] > 0.5).astype(np.int64)       # their nearest shot is an attack
        data = {"obs": obs, "frames": np.zeros((n, 2), np.int64), "direction": rng.integers(0, 9, n),
                "button": rng.integers(0, len(fight.BUTTONS), n), "logp": np.full(n, -4.0, np.float32),
                "adv": np.zeros(n, np.float32), "ret": np.zeros(n, np.float32),
                "value": np.zeros(n, np.float32), "mask": np.ones(n, bool), "at": np.arange(n) % 128,
                "memory": np.zeros((n, 8), np.float32), "next": np.full(n, -1), "danger": coming}
        first = train.update(policy, optimizer, data)["warned"]
        for _ in range(200):            # one step each: the made-up choices stop every update after its first pass (MAX_KL)
            last = train.update(policy, optimizer, data)["warned"]
        self.assertGreater(last, first + 0.2)           # 0: no better than knowing how often it happens


class RunTests(unittest.TestCase):
    def test_a_run_without_the_head_carries_on_with_it(self):
        from tests.test_train_loop import LoopTests
        with tempfile.TemporaryDirectory() as name:
            folder, start = pathlib.Path(name) / "run", pathlib.Path(name) / "start"
            start.mkdir()
            old = Policy(SIZE, (64, 32), False, memory=8)
            torch.save({"policy": old.state_dict(), "pool": [old.state_dict()], "obs": fight.OBS}, start / "latest.pt")
            go = lambda *more: LoopTests().run_training(folder, [], more=["--unjudged", *more])
            go("--notes", "--start", str(start))
            self.assertNotIn("danger.weight", torch.load(folder / "latest.pt", weights_only=False)["policy"])
            go("--danger")
            saved = torch.load(folder / "latest.pt", weights_only=False)
            self.assertIn("danger.weight", saved["policy"])
            self.assertEqual(len(saved["optimizer"]["param_groups"]), 2)
            go("--danger")                                  # and again, from a save that has it
            go()                                            # without the flag it keeps the head, unused
            self.assertIn("danger.weight", torch.load(folder / "latest.pt", weights_only=False)["policy"])


if __name__ == "__main__":
    unittest.main()
