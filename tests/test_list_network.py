import unittest

import numpy as np
import torch

from bot import fight, moves
from bot.model import EMBED, Fast, NEAR, Policy, with_list

ROWS = 2 * moves.LENGTH


def inputs(n, rng, filled=None):
    """Random observations with each player's list filled to a random length."""
    obs = np.zeros((n, fight.SEEN), np.float32)
    obs[:, :fight.OBS] = rng.normal(size=(n, fight.OBS))
    rows = np.zeros((n, ROWS, moves.FEATURES), np.float32)
    for i in range(n):
        for at in (0, moves.LENGTH):
            k = int(rng.integers(0, moves.LENGTH + 1)) if filled is None else filled
            rows[i, at:at + k] = rng.random((k, moves.FEATURES))
            rows[i, at:at + k, 0] = 1
    obs[:, fight.OBS:] = rows.reshape(n, -1)
    frames = rng.integers(0, fight.FRAMES, (n, 2 + ROWS))
    return obs, frames


class ListNetworkTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.rng = np.random.default_rng(0)
        self.net = Policy()

    def without_list(self):
        state = self.net.state_dict()
        old = {k: v for k, v in state.items() if not k.startswith(("entry", "ask"))}
        old["body.0.weight"] = state["body.0.weight"][:, :fight.OBS + 2 * EMBED]
        return old

    def test_fast_matches_torch(self):
        for filled in (None, 0, 1, moves.LENGTH):
            obs, frames = inputs(16, self.rng, filled)
            with torch.no_grad():
                a = self.net(torch.tensor(obs), torch.tensor(frames))
            fast = Fast(self.net.state_dict())
            for rows in (slice(0, 16), slice(3, 5)):
                for x, y in zip(a, fast(obs[rows], frames[rows])):
                    np.testing.assert_allclose(x.numpy()[rows], y, atol=2e-4)

    def test_adding_the_list_changes_nothing_at_first(self):
        obs, frames = inputs(32, self.rng)
        old = self.without_list()
        for x, y in zip(Fast(old)(obs, frames), Fast(with_list(old))(obs, frames)):
            np.testing.assert_allclose(x, y, atol=1e-5)
        self.net.load_state_dict(with_list(old))       # and it fits the trainer's network

    def test_it_can_learn_from_an_old_move(self):
        """The answer depends only on a move 40 entries back: was it blocked?"""
        net = Policy()
        net.load_state_dict(with_list(self.without_list()))
        best = torch.optim.Adam(net.parameters(), lr=1e-3)
        obs, frames = inputs(512, self.rng, filled=60)
        rows = obs[:, fight.OBS:].reshape(512, ROWS, moves.FEATURES)
        answer = self.rng.integers(0, 2, 512)
        rows[:, :, 7] = 0
        rows[:, 40, 7] = answer
        obs[:, :fight.OBS] = 0
        x, f, y = torch.tensor(obs), torch.tensor(frames), torch.tensor(answer)
        for _ in range(150):
            loss = torch.nn.functional.cross_entropy(net(x, f)[0][:, :2], y)
            best.zero_grad(); loss.backward(); best.step()
        self.assertLess(loss.item(), 0.2)

    def test_training_reaches_every_part(self):
        net = Policy()
        net.load_state_dict(with_list(self.without_list()))
        best = torch.optim.Adam(net.parameters(), lr=1e-3)
        before = {k: v.clone() for k, v in net.state_dict().items()}
        obs, frames = (torch.tensor(v) for v in inputs(64, self.rng))
        for _ in range(3):
            out = net(obs, frames)
            loss = sum(o.pow(2).mean() for o in out)
            best.zero_grad(); loss.backward(); best.step()
        for name in ("entry.weight", "ask.weight"):
            self.assertFalse(torch.equal(before[name], net.state_dict()[name]), name)


if __name__ == "__main__":
    unittest.main()
