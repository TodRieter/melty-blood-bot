import unittest

import numpy as np
import torch

from bot import fight
from bot.model import Fast, Policy, bigger, with_list, without_list


def inputs(n=32, width=fight.OBS):
    rng = np.random.default_rng(0)
    return rng.normal(size=(n, width)).astype(np.float32), rng.integers(0, fight.FRAMES, (n, 2 + 160))


class SizeTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.small = Policy(widths=(512, 256), reads_list=False)
        with torch.no_grad():
            for head in (self.small.direction, self.small.button):
                head.weight.mul_(100)

    def same(self, a, b, obs, frames, atol=1e-4):
        for x, y in zip(Fast(a)(obs, frames), Fast(b)(obs, frames)):
            np.testing.assert_allclose(x, y, atol=atol)

    def test_bigger_plays_the_same_at_first(self):
        obs, frames = inputs()
        state = bigger(self.small.state_dict(), (1024, 512))
        self.assertEqual(state["body.0.weight"].shape[0], 1024)
        self.same(self.small.state_dict(), state, obs, frames)

    def test_every_new_part_learns(self):
        state = bigger(self.small.state_dict(), (1024, 512))
        net = Policy.like(state)
        best = torch.optim.Adam(net.parameters(), lr=1e-3)
        obs, frames = (torch.tensor(v) for v in inputs())
        for _ in range(4):
            loss = sum(out.pow(2).mean() for out in net(obs, frames))
            best.zero_grad(); loss.backward(); best.step()
        after = net.state_dict()
        self.assertTrue((after["body.0.weight"][512:] != state["body.0.weight"][512:]).any(1).float().mean() > 0.9)
        self.assertTrue((after["direction.weight"][:, 256:] != 0).any(0).float().mean() > 0.9)

    def test_like_rebuilds_any_network(self):
        for net in (self.small, Policy(), Policy(widths=(1024, 512), reads_list=False)):
            copy = Policy.like(net.state_dict())
            copy.load_state_dict(net.state_dict())

    def test_taking_the_list_out(self):
        listed = with_list(self.small.state_dict())
        obs, frames = inputs()
        back = without_list(listed)
        self.assertNotIn("entry.weight", back)
        self.same(self.small.state_dict(), back, obs, frames)

    def test_torch_and_numpy_agree_without_a_list(self):
        obs, frames = inputs()
        with torch.no_grad():
            out = self.small(torch.tensor(obs), torch.tensor(frames[:, :2]))
        for x, y in zip(out, Fast(self.small.state_dict())(obs, frames[:, :2])):
            np.testing.assert_allclose(x.numpy(), y, atol=2e-4)


if __name__ == "__main__":
    unittest.main()
