"""The live window: what it says about a network has to be what the network does."""
import json
import unittest

import numpy as np
import torch

from bot import fight, view
from bot.model import Fast, Policy


def net(**kind):
    torch.manual_seed(0)
    policy = Policy(reads_list=False, **kind)
    for head in (policy.direction, policy.button):
        torch.nn.init.normal_(head.weight, std=0.3)
    return Fast(policy.state_dict())


class GroupTests(unittest.TestCase):
    def test_every_input_belongs_to_exactly_one_group(self):
        for known in (fight.OBS, fight.OBS + fight.NOTES, view.SENT):
            rows = np.concatenate(list(view.groups(known).values()))
            self.assertEqual(sorted(rows), list(range(known + 2 * view.EMBED)))


class LookTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.net, self.lens = net(), None
        self.lens = view.Lens(self.net)
        self.obs = rng.normal(size=fight.SEEN).astype(np.float32)
        self.frames = np.array([700, 15 * 1024 + 5] + [0] * (2 * fight.moves.LENGTH))

    def test_the_chances_are_the_ones_it_plays_with(self):
        lean = (np.linspace(-1, 1, 9), np.linspace(1, -1, len(fight.BUTTONS)))
        seen = self.lens.look(self.obs, self.frames, lean)
        direction, button, value = self.net(self.obs[None], self.frames[None])
        for logits, more, got in ((direction, lean[0], seen["direction"]), (button, lean[1], seen["button"])):
            odds = np.exp(logits[0] + more - (logits[0] + more).max())
            np.testing.assert_allclose(got, odds / odds.sum(), atol=1e-3)
        self.assertAlmostEqual(seen["value"], float(value[0]), places=2)

    def test_the_fight_sends_all_that_the_newest_networks_read(self):
        from types import SimpleNamespace
        from bot import play
        window = play.Window()
        sent = []
        window.feed = SimpleNamespace(send=lambda info, arrays: sent.append(arrays))
        obs = np.zeros((2, fight.SEEN + fight.NOTES + fight.MORE), np.float32)
        game = SimpleNamespace(record=lambda: np.zeros(2 * fight.WORDS, np.int32), lives=[1, 1], full=[1, 1])
        window.show(game, obs, np.zeros((2, 2), int), {0: (0, 0), 1: (0, 0)}, True, {0: (view.PAGE, 0), 1: (view.PAGE, 0)},
                    ["a", "b"], True, 5, None, [])
        for known in (fight.OBS, fight.OBS + fight.NOTES, view.SENT):
            lens = view.Lens(Fast(Policy(known, reads_list=False).state_dict()))
            seen = lens.look(sent[0]["obs"][0], sent[0]["frames"][0])
            self.assertEqual(sum(seen["families"].values()) > 0, True)
        self.assertLess(len(view.pack({}, sent[0])), 60000)

    def test_too_few_inputs_are_said_aloud(self):
        with self.assertRaisesRegex(ValueError, "1393"):
            view.Lens(Fast(Policy(1393, reads_list=False).state_dict())).look(np.zeros(1308, np.float32), self.frames)

    def test_an_older_network_that_knows_fewer_buttons(self):
        from bot.model import Fast, Policy
        lens = view.Lens(Fast(Policy(reads_list=False, buttons=31).state_dict()))
        seen = lens.look(self.obs, self.frames, (np.zeros(9), np.ones(len(fight.BUTTONS))))
        self.assertEqual(len(seen["button"]), len(fight.BUTTONS))
        self.assertEqual(seen["button"][31:], [0] * (len(fight.BUTTONS) - 31))
        self.assertAlmostEqual(sum(seen["button"]), 1, places=2)

    def test_an_input_the_network_ignores_counts_for_nothing(self):
        rows = view.groups()["Shots and effects"]
        self.net.body[0][0][rows] = 0
        seen = view.Lens(self.net).look(self.obs, self.frames, None)
        self.assertAlmostEqual(seen["matters"]["Shots and effects"], 0, places=4)
        self.assertGreater(max(seen["matters"].values()), 0.01)

    def test_every_unit_is_drawn_once(self):
        seen = self.lens.look(self.obs, self.frames, None)
        self.assertEqual([len(layer) for layer in seen["layers"]], [512, 256])
        self.assertEqual([sorted(order) for order in self.lens.order], [list(range(512)), list(range(256))])
        json.dumps(seen)


class MessageTests(unittest.TestCase):
    def test_there_and_back_and_small_enough_to_send(self):
        arrays = {"obs": np.ones((2, fight.SEEN), np.float32)[:, :fight.OBS], "frames": np.ones((2, 2), np.int32)}
        data = view.pack({"names": ["Saber", "Mash"]}, arrays)
        self.assertLess(len(data), 60000)
        info, back = view.unpack(data)
        self.assertEqual(info["names"], ["Saber", "Mash"])
        for key in arrays:
            np.testing.assert_array_equal(back[key], arrays[key])

    def test_sending_never_stops_the_fight(self):
        feed = view.Feed(port=1)
        for _ in range(50):
            feed.send({}, {"obs": np.zeros((2, 8), np.float32)})


if __name__ == "__main__":
    unittest.main()
