"""Player profiles: the bot's memory of one player, kept between matches."""
import pathlib
import tempfile
import unittest
from unittest import mock

import numpy as np

from bot import hub, profiles


class Net:
    def __init__(self, size=3):
        self.remembers, self.mind = size, {}

    def forget(self):
        self.mind.clear()


class ProfileTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = pathlib.Path(folder.name)

    def test_the_default_name_has_the_date_and_time_and_ids_never_repeat(self):
        when = 1797550000.0
        one, two = profiles.create(folder=self.folder, now=when), profiles.create(folder=self.folder, now=when)
        self.assertNotEqual(one, two)
        name = profiles.info(one, self.folder)["name"]
        self.assertRegex(name, r"^Player \d{4}-\d\d-\d\d \d\d:\d\d:\d\d$")
        self.assertEqual(name, profiles.default_name(when))
        self.assertEqual(profiles.info(two, self.folder)["name"], name)       # the same name is fine: the id differs

    def test_memory_comes_back_for_the_same_bot_and_matchup_only(self):
        ident = profiles.create("Me", self.folder)
        kept, net = profiles.Kept(ident, self.folder), Net()
        net.mind[1] = np.array([0.5, -0.25, 1.0], np.float32)
        self.assertTrue(kept.save(net, "memory", (15, 2)))
        other = Net()
        self.assertTrue(kept.load(other, "memory", (15, 2)))
        np.testing.assert_array_equal(other.mind[1], net.mind[1])
        self.assertFalse(kept.load(other, "memory", (15, 11)))
        self.assertEqual(other.mind, {})                                  # another matchup starts empty
        self.assertFalse(kept.load(Net(size=5), "memory", (15, 2)))         # another size of network too
        self.assertEqual(profiles.listed(self.folder)[0]["memories"], 1)

    def test_forgetting_empties_the_profile_but_keeps_it(self):
        ident = profiles.create("Me", self.folder)
        net = Net()
        net.mind[1] = np.ones(3, np.float32)
        profiles.Kept(ident, self.folder).save(net, "memory", (15, 2))
        profiles.clear(ident, self.folder)
        self.assertEqual(profiles.listed(self.folder)[0]["memories"], 0)

    def test_only_real_profile_ids_are_reached(self):
        for bad in ("../..", "p-1", "..\\x", "p-20261217-120000"):
            with self.assertRaises(ValueError):
                profiles.find(bad, self.folder)


class PlayTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.runs = pathlib.Path(folder.name)
        for target, name, value in ((hub, "playing", lambda lines=None: None), (hub.threading, "Thread", mock.Mock())):
            patch = mock.patch.object(target, name, value)
            patch.start()
            self.addCleanup(patch.stop)
        self.hub = hub.Hub(self.runs)
        self.started = []
        patch = mock.patch.object(hub, "start", lambda *words, out=None: self.started.append([str(w) for w in words]))
        patch.start()
        self.addCleanup(patch.stop)

    def test_keeping_memory_needs_a_profile(self):
        with self.assertRaisesRegex(ValueError, "Pick a profile"):
            self.hub.act({"do": "play", "fresh": False})
        self.assertEqual(self.started, [])

    def test_the_profile_goes_to_the_play_program(self):
        ident = self.hub.act({"do": "profile-create", "name": ""})["id"]
        self.hub.act({"do": "play", "fresh": False, "profile": ident})
        self.assertEqual(self.started[0][self.started[0].index("--profile") + 1], ident)
        self.hub.act({"do": "play", "fresh": True, "profile": ident})
        self.assertNotIn("--profile", self.started[1])

    def test_watching_two_bots_can_keep_player_2s_memory(self):
        ident = self.hub.act({"do": "profile-create", "name": "Older champion Aoko"})["id"]
        with mock.patch.object(hub.play, "choose", lambda folder=None: folder):
            for name in ("champion", "memory"):
                (self.runs / name).mkdir()
            self.hub.act({"do": "watch", "one": "champion", "two": "memory", "fresh": False, "profile": ident})
            with self.assertRaisesRegex(ValueError, "Pick a profile"):
                self.hub.act({"do": "watch", "one": "champion", "two": "memory", "fresh": False})
        self.assertIn("--watch", self.started[0])
        self.assertEqual(self.started[0][self.started[0].index("--profile") + 1], ident)


if __name__ == "__main__":
    unittest.main()
