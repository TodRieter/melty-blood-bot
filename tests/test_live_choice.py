"""Which network the live bot uses: per character, and the newest save of a run that is still training."""
import json
import os
import pathlib
import tempfile
import time
import unittest
from unittest import mock

import torch

from bot import fight, play, train


class LiveTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.runs = pathlib.Path(self.folder.name)
        self.put("champion/best.pt", 1)
        self.put("new/latest.pt", 2)
        (self.runs / "current.txt").write_text("champion")
        (self.runs / "bots.json").write_text(json.dumps({"12": "new"}))

    def tearDown(self):
        self.folder.cleanup()

    def put(self, name, value, age=5):
        path = self.runs / name
        path.parent.mkdir(exist_ok=True)
        torch.save({"policy": {"v": torch.tensor(value)}, "obs": fight.OBS}, path)
        os.utime(path, (time.time() - age,) * 2)

    def value(self, live, character):
        return int(live.state(character)[0]["v"])

    def test_each_character_has_its_own_bot(self):
        live = play.Live(self.runs, busy=lambda: [])
        self.assertEqual((self.value(live, 0), self.value(live, 12)), (1, 2))

    def test_a_training_run_gives_its_newest_save(self):
        live = play.Live(self.runs, busy=lambda: [self.runs / "new"])
        live.refresh()
        self.assertEqual(self.value(live, 12), 2)
        self.put("new/latest.pt", 3)
        live.refresh()
        self.assertEqual(self.value(live, 12), 3)

    def test_never_opens_a_save_that_may_be_replaced_soon(self):
        live = play.Live(self.runs, busy=lambda: [self.runs / "new"])
        live.refresh()
        self.put("new/latest.pt", 3, age=play.SAFE + 5)
        live.refresh()
        self.assertEqual(self.value(live, 12), 2)

    def test_before_the_first_safe_moment_it_says_there_is_none(self):
        self.put("new/latest.pt", 3, age=play.SAFE + 5)
        live = play.Live(self.runs, busy=lambda: [self.runs / "new"])
        live.refresh()
        self.assertEqual(live.state(12), (None, None))

    def test_a_named_folder_is_used_for_everyone(self):
        live = play.Live(self.runs, busy=lambda: [], only=self.runs / "champion")
        self.assertEqual(self.value(live, 12), 1)


class SaveTests(unittest.TestCase):
    def test_a_save_that_is_being_read_is_tried_again(self):
        part, target = mock.Mock(), object()
        part.replace.side_effect = [PermissionError, PermissionError, None]
        with mock.patch("time.sleep"):
            train.put_in_place(part, target)
        self.assertEqual(part.replace.call_count, 3)


if __name__ == "__main__":
    unittest.main()
