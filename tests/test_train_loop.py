"""The training loop with a made-up crew: checks, best version, ending by itself, restarting."""
import json
import pathlib
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
import torch

from bot import fight, progress, train
from bot.model import Policy


class Crew:
    swing = 0.0
    waiting, kept = False, None
    seed, options, local, names = 1, {}, 1, []

    @property
    def got_names(self):
        return self.matchups

    def send(self, *message):
        """As the real one: answered later. Another request meanwhile keeps these answers for receive()."""
        self.sent, self.waiting = message, True

    def receive(self):
        if self.waiting:
            self.kept, self.waiting = self.ask(*self.sent, now=True), False
        out, self.kept = self.kept, None
        return out

    def __init__(self, *args, **options):
        self.matchups, self.asked, self.options = ["a vs b"], [], options
        Crew.last = self

    def ask(self, name, *details, now=False):
        if self.waiting and not now:
            self.kept, self.waiting = self.ask(*self.sent, now=True), False
        self.asked.append(name)
        if name != "collect":
            return [None]
        n, rng = 64, np.random.default_rng(0)
        data = {"obs": rng.normal(size=(n, fight.SEEN)).astype(np.float32), "frames": np.zeros((n, 2), np.int64),
                "direction": np.zeros(n, np.int64), "button": np.full(n, 13), "logp": np.full(n, -4.0, np.float32)}
        data.update({key: rng.normal(size=n).astype(np.float32) for key in ("adv", "ret", "value")})
        return [(data, [{"against": "cpu", "won": 1.0, "ko": True, "length": 5}])]

    def evaluate(self, state, opponents, fights):
        swings = [Crew.swing + 0.1, Crew.swing - 0.1] * 100
        return {"a vs b": {name: {"fights": 200, "won": 100, "by_ko": 100, "drew": 0, "dealt": 0.5, "taken": 0.5,
                                  "swings": swings} for name in opponents}}

    def close(self):
        pass


class LoopTests(unittest.TestCase):
    def run_training(self, folder, swings, step=20 * 60 + 1, more=()):
        """Time jumps 20 minutes an update, so every update is followed by a check."""
        clock, values = [0.0], iter(swings)
        self.heats = []
        real_update = lambda policy, optimizer, data, entropy: self.heats.append(entropy) or clock.__setitem__(0, clock[0] + step) or {"gain": 0.0}

        def evaluate(crew, *args):
            Crew.swing = next(values)
            return original(crew, *args)
        original = Crew.evaluate
        with mock.patch.object(train, "Crew", Crew), mock.patch.object(train, "copies", lambda n: [1]), \
                mock.patch.object(train.helpers, "SWITCH", pathlib.Path(folder) / "no-helpers"), \
                mock.patch.object(train, "update", real_update), mock.patch.object(Crew, "evaluate", evaluate), \
                mock.patch.object(train.time, "time", lambda: clock[0] + 1e6), \
                mock.patch.object(sys, "argv", ["train", str(folder), "--minutes", "119", *more]):
            train.main()

    def test_keeps_the_size_it_starts_from(self):
        """Also when it carries on, and the fights leave the list out when the network has none."""
        with tempfile.TemporaryDirectory() as name:
            folder, start = pathlib.Path(name) / "run", pathlib.Path(name) / "start"
            start.mkdir()
            net = Policy(widths=(64, 32), reads_list=False)
            torch.save({"policy": net.state_dict(), "pool": [], "obs": fight.OBS}, start / "latest.pt")
            for more in (["--start", str(start)], []):
                with self.assertRaises(SystemExit):
                    self.run_training(folder, [0] + [.3] * 10, more=more)
                saved = torch.load(folder / "latest.pt", weights_only=False)["policy"]
                self.assertEqual((len(saved["body.0.weight"]), "entry.weight" in saved), (64, False))
                self.assertFalse(Crew.last.options["listed"])
                for made in folder.glob("*.json*"):
                    made.unlink()

    def test_unjudged_runs_until_time_is_up_with_the_given_temperature(self):
        with tempfile.TemporaryDirectory() as name:
            self.run_training(pathlib.Path(name), [], more=["--unjudged", "--entropy", "0.04"])
            self.assertNotIn("evaluate", Crew.last.asked)
            self.assertFalse((pathlib.Path(name) / "progress.jsonl").exists())
            self.assertTrue((pathlib.Path(name) / "latest.pt").exists())
            self.assertEqual(set(self.heats), {0.04})

    def test_stops_once_it_has_learned_from_enough_decisions(self):
        with tempfile.TemporaryDirectory() as name:
            self.run_training(pathlib.Path(name), [], step=1, more=["--unjudged", "--decisions", "200"])
            saved = torch.load(pathlib.Path(name) / "latest.pt", weights_only=False)
            self.assertEqual(saved["progress"]["decisions"], 256)      # 64 an update: the first update past 200

    def test_overlapped_it_learns_from_every_batch_once_and_stops_on_time(self):
        with tempfile.TemporaryDirectory() as name:
            self.run_training(pathlib.Path(name), [], step=1, more=["--unjudged", "--overlap", "--decisions", "200"])
            saved = torch.load(pathlib.Path(name) / "latest.pt", weights_only=False)
            self.assertEqual(saved["progress"]["decisions"], 256)
            self.assertEqual(Crew.last.asked.count("collect"), 4)      # none left over past the last update

    def test_ends_when_flat_and_keeps_the_best(self):
        with tempfile.TemporaryDirectory() as name:
            folder = pathlib.Path(name)
            with self.assertRaises(SystemExit) as end:
                self.run_training(folder, [0] + [.3] * 10)
            self.assertEqual(end.exception.code, train.ENDED)
            readings, best = progress.read(folder)
            self.assertEqual(len(readings), 6)
            self.assertAlmostEqual(best.minutes, 20, delta=1)
            self.assertTrue((folder / "best.pt").exists() and (folder / "latest.pt").exists())
            rows = [json.loads(line) for line in (folder / "log.jsonl").read_text().splitlines()]
            self.assertEqual([r for r in rows if "used" in r][1]["used"]["236A"], 1.0)

    def test_a_lucky_check_is_measured_again(self):
        with tempfile.TemporaryDirectory() as name:
            folder = pathlib.Path(name)
            with self.assertRaises(SystemExit):
                self.run_training(folder, [0, .3] + [0] * 12)      # .3 once, 0 when measured again
            self.assertEqual(progress.read(folder)[1].minutes, progress.read(folder)[0][0].minutes)

    def test_other_matchups_are_refused(self):
        with tempfile.TemporaryDirectory() as name:
            folder = pathlib.Path(name)
            with self.assertRaises(SystemExit):
                self.run_training(folder, [0] * 10)
            rows = (folder / "progress.jsonl").read_text()
            (folder / "progress.jsonl").write_text(rows.replace("a vs b", "c vs d"))
            with self.assertRaisesRegex(SystemExit, "c vs d"):
                self.run_training(folder, [0] * 10)

    def test_the_end_of_a_run_is_checked(self):
        with tempfile.TemporaryDirectory() as name:
            folder = pathlib.Path(name)
            self.run_training(folder, [.1 * i for i in range(10) for _ in (0, 1)], step=7.5 * 60)
            last = progress.read(folder)[0][-1]
            self.assertGreater(last.minutes, 115)

    def test_restart_does_not_start_over(self):
        with tempfile.TemporaryDirectory() as name:
            folder = pathlib.Path(name)
            self.run_training(folder, [0] + [.1 * i for i in range(1, 9) for _ in (0, 1)])
            before = len(progress.read(folder)[0])
            with self.assertRaises(SystemExit):
                self.run_training(folder, [.6] * 20)
            readings, _ = progress.read(folder)
            self.assertGreater(len(readings), before)
            self.assertGreater(readings[before].minutes, readings[before - 1].minutes)


if __name__ == "__main__":
    unittest.main()
