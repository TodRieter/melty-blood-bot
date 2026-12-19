"""The window to start training without help: opening matchups, training, testing, and which characters get the result."""
import json
import os
import pathlib
import tempfile
import unittest
from unittest import mock

from bot import trainer


class PlanTests(unittest.TestCase):
    def test_open_copies_are_used_again_each_once(self):
        listed = [(1, "saber", "aoko"), (2, "saber", "mash"), (3, "saber", "aoko"), (9, "neco", "aoko")]
        have, missing = trainer.match([("saber", "aoko"), ("ciel", "aoko"), ("saber", "aoko"), ("saber", "aoko")], listed)
        self.assertEqual(have, [(1, "saber", "aoko"), (3, "saber", "aoko")])
        self.assertEqual(missing, [("ciel", "aoko"), ("saber", "aoko")])

    def test_both_spellings_of_akiha_are_the_same(self):
        self.assertEqual(trainer.match([("neco", "akiha")], [(4, "neco", "r0c2")]), ([(4, "neco", "r0c2")], []))

    def test_dead_copies_are_forgotten(self):
        with tempfile.TemporaryDirectory() as folder:
            file = pathlib.Path(folder) / "matchups.txt"
            file.write_text("1 saber aoko\n2 mash aoko\n\n")
            self.assertEqual(trainer.listed(file, alive=lambda pid: pid == 2), [(2, "mash", "aoko")])


class OthersTests(unittest.TestCase):
    def test_sees_training_in_every_stage_but_not_itself(self):
        lines = ["5 python -m bot.train runs/x", f"{os.getpid()} python -m bot.trainer --go a-b", "6 python -u tools/drill.py prepare",
                 "7 python -m bot.play"]
        self.assertEqual([pid for pid, _ in trainer.others(lines)], [5, 6])

    def test_runs_programs_under_the_name_bot_play_looks_for(self):
        self.assertTrue(trainer.PYTHON.lower().endswith("\\python.exe") and pathlib.Path(trainer.PYTHON).exists())


class TodayTests(unittest.TestCase):
    """2026-12-18: the graphics card, read scoring, and seeing shots, as the loop in runs/twin_chain.py trains."""

    def command(self, **options):
        job = trainer.Job([("aoko", "akiha")], 30, say=lambda line: None, runs=pathlib.Path(tempfile.mkdtemp()), **options)
        job.source, job.rival_files = None, []
        job.folder.mkdir(parents=True)
        ran = []
        job.lines = lambda *words, python=None: ran.append((python, words)) or iter(())
        job.train()
        return ran[0][0], [str(word) for word in ran[0][1]]

    def test_the_graphics_card_trains_with_its_own_python(self):
        python, words = self.command(gpu=True)
        self.assertEqual(python, trainer.GPU_PYTHON)
        self.assertEqual(words[words.index("--device") + 1], "cuda")
        python, words = self.command()
        self.assertIsNone(python)
        self.assertNotIn("--device", words)

    def test_read_scoring_needs_and_gets_a_memory(self):
        words = self.command(reads=True)[1]
        self.assertIn("--reads", words)
        self.assertIn("--memory", words)

    def test_seeing_shots_practises_zoning_and_with_a_memory_foresees_attacks(self):
        words = self.command(shots=True)[1]
        self.assertIn("--zoning", words)
        self.assertNotIn("--danger", words)
        words = self.command(shots=True, memory=True)[1]
        self.assertIn("--danger", words)


class DecideTests(unittest.TestCase):
    ROW = staticmethod(lambda mean, error=0.02: [mean, error, 60, 100])

    def test_only_characters_that_beat_what_they_play_with_now_are_switched(self):
        pairs = {"saber (#12) vs aoko (#15)": self.ROW(0.3), "mash (#20) vs aoko (#15)": self.ROW(-0.2)}
        got = trainer.decide({12: "old", 20: "old"}, {"old": pairs}, cpu=(0.4, 0.02), cpu_before=(0.4, 0.02))
        self.assertEqual(got, {12: True, 20: False})

    def test_inside_the_noise_is_not_better(self):
        pairs = {"saber (#12) vs aoko (#15)": self.ROW(0.05, 0.05)}
        self.assertEqual(trainer.decide({12: "old"}, {"old": pairs}, (0.4, 0.02), (0.4, 0.02)), {12: False})

    def test_nobody_is_switched_when_it_got_worse_against_the_cpu(self):
        pairs = {"saber (#12) vs aoko (#15)": self.ROW(0.3)}
        self.assertEqual(trainer.decide({12: "old"}, {"old": pairs}, (0.1, 0.02), (0.4, 0.02)), {12: False})


class OpenTests(unittest.TestCase):
    def open(self, works):
        with tempfile.TemporaryDirectory() as folder:
            root = pathlib.Path(folder)
            job = trainer.Job([("saber", "aoko"), ("ciel", "aoko")], 1, say=lambda text: None, runs=root)

            def lines(program, new, until, _, idle, pair):
                if pair in works:
                    new.write_text(f"77 {pair.replace('-', ' ')}\n")
                return []
            job.lines = lines
            with mock.patch.object(trainer.play, "COPIES", root / "copies.txt"), mock.patch.object(trainer, "listed", return_value=[]):
                job.open_copies()
            return job.pairs, (root / "copies.txt").read_text().split()

    def test_goes_on_with_the_matchups_that_opened(self):
        self.assertEqual(self.open(["ciel-aoko"]), ([("ciel", "aoko")], ["77"]))

    def test_stops_when_none_opened(self):
        with self.assertRaises(RuntimeError):
            self.open([])


class RunTests(unittest.TestCase):
    """The whole sequence with pretend programs."""

    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.root = pathlib.Path(self.folder.name)
        (self.root / "bots.json").write_text('{"12": "practice"}')
        self.job = trainer.Job([("saber", "aoko")], 1, say=lambda text: None, runs=self.root)
        for name in ("open_copies", "prepare", "train", "keep_muted"):
            setattr(self.job, name, mock.Mock())
        self.job.open_copies.return_value = [(1, "saber", "aoko")]
        self.job.rivals = {12: "old"}

    def names(self):
        return json.loads((self.root / "bots.json").read_text())

    def test_characters_play_with_the_training_state_meanwhile_and_keep_it_if_better(self):
        seen = []
        self.job.train.side_effect = lambda: seen.append(self.names()["12"])
        self.job.test = lambda: {12: True}
        with mock.patch.object(trainer, "others", return_value=[]):
            self.job.run()
        self.assertEqual(seen, [self.job.folder.name])
        self.assertEqual(self.names()["12"], self.job.folder.name)
        self.assertEqual(trainer.settings(self.root)["from"], self.job.folder.name)

    def test_the_old_bot_comes_back_when_not_better_or_when_it_fails(self):
        for test in (lambda: {12: False}, mock.Mock(side_effect=RuntimeError("crash"))):
            self.job.test = test
            with mock.patch.object(trainer, "others", return_value=[]):
                self.job.run()
            self.assertEqual(self.names(), {"12": "practice"})
            self.assertNotEqual(trainer.settings(self.root).get("from"), self.job.folder.name)

    def test_refuses_while_another_training_runs(self):
        with mock.patch.object(trainer, "others", return_value=[(5, "-m bot.train runs/x")]):
            self.job.run()
        self.job.open_copies.assert_not_called()
        self.assertEqual(self.names(), {"12": "practice"})


if __name__ == "__main__":
    unittest.main()
