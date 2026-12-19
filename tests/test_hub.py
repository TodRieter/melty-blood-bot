"""The Melty Bot window: its program (bot/hub.py), the training queue (bot/runner.py) and the training kinds it starts."""
import os
import json
import pathlib
import tempfile
import unittest
from unittest import mock

from bot import hub, runner, trainer


class Words(trainer.Job):
    """A Job that only says which training command it would run."""

    def lines(self, *words, python=None):
        self.words = [str(w) for w in words]
        return iter(())


def command(**options):
    with tempfile.TemporaryDirectory() as folder:
        job = Words([("saber", "aoko")], 30, say=lambda text: None, runs=pathlib.Path(folder), **options)
        job.folder.mkdir()
        job.source, job.rival_files = options.get("start") or None, ["runs/habits2/latest.pt", "runs/you/latest.pt"]
        job.train()
        return job.words


class TrainingKindTests(unittest.TestCase):
    def test_a_new_bot_with_memory_starts_from_nothing_and_remembers(self):
        words = command(start="", memory=True, rivals=True, throws=False)
        self.assertIn("--memory", words)
        self.assertNotIn("--start", words)
        self.assertNotIn("--practice", words)
        self.assertEqual(words[words.index("--rivals") + 1:], ["runs/habits2/latest.pt", "runs/you/latest.pt"])

    def test_going_on_from_a_bot_starts_from_its_copy(self):
        words = command(start="habits2", throws=True)
        self.assertIn("--start", words)
        self.assertTrue(words[words.index("--start") + 1].endswith("-start"))
        self.assertIn("--practice", words)
        self.assertNotIn("--memory", words)

    def test_memory_has_no_throw_practice(self):
        self.assertNotIn("--practice", command(start="habits2", throws=True, memory=True))

    def test_a_name_is_written_for_the_bots_page(self):
        with tempfile.TemporaryDirectory() as folder:
            run = pathlib.Path(folder) / "run-1"
            run.mkdir()
            self.assertEqual(trainer.title(run), "run-1")
            (run / "title.txt").write_text("Saber with memory")
            self.assertEqual(trainer.title(run), "Saber with memory")


class FakeJob:
    made, finish = [], True

    def __init__(self, **options):
        self.options, self.stopped = options, False
        FakeJob.made.append(self)

    def run(self):
        return FakeJob.finish

    def stop(self):
        self.stopped = True


class RunnerTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        runs = pathlib.Path(folder.name)
        self.patches = [mock.patch.object(runner, name, runs / getattr(runner, name).name) for name in ("QUEUE", "LOG", "STOP", "LOCK")]
        self.patches.append(mock.patch.object(runner, "notify", lambda *_: None))
        for patch in self.patches:
            patch.start()
            self.addCleanup(patch.stop)
        FakeJob.made, FakeJob.finish = [], True

    def job(self, id, state="waiting"):
        return {"id": id, "folder": id, "title": id, "pairs": [["saber", "aoko"]], "minutes": 30, "start": "", "memory": True,
                "rivals": True, "throws": False, "give": True, "state": state}

    def test_jobs_run_in_order_and_are_marked(self):
        runner.save([self.job("a", "done"), self.job("b"), self.job("c")])
        runner.main(make=FakeJob, others=lambda: [])
        self.assertEqual([job.options["folder"] for job in FakeJob.made], ["b", "c"])
        self.assertEqual(FakeJob.made[0].options["memory"], True)
        self.assertEqual([row["state"] for row in runner.jobs()], ["done", "done", "done"])
        self.assertFalse(runner.LOCK.exists())

    def test_a_job_that_did_not_finish_is_stopped_not_done(self):
        FakeJob.finish = None
        runner.save([self.job("a")])
        runner.main(make=FakeJob, others=lambda: [])
        self.assertEqual(runner.jobs()[0]["state"], "stopped")

    def test_it_waits_while_other_training_runs(self):
        runner.save([self.job("a")])
        busy = iter([[(5, "x")], []])
        with mock.patch.object(runner.time, "sleep") as slept:
            runner.main(make=FakeJob, others=lambda: next(busy), wait=60)
        slept.assert_any_call(60)
        self.assertEqual(len(FakeJob.made), 1)

    def test_only_one_runner_works(self):
        runner.save([self.job("a")])
        with mock.patch.object(runner, "running", lambda: 1234):
            runner.main(make=FakeJob, others=lambda: [])
        self.assertEqual(FakeJob.made, [])

    def test_it_finds_its_runner_among_the_programs(self):
        runner.LOCK.write_text("77")
        self.assertEqual(runner.running(lines=["77 python -m bot.runner"]), 77)
        self.assertIsNone(runner.running(lines=["77 python -m bot.play"]))


class HubTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.runs = pathlib.Path(folder.name)
        for name in ("habits2", "you"):
            (self.runs / name).mkdir()
            (self.runs / name / "latest.pt").write_bytes(b"x")
        for name, value in (("QUEUE", self.runs / "queue.json"), ("LOG", self.runs / "queue.log")):
            patch = mock.patch.object(runner, name, value)
            patch.start()
            self.addCleanup(patch.stop)
        for target, name, value in ((hub, "training_now", lambda lines=None: []), (hub, "playing", lambda lines=None: None),
                                    (runner, "running", lambda lock=None, lines=None: 1), (hub.threading, "Thread", mock.Mock()),
                                    (hub.play, "choose", lambda folder=None: folder / "latest.pt")):
            patch = mock.patch.object(target, name, value)
            patch.start()
            self.addCleanup(patch.stop)
        self.hub = hub.Hub(self.runs)

    def add(self, **more):
        ask = {"do": "queue-add", "pairs": [["saber", "aoko"], ["mash", "aoko"]], "minutes": 60, "memory": True, **more}
        return self.hub.act(ask)

    def test_adding_training_queues_it_and_remembers_the_choices(self):
        self.add(title="Memory test")
        rows = runner.jobs()
        self.assertEqual((rows[0]["title"], rows[0]["state"], rows[0]["memory"], rows[0]["throws"]), ("Memory test", "waiting", True, False))
        self.assertEqual(json.loads((self.runs / "hub.json").read_text())["train"]["minutes"], 60.0)

    def test_todays_options_are_queued_and_read_scoring_brings_a_memory(self):
        self.add(memory=False, gpu=True, reads=True, shots=True)
        row = runner.jobs()[0]
        self.assertEqual((row["gpu"], row["reads"], row["shots"], row["memory"]), (True, True, True, True))
        self.assertTrue({"gpu", "reads", "shots"} <= set(runner.FIELDS))

    def test_until_stopped_trains_a_week_at_most_and_says_so(self):
        self.add(until=True, minutes=0, title="Overnight")
        row = runner.jobs()[0]
        self.assertEqual((row["minutes"], row["until"]), (hub.UNTIL_STOPPED, True))
        self.assertEqual(hub.UNTIL_STOPPED, 7 * 24 * 60)

    def test_wrong_training_is_refused_in_plain_words(self):
        for more, words in (({"pairs": []}, "at least one"), ({"minutes": 1}, "between"), ({"start": "nothing"}, "no bot"),
                            ({"pairs": [["saber", "aoko"]] * 9}, "At most")):
            with self.assertRaisesRegex(ValueError, words):
                self.add(**more)
        self.assertEqual(runner.jobs(), [])

    def test_waiting_jobs_move_and_go(self):
        self.add(title="one")
        self.add(title="two")
        second = runner.jobs()[1]["id"]
        self.hub.act({"do": "queue-move", "id": second, "by": -1})
        self.assertEqual([row["title"] for row in runner.jobs()], ["two", "one"])
        self.hub.act({"do": "queue-remove", "id": second})
        self.assertEqual([row["title"] for row in runner.jobs()], ["one"])

    def test_removing_a_running_job_asks_it_to_stop(self):
        self.add()
        runner.change(runner.jobs()[0]["id"], state="running")
        self.assertIn("Stopping", self.hub.act({"do": "queue-remove", "id": runner.jobs()[0]["id"]}))
        self.assertTrue(runner.jobs()[0]["cancel"])

    def test_a_bot_is_given_to_one_character(self):
        with mock.patch.object(self.hub.bots, "all", lambda training=(): []):
            self.hub.act({"do": "give", "bot": "habits2", "character": "15"})
            self.hub.act({"do": "rename", "bot": "habits2", "title": "  Current   bot "})
        self.assertEqual(json.loads((self.runs / "bots.json").read_text()), {"15": "habits2"})
        self.assertEqual((self.runs / "habits2" / "title.txt").read_text(), "Current bot")

    def test_folders_outside_runs_are_not_reached(self):
        with self.assertRaisesRegex(ValueError, "no bot"):
            self.hub.act({"do": "note", "bot": "../../Windows", "text": "x"})

    def test_unknown_buttons_are_refused(self):
        with self.assertRaisesRegex(ValueError, "unknown"):
            self.hub.act({"do": "format-disk"})

    def test_playing_twice_is_refused(self):
        with mock.patch.object(hub, "playing", lambda lines=None: {"pid": 1}):
            with self.assertRaisesRegex(ValueError, "playing already"):
                self.hub.act({"do": "play"})


class ListTests(unittest.TestCase):
    def test_training_is_read_from_its_command_and_log(self):
        with tempfile.TemporaryDirectory() as folder:
            runs = pathlib.Path(folder)
            (runs / "memory").mkdir()
            (runs / "memory" / "log.jsonl").write_text('{"updates": 1, "seconds": 600}\n{"updates": 2, "seconds": 1200}\n')
            with mock.patch.object(hub, "RUNS", runs), mock.patch.object(runner, "running", lambda lines=None: None):
                found = hub.training_now(["9 python -u -m bot.train runs/memory --games 8 --minutes 120 --memory"])
        self.assertEqual((found[0]["folder"], found[0]["minutes"], found[0]["done"], found[0]["memory"], found[0]["by"]),
                         ("memory", 120.0, 20.0, True, "outside"))

    def test_decisions_trained_count_what_the_checkpoint_loop_did_before_this_folder(self):
        with tempfile.TemporaryDirectory() as folder:
            runs = pathlib.Path(folder)
            for name in ("zoner", "other"):
                (runs / name).mkdir()
                (runs / name / "log.jsonl").write_text('{"updates": 1, "seconds": 60, "decisions": 1000000, "rate": 600.0}\n')
            (runs / "twin-chain.json").write_text('{"folder": "zoner", "base": 32000000}')
            with mock.patch.object(hub, "RUNS", runs), mock.patch.object(runner, "running", lambda lines=None: None):
                found = hub.training_now(["8 python -u -m bot.train runs/zoner --minutes 1200",
                                          "9 python -u -m bot.train runs/other --minutes 60"])
        self.assertEqual([(f["folder"], f["decisions"]) for f in found], [("zoner", 33000000), ("other", 1000000)])

    def test_a_venv_launcher_and_its_python_are_one_training(self):
        # On Windows a venv's python.exe starts the real Python with the same command: two processes, one training.
        with tempfile.TemporaryDirectory() as folder:
            runs = pathlib.Path(folder)
            (runs / "zoner").mkdir()
            (runs / "zoner" / "log.jsonl").write_text('{"updates": 1, "seconds": 60, "rate": 637.0}\n')
            command = "python -u -m bot.train runs/zoner --minutes 1200"
            with mock.patch.object(hub, "RUNS", runs), mock.patch.object(runner, "running", lambda lines=None: None):
                found = hub.training_now([f"8 {command}", f"9 {command}"])
        self.assertEqual([(f["folder"], f["rate"]) for f in found], [("zoner", 637.0)])

    def test_the_checkpoint_loop_testing_between_stretches_is_shown_as_checkpoint_testing(self):
        with tempfile.TemporaryDirectory() as folder:
            runs = pathlib.Path(folder)
            (runs / "reads-shots").mkdir()
            (runs / "reads-shots" / "title.txt").write_text("Reads bot, sees shots")
            (runs / "twin-chain.json").write_text('{"folder": "reads-shots"}')
            loop = "5 python -u runs/twin_chain.py"
            with mock.patch.object(hub, "RUNS", runs), mock.patch.object(runner, "running", lambda lines=None: None):
                testing = hub.training_now([loop, "6 python -u tools/match_test.py runs/reads-shots/at-26.2m.pt"])
                learning = hub.training_now([loop, "7 python -u -m bot.train runs/reads-shots --minutes 1200"])
                alone = hub.training_now(["6 python -u tools/match_test.py a.pt"])
        self.assertEqual([(t["title"], t["checkpoint"], t["folder"]) for t in testing],
                         [("Checkpoint testing: Reads bot, sees shots", True, "reads-shots")])
        self.assertEqual([t.get("checkpoint", False) for t in learning], [False])
        self.assertEqual(alone, [])

    def test_start_copies_and_windows_are_not_bots(self):
        for name in ("run-1-start", "view-window-hub", "records"):
            self.assertTrue(hub.NOT_BOTS.search(name), name)
        self.assertFalse(hub.NOT_BOTS.search("habits2"))


if __name__ == "__main__":
    unittest.main()


class UpdatedTests(unittest.TestCase):
    def test_code_changed_after_the_start_means_reopen(self):
        with tempfile.TemporaryDirectory() as folder:
            code = pathlib.Path(folder) / "hub.py"
            code.write_text("x")
            began = code.stat().st_mtime
            self.assertFalse(hub.updated([code], began))
            os.utime(code, (began + 5, began + 5))
            self.assertTrue(hub.updated([code], began))

    def test_the_page_is_the_one_from_the_start(self):
        self.assertEqual(hub.PAGE_BYTES[:15], hub.PAGE.read_bytes()[:15])
