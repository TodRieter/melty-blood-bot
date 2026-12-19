"""The window on a training: the numbers it shows have to be the ones that happened."""
import json
import pathlib
import tempfile
import time
import unittest
import urllib.request

import numpy as np

from bot import fight, habits, play, progress_view as room, pulse, view

PAIR = "saber (#12) vs count (#22)"


def row(t=0, against="cpu", won=1.0, side=0, lives=(0.5, 0.0), hit=(4, 2), swinging=(1, 2), game=0):
    return {"t": t, "game": game, "pair": PAIR, "against": against, "won": won, "side": side, "lives": list(lives),
            "hit": list(hit), "swinging": list(swinging)}


class StatsTests(unittest.TestCase):
    def test_names(self):
        self.assertEqual(room.read_pair(PAIR), ["Saber", play.NAMES[22]])

    def test_a_fight_counts_for_the_side_that_learned(self):
        seats = room.stats([row(1), row(2, won=0.0, side=1, lives=(0.3, 0.0))])["seats"]
        self.assertEqual((seats["0-0"]["won"], seats["0-0"]["fights"], seats["0-0"]["lead"], seats["0-0"]["swinging"]), (1, 1, 0.5, 0.25))
        self.assertEqual((seats["0-1"]["won"], seats["0-1"]["fights"], seats["0-1"]["lead"], seats["0-1"]["swinging"]), (0, 1, -0.3, 1))

    def test_fights_against_itself_are_practice_but_no_win_rate(self):
        seats = room.stats([row(1, "self")])["seats"]
        for side in ("0-0", "0-1"):
            self.assertEqual((seats[side]["fights"], seats[side]["won"]), (1, None))

    def test_harder_opponents_later_are_not_getting_worse(self):
        rows = [row(t, "mash", won=float(t % 10 < 9)) for t in range(0, 600, 2)] + [row(t, "cpu", won=float(t % 10 < 2)) for t in range(0, 600, 20)]
        rows += [row(t, "mash", won=float(t % 10 < 9)) for t in range(3000, 3600, 20)] + [row(t, "cpu", won=float(t % 20 < 10)) for t in range(3000, 3600, 2)]
        rows.sort(key=lambda r: r["t"])
        seat = room.stats(rows)["seats"]["0-0"]
        self.assertGreaterEqual(seat["improved"][0], -0.6)
        same = room.stats([row(t, kind, won=float(t // 2 % 2)) for t in range(0, 3600, 2) for kind in ("cpu", "mash")])["seats"]["0-0"]
        self.assertLess(abs(same["improved"][0]), same["improved"][1])

    def test_improved_needs_enough_fights(self):
        self.assertIsNone(room.stats([row(t) for t in range(0, 3600, 100)])["seats"]["0-0"]["improved"])

    def test_nothing_yet(self):
        self.assertEqual(room.stats([])["seats"], {})

    def test_half_a_line_waits(self):
        with tempfile.TemporaryDirectory() as folder:
            file = pathlib.Path(folder) / "fights.jsonl"
            line = json.dumps(row(1)) + "\n"
            file.write_text(line + line[:20])
            fights = room.Fights(file)
            self.assertEqual(len(fights.read()), 1)
            file.write_text(line + line)
            self.assertEqual(len(fights.read()), 2)


class RoomTests(unittest.TestCase):
    def setUp(self):
        import torch
        from bot.model import Policy
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.runs, self.sent = pathlib.Path(self.folder.name), []
        (self.runs / "new").mkdir()
        self.policy = Policy(view.SENT, reads_list=False)
        torch.save({"policy": self.policy.state_dict()}, self.runs / "new" / "pulse.pt")
        self.room = room.Room(self.runs)

    def test_two_runs_training_at_once_do_not_make_it_switch_back_and_forth(self):
        """2026-12-18: with two runs sending, the window started over at every picture (reloading the network each time)
        and grew to 44.6 GB. It keeps the run it shows until that one goes quiet."""
        hear = lambda run: self.room.hear(view.pack({"run": run, "game": 0}, {"x": np.zeros(3, np.float32)}))
        hear("new")
        self.room.lens = "kept"
        for _ in range(5):
            hear("other")
            hear("new")
        self.assertEqual((self.room.run, self.room.lens), ("new", "kept"))
        self.room.doing["at"] -= room.FOLLOW_AFTER + 1
        hear("other")
        self.assertEqual(self.room.run, "other")

    def picture(self, side):
        feed = type("Feed", (), {"send": lambda _, *message: self.room.hear(view.pack(*message))})()
        one = pulse.Pulse("new", 3, [12, 15], ["Saber", "Aoko"], feed)
        obs = np.zeros((2, view.SENT), np.float32)
        obs[:, fight.OBS + habits.PLACE["wake-up", "throw"]] = 0.7
        one.beat("cpu", side, obs, np.zeros((2, 2), int), [(1, 2), (0, 0)], [1, 0.5], [0, 1])
        one.beat("cpu", side, obs, np.zeros((2, 2), int), [(1, 2), (0, 0)], [0, 0], [0, 1])       # too soon: not sent

    def test_the_side_that_learns_is_shown(self):
        self.picture(0)
        self.room.board("3-0")
        self.room.board("3-1")
        self.room.draw()
        seats = json.loads(self.room.boards["all"].text)["seats"]
        self.assertEqual([len(units) for units in seats["3-0"]["units"]], [512, 256])
        self.assertEqual(seats["3-0"]["lives"], [1, 0.5])
        self.assertNotIn("units", seats["3-1"])
        one = json.loads(self.room.boards["3-0"].text)
        self.assertEqual(one["noticed"], [["wake-up", "throw", 0.7]])
        self.assertEqual(one["chose"], [1, 2])
        self.assertGreater(len(one["matters"]), 5)
        self.assertFalse(json.loads(self.room.boards["3-1"].text)["learns"])

    def test_both_sides_learn_against_itself(self):
        self.picture(None)
        self.room.draw()
        self.assertTrue(all("units" in seat for seat in json.loads(self.room.boards["all"].text)["seats"].values()))

    def test_the_diary_is_what_the_window_reads(self):
        diary = pulse.Diary(self.runs / "new", [PAIR])
        self.addCleanup(diary.fights.close)
        diary.write(60, [[{k: v for k, v in row().items() if k not in ("t", "game", "pair")}]], [PAIR])
        self.assertEqual(self.room.names()[0]["run"], "new")
        self.assertEqual(self.room.stats("new")["seats"]["0-0"]["fights"], 1)
        self.assertEqual(self.room.stats("../elsewhere")["seats"], {})

    def test_pages(self):
        server = room.serve(self.room, 0)
        self.addCleanup(server.shutdown)
        ask = lambda path: urllib.request.urlopen(f"http://127.0.0.1:{server.server_address[1]}{path}", timeout=5).read().decode()
        page = ask("/")
        self.assertNotIn("/*PANEL", page)
        self.assertNotIn("/*BUTTONS*/", page)
        self.assertEqual(json.loads(ask("/stats.json"))["seats"], {})


class ReplayTests(RoomTests):
    """One whole fight, from the training to the page."""
    def fight(self, one, decisions=80, against="cpu", side=0, winner=0):
        obs = np.zeros((2, view.SENT + 50), np.float32)
        for i in range(decisions):
            rows = np.zeros((2, fight.WORDS), np.int32)
            rows[0, fight.X], rows[1, fight.X], rows[0, fight.Y], rows[1, fight.PATTERN] = i, 900, -5, 601
            one.keep(obs + i / 1000, np.zeros((2, 2), int), [(1, 2), (0, 0)], [1, 1 - i / 100], rows.ravel())
        one.over(against, side, winner)

    def pulse(self):
        return pulse.Pulse("new", 3, [12, 15], ["saber", "aoko"], type("Feed", (), {"send": lambda *_: None})(), self.runs / "new")

    def test_nothing_is_written_unless_asked(self):
        self.fight(self.pulse())
        self.assertEqual(list((self.runs / "new").glob("replay*")), [])

    def test_there_and_back(self):
        one, want = self.pulse(), self.runs / "new" / "replay-3-0.want"
        want.touch()
        self.fight(one, against="idle", side=1)         # the other seat learned: not this fight
        self.fight(one, decisions=10)                   # too short
        self.assertTrue(want.exists())
        self.fight(one)
        self.assertFalse(want.exists())
        from bot.model import Fast
        got = json.loads(json.dumps(room.replay(want.with_suffix(".npz"), "3-0", view.Lens(Fast(self.policy.state_dict())))))
        self.assertEqual((len(got["steps"]), got["names"], got["won"], got["against"]), (80, ["Saber", "Aoko"], True, "cpu"))
        last = got["steps"][-1]
        self.assertEqual((last["chose"], last["lives"]), ([1, 2], [1, 0.21]))
        self.assertEqual(last["bodies"], [[79, 5, "In the air"], [900, 0, "Hit"]])
        self.assertIn("layers", last)

    def test_an_older_run_says_so(self):
        self.picture(0)
        self.room.draw()
        self.assertIn("problem", self.room.replay("3-0", wait=0))

    def test_trouble_here_never_stops_the_training(self):
        one = self.pulse()
        self.assertIs(pulse.careful(one, "keep", None, None, [], [], np.zeros(2 * fight.WORDS)), one)
        self.assertIsNone(pulse.careful(one, "keep", None, None, 5, 5, 5))
        self.assertIsNone(pulse.careful(None, "keep"))

    def test_the_collector_hands_over_every_decision(self):
        from types import SimpleNamespace
        from bot import train
        game = SimpleNamespace(lives=[10, 10], full=[10, 10], score=[0, 0], notes=False, commit=fight.Commit(), decisions=0,
                               record=lambda: np.zeros(2 * fight.WORDS, np.int32), cpu=lambda on: None,
                               reset=lambda **_: (np.zeros((2, view.SENT), np.float32), np.zeros((2, 2), int)))
        collector = train.Collector(game, np.random.default_rng(0))
        collector.pulse = self.pulse()
        (self.runs / "new" / "replay-3-1.want").touch()
        count = [0]

        def advance(actions):
            count[0] += 1
            for side in (0, 1):
                game.commit.take(side, *actions[side])
            collector.start_lives, collector.full = [10, 10], [10, 10]
            done = count[0] % 70 == 0
            return *game.reset(), (0, 0), done, {"winner": 1, "ko": True, "lives": [0, 10], "decisions": 70, "cut": False, "more": False}
        collector.advance = advance
        net = SimpleNamespace(act=lambda *_: (np.zeros(2, int), np.ones(2, int), np.zeros(2), np.zeros(2)))
        Net = type("Net", (), {"act": lambda self, *_: net.act(), "__call__": lambda self, *_: (None, None, np.zeros(2))})
        from unittest import mock
        with mock.patch.object(train, "choose_opponent", return_value=("self", None)):
            data, results = collector.collect(Net(), [], 280)
        self.assertIsNotNone(collector.pulse)
        self.assertEqual(len(results), 2)
        with np.load(self.runs / "new" / "replay-3-1.npz") as saved:
            self.assertEqual(saved["obs"].shape, (70, view.SENT))
            self.assertEqual(json.loads(str(saved["about"]))["winner"], 1)


class OpeningTests(unittest.TestCase):
    def test_hit_out_of_its_own_attack(self):
        count = pulse.Openings()
        for mine, other in ((0, 0), (1, 0), (600, 0), (601, 0), (0, 0), (600, 0)):      # attacks and is hit, then is hit standing
            rows = np.zeros((2, fight.WORDS), np.int32)
            rows[0, fight.PATTERN], rows[1, fight.PATTERN] = mine, other
            count.see(rows.ravel())
        self.assertEqual((count.hit, count.swinging), ([2, 0], [1, 0]))


if __name__ == "__main__":
    unittest.main()
