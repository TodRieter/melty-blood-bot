"""Scoring trials: the same matchups for every variant, their weights, reading the judge's results, and the meter value."""
import json, pathlib, tempfile, unittest, unittest.mock
import numpy as np
from bot import fight, scoring, train, trials


class GroupTests(unittest.TestCase):
    def test_every_variant_gets_one_copy_of_each_matchup(self):
        copies = [(1, "aoko", "akiha"), (2, "aoko", "akiha"), (3, "saber", "mash"), (4, "saber", "mash")]
        self.assertEqual(trials.groups(copies, [("aoko", "akiha"), ("saber", "mash")], 2), [[1, 3], [2, 4]])

    def test_a_matchup_one_variant_can_not_have_is_left_out_for_all(self):
        copies = [(1, "aoko", "akiha"), (2, "aoko", "akiha"), (3, "saber", "mash")]
        self.assertEqual(trials.groups(copies, [("aoko", "akiha"), ("saber", "mash")], 2), [[1], [2]])


class WeightTests(unittest.TestCase):
    def test_the_meter_value_variant_replaces_the_meter_rules(self):
        mine = trials.weights("meter_value", card=pathlib.Path("no-such-file.json"))
        self.assertEqual(mine["meter_value"], {"value": 0.15, "on": True})
        self.assertFalse(mine["meter"]["on"])
        self.assertFalse(mine["moon"]["on"])
        self.assertTrue(mine["reads"]["on"])                        # the reads bonus stays, and fades
        today = trials.weights("today", card=pathlib.Path("no-such-file.json"))
        self.assertEqual(today["meter_value"]["value"], 0.0)       # off by default

    def test_a_runs_own_file_sets_the_weights(self):
        keep = (fight.METER_VALUE, fight.HEALING)
        try:
            with tempfile.TemporaryDirectory() as folder:
                file = pathlib.Path(folder) / "scoring.json"
                file.write_text(json.dumps(trials.weights("meter_value", card=pathlib.Path("no-such-file.json"))))
                used = scoring.apply(str(file))                    # as the copies' processes get it (MB_SCORING)
                self.assertEqual((fight.METER_VALUE, fight.HEALING, used["meter"], used["reads_fade"]), (0.15, 1.0, 0.0, 20.0))
        finally:
            scoring.apply(pathlib.Path("no-such-file.json"))
            fight.METER_VALUE, fight.HEALING = keep


class ResultTests(unittest.TestCase):
    def test_reads_the_judges_lines(self):
        lines = ["trial-1-today vs habits2: matches won 62.5% +-8.1% of 120, rounds 60.0% | a round: ...", "    aoko-akiha 60%",
                 "trial-1-meter_value vs habits2: matches won 70.0% +-7.0% of 120, rounds 66.0%"]
        self.assertEqual(trials.read_results(lines), {"trial-1-today": {"habits2": [0.625, 0.081, 120]},
                                                      "trial-1-meter_value": {"habits2": [0.7, 0.07, 120]}})


class MeterValueTests(unittest.TestCase):
    def record(self, meters):
        out = np.zeros(2 * fight.WORDS, np.int64)
        out[fight.METER], out[fight.WORDS + fight.METER] = meters
        return out

    def test_spending_costs_and_charging_gains(self):
        keep = (fight.METER_VALUE, fight.HEALING)
        try:
            fight.METER_VALUE, fight.HEALING = 0.15, 1.0
            won = fight.position_won(self.record((20000, 0)), self.record((10000, 5000)), [100, 100], [100, 100], [100, 100])
            self.assertAlmostEqual(won[0], -0.15)               # one bar spent
            self.assertAlmostEqual(won[1], 0.075)               # half a bar charged
            won = fight.position_won(self.record((0, 0)), self.record((0, 0)), [50, 100], [60, 90], [100, 100])
            self.assertAlmostEqual(won[0], 0.1)                 # healed a tenth of the bar; losses are the usual reward's
            self.assertEqual(won[1], 0.0)
            fight.METER_VALUE = fight.HEALING = 0.0
            self.assertEqual(fight.position_won(self.record((30000, 0)), self.record((0, 0)), [1, 1], [2, 1], [1, 1]), [0.0, 0.0])
        finally:
            fight.METER_VALUE, fight.HEALING = keep


class FadeTests(unittest.TestCase):
    def test_a_helper_that_joins_later_gets_the_fade_too(self):
        crew = train.Crew.__new__(train.Crew)
        crew.kinds = {"pool": [], "anchor": [], "rival": {}, "stage": None, "fade": None}
        crew.remember(("fade", 0.5))
        crew.remember(("fade", 0.4))
        self.assertEqual(crew.replay(), [("fade", 0.4)])


if __name__ == "__main__":
    unittest.main()


class EvolveTests(unittest.TestCase):
    def test_a_child_changes_one_or_two_weights_within_their_limits(self):
        rng = np.random.default_rng(1)
        parent = trials.weights("meter_value", card=pathlib.Path("no-such-file.json"))
        for _ in range(50):
            child, words = trials.mutate(parent, rng)
            changed = [name for name in child if child[name] != parent[name]]
            self.assertTrue(words)
            self.assertLessEqual(len(changed), 2)
            self.assertTrue(set(changed) <= set(trials.GENES))
            for name in changed:
                most = scoring.WEIGHTS[scoring.NAMES.index(name)][6]
                self.assertTrue(0 <= child[name]["value"] <= most)

    def test_the_better_half_is_kept_and_the_rest_are_their_children(self):
        family = {"members": [{"id": f"1{l}", "gen": 1, "mean": m, "weights": trials.weights("today", card=pathlib.Path("x")),
                               "folder": f"t-1{l}", "change": "x"} for l, m in zip("abcd", (0.4, 0.7, 0.5, 0.6))]}
        new = trials.breed(family, np.random.default_rng(2))
        self.assertEqual([m["id"] for m in new], ["2a", "2b", "2c", "2d"])
        self.assertEqual([m["parent"] for m in new], ["1b", "1d", "1b", "1d"])
        self.assertEqual([m["from"] for m in new], ["t-1b", "t-1d", "t-1b", "t-1d"])       # children go on from the parent's network
        self.assertEqual([m["kept"] for m in family["members"][:4]], [False, True, False, True])
        self.assertEqual(trials.best(family)["id"], "1b")

    def test_a_plain_trials_results_become_generation_one(self):
        with tempfile.TemporaryDirectory() as folder:
            trial = pathlib.Path(folder) / "trial-1"
            trial.mkdir()
            (pathlib.Path(folder) / "trial-1-today").mkdir()
            (pathlib.Path(folder) / "trial-1-today" / "scoring.json").write_text('{"meter": {"value": 0.25, "on": true}}')
            (trial / "results.json").write_text(json.dumps({"variants": {"today": "T", "meter_value": "M", "start": "S"},
                                                            "decisions": 3000000, "pairs": [["saber", "aoko"]],
                                                            "won": {"today": {"zoner": [0.6, 0.1, 100]}, "start": {"zoner": [0.5, 0.1, 100]}}}))
            family = trials.family_of(trial)
            self.assertEqual([(m["id"], m["folder"], m["mean"]) for m in family["members"]],
                             [("1a", "trial-1-today", 0.6), ("1b", "trial-1-meter_value", 0.0)])
            self.assertEqual(family["members"][0]["weights"]["meter"]["value"], 0.25)
            self.assertEqual(family["start"], {"zoner": [0.5, 0.1, 100]})


class LoopTests(unittest.TestCase):
    def make(self, runs, **extra):
        trial = trials.Trial([("saber", "aoko")], runs=runs, folder="trial-9", start="habits2", say=lambda *a: None, **extra)
        trial.open_copies = lambda: [(1, "saber", "aoko"), (2, "saber", "aoko"), (3, "saber", "aoko"), (4, "saber", "aoko")]
        trial.keep_muted = trial.prepare = lambda: None
        trial.rival_files, trained = [], []

        def train_all(members, teams, family):
            for m in members:
                m["folder"], m["state"] = f"trial-9-{m['id']}", "trained"
            trained.append([m["id"] for m in members])

        def judge(members, pids, family):
            for m in members:
                m.update(won={"zoner": [0.5 + 0.01 * len(m["change"]) % 0.4, 0.1, 100]}, state="judged")
                m["mean"] = trials.mean(m["won"])
            family["start"] = family["start"] or {"zoner": [0.5, 0.1, 100]}
        trial.train_all, trial.judge = train_all, judge
        return trial, trained

    def test_generations_follow_each_other_and_are_saved(self):
        with tempfile.TemporaryDirectory() as folder, unittest.mock.patch("bot.trainer.others", lambda: []):
            trial, trained = self.make(pathlib.Path(folder), variants=["today", "meter_value"], generations=3, population=4)
            self.assertTrue(trial.run())
            self.assertEqual(trained, [["1a", "1b", "1c", "1d"], ["2a", "2b", "2c", "2d"], ["3a", "3b", "3c", "3d"]])
            family = json.loads((pathlib.Path(folder) / "trial-9" / "family.json").read_text())
            self.assertEqual(len(family["members"]), 12)
            self.assertEqual(sum(m.get("kept") is True for m in family["members"] if m["gen"] == 1), 2)

    def test_a_plain_trial_goes_on_evolving(self):
        with tempfile.TemporaryDirectory() as folder, unittest.mock.patch("bot.trainer.others", lambda: []):
            runs = pathlib.Path(folder)
            (runs / "trial-9").mkdir()
            (runs / "trial-9" / "results.json").write_text(json.dumps({
                "variants": {"today": "T", "meter_value": "M", "start": "S"}, "decisions": 3000000, "pairs": [["saber", "aoko"]],
                "won": {"today": {"zoner": [0.6, 0.1, 100]}, "meter_value": {"zoner": [0.7, 0.1, 100]}, "start": {"zoner": [0.5, 0.1, 100]}}}))
            trial, trained = self.make(runs, generations=3)
            self.assertEqual(trial.size, 2)
            self.assertTrue(trial.run())
            self.assertEqual(trained, [["2a", "2b"], ["3a", "3b"]])            # generation 1 is not trained again
            family = json.loads((runs / "trial-9" / "family.json").read_text())
            self.assertEqual(family["members"][2]["parent"], "1b")              # meter value won generation 1


class LoadTests(unittest.TestCase):
    def test_our_loader_gives_the_same_as_torch_and_falls_back(self):
        import torch
        from bot.model import load
        saved = {"policy": {"w": torch.ones(3)}, "scale": (np.zeros(2, np.float32), np.ones(2)), "pool": [np.arange(3)], "obs": 7}
        with tempfile.TemporaryDirectory() as folder:
            file = pathlib.Path(folder) / "x.pt"
            torch.save(saved, file)
            got = load(file)
            self.assertTrue(torch.equal(got["policy"]["w"], saved["policy"]["w"]))
            self.assertEqual(got["scale"][0].dtype, np.float32)
            self.assertEqual(got["pool"][0].tolist(), [0, 1, 2])

            class Odd:                                   # anything the safe loader refuses: loaded the old way
                pass
            globals()["Odd"] = Odd
            Odd.__module__, Odd.__qualname__ = __name__, "Odd"
            torch.save({"odd": Odd()}, file)
            self.assertIsInstance(load(file)["odd"], Odd)


class FromMemberTests(unittest.TestCase):
    def test_a_trial_can_start_from_earlier_members_weights_alone_or_together(self):
        card = pathlib.Path("no-such-file.json")
        with tempfile.TemporaryDirectory() as folder:
            runs = pathlib.Path(folder)
            for name, change in (("t-2b", {"healing": {"value": 0.3, "on": True}}), ("t-4b", {"meter": {"value": 0.346, "on": True}})):
                (runs / name).mkdir()
                (runs / name / "scoring.json").write_text(json.dumps({**trials.weights("today", card=card), **change}))
            self.assertTrue(trials.known("from:t-2b+t-4b", runs))
            self.assertFalse(trials.known("from:t-9z", runs))
            self.assertFalse(trials.known("nonsense", runs))
            both = trials.weights("from:t-2b+t-4b", card=card, runs=runs)
            self.assertEqual((both["healing"]["value"], both["meter"]["value"], both["reads"]["value"]), (0.3, 0.346, 0.5))
            self.assertEqual(trials.title("from:t-4b", runs, card), "Like t-4b: meter and forced release 0.346")
