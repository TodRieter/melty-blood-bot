"""Weights set in the Melty Bot window (bot/scoring.py), the bot list's sort numbers (hub.rating, train.lineage)."""
import json, pathlib, tempfile, unittest

from bot import fight, hub, meter_score, scoring, styles, train


class ScoringTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.file = pathlib.Path(self.folder.name) / "scoring.json"
        self.addCleanup(self.folder.cleanup)
        self.addCleanup(scoring.apply, self.file.with_name("none.json"))        # the defaults again

    def test_defaults_are_todays_values(self):
        used = scoring.apply(self.file)
        self.assertEqual((fight.DEALT, fight.TAKEN, fight.KO_WIN, fight.TIME_WIN), (1.0, 1.0, 1.0, 0.3))
        self.assertEqual((meter_score.KAPPA, meter_score.MOON_KAPPA, train.ZONER_SHARE, styles.Zoner.LOOP), (0.25, 0.5, 0.15, 0.5))
        self.assertEqual(set(used), set(scoring.NAMES))

    def test_saved_weights_reach_their_modules_and_off_is_zero(self):
        scoring.save({"moon": {"value": 1.5, "on": True}, "meter": {"value": 0.25, "on": False}, "loops": {"value": 0.8}}, self.file)
        scoring.apply(self.file)
        self.assertEqual((meter_score.MOON_KAPPA, meter_score.KAPPA, styles.Zoner.LOOP), (1.5, 0.0, 0.8))

    def test_only_changes_are_kept_and_reset_brings_the_defaults_back(self):
        kept = scoring.save({"dealt": {"value": 1.0, "on": True}, "taken": {"value": 2.0, "on": True}}, self.file)
        self.assertEqual(list(kept), ["taken"])
        self.assertEqual(next(r for r in scoring.table(self.file) if r["name"] == "taken")["value"], 2.0)
        scoring.reset(self.file)
        self.assertEqual(next(r for r in scoring.table(self.file) if r["name"] == "taken")["value"], 1.0)

    def test_bad_values_are_refused(self):
        for bad in ({"moon": {"value": -1}}, {"moon": {"value": 99}}, {"moon": {"value": "x"}}, {"nope": {"value": 1}}):
            with self.assertRaises(ValueError):
                scoring.save(bad, self.file)


class RewardTests(unittest.TestCase):
    def test_damage_weights_count_for_each_side_on_its_own(self):
        self.addCleanup(setattr, fight, "TAKEN", fight.TAKEN)
        fight.TAKEN = 2.0
        lost = [0.1, 0.3]           # what each lost: the same sums as Fight.step
        rewards = [fight.DEALT * lost[1] - fight.TAKEN * lost[0], fight.DEALT * lost[0] - fight.TAKEN * lost[1]]
        self.assertAlmostEqual(rewards[0], 0.1)
        self.assertAlmostEqual(rewards[1], -0.5)


class SortNumberTests(unittest.TestCase):
    def test_rating_is_the_best_checkpoint_for_best_pt_and_the_newest_otherwise(self):
        ratings = {"runs/a/at-10.0m.pt": [30, 60], "runs/a/at-13.0m.pt": [24, 60], "runs/b/at-1m.pt": [6, 6]}
        self.assertEqual(hub.rating(ratings, "a", True), 50.0)
        self.assertEqual(hub.rating(ratings, "a", False), 40.0)
        self.assertIsNone(hub.rating(ratings, "c", True))

    def test_lineage_reads_before_txt_or_the_loops_base(self):
        with tempfile.TemporaryDirectory() as name:
            runs = pathlib.Path(name)
            (runs / "x").mkdir(); (runs / "y").mkdir(); (runs / "z").mkdir()
            (runs / "x" / "before.txt").write_text("43870928")
            (runs / "twin-chain.json").write_text(json.dumps({"folder": "y", "base": 32826157}))
            self.assertEqual([train.lineage(runs / f) for f in "xyz"], [43870928, 32826157, 0])


if __name__ == "__main__":
    unittest.main()
