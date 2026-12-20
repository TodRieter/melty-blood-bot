"""Scoring trials: the same matchups for every variant, their weights, reading the judge's results, and the meter value."""
import json, pathlib, tempfile, unittest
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
