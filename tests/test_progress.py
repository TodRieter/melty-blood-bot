import pathlib
import tempfile
import unittest

from bot import progress
from bot.progress import Reading, better, verdict


def run(*rows, every=20, error=0.03):
    """Readings every 20 minutes. Each row: one number for all three yardsticks, or (cpu, start, held-out)."""
    out = []
    for i, row in enumerate(rows):
        row = row if isinstance(row, tuple) else (row,) * 3
        out.append(Reading(i * every, {n: (v, error) for n, v in zip(("cpu", "start", "held-out"), row)}))
    return out


def verdicts(readings):
    return [verdict(readings[:n + 1])[0] for n in range(len(readings))]


class VerdictTests(unittest.TestCase):
    def test_steady_gain_goes_on(self):
        self.assertEqual(verdicts(run(0, .1, .2, .3, .4, .5, .6)), ["go on"] * 7)

    def test_no_change_stops_after_an_hour(self):
        self.assertEqual(verdicts(run(0, 0, 0, 0, 0)), ["go on", "go on", "go on", "go on", "flat"])

    def test_gain_that_ends_is_flat_an_hour_later(self):
        self.assertEqual(verdicts(run(0, .2, .2, .2, .2, .2)), ["go on"] * 5 + ["flat"])

    def test_one_unlucky_check_does_not_end_a_run(self):
        self.assertEqual(verdicts(run(0, .05, .10, .15, .20, .12, .30)), ["go on"] * 7)

    def test_one_bad_check_is_not_a_fall(self):
        self.assertNotIn("falling", verdicts(run(0, .1, (.2, -.2, .2), .3, .4, .5)))

    def test_two_bad_checks_are(self):
        word, why = verdict(run(0, (.1, -.3, .1), (.2, -.3, .2)))
        self.assertEqual(word, "falling")
        self.assertIn("start", why)

    def test_two_different_yardsticks_once_each_are_not(self):
        self.assertEqual(verdict(run(0, (.1, -.3, .1), (-.3, .1, .1)))[0], "go on")

    def test_old_gain_does_not_hide_a_fall(self):
        self.assertEqual(verdict(run(0, .3, .5, .6, .6, (.9, .1, .9), (.9, .1, .9)))[0], "falling")


class BetterTests(unittest.TestCase):
    def test_small_is_luck(self):
        a, b, c = run(0, .02, .2)
        self.assertFalse(better(b, a))
        self.assertTrue(better(c, a))


class FileTests(unittest.TestCase):
    def test_a_restart_carries_on(self):
        with tempfile.TemporaryDirectory() as name:
            folder = pathlib.Path(name)
            self.assertEqual(progress.read(folder), ([], None))
            rows = run(0, .2, .2, .2, .2)
            for i, row in enumerate(rows):
                progress.add(folder, row, best=i == 1)
            readings, best = progress.read(folder)
            self.assertEqual(readings, rows)
            self.assertEqual(best, rows[1])
            self.assertEqual(verdict(readings), verdict(rows))


class ScoreTests(unittest.TestCase):
    def test_mean_and_error(self):
        mean, error = progress.score([1, -1] * 50)
        self.assertAlmostEqual(mean, 0)
        self.assertAlmostEqual(error, 0.1005, places=3)


if __name__ == "__main__":
    unittest.main()
