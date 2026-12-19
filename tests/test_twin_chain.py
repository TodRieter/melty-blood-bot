import sys
import pathlib
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "runs"))
import twin_chain


class ChainTests(unittest.TestCase):
    def test_reads_every_version_measured_together(self):
        text = ("reads-fast/at-20.1m vs habits2: matches won 47.2% +-5.1% of 360, rounds 50%\n    akiha vs aoko 40%\n"
                "reads-twin/at-20.1m vs habits2: matches won 43.0% +-5.1% of 360, rounds 48%\n")
        self.assertEqual(twin_chain.results(text), {"reads-fast/at-20.1m": (47.2, 360), "reads-twin/at-20.1m": (43.0, 360)})
        self.assertEqual(twin_chain.label("runs/reads-twin/at-20.1m.pt"), "reads-twin/at-20.1m")

    def test_measuring_again_pools_and_the_best_is_the_highest_pooled(self):
        ratings = {}
        twin_chain.pool(ratings, "a.pt", 50.0, 360)
        twin_chain.pool(ratings, "b.pt", 48.0, 360)
        self.assertEqual(twin_chain.best(ratings), "a.pt")
        twin_chain.pool(ratings, "a.pt", 40.0, 360)         # it was luck
        self.assertAlmostEqual(twin_chain.rate(ratings, "a.pt"), 45.0)
        self.assertEqual(twin_chain.best(ratings), "b.pt")

    def test_longer_slices_go_only_when_clearly_worse_than_both_twins(self):
        self.assertTrue(twin_chain.longer_kept(46.0, 42.0, 39.0))       # within 4 points of the lower twin
        self.assertFalse(twin_chain.longer_kept(46.0, 45.0, 43.0))      # 2 below both, the twins only 1 apart
        self.assertTrue(twin_chain.longer_kept(44.0, 44.0, 50.0))

    def test_slope_is_points_per_3_million_over_the_last_four_checkpoints(self):
        checks = [(5.0, 10.0), (11.1, 44.2), (14.1, 40.6), (17.1, 45.6), (20.1, 46.0)]
        self.assertAlmostEqual(twin_chain.slope(checks), 3 * 15.6 / 45, places=3)
        self.assertEqual(twin_chain.slope(checks[:2]), 0.0)                 # too few to tell

    def test_flat_only_when_not_the_best_and_not_rising(self):
        self.assertFalse(twin_chain.flat(new_is_best=True, rising=-1.0))
        self.assertFalse(twin_chain.flat(new_is_best=False, rising=0.6))
        self.assertTrue(twin_chain.flat(new_is_best=False, rising=0.2))
        self.assertEqual((twin_chain.LIMIT, twin_chain.PATIENCE), (100_000_000, 3))


if __name__ == "__main__":
    unittest.main()
