"""The overnight rules: who is kept, and when the temperature goes up."""
import sys
import pathlib
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "tools"))
import night


def row(mean, error=0.02):
    return (mean, error)


class JudgeTests(unittest.TestCase):
    def test_better_needs_a_clear_win_over_the_best(self):
        self.assertEqual(night.judge(row(.06), row(.2), row(.2)), "better")
        self.assertEqual(night.judge(row(.03), row(.2), row(.2)), "same")

    def test_beating_the_best_but_losing_to_the_cpu_is_no_gain(self):
        self.assertEqual(night.judge(row(.06), row(.05), row(.2)), "same")

    def test_a_clear_gain_on_the_cpu_counts_if_the_best_is_not_stronger(self):
        self.assertEqual(night.judge(row(.0), row(.3), row(.2)), "better")
        self.assertEqual(night.judge(row(-.03), row(.3), row(.2)), "same")

    def test_worse(self):
        self.assertEqual(night.judge(row(-.06), row(.2), row(.2)), "worse")


class HeatTests(unittest.TestCase):
    def climb(self, results, wild=()):
        heat, climbing, seen = night.BASE, True, []
        for number, result in enumerate(results):
            heat, climbing = night.next_heat(heat, result, climbing, number in wild)
            seen.append(round(heat / night.BASE))
        return seen

    def test_doubles_until_something_happens(self):
        self.assertEqual(self.climb(["same"] * 4), [2, 4, 8, 16])

    def test_a_worse_round_does_not_stop_the_climb(self):
        self.assertEqual(self.climb(["same", "worse", "worse", "same"]), [2, 4, 8, 16])

    def test_back_to_normal_after_a_gain_then_up_again(self):
        self.assertEqual(self.climb(["same", "same", "better", "same"]), [2, 4, 1, 2])

    def test_stays_normal_once_play_was_nearly_random(self):
        self.assertEqual(self.climb(["same", "same", "worse", "same", "worse"], wild=(2,)), [2, 4, 1, 1, 1])

    def test_stays_normal_after_the_top(self):
        self.assertEqual(night.next_heat(night.TOP, "same", True, False), (night.BASE, False))


class CoolTests(unittest.TestCase):
    """Training is replaced by a list of how random the play is after each stretch."""

    def cool(self, levels, left=1000):
        class Fake(night.Night):
            def __init__(self):
                self.said, self.trained, self.end = [], [], None
            def train(self, folder, start, minutes, heat):
                self.trained.append((minutes, heat))
            def randomness(self, folder):
                return levels[min(len(self.trained), len(levels)) - 1]
            def over(self, spare=0):
                return len(self.trained) >= left
            def say(self, text):
                self.said.append(text)
        fake = Fake()
        fake.cool(None, None)
        return fake

    def test_goes_on_until_play_is_calm_again(self):
        fake = self.cool([4.6, 4.3, 4.0, night.CALM - .01, 3.0])
        self.assertEqual(len(fake.trained), 4)
        self.assertEqual({heat for _, heat in fake.trained}, {night.BASE})

    def test_gives_up_after_the_limit_and_says_so(self):
        fake = self.cool([4.3])
        self.assertEqual(sum(minutes for minutes, _ in fake.trained), night.COOL_LIMIT)
        self.assertIn("still", fake.said[-1])

    def test_ends_with_the_run(self):
        self.assertEqual(len(self.cool([4.3], left=2).trained), 2)


class RandomnessTests(unittest.TestCase):
    def test_mean_of_the_last_updates(self):
        import json, tempfile
        with tempfile.TemporaryDirectory() as folder:
            folder = pathlib.Path(folder)
            rows = [{"entropy": 5.0}] * 100 + [{"evaluation": {}}] + [{"entropy": 3.0}] * 50
            (folder / "log.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
            self.assertAlmostEqual(night.Night.randomness(None, folder), 3.0)


class PickTests(unittest.TestCase):
    def test_most_successful_over_all_opponents(self):
        table = {"big": {"cpu": row(.2), "same": row(-.1), "begin": row(0.)},
                 "same": {"cpu": row(.3), "big": row(.1), "begin": row(.1)},
                 "begin": {"cpu": row(.2), "big": row(0.), "same": row(-.1)}}
        self.assertEqual(night.pick(table), "same")


if __name__ == "__main__":
    unittest.main()
