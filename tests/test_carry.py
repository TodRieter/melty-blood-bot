"""tools/carry_test.py: the memory carries over between matches only when asked, and the habit notes do in both ways."""
import io
import pathlib
import sys
import unittest
from contextlib import redirect_stdout
from unittest import mock

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "tools"))
import carry_test
from bot import train


class Game:
    """Rounds of three decisions; player 1 wins every round, each round a little bigger if the net remembers more."""

    def __init__(self):
        self.full, self.books, self.resets = [1, 1], ["empty"], []

    def reset(self, middle=None, same=False):
        self.resets.append(same)
        if not same:
            self.books = ["empty"]
        self.steps = 0
        return np.zeros((2, 4), np.float32), np.zeros((2, 3), np.int64)

    def step(self, actions):
        self.steps += 1
        self.books.append("seen")
        return (np.zeros((2, 4), np.float32), np.zeros((2, 3), np.int64)), 0, self.steps == 3, {"lives": [1, 0.5]}


class Net:
    remembers = 2

    def __init__(self):
        self.mind, self.forgot = {}, 0

    def forget(self):
        self.mind.clear()
        self.forgot += 1

    def act(self, obs, frames, rng, lean=None):
        self.mind[0] = self.mind.get(0, np.zeros(2)) + 0.1
        return np.zeros(2, int), np.zeros(2, int), None, None


class SeriesTests(unittest.TestCase):
    def run_series(self, carry):
        game, net = Game(), Net()
        with mock.patch.object(train, "play", lambda *a, **k: (0, 0)):
            rows = carry_test.series(game, net, np.random.default_rng(0), 0, 5, 0, 3, carry)
        return rows, game, net

    def test_a_carried_memory_starts_each_match_where_the_last_ended(self):
        rows, _, net = self.run_series(True)
        self.assertEqual(rows[0][3], 0.0)
        self.assertAlmostEqual(rows[1][3], 0.6)          # two rounds of three decisions
        self.assertAlmostEqual(rows[2][3], 1.2)
        self.assertEqual(net.forgot, 1)

    def test_a_fresh_memory_is_empty_at_every_match(self):
        rows, _, net = self.run_series(False)
        self.assertEqual([row[3] for row in rows], [0.0, 0.0, 0.0])

    def test_matches_are_best_of_three_and_the_notes_go_on(self):
        rows, game, _ = self.run_series(False)
        self.assertEqual(game.resets, [False, True] * 3)      # player 1 wins two rounds: the match is over
        self.assertTrue(all(row[2] for row in rows))
        self.assertGreater(len(game.books), 6)                # notes of earlier matches were put back

    def test_the_report_compares_from_the_second_match_on(self):
        table = {"carried": [[[m, 0.5, 1, 0] for m in range(3)]] * 4, "fresh": [[[m, 0.2, 0, 0] for m in range(3)]] * 4}
        with redirect_stdout(io.StringIO()) as out:
            gain, _ = carry_test.report(table)
        self.assertAlmostEqual(gain, 0.3)
        self.assertIn("+100.0%", out.getvalue())


if __name__ == "__main__":
    unittest.main()
