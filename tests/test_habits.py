"""The book of habits, and practice players that have some."""
import pathlib
import tempfile
import unittest
from unittest import mock

import numpy as np

from bot import fight, habits, reads, styles, train

WAKE = [0, 590, 590, 593]


def wake_up(book, then, times):
    for _ in range(times):
        for move in (*WAKE, then, then, 0, 0):
            book.see([0, move], [0, 0], [0, 20000], [0, 0])


class BookTests(unittest.TestCase):
    def share(self, book, name):
        return book.numbers()[habits.NAMES.index(name)]

    def test_a_habit_shows_and_grows(self):
        book = habits.Book(0)
        self.assertEqual(book.numbers().sum(), 0)
        wake_up(book, 1, 1)
        first = self.share(book, "wake-up: attack")
        wake_up(book, 1, 5)
        self.assertGreater(first, 0.4)
        self.assertGreater(self.share(book, "wake-up: attack"), 0.7)

    def test_a_changed_mind_is_noticed(self):
        book = habits.Book(0)
        wake_up(book, 1, 8)
        wake_up(book, 34, 8)
        self.assertGreater(self.share(book, "wake-up: jump"), self.share(book, "wake-up: attack"))

    def test_lasts_through_rounds_not_matches(self):
        book = habits.Book(0)
        wake_up(book, 1, 4)
        before = self.share(book, "wake-up: attack")
        book.next_round()
        self.assertEqual(self.share(book, "wake-up: attack"), before)
        book.clear()
        self.assertEqual(self.share(book, "wake-up: attack"), 0)

    def test_hidden_keeps_the_score_only(self):
        book = habits.Book(0)
        wake_up(book, 1, 4)
        self.assertEqual(book.numbers((1, 0), hidden=True).tolist()[-2:], [1, 0])
        self.assertEqual(book.numbers((1, 0), hidden=True)[:habits.HABITS].sum(), 0)

    def test_kept_between_sessions_but_trusted_less(self):
        book, later = habits.Book(0), habits.Book(0)
        wake_up(book, 1, 8)
        with tempfile.TemporaryDirectory() as folder:
            book.save(pathlib.Path(folder) / "x.json")
            later.load(pathlib.Path(folder) / "x.json")
        self.assertTrue(0.4 < self.share(later, "wake-up: attack") < self.share(book, "wake-up: attack"))
        later.load("nowhere.json")


class PlantedTests(unittest.TestCase):
    def test_does_its_habit_on_wake_up_and_plays_on(self):
        net = mock.Mock(remembers=0)
        net.act.return_value = np.array([1]), np.array([3]), None, None
        player = styles.Planted(net, np.random.default_rng(0), 1)
        player.plan, player.loyal, player.change = {"wake-up": ("throw", (0, 7))}, 1.0, None
        record, done = np.zeros(2 * fight.WORDS, np.int32), []
        for move in [0, 0, 590, 590, 593, 0, 0, 0, 0, 0, 0]:
            record[fight.WORDS + fight.PATTERN] = move
            done.append(player(np.zeros(fight.OBS), np.zeros(2, int), record, np.random.default_rng(0)))
        self.assertEqual(done[:2], [(1, 3)] * 2)
        self.assertEqual(done[2:9], [(0, 7)] * 7)          # all the way up, then while it can act
        self.assertEqual(done[-1], (1, 3))

    def test_all_options_exist(self):
        for seed in range(200):
            player = styles.Planted(None, np.random.default_rng(seed), 0)
            for moment, (option, action) in player.plan.items():
                self.assertIn(moment, styles.Planted.LIKELY)
                self.assertLess(action[1], len(fight.BUTTONS))


class Match:
    """Rounds that always end after two decisions; player 1 wins them all."""
    notes, score = True, [0, 0]

    def __init__(self):
        self.lives, self.full, self.commit, self.decisions, self.resets = [1, 1], [1, 1], fight.Commit(), 0, []

    def cpu(self, on):
        pass

    def record(self):
        return np.zeros(2 * fight.WORDS, np.int32)

    def under_pressure(self):
        return False

    def keep_middle(self):
        pass

    def reset(self, same=False, close=False):
        self.resets.append(same)
        self.score = self.score if same else [0, 0]
        self.decisions = 0
        return np.zeros((2, 4)), np.zeros((2, 2), int)

    def step(self, actions):
        self.decisions += 1
        done, info = self.decisions == 2, None
        if done:
            self.score[0] += 1
            info = {"winner": 0, "ko": True, "lives": [1, 0], "decisions": 2, "cut": False, "more": self.score[0] < 2}
        return (np.zeros((2, 4)), np.zeros((2, 2), int)), (float(done), -float(done)), done, info


class Net:
    def act(self, obs, frames, rng):
        return np.zeros(2, int), np.zeros(2, int), np.zeros(2), np.zeros(2)

    def __call__(self, obs, frames):
        return None, None, np.full(2, 0.5)


class MatchTests(unittest.TestCase):
    def test_goes_on_until_two_wins_and_counts_the_next_round(self):
        with mock.patch.object(train, "choose_opponent", return_value=("self", None)):
            game = Match()
            data, results = train.Collector(game, np.random.default_rng(0)).collect(Net(), [], 16)
        self.assertEqual(game.resets[:4], [False, True, False, True])
        ends = data["ret"].reshape(-1, 2)[:, -1]
        self.assertAlmostEqual(ends[0], 1 + train.GAMMA * 0.5, 5)        # round 1, won: what comes next counts too
        self.assertAlmostEqual(ends[2], 1.0, 5)                          # the match is over


class TeachTests(unittest.TestCase):
    def test_the_reply_is_learned_only_for_its_habit(self):
        import sys
        sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "tools"))
        import teach_habits
        import torch
        from bot.model import Policy
        torch.manual_seed(0)
        rng, size = np.random.default_rng(0), fight.OBS + fight.NOTES
        policy = Policy(size, reads_list=False).state_dict()
        count = 1500
        option = rng.integers(0, 2, count)              # they block: throw (7). They attack: block low (28)
        rows = {"obs": rng.normal(0, 0.05, (count, size)).astype(np.float32), "frames": np.zeros((count, 2), int),
                "action": np.stack([np.zeros(count, int), np.where(option, 7, 28)], 1), "group": np.arange(count),
                "place": np.where(option, habits.PLACE["wake-up", "block"], habits.PLACE["wake-up", "attack"])}
        _, report = teach_habits.teach(policy, rows, steps=900)
        shown, none = (report[f"odds of the tested reply, {kind}"][1] for kind in ("shown", "none"))
        self.assertGreater(shown, none + 0.15)

    def test_a_match_can_begin_with_the_habits_known(self):
        book, player = habits.Book(0), styles.Planted(None, np.random.default_rng(3), 1)
        player.plan = {"wake-up": ("throw", (0, 7)), "when they dash in": ("jump", (7, 0))}
        book.expect(player.habits(), np.random.default_rng(0))
        shown = dict(zip(habits.NAMES, book.numbers()))
        self.assertGreater(shown["wake-up: throw"], 0.6)
        self.assertGreater(shown["when I dash in: jump"], 0.6)


class MeasureTests(unittest.TestCase):
    def test_a_network_with_habits_is_given_them(self):
        from bot.measure import wants_notes
        old, new = {"mean": np.zeros(fight.OBS)}, {"mean": np.zeros(fight.OBS + fight.NOTES)}
        self.assertFalse(wants_notes([old, None]))
        self.assertTrue(wants_notes([old, new]))
        with self.assertRaises(SystemExit):
            wants_notes([new, {**old, "entry.weight": 0}])


class KnockoutTests(unittest.TestCase):
    def test_blocking_at_no_health_is_not_the_end(self):
        record = np.zeros(2 * fight.WORDS, np.int32)
        record[fight.HEALTH], record[fight.PATTERN] = 5000, 177
        for move, out in ((17, False), (0, False), (620, True)):
            record[fight.WORDS + fight.PATTERN] = move
            self.assertEqual(fight.knocked_out(record), out)


if __name__ == "__main__":
    unittest.main()
