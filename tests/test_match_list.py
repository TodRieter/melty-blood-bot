import unittest

from bot.match_list import AFTER, MatchList
from bot.reads import Event


def event(option, moment="wake-up", band="near", move=80, corner=False):
    return Event(moment, option, move, band, corner)


class MatchListTests(unittest.TestCase):
    def setUp(self):
        self.list = MatchList()

    def pick(self, *options, **more):
        for option in options:
            self.list.add([event(option, **more)], 0, (1.0, 1.0))

    def test_keeps_everything_across_rounds(self):
        self.pick("shield", "shield")
        self.list.next_round()
        self.pick("shield")
        self.assertEqual([(e.option, e.round) for e in self.list.entries], [("shield", 1), ("shield", 1), ("shield", 2)])
        self.assertEqual(self.list.habit("wake-up").option, "shield")

    def test_one_or_two_are_not_a_habit(self):
        self.pick("shield", "shield")
        self.assertIsNone(self.list.habit("wake-up"))

    def test_a_mixed_player_has_no_habit(self):
        self.pick("shield", "jump", "attack", "shield", "block", "jump", "attack")
        self.assertIsNone(self.list.habit("wake-up"))

    def test_three_of_five_can_be_chance(self):
        self.pick("shield", "jump", "shield", "attack", "shield")
        self.assertIsNone(self.list.habit("wake-up"))

    def test_numbers_of_a_habit(self):
        self.pick("shield", "shield", "jump", "shield", "shield")
        habit = self.list.habit("wake-up")
        self.assertEqual((habit.option, habit.times, habit.out_of), ("shield", 4, 5))

    def test_recent_choices_win(self):
        self.pick(*["shield"] * 12, *["jump"] * 6)
        self.assertEqual(self.list.habit("wake-up").option, "jump")

    def test_range_matters_when_it_was_seen_often_enough(self):
        self.pick(*["shield"] * 5, band="near")
        self.pick(*["jump"] * 4, band="far")
        self.assertEqual(self.list.habit("wake-up", "near").option, "shield")
        self.assertEqual(self.list.habit("wake-up", "far").option, "jump")
        self.assertIsNone(self.list.habit("wake-up", "middle"))        # nothing seen there, and mixed overall

    def test_other_ranges_fill_in(self):
        self.pick(*["shield"] * 4, band="near")
        self.assertEqual(self.list.habit("wake-up", "far").option, "shield")

    def test_what_the_bot_did_and_how_it_went(self):
        self.list.add([event("shield")], 0, (1.0, 1.0))
        self.list.add([], 55, (1.0, 1.0))                              # the bot throws
        for _ in range(AFTER):
            self.list.add([], 55, (1.0, 0.8))
        entry = self.list.entries[0]
        self.assertEqual(entry.answer, "throw")
        self.assertAlmostEqual(entry.swing, 0.2)

    def test_a_round_end_closes_the_open_ones(self):
        self.list.add([event("shield")], 0, (1.0, 0.1))
        self.list.add([], 1, (1.0, 0.0))
        self.list.next_round()
        self.assertAlmostEqual(self.list.entries[0].swing, 0.1)
        self.list.add([], 0, (1.0, 1.0))                               # full health again is not a swing
        self.assertAlmostEqual(self.list.entries[0].swing, 0.1)

    def test_words(self):
        self.pick("shield", "shield", "shield")
        self.assertEqual(self.list.summary(), ["on wake-up you shield (3 of 3)"])
        self.assertEqual(self.list.summary(), [])                      # only what changed


if __name__ == "__main__":
    unittest.main()
