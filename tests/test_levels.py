"""Changing the level while the bot plays."""
import pathlib
import tempfile
import unittest
from unittest import mock

import numpy as np

from bot import fight, levels, play, reads


class KeyTests(unittest.TestCase):
    def picked(self, held, here=True):
        return play.level_key(lambda key: key in held, here)

    def test_ctrl_and_a_number(self):
        for level in range(1, 6):
            self.assertEqual(self.picked({play.CTRL, ord(str(level))}), level)
            self.assertEqual(self.picked({play.CTRL, play.NUMPAD + level}), level)

    def test_not_without_ctrl_or_in_another_program(self):
        self.assertIsNone(self.picked({ord("3")}))
        self.assertIsNone(self.picked({play.CTRL, ord("3")}, here=False))
        self.assertIsNone(self.picked({play.CTRL, ord("7")}))


class ChangeTests(unittest.TestCase):
    def test_a_new_level_forgets_what_was_seen_before(self):
        game = play.Game.__new__(play.Game)
        game.delay, game.seen, game.characters = 0, ["long ago"], [99, 99]
        game.set_level(1)
        self.assertEqual((game.delay, game.seen), ((levels.LATEST, levels.LATEST), []))

    def test_the_same_level_changes_nothing(self):
        game = play.Game.__new__(play.Game)
        game.characters = [99, 99]
        game.delay, game.seen = None, []
        game.set_level(2)
        game.seen = ["now"]
        game.set_level(2)
        self.assertEqual(game.seen, ["now"])


class DifficultyTests(unittest.TestCase):
    """The game counts its difficulty from 0."""

    def levels(self, level=None):
        found = play.Levels.__new__(play.Levels)
        found.level, found.setting = level or 5, 0 if level is None else None
        return found

    def test_the_first_match_takes_the_games_difficulty(self):
        levels = self.levels()
        self.assertTrue(levels.follow(1))
        self.assertEqual(levels.level, 2)

    def test_a_level_picked_with_the_keys_stays_until_the_difficulty_changes(self):
        levels = self.levels()
        levels.follow(4)
        levels.level = 3
        self.assertFalse(levels.follow(4))          # a pause, or the next match at the same difficulty
        self.assertEqual(levels.level, 3)
        levels.follow(0)
        self.assertEqual(levels.level, 1)

    def test_a_level_given_at_the_start_holds_until_the_difficulty_changes(self):
        levels = self.levels(level=4)
        levels.follow(1)
        self.assertEqual(levels.level, 4)
        levels.follow(2)
        self.assertEqual(levels.level, 3)

    def test_nonsense_is_ignored(self):
        levels = self.levels()
        self.assertFalse(levels.follow(77))
        self.assertEqual(levels.level, 5)


@mock.patch.object(levels, "HESITATE", -1)
class SlipTests(unittest.TestCase):
    def record(self, mine=0, move=0, apart=20000):
        record = np.zeros(2 * fight.WORDS, np.int32)
        record[fight.PATTERN], record[fight.WORDS + fight.PATTERN], record[fight.WORDS + fight.X] = mine, move, apart
        return record

    def slips(self, way=0, sure=True):
        rng = mock.Mock()
        rng.random.return_value, rng.choice.return_value = 0.0 if sure else 0.99, way
        slips = levels.Slips(0, rng)
        slips.take(self.record(), 99, 1.0, (0, 0))
        return slips

    def test_full_strength_is_never_touched(self):
        slips = self.slips()
        for _ in range(3):
            self.assertEqual(slips.take(self.record(move=605), 99, 0.0, (1, 3)), (1, 3))
            slips.take(self.record(), 99, 0.0, (0, 0))
        self.assertEqual(slips.made, [0, 0, 0, 0])

    def test_a_dropped_combo_ends(self):
        slips = self.slips()
        done = [slips.take(self.record(move=605), 99, 1.0, (1, 3)) for _ in range(levels.DROP + 1)]
        self.assertEqual(done, [(1, levels.NO_BUTTON)] * levels.DROP + [(1, 3)])

    def test_the_guard_fails_in_three_ways(self):
        for way, done in ((0, (5, levels.LOW)), (1, (0, 0)), (2, (0, 1))):
            self.assertEqual(self.slips(way).take(self.record(move=1), 99, 1.0, (5, levels.HIGH)), done)

    def test_only_close_attacks_fool_the_guard(self):
        self.assertEqual(self.slips(1).take(self.record(move=1, apart=200000), 99, 1.0, (5, levels.HIGH)), (5, levels.HIGH))

    def test_a_punish_is_missed_after_blocking(self):
        slips = self.slips()
        slips.take(self.record(mine=17), 99, 1.0, (5, 0))
        self.assertEqual(slips.take(self.record(), 99, 1.0, (1, 1)), (1, levels.NO_BUTTON))

    def test_it_hesitates_now_and_then(self):
        with mock.patch.object(levels, "HESITATE", 0.5):
            slips = levels.Slips(0, np.random.default_rng(0))
            done = [slips.take(self.record(), 99, 1.0, (1, 3)) for _ in range(60)]
        self.assertEqual(set(done), {(1, 3), (1, levels.NO_BUTTON)})

    def test_without_bad_luck_nothing_changes(self):
        slips = self.slips(sure=False)
        self.assertEqual(slips.take(self.record(move=605), 99, 1.0, (1, 3)), (1, 3))

    def test_measured_characters_use_their_own_numbers(self):
        self.assertEqual(levels.handicap(12, 2, {12: {2: 0.9}}), 0.9)
        self.assertEqual(levels.handicap(15, 2, {12: {2: 0.9}}), levels.USUAL[2])
        self.assertEqual(levels.handicap(12, 5, {12: {5: 0.9}}), 0.0)


class SimPaLTests(unittest.TestCase):
    def test_it_gets_easier_when_it_wins_and_harder_when_it_loses(self):
        with tempfile.TemporaryDirectory() as folder:
            file = pathlib.Path(folder) / "simpal.json"
            pal = levels.SimPaL(file)
            start = pal.handicap(15, 12)
            close = pal.round_over(15, 12, 0.0, 0.1)
            clear = pal.round_over(15, 12, 0.0, 0.9)
            self.assertTrue(start < close < clear)
            self.assertGreater(clear - close, close - start)
            self.assertLess(pal.round_over(15, 12, 0.5, 0.0), clear)
            self.assertEqual(levels.SimPaL(file).handicap(15, 12), pal.handicap(15, 12))      # remembered
            for _ in range(50):
                pal.round_over(15, 12, 1.0, 0.0)
            self.assertEqual(pal.handicap(15, 12), 0.0)

    def test_its_reactions_stay_human_however_well_it_plays(self):
        for handicap in (0.0, 1.0):
            game = play.Game.__new__(play.Game)
            game.delay, game.seen, game.characters, game.simpal = 0, [], [15, 12], mock.Mock()
            game.simpal.handicap.return_value = handicap
            game.set_level(levels.SIMPAL)
            self.assertEqual(game.delay, (levels.SIMPAL_DELAY,) * 2)

    def test_the_game_difficulty_never_picks_it(self):
        found = play.Levels.__new__(play.Levels)
        found.level, found.setting = 5, 0
        self.assertFalse(found.follow(5))


class DelayTests(unittest.TestCase):
    def test_each_player_can_have_its_own_delay(self):
        game = fight.Fight.__new__(fight.Fight)
        game.listed, game.seen, game.delay, game.moves = False, [], (2, 0), fight.moves.MoveList()
        game.history = np.zeros((2, fight.HISTORY, fight.HISTORY_ROW), np.float32)
        for now in range(5):
            game.look = lambda: (np.full((2, fight.OBS), now, np.float32), np.full((2, 2), now))
            obs, frames = game.observe()
        self.assertEqual((obs[0, 0], obs[1, 0], frames[0, 0], frames[1, 0]), (2, 4, 2, 4))


if __name__ == "__main__":
    unittest.main()
