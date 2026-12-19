"""Starting the live bot without help: idle training copies are left alone, running training is stopped when asked."""
import pathlib
import tempfile
import unittest

from bot import play

GAME = play.GAME


class RunningTests(unittest.TestCase):
    def test_skips_training_copies_and_other_games(self):
        lines = [f"11 {GAME}", f"22 {GAME.upper()}", "33 ", r"44 E:\SteamLibrary\MBTL.exe"]
        self.assertEqual(play.own_copy(lines, {"11"}), 22)
        self.assertIsNone(play.own_copy(lines, {"11", "22"}))


class TrainingTests(unittest.TestCase):
    LINES = ['5 "python.exe" tools/night.py runs/night --until 08:00',
             '6 "python.exe" -u -m bot.train runs\\night\\round01 --start x',
             '7 "python.exe" -u -m bot.measure a.pt',
             '8 "python.exe" -c "from multiprocessing.spawn import spawn_main"',
             '9 "python.exe" -m bot.play --level 5']

    def test_finds_training_and_nothing_else(self):
        self.assertEqual([pid for pid, _ in play.training(self.LINES)], [5, 6, 7])

    def test_drivers_end_first_and_the_trainer_may_save(self):
        ended, asked = [], []
        play.stop_training(play.training(self.LINES), end=ended.append, ask=asked.append, wait=lambda pid: True)
        self.assertEqual(ended, [5, 7])
        self.assertEqual(asked, [pathlib.Path("runs\\night\\round01")])

    def test_a_trainer_that_does_not_stop_is_ended(self):
        ended = []
        play.stop_training([(6, self.LINES[1])], end=ended.append, ask=lambda folder: None, wait=lambda pid: False)
        self.assertEqual(ended, [6])


class AnswerTests(unittest.TestCase):
    def test_only_a_clear_s_stops_the_training(self):
        self.assertEqual([play.wish(a) for a in ("", "p", "y", "S ", "stop", "c", "n")],
                         ["play", "play", "play", "stop", "stop", "cancel", "cancel"])


class RoomTests(unittest.TestCase):
    def test_training_programs_and_copies_give_way_but_not_the_live_game(self):
        lines = TrainingTests.LINES
        self.assertEqual(play.background(lines, {"11", "22"}), [5, 6, 7, 8, 11, 22])


if __name__ == "__main__":
    unittest.main()
