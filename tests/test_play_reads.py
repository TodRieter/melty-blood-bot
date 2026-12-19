import io
import unittest
from contextlib import redirect_stdout

import numpy as np

from bot import fight, play


def record(mine, theirs, their_shields=0):
    """Both players standing close, as the game's memory would show them. You are player 1, the bot player 2."""
    out = np.zeros((2, fight.WORDS), np.int32)
    out[0, fight.PATTERN], out[1, fight.PATTERN] = theirs, mine
    out[1, fight.X] = 20000
    out[0, fight.SHIELDS] = their_shields
    return out.ravel()


class PlayReadsTests(unittest.TestCase):
    def test_your_habit_is_found_over_several_rounds_and_told_once(self):
        watcher = play.Watcher()
        told = []
        for _ in range(4):
            for move in (649, 590, 593, 13, 80, 80, 80, 80, 0):
                watcher.see(record(0, move), (1.0, 1.0))
            told.append(watcher.round_over())
        self.assertEqual(told, [[], [], ["on wake-up you shield (3 of 3)"], []])

    def test_a_new_round_starts_the_reader_afresh(self):
        watcher = play.Watcher()
        watcher.see(record(0, 649), (1.0, 1.0))
        watcher.see(record(0, 590), (1.0, 1.0))
        watcher.round_over()
        self.assertEqual(watcher.reader.waiting(), [])
        self.assertEqual(watcher.list.round, 2)


if __name__ == "__main__":
    unittest.main()
