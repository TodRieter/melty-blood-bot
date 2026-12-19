import unittest

import mbenv


class Memory:
    def __init__(self, data):
        self.data, self.writes = data, 0

    def read(self, address, size):
        assert (address, size) == (mbenv.COUNTER_CHECK, len(self.data))
        return self.data

    def write(self, address, data):
        self.data, self.writes = data, self.writes + 1


class GuardTests(unittest.TestCase):
    """The game lets a script count in slot -68457 of a list of 10, which breaks other things in its memory."""

    def test_closes_the_hole_once(self):
        game = Memory(mbenv.CHECK_MINUS_ONE)
        mbenv.guard_counters(game)
        mbenv.guard_counters(game)
        self.assertEqual((game.data, game.writes), (mbenv.CHECK_NEGATIVE, 1))

    def test_touches_nothing_it_does_not_know(self):
        game = Memory(b"\x90" * len(mbenv.CHECK_MINUS_ONE))
        with self.assertRaises(mbenv.EnvError):
            mbenv.guard_counters(game)
        self.assertEqual(game.writes, 0)


if __name__ == "__main__":
    unittest.main()
