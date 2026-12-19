import collections
import pathlib
import tempfile
import unittest
from unittest import mock

import numpy as np

from bot import fight, styles, train


def shares(pool, anchors):
    rng = np.random.default_rng(0)
    names = collections.Counter(train.choose_opponent(rng, pool, None, False, anchors)[0] for _ in range(100000))
    out = {name: names[name] / 1e5 for name in ("cpu", "strings", "anchor", "pool", "self")}
    out["scripts"] = sum(names[name] for name in styles.ALL) / 1e5
    return out


class FakeEnv:
    def __init__(self):
        self.manual, self.flag, self.loads = 3, 0, 0

    def set(self, name, value):
        assert name == "manual"
        self.manual = value

    def load(self, slot):
        self.loads += 1
        self.flag = 0               # as in the real save: player 2 is ours


class ShareTests(unittest.TestCase):
    def test_all(self):
        got = shares(["p"], ["a"])
        for name, share in {"cpu": 0.30, "scripts": 0.05, "strings": 0.10, "anchor": 0.10, "pool": 0.20, "self": 0.25}.items():
            self.assertAlmostEqual(got[name], share, delta=0.01, msg=name)

    def test_missing_shares_go_to_self(self):
        got = shares([], [])
        self.assertAlmostEqual(got["self"], 0.55, delta=0.01)
        self.assertAlmostEqual(got["cpu"], 0.30, delta=0.01)


class HandoverTests(unittest.TestCase):
    def setUp(self):
        self.game = object.__new__(fight.Fight)
        self.game.env = self.env = FakeEnv()
        self.game.with_cpu = False
        self.game.middles, self.game.rng = [], np.random.default_rng(0)
        self.game.history, self.game.middle_chance = np.zeros((2, 4, 36)), 0
        self.game.commit = fight.Commit()
        self.game.life = lambda side: 100
        self.game.observe = lambda: None
        self.hushed = []
        self.game.hush = lambda: self.hushed.append(self.env.loads)
        self.mended = []
        self.game.mend = lambda: self.mended.append(self.env.loads)
        self.game.wake_cpu = lambda: setattr(self.env, "flag", 1)

    def test_waiting_sounds_are_dropped_every_fight(self):
        self.game.reset()
        self.game.reset()
        self.assertEqual(len(self.hushed), 2)
        self.assertEqual(self.mended, [1, 2])           # after the load, which could bring damage back

    def test_cpu_then_self_play(self):
        self.game.cpu(True)
        for _ in range(2):          # after every load, not only the first
            self.game.reset()
            self.assertEqual((self.env.manual, self.env.flag), (1, 1))
        self.game.cpu(False)
        self.game.reset()
        self.assertEqual((self.env.manual, self.env.flag), (3, 0))


class FakeMemory:
    """The pool of shots and effects, as the game has it in memory."""

    def __init__(self, shift):
        self.shift = shift
        self.pool = np.zeros((fight.POOL_SIZE, fight.POOL_BYTES // 4), np.uint32)
        self.pool[:, 0] = fight.POOL_KIND + shift

    def read(self, address, n):
        assert (address, n) == (fight.POOL, fight.POOL_SIZE * fight.POOL_BYTES)
        return self.pool.tobytes()

    def write(self, address, data):
        self.pool.reshape(-1)[(address - fight.POOL) // 4] = np.frombuffer(data, "<u4")[0]


class MendTests(unittest.TestCase):
    """The game now and then counts down the first value of an object in its pool, and crashes on it much later."""

    def setUp(self):
        self.game = object.__new__(fight.Fight)
        self.game.pid, self.game.env_shift, self.game._peek = 1, lambda: None, FakeMemory(0x120000)
        self.game.played, self.game.began = [], (0, False)

    def test_repairs_only_what_is_damaged(self):
        pool = self.game._peek.pool
        pool[5, 1] = 77
        pool[1932, 0] -= 2
        pool[1997, 0] -= 3
        self.assertEqual(self.game.mend(), [(1932, -2), (1997, -3)])
        self.assertTrue((pool[:, 0] == fight.POOL_KIND + 0x120000).all())
        self.assertEqual(pool[5, 1], 77)
        self.assertEqual(self.game.mend(), [])

    def test_repairs_a_value_far_off(self):
        """2026-12-15 19:54: the upper half was wiped, the repair skipped it, and the copy crashed."""
        self.game._peek.pool[1985, 0] = 0x926C
        self.assertEqual([index for index, _ in self.game.mend()], [1985])
        self.assertEqual(self.game._peek.pool[1985, 0], fight.POOL_KIND + 0x120000)

    def test_stops_when_the_pool_is_not_where_it_should_be(self):
        """Many wrong values are not this fault, and writing there could break the game."""
        self.game._peek.pool[:500, 0] = 7
        with self.assertRaises(RuntimeError):
            self.game.mend()
        self.assertEqual(self.game._peek.pool[0, 0], 7)

    def test_keeps_the_fight_that_did_it(self):
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(fight, "DAMAGE", pathlib.Path(folder)):
            self.game.played, self.game.began = [np.ones((4, 2), np.uint32)] * 3, (0, True)
            self.game._peek.pool[1985, 0] -= 1
            self.game.mend()
            with np.load(next(pathlib.Path(folder).glob("*.npz"))) as kept:
                self.assertEqual(kept["inputs"].shape, (3, 4, 2))
                self.assertEqual((int(kept["slot"]), bool(kept["cpu"])), (0, True))


class ListedTests(unittest.TestCase):
    def test_without_the_list_nothing_is_kept_or_shown(self):
        game = object.__new__(fight.Fight)
        game.listed, game.delay, game.moves = False, 0, fight.moves.MoveList()
        game.history = np.zeros((2, fight.HISTORY, fight.HISTORY_ROW), np.float32)
        game.commit = fight.Commit()
        game.look = lambda: (np.zeros((2, fight.OBS), np.float32), np.zeros((2, 2), np.int64))
        game.record = lambda: self.fail("the list was filled")
        obs, frames = game.observe()
        self.assertEqual((obs.shape, frames.shape), ((2, fight.OBS), (2, 2)))


if __name__ == "__main__":
    unittest.main()
