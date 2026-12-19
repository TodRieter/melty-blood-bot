import pathlib
import tempfile
import unittest

import numpy as np
import torch

from bot import fight, grow_moves, play
from bot.model import EMBED, Fast, WIDTHS

OLD_OBS = grow_moves.old_obs(9)


def old_network():
    """A random network in the layout from before the new moves."""
    make = lambda *shape: torch.randn(*shape) * 0.05
    sizes = [OLD_OBS + 2 * EMBED, *WIDTHS]
    state = {"mean": make(OLD_OBS), "std": torch.rand(OLD_OBS) + 0.5, "frames.weight": make(2 * fight.FRAMES, EMBED)}
    for i, (a, b) in enumerate(zip(sizes, sizes[1:])):
        state[f"body.{i}.weight"], state[f"body.{i}.bias"] = make(b, a), make(b)
    for name, n in (("direction", 9), ("button", 9), ("value", 1)):
        state[f"{name}.weight"], state[f"{name}.bias"] = make(n, WIDTHS[-1]), make(n)
    return state


def to_new(old):
    """Old observations in the new layout, with the new history columns empty."""
    new = np.zeros((len(old), fight.OBS), np.float32)
    start = fight.HISTORY_AT
    before = start - fight.GAUGES
    new[:, :before] = old[:, :before]
    for i in range(fight.HISTORY):
        new[:, start + i * grow_moves.NEW_ROW:start + i * grow_moves.NEW_ROW + 18] = old[:, before + i * 18:before + (i + 1) * 18]
    new[:, -4:] = old[:, -4:]
    return new


class GrowTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.rng = np.random.default_rng(0)
        self.old = old_network()
        self.x = self.rng.normal(size=(64, OLD_OBS)).astype(np.float32)
        self.frames = self.rng.integers(0, fight.FRAMES, (64, 2))

    def test_same_answers(self):
        a = Fast(self.old)(self.x, self.frames)
        b = Fast(grow_moves.grow(self.old, -20))(to_new(self.x), self.frames)
        np.testing.assert_allclose(a[0], b[0], atol=1e-4)
        np.testing.assert_allclose(a[1], b[1][:, :9], atol=1e-4)
        np.testing.assert_allclose(a[2], b[2], atol=1e-4)

    def test_new_choices_stay_off(self):
        net = Fast(grow_moves.grow(self.old, -20))
        rows = self.rng.integers(0, 64, 10000)
        _, buttons, _, _ = net.act(to_new(self.x)[rows], self.frames[rows], self.rng)
        self.assertLess(buttons.max(), 9)

    def test_new_choices_can_be_tried(self):
        net = Fast(grow_moves.grow(self.old, 0))
        rows = self.rng.integers(0, 64, 10000)
        _, buttons, _, _ = net.act(to_new(self.x)[rows], self.frames[rows], self.rng)
        self.assertEqual(set(buttons), set(range(fight.SEEN_BUTTONS)))

    def test_grown_twice_is_refused(self):
        with self.assertRaises(ValueError):
            grow_moves.grow(grow_moves.grow(self.old, -20), -20)


class ChooseTests(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.runs = pathlib.Path(self.dir.name)
        (self.runs / "mine").mkdir()
        (self.runs / "current.txt").write_text("mine\n")

    def tearDown(self):
        self.dir.cleanup()

    def put(self, name, obs=fight.OBS):
        torch.save({"policy": {}, "obs": obs}, self.runs / "mine" / name)

    def test_best_before_latest(self):
        self.put("latest.pt")
        self.assertEqual(play.choose(self.runs).name, "latest.pt")
        self.put("best.pt")
        self.assertEqual(play.choose(self.runs), self.runs / "mine" / "best.pt")

    def test_wrong_layout_names_the_folder(self):
        self.put("latest.pt", obs=OLD_OBS)
        with self.assertRaisesRegex(SystemExit, "mine"):
            play.choose(self.runs)

    def test_nothing_there(self):
        with self.assertRaisesRegex(SystemExit, "mine"):
            play.choose(self.runs)


if __name__ == "__main__":
    unittest.main()
