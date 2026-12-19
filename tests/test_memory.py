"""The network's own memory: the same in torch and numpy, kept for a match, learned through time, and of use."""
import pathlib
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np
import torch

from bot import fight, pulse, reads, styles, train, view
from bot.model import Fast, Policy, with_memory

SIZE = fight.OBS + fight.NOTES + fight.MORE


def network(recall=0.1, widths=(32, 16), memory=8):
    torch.manual_seed(1)
    policy = Policy(SIZE, widths, False, memory=memory)
    if recall:
        torch.nn.init.normal_(policy.recall.weight, std=recall)
    return policy


def moments(count, side=0, seed=0):
    obs = np.random.default_rng(seed).normal(size=(count, SIZE)).astype(np.float32)
    obs[:, fight.OBS - 1] = side
    return obs, np.zeros((count, 2), np.int64)


class NetworkTests(unittest.TestCase):
    def test_a_trained_network_plays_the_same_with_a_memory_added(self):
        old = Policy(SIZE, (32, 16), False).state_dict()
        obs, frames = moments(2)
        for a, b in zip(Fast(old)(obs, frames), Fast(with_memory(old, 8))(obs, frames)):
            np.testing.assert_allclose(a, b, atol=1e-6)
        self.assertEqual(Policy.like(with_memory(old, 8)).remembers, 8)

    def test_numpy_and_torch_agree_over_a_stretch(self):
        policy = network()
        fast, rng = Fast(policy.state_dict()), np.random.default_rng(0)
        obs, frames = moments(30)
        seen = []
        for t in range(30):
            seen.append(fast(obs[t:t + 1], frames[t:t + 1])[1][0])
            fast.act(obs[t:t + 1], frames[t:t + 1], rng)
        # Two stretches of other lengths side by side, the second one beginning with the memory of that moment.
        again = Fast(policy.state_dict())
        for t in range(20):
            again.act(obs[t:t + 1], frames[t:t + 1], rng)
        before = np.stack([np.zeros(8, np.float32), again.mind[0]])
        place = torch.tensor([2 * t for t in range(20)] + [2 * t + 1 for t in range(10)])
        button = policy.sequence(torch.tensor(obs), torch.tensor(frames), place, (20, 2), torch.tensor(before))[1]
        np.testing.assert_allclose(button.detach().numpy(), np.stack(seen), atol=1e-5)

    def test_each_player_has_its_own_and_looking_does_not_change_it(self):
        fast, rng = Fast(network().state_dict()), np.random.default_rng(0)
        (one, frames), (two, _) = moments(1, 0), moments(1, 1, seed=5)
        fast.act(np.concatenate([one, two]), np.zeros((2, 2), int), rng)
        kept = fast.mind[0].copy()
        self.assertFalse(np.allclose(kept, fast.mind[1]))
        fast(one, frames)
        fast.act(two, frames, rng)
        fast.fresh().act(one, frames, rng)
        np.testing.assert_array_equal(fast.mind[0], kept)
        fast.forget()
        self.assertEqual(fast.mind, {})

    def test_the_window_shows_what_the_memory_does(self):
        fast, rng = Fast(network(1.0).state_dict()), np.random.default_rng(0)
        obs, frames = moments(9)
        for t in range(8):
            fast.act(obs[t:t + 1], frames[t:t + 1], rng)
        mind = fast.mind[0].copy()
        button = fast(obs[8:], frames[8:])[1][0]
        seen = view.Lens(fast).look(obs[8], frames[8], memory=mind)
        np.testing.assert_allclose(seen["button"][:len(button)], view.softmax(button), atol=1e-3)
        self.assertEqual(len(seen["recall"]), 8)
        self.assertAlmostEqual(sum(seen["expects"].values()), 1, places=2)
        self.assertGreater(seen["matters"]["Its own memory"], 0)


class ForeseeTests(unittest.TestCase):
    def test_what_comes_next(self):
        jump, stand = 35, 0
        rows = [stand] * 20 + [jump] * 3 + [600] * 2
        got = reads.coming(rows, over=True)
        self.assertEqual(got[19], reads.NEXT.index("jump"))
        self.assertEqual(got[5], reads.NEXT.index("jump"))
        self.assertEqual((got[4], got[20], got[-1]), (0, 0, 0))
        self.assertEqual(reads.coming(rows, over=False)[-1], -1)          # cut off: nobody knows


class CollectTests(unittest.TestCase):
    def collect(self, want=500, rounds=3):
        """Matches of three rounds of 70 decisions, blocking now and then."""
        count, policy = [0], network()
        row = np.zeros(2 * fight.WORDS, np.int32)
        observe = lambda: (np.stack([moments(1, side, count[0])[0][0] for side in (0, 1)]), np.zeros((2, 2), int))
        game = SimpleNamespace(lives=[10, 10], full=[10, 10], score=[0, 0], notes=True, commit=fight.Commit(), decisions=0,
                               characters=[1, 2], record=lambda: row, cpu=lambda on: None, reset=lambda **_: observe())
        collector = train.Collector(game, np.random.default_rng(0))

        def advance(actions):
            count[0] += 1
            for side in (0, 1):
                game.commit.take(side, *actions[side])
            collector.start_lives, collector.full = [10, 10], [10, 10]
            done = count[0] % 70 == 0
            return *observe(), (0.1, -0.1), done, {"winner": 1, "ko": True, "lives": [0, 10], "decisions": 70, "cut": False,
                                                   "more": count[0] % (70 * rounds) != 0}
        collector.advance = advance
        with mock.patch.object(train, "choose_opponent", return_value=("self", None)):
            return policy, collector, collector.collect(Fast(policy.state_dict()), [], want)[0]

    def test_memories_go_on_between_rounds_and_end_with_the_match(self):
        policy, collector, data = self.collect()
        rounds = np.flatnonzero(data["at"] == 0)        # both sides of each round
        empty = [bool((data["memory"][row] == 0).all()) for row in rounds]
        self.assertEqual(empty[:8], [True, True, False, False, False, False, True, True])
        self.assertTrue(0 < data["mask"].sum() < len(data["mask"]))     # blocks are kept up without choosing

    def test_what_is_learned_from_is_what_was_played(self):
        policy, collector, data = self.collect()
        for rows, place, shape, first in train.stretches(data["at"]):
            d, b, value, _ = policy.sequence(torch.tensor(data["obs"][rows]), torch.tensor(data["frames"][rows]), place, shape,
                                             torch.tensor(data["memory"][first]))
            logp = (torch.log_softmax(d, 1)[range(len(rows)), data["direction"][rows]]
                    + torch.log_softmax(b, 1)[range(len(rows)), data["button"][rows]]).detach().numpy()
            use = data["mask"][rows]
            np.testing.assert_allclose(logp[use], data["logp"][rows][use], atol=1e-4)
            np.testing.assert_allclose(value.detach().numpy()[use], data["value"][rows][use], atol=1e-4)

    def test_a_memory_survives_new_weights(self):
        policy, collector, _ = self.collect(want=100)
        self.assertEqual(set(collector.mind), {0, 1})
        self.assertGreater(np.abs(collector.mind[0]).sum(), 0)

    def test_opponents_do_not_share_it(self):
        net = Fast(network().state_dict())
        for made in (styles.Leaning(net, np.random.default_rng(0)), styles.Planted(net, np.random.default_rng(0), 1),
                     styles.Punisher(net, np.random.default_rng(0), 1)):
            self.assertIsNot(made.net.mind, net.mind)
        kinds = {train.choose_rival(np.random.default_rng(i), [], net, {}, 1.0, [1, 2])[0] for i in range(200)}
        self.assertTrue({"planted", "leaning", "punisher"} <= kinds)


class RunTests(unittest.TestCase):
    def test_a_run_that_starts_from_a_bot_without_one(self):
        """The training program itself, with a made-up crew: begins, saves, carries on, and an older run cannot get one later."""
        from tests.test_train_loop import LoopTests
        with tempfile.TemporaryDirectory() as name:
            folder, start = pathlib.Path(name) / "run", pathlib.Path(name) / "start"
            start.mkdir()
            old = Policy(SIZE, (64, 32), False)
            torch.save({"policy": old.state_dict(), "pool": [old.state_dict()], "obs": fight.OBS}, start / "latest.pt")
            go = lambda target, *more: LoopTests().run_training(target, [], more=["--unjudged", *more])
            go(folder, "--notes", "--memory", "--start", str(start))
            saved = torch.load(folder / "latest.pt", weights_only=False)["policy"]
            self.assertEqual(saved["recall.weight"].shape, (32, 128))
            # The same weights, with the timing and the shots (2026-12-18) added after the features as zeros: it plays the same.
            weight, was, new = saved["body.0.weight"], old.state_dict()["body.0.weight"], fight.TIMING + fight.SHOTS
            torch.testing.assert_close(torch.cat([weight[:, :SIZE], weight[:, SIZE + new:]], 1), was)
            self.assertEqual(float(weight[:, SIZE:SIZE + new].abs().sum()), 0.0)
            go(folder)
            self.assertIn("recall.weight", torch.load(folder / "latest.pt", weights_only=False)["policy"])
            go(pathlib.Path(name) / "other", "--notes", "--start", str(start))
            with self.assertRaisesRegex(SystemExit, "no memory"):
                go(pathlib.Path(name) / "other", "--memory")


def guessing(memory, updates, seed=0, matches=48, length=48):
    """Every match the opponent has another habit: one of four answers, nearly always the same. The bot sees what it did only
    after choosing, and wins by having countered it. Returns the share won in the first and the last third of a match."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    policy = Policy(SIZE, (64, 32), False, memory=memory)
    optimizer = torch.optim.Adam(policy.parameters(), lr=1e-3)
    history = []
    for _ in range(updates):
        net = Fast(policy.state_dict())
        data = {key: [] for key in ("obs", "frames", "direction", "button", "logp", "adv", "ret", "value", "mask", "at", "memory", "next")}
        wins = np.zeros((matches, length))
        tracks, every = [[] for _ in range(matches)], [[] for _ in range(matches)]
        habit, saw = rng.integers(4, size=matches), np.full(matches, -1)
        frames = np.zeros((matches, 2), np.int64)
        for t in range(length):
            obs = np.zeros((matches, SIZE), np.float32)
            obs[np.arange(matches)[saw >= 0], saw[saw >= 0]] = 1
            obs[:, fight.OBS - 1] = np.arange(matches)
            d, b, logp, value = net.act(obs, frames, rng)
            did = np.where(rng.random(matches) < 0.9, habit, rng.integers(4, size=matches))
            wins[:, t] = d == did
            show = rng.random(matches) < 0.25           # mostly there is nothing to see: it has to be remembered
            for m in range(matches):
                tracks[m].append([obs[m], frames[m], d[m], b[m], logp[m], value[m], float(wins[m, t])])
                every[m].append((obs[m], frames[m], net.before[m] if memory else np.zeros(1, np.float32), True))
            saw = np.where(show, did, -1)
        for m in range(matches):
            train.Collector.finish_all(tracks[m], every[m], [0] * length, 0.0, data, 0.5, 0.9)
        data = {key: np.array(value) for key, value in data.items()}
        train.update(policy, optimizer, data, 0.003)
        history.append((wins[:, :length // 3].mean(), wins[:, -length // 3:].mean()))
    return np.mean(history[-5:], 0)


class UseTests(unittest.TestCase):
    def test_it_learns_to_read_an_opponent_within_a_match(self):
        with mock.patch.object(train, "TOGETHER", 600):
            early, late = guessing(16, 90)
        self.assertGreater(late, 0.6)           # 25% is guessing
        self.assertGreater(late, early)


if __name__ == "__main__":
    unittest.main()


class EmptyStretchTests(unittest.TestCase):
    def test_a_stretch_with_no_choices_of_its_own_is_skipped(self):
        # 2026-12-19: a whole stretch inside blocks (nothing chosen) crashed the update ("cannot reshape tensor of 0 elements").
        torch.manual_seed(0)
        rng = np.random.default_rng(0)
        policy = Policy(SIZE, (64, 32), False, memory=16)
        optimizer = torch.optim.Adam(policy.parameters(), lr=1e-3)
        net = Fast(policy.state_dict())
        data = {key: [] for key in ("obs", "frames", "direction", "button", "logp", "adv", "ret", "value", "mask", "at", "memory", "next")}
        for match, free in enumerate((False, True)):
            track, every = [], []
            for t in range(train.STRETCH):
                obs = np.zeros((1, SIZE), np.float32)
                obs[0, fight.OBS - 1] = match
                frames = np.zeros((1, 2), np.int64)
                d, b, logp, value = net.act(obs, frames, rng)
                if free:
                    track.append([obs[0], frames[0], d[0], b[0], logp[0], value[0], 1.0])
                every.append((obs[0], frames[0], net.before[0], free))
            train.Collector.finish_all(track, every, [0] * train.STRETCH, 0.0, data, 0.5, 0.9)
        data = {key: np.array(value) for key, value in data.items()}
        with mock.patch.object(train, "TOGETHER", 1):           # every stretch alone in its batch
            train.update(policy, optimizer, data, 0.003)
