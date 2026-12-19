import unittest
from types import SimpleNamespace

import numpy as np
import torch

from bot import fight, read_score, reads, train
from bot.model import Fast, Policy
from bot.read_score import KAPPA, ReadScore

STAND, ATTACK, LOW, HIT, BLOCK = 0, 1, 4, 600, 17
NONE = (0.0, 0.0)


def odds(top, sure):
    q = np.full(len(reads.NEXT), (1 - sure) / (len(reads.NEXT) - 1))
    q[top] = sure
    return q


def play(score, steps, guess):
    """steps: (bot move, opponent move, bot lost, opponent lost). The bot is player 0. Returns the extra of every step."""
    was, out = (STAND, STAND), []
    for mine, theirs, lost_me, lost_them in steps:
        now = (mine, theirs)
        out.append(score.step(was, now, (lost_me, lost_them), guess))
        was = now
    return out


class ReadScoreTests(unittest.TestCase):
    def test_a_right_read_that_lands_a_hit_earns_a_bonus_scaled_by_the_odds(self):
        score = ReadScore(0)
        guess = odds(reads.choice(ATTACK), 0.6)
        # They attack, the bot hits them for a tenth of a bar, they are stuck a moment, then both are back in neutral.
        out = play(score, [(STAND, ATTACK, 0, 0), (ATTACK, HIT, 0, 0.1), (STAND, STAND, 0, 0)], guess)
        ahead = read_score.ADVANTAGE * read_score.PER_DECISION
        self.assertAlmostEqual(sum(out), KAPPA * 0.6 * (0.1 + ahead))
        self.assertEqual((score.right, score.wrong), (1, 0))

    def test_a_wrong_read_that_gets_punished_costs_by_how_sure_the_wrong_guess_was(self):
        score = ReadScore(0)
        guess = odds(reads.choice(LOW), 0.8)          # it was sure of a low; they did a normal attack and hit it
        out = play(score, [(STAND, ATTACK, 0, 0), (HIT, ATTACK, 0.2, 0), (STAND, STAND, 0, 0)], guess)
        ahead = -read_score.ADVANTAGE * read_score.PER_DECISION
        self.assertAlmostEqual(sum(out), KAPPA * 0.8 * (-0.2 + ahead))
        self.assertEqual((score.right, score.wrong), (0, 1))

    def test_a_lucky_hit_after_a_wrong_read_and_a_hit_taken_after_a_right_one_add_nothing(self):
        lucky = play(ReadScore(0), [(STAND, ATTACK, 0, 0), (ATTACK, HIT, 0, 0.1), (STAND, STAND, 0, 0)], odds(reads.choice(LOW), 0.9))
        unlucky = play(ReadScore(0), [(STAND, ATTACK, 0, 0), (HIT, ATTACK, 0.1, 0), (STAND, STAND, 0, 0)],
                       odds(reads.choice(ATTACK), 0.9))
        self.assertEqual(sum(lucky), 0)
        self.assertEqual(sum(unlucky), 0)

    def test_it_is_no_read_while_the_bot_is_stuck(self):
        score = ReadScore(0)
        # Their first attack is a read. What they go on with while the bot is being hit is a combo, not a choice it could read.
        play(score, [(STAND, ATTACK, 0, 0), (HIT, LOW, 0.05, 0), (HIT, ATTACK, 0.05, 0), (HIT, LOW, 0.05, 0), (STAND, STAND, 0, 0)],
             odds(reads.choice(LOW), 0.9))
        self.assertEqual(score.right + score.wrong, 1)

    def test_waiting_a_second_while_free_is_a_choice(self):
        score = ReadScore(0)
        guess = odds(0, 0.7)                              # it guessed "nothing new"
        steps = [(STAND, STAND, 0, 0)] * reads.SOON + [(ATTACK, BLOCK, 0, 0), (STAND, BLOCK, 0, 0), (STAND, STAND, 0, 0)]
        out = play(score, steps, guess)
        self.assertEqual(score.right, 1)
        self.assertGreater(sum(out), 0)                   # blocking its attack kept them stuck: an advantage, no damage

    def test_an_exchange_ends_after_three_seconds_at_most(self):
        score = ReadScore(0)
        steps = [(STAND, ATTACK, 0, 0)] + [(ATTACK, BLOCK, 0, 0)] * (read_score.CAP + 5)
        out = play(score, steps, odds(reads.choice(ATTACK), 0.5))
        self.assertEqual(sum(x != 0 for x in out), 1)
        self.assertIsNone(score.open)

    def test_the_end_of_a_round_counts_what_is_still_open(self):
        score = ReadScore(0)
        play(score, [(STAND, ATTACK, 0, 0)], odds(reads.choice(ATTACK), 0.5))
        self.assertAlmostEqual(score.finish((0.0, 0.3)), KAPPA * 0.5 * 0.3)
        self.assertIsNone(score.open)



class TrainingTests(unittest.TestCase):
    def test_the_training_step_adds_the_read_bonus_to_the_usual_reward(self):
        script = [((STAND, ATTACK), 10), ((ATTACK, HIT), 9), ((STAND, STAND), 9)]     # moves after each decision, player 2's health
        row, at = np.zeros(2 * fight.WORDS, np.int32), [0]

        def step(actions):
            moves, life = script[at[0]]
            at[0] += 1
            row[fight.PATTERN], row[fight.WORDS + fight.PATTERN] = moves
            game.lives = [10, life]
            return (None, None), (0.25, -0.25), False, None
        game = SimpleNamespace(lives=[10, 10], full=[10, 10], decisions=1, notes=False, step=step, record=lambda: row,
                               under_pressure=lambda: False, reads=True)
        collector = train.Collector(game, np.random.default_rng(0))
        collector.rng = SimpleNamespace(random=lambda: 1.0)
        collector.scores, collector.guess = {0: ReadScore(0)}, np.stack([odds(reads.choice(ATTACK), 0.6)] * 2)
        extra = sum(collector.advance([(0, 0), (0, 0)])[2][0] - 0.25 for _ in script)
        self.assertAlmostEqual(extra, KAPPA * 0.6 * (0.1 + read_score.ADVANTAGE * read_score.PER_DECISION))
        self.assertEqual(collector.read_results(), {"reads_right": 1, "reads_wrong": 0, "read_extra": collector.scores[0].total})

    def test_the_quick_network_guesses_as_the_real_one_does(self):
        torch.manual_seed(2)
        size = fight.OBS + fight.NOTES + fight.MORE
        policy = Policy(size, (32, 16), False, memory=8)
        torch.nn.init.normal_(policy.recall.weight, std=0.1)
        obs = np.random.default_rng(0).normal(size=(1, size)).astype(np.float32)
        obs[:, fight.OBS - 1] = 0
        frames = np.zeros((1, 2), np.int64)
        fast = Fast(policy.state_dict())
        fast(obs, frames)
        guess = policy.sequence(torch.tensor(obs), torch.tensor(frames), torch.tensor([0]), (1, 1), torch.zeros(1, 8))[3]
        np.testing.assert_allclose(fast.foreseen, torch.softmax(guess, 1).detach().numpy(), atol=1e-5)


if __name__ == "__main__":
    unittest.main()
