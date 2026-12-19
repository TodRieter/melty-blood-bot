"""The zoner practice opponent (2026-12-18): what the user did to perfect the bot, so the bots meet it in training.
Stay far away, back off when the bot comes, throw a shot whenever free; up close the network fights."""
import unittest

import numpy as np

from bot import fight, styles, train
from tests.test_rivals import AT, Still, record

FAR, MIDDLE, CLOSE = 170000, 70000, 15000
SHOT_BUTTONS = {AT[name] for _, name in styles.Zoner.SHOTS}


class ZonerTests(unittest.TestCase):
    def setUp(self):
        styles.Zoner.tries = {}
        self.addCleanup(lambda: setattr(styles.Zoner, "tries", {}))

    def player(self):
        one = styles.Zoner(Still(), np.random.default_rng(0), 0)
        one.rhythm, one.keep = 2, 100000
        return one

    def go(self, one, *args, **more):
        return one(np.zeros(1), np.zeros(2, int), record(*args, **more), np.random.default_rng(0))

    def test_far_and_free_it_throws_a_shot(self):
        one = self.player()
        got = [self.go(one, FAR) for _ in range(4)]
        self.assertTrue(any(button in SHOT_BUTTONS for _, button in got))

    def test_when_the_bot_comes_closer_it_backs_off_instead(self):
        one = self.player()
        got = [self.go(one, MIDDLE) for _ in range(6)]
        self.assertTrue(all(direction in (5, 6) or button == AT["back-dash"] for direction, button in got))

    def test_up_close_the_network_fights(self):
        self.assertEqual(self.go(self.player(), CLOSE), (1, 0))

    def test_while_its_shot_comes_out_it_waits(self):
        one = self.player()
        self.assertEqual(self.go(one, FAR, mine=229), (0, 0))      # in its own special: nothing to press

    def test_it_learns_which_shot_lands_from_far(self):
        one, chosen = self.player(), []
        good = 3
        for _ in range(400):
            at = one.pick(15)
            one.tries[15][at][1] += 1
            one.tries[15][at][0] += at == good
            chosen.append(at)
        self.assertGreater(np.mean(np.array(chosen[-100:]) == good), 0.6)

    def test_a_shot_that_hits_counts_for_it(self):
        one = self.player()
        while True:
            _, button = self.go(one, FAR)
            if button in SHOT_BUTTONS:
                break
        at = one.open[1]
        self.go(one, FAR, other=606)                                 # the bot got hit
        self.assertEqual(one.tries[0][at][0], 1)

    def test_zoners_come_only_with_the_option(self):
        rng = np.random.default_rng(1)
        kinds = {train.choose_rival(rng, [], None, {}, 1.0, (15, 2))[0] for _ in range(3000)}
        self.assertNotIn("zoner", kinds)
        train.ZONERS = True
        try:
            kinds = [train.choose_rival(rng, [], None, {}, 1.0, (15, 2))[0] for _ in range(3000)]
        finally:
            train.ZONERS = False
        self.assertGreater(kinds.count("zoner") / len(kinds), 0.08)


if __name__ == "__main__":
    unittest.main()


class LoopTests(unittest.TestCase):
    """Half the zoners play the user's loop: one shot all match (Aoko: 214B, the Starmine)."""
    def setUp(self):
        styles.Zoner.tries = {}
        self.addCleanup(lambda: setattr(styles.Zoner, "tries", {}))

    def thrown(self, character, loop):
        one = styles.Zoner(Still(), np.random.default_rng(0), 0)
        one.rhythm, one.keep, one.loop = 1, 100000, loop
        rows = record(FAR).reshape(2, -1).copy()
        rows[0].view("u1")[fight.CHARACTER] = character
        got = [one(np.zeros(1), np.zeros(2, int), rows.ravel(), np.random.default_rng(seed))[1] for seed in range(60)]
        return {button for button in got if button in SHOT_BUTTONS}

    def test_aokos_loop_is_only_starmines(self):
        self.assertEqual(self.thrown(15, True), {AT["214B"], AT["held 3"]})      # tapped and held

    def test_another_character_loops_one_shot(self):
        self.assertEqual(len(self.thrown(2, True)), 1)

    def test_without_the_loop_it_still_tries_shots(self):
        self.assertGreater(len(self.thrown(15, False)), 1)

    def test_about_half_loop(self):
        rng = np.random.default_rng(1)
        share = np.mean([styles.Zoner(Still(), rng, 0).loop for _ in range(400)])
        self.assertTrue(0.4 < share < 0.6)
