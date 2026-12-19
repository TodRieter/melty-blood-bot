"""Meter and Forced Release scoring (train --meter): a bonus when it pays off, a penalty when punished, nothing otherwise."""
import unittest

from bot import meter_score as ms
from bot import meter_score

HEAT = 76           # a move of Forced Release (train.HEATED)
IDLE = 0


def run(score, steps):
    """steps: (own meter, own life, opponent life, own move) a decision. Returns the extra of every decision."""
    out, was = [], None
    for meter, mine, theirs, move in steps:
        now = (meter, mine, theirs, move)
        if was:
            out.append(score.step(meter_before=was[0], meter_after=meter, lives_before=(was[1], was[2]),
                                  lives_after=(mine, theirs), move=move))
        was = now
    return out


class MeterTests(unittest.TestCase):
    def test_spent_meter_that_hits_first_is_a_bonus(self):
        s = ms.MeterScore(0)
        steps = [(20000, 1.0, 1.0, IDLE), (10000, 1.0, 1.0, 300)] + [(10000, 1.0, 0.8, 300)] + [(10000, 1.0, 0.8, IDLE)] * ms.WINDOW
        extra = run(s, steps)
        self.assertAlmostEqual(sum(extra), ms.KAPPA * 0.2)
        self.assertEqual((s.counts["meter"], s.counts["meter_good"], s.counts["meter_bad"]), (1, 1, 0))

    def test_spent_meter_then_hit_is_a_penalty(self):
        s = ms.MeterScore(0)
        steps = [(20000, 1.0, 1.0, IDLE), (10000, 1.0, 1.0, 300), (10000, 0.7, 1.0, 30)] + [(10000, 0.7, 0.9, IDLE)] * ms.WINDOW
        self.assertAlmostEqual(sum(run(s, steps)), ms.KAPPA * (0.1 - 0.3))
        self.assertEqual(s.counts["meter_bad"], 1)

    def test_blocked_and_not_punished_is_nothing(self):
        s = ms.MeterScore(0)
        steps = [(20000, 1.0, 1.0, IDLE), (10000, 1.0, 1.0, 300)] + [(10000, 1.0, 1.0, IDLE)] * (ms.WINDOW + 2)
        self.assertEqual(sum(run(s, steps)), 0)
        self.assertEqual((s.counts["meter"], s.counts["meter_good"], s.counts["meter_bad"]), (1, 0, 0))

    def test_meter_going_up_is_not_spending(self):
        s = ms.MeterScore(0)
        run(s, [(0, 1.0, 1.0, IDLE), (5000, 1.0, 1.0, IDLE), (6000, 1.0, 1.0, IDLE)])
        self.assertEqual(s.counts["meter"], 0)


class ReleaseTests(unittest.TestCase):
    def test_healing_to_more_health_than_before_is_a_success(self):
        s = ms.MeterScore(0)
        steps = [(30000, 0.5, 1.0, IDLE), (0, 0.5, 1.0, HEAT)] + [(0, 0.6, 1.0, IDLE)] * (ms.WINDOW + 1)
        self.assertAlmostEqual(sum(run(s, steps)), ms.KAPPA * 0.1)
        self.assertEqual((s.counts["release"], s.counts["release_good"], s.counts["meter"]), (1, 1, 0))

    def test_hit_after_release_and_down_on_health_is_a_penalty(self):
        s = ms.MeterScore(0)
        steps = [(30000, 0.5, 1.0, IDLE), (0, 0.5, 1.0, HEAT), (0, 0.55, 1.0, IDLE), (0, 0.3, 1.0, 30)] + [(0, 0.3, 1.0, IDLE)] * ms.WINDOW
        self.assertAlmostEqual(sum(run(s, steps)), -ms.KAPPA * 0.2)
        self.assertEqual(s.counts["release_bad"], 1)

    def test_hit_but_healed_back_to_even_or_better_is_not_punished(self):
        s = ms.MeterScore(0)
        steps = [(30000, 0.5, 1.0, IDLE), (0, 0.5, 1.0, HEAT), (0, 0.45, 1.0, 30)] + [(0, 0.52, 1.0, IDLE)] * ms.WINDOW
        self.assertGreater(sum(run(s, steps)), 0)

    def test_the_round_ending_closes_what_is_open(self):
        s = ms.MeterScore(0)
        run(s, [(20000, 1.0, 1.0, IDLE), (10000, 1.0, 1.0, 300), (10000, 1.0, 0.0, 300)])
        self.assertAlmostEqual(s.finish(), ms.KAPPA * 1.0)
        self.assertEqual(s.finish(), 0.0)


if __name__ == "__main__":
    unittest.main()


class MoonChargeTests(unittest.TestCase):
    """Hit while moon charging: a penalty on top of the damage (the user, 2026-12-18). Charging unhit: nothing."""
    def test_hit_while_charging_costs_extra(self):
        m = meter_score.MeterScore(0)
        m.step(0, 0, (1.0, 1.0), (1.0, 1.0), meter_score.MOON)
        extra = m.step(0, 0, (1.0, 1.0), (0.9, 1.0), 650)
        self.assertAlmostEqual(extra, -meter_score.MOON_KAPPA * 0.1)
        self.assertEqual((m.counts["moon"], m.counts["moon_bad"]), (1, 1))

    def test_charging_unhit_is_neutral(self):
        m = meter_score.MeterScore(0)
        out = [m.step(0, 0, (1.0, 1.0), (1.0, 1.0), meter_score.MOON) for _ in range(10)] + [m.step(0, 0, (1.0, 1.0), (1.0, 1.0), 0)]
        self.assertEqual(sum(out), 0.0)
        self.assertEqual((m.counts["moon"], m.counts["moon_bad"]), (1, 0))

    def test_hit_after_the_charge_ended_is_not_its_fault(self):
        m = meter_score.MeterScore(0)
        m.step(0, 0, (1.0, 1.0), (1.0, 1.0), meter_score.MOON)
        m.step(0, 0, (1.0, 1.0), (1.0, 1.0), 0)
        self.assertEqual(m.step(0, 0, (1.0, 1.0), (0.9, 1.0), 650), 0.0)


class MoonDrainTests(unittest.TestCase):
    def test_the_charge_draining_its_own_health_is_not_a_hit(self):
        m = meter_score.MeterScore(0)
        m.step(0, 0, (1.0, 1.0), (1.0, 1.0), meter_score.MOON)
        self.assertEqual(m.step(0, 0, (1.0, 1.0), (0.99, 1.0), meter_score.MOON), 0.0)
        self.assertEqual(m.counts["moon_bad"], 0)
