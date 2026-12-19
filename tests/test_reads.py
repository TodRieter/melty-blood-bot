import unittest

from bot.reads import Reader

STAND, HURT, LAUNCHED, LYING, UP, RISEN = 0, 606, 620, 649, 590, 593


class ReaderTests(unittest.TestCase):
    """Me on the left (side 0), the opponent on the right (side 1)."""

    def setUp(self):
        self.reader = Reader(me=0)
        self.events = []

    def play(self, theirs, mine=STAND, shields=(0, 0), x=(0, 20000), y=0, hold=4):
        """theirs: their moves, one a decision; the last one stays for `hold` more. x, y: positions, y and their x may be lists."""
        lists = [mine, shields, x, y]
        mine, shields, x, y = [v + v[-1:] * hold if isinstance(v, list) else v for v in lists]
        for i, move in enumerate(theirs + theirs[-1:] * hold):
            height = y[i] if isinstance(y, list) else y
            place = x[i] if isinstance(x, list) else x
            my = mine[i] if isinstance(mine, list) else mine
            got = shields[i] if isinstance(shields, list) else shields
            self.events += self.reader.see((my, move), got, place, (0, height))
        return [(e.moment, e.option) for e in self.events]

    def test_wake_up_choices(self):
        for then, option in ((251, "attack"), (4, "attack"), (80, "shield"), (81, "shield"), (18, "block"), (36, "jump"),
                             (46, "back-dash"), (43, "dash"), (55, "throw")):
            self.setUp()
            got = self.play([LYING, UP, UP, RISEN, 13, 0, then, then])
            self.assertIn(("wake-up", option), got, option)
            self.assertEqual(len([e for e in got if e[0] == "wake-up"]), 1)

    def test_wake_up_doing_nothing(self):
        self.assertIn(("wake-up", "wait"), self.play([LYING, UP, RISEN] + [0] * 20))

    def test_wake_up_is_open_while_they_choose(self):
        self.play([LYING, UP], hold=0)
        self.assertIn("wake-up", self.reader.waiting())
        self.play([RISEN, 13, 251])
        self.assertNotIn("wake-up", self.reader.waiting())

    def test_after_blocking(self):
        self.assertIn(("after blocking", "shield"), self.play([17, 17, 11, 80]))
        self.setUp()
        self.assertIn(("after blocking", "block"), self.play([18, 12, 18]))
        self.setUp()
        self.assertEqual(self.play([17, 17, 606]), [])         # opened up: not a choice

    def test_jump_ins(self):
        up, down = [0, -20000, -40000], [-45000, -30000, -10000]
        self.assertIn(("jump-in", "early attack"), self.play([35, 38, 9], y=[0, -10000, -30000]))
        self.setUp()
        self.assertIn(("jump-in", "late attack"), self.play([35, 38, 38, 38, 9], y=[0, -30000, -45000, -30000, -10000]))
        self.setUp()
        self.assertIn(("jump-in", "air shield"), self.play([35, 38, 82], y=up))
        self.setUp()
        self.assertIn(("jump-in", "empty jump"), self.play([35, 38, 38, 38, 38, 38, 21], y=up + down + [0]))
        self.setUp()
        got = self.play([37, 40, 9], y=up, x=(0, 80000))        # jumping away, far off
        self.assertNotIn("jump-in", [moment for moment, _ in got])

    def test_air_recovery_direction(self):
        for step, option in ((-4000, "forward"), (4000, "back"), (0, "straight up")):
            self.setUp()
            xs = [(0, 50000), (0, 50000)] + [(0, 50000 + step * i) for i in range(6)]
            self.assertIn(("recovery", option), self.play([LAUNCHED, LAUNCHED, 32, 32, 32, 32, 32, 21], x=xs,
                                                          y=[-30000] * 7 + [0]), option)

    def test_no_recovery(self):
        self.assertIn(("recovery", "none"), self.play([LAUNCHED, LAUNCHED, LYING, UP], y=[-30000, -30000, 0, 0]))

    def test_after_they_shield(self):
        self.assertIn(("after they shield", "throw"), self.play([80, 80, 80, 55], shields=[(0, 0), (0, 1), (0, 1), (0, 1)]))
        self.setUp()
        self.assertIn(("after they shield", "shield"), self.play([80, 80, 80], shields=[(0, 0), (0, 1), (0, 2)]))

    def test_shielding_again_without_letting_go(self):
        """The move stays the same. A lone shield ends by itself after 22 decisions at most."""
        got = self.play([80] * 30, shields=[(0, 0)] + [(0, 1)] * 29)
        self.assertEqual(got, [("after they shield", "shield")])
        self.setUp()
        got = self.play([80] * 20 + [0] * 13, shields=[(0, 0)] + [(0, 1)] * 32)
        self.assertEqual(got, [("after they shield", "wait")])

    def test_a_dash_into_a_throw_is_a_throw(self):
        self.assertEqual(self.play([LYING, UP, RISEN, 43, 55, 56])[0], ("wake-up", "throw"))
        self.setUp()
        self.assertEqual(self.play([17, 17, 80, 55, 56])[0], ("after blocking", "throw"))       # A+shield: the shield shows first
        self.setUp()
        self.assertEqual(self.play([LYING, UP, RISEN, 43, 43, 43, 44])[0], ("wake-up", "dash"))

    def test_follow_ups_after_a_shield(self):
        for moves, option in (([80, 80, 94], "shield counter"), ([81, 81, 98], "shield counter"), ([82, 82, 95], "shield counter"),
                              ([80, 38, 96], "leaping shield counter")):
            self.setUp()
            self.assertEqual(self.play(moves, shields=[(0, 0), (0, 1), (0, 1)])[0], ("after they shield", option))

    def test_after_being_shielded(self):
        got = self.play([1, 1, 1, 80], mine=80, shields=[(0, 0), (1, 0), (1, 0), (1, 0)])
        self.assertIn(("after being shielded", "shield"), got)

    def test_the_clock_waits_until_they_can_act(self):
        """A shield holds them for up to a second, and so does their own shielded attack."""
        self.assertEqual(self.play([80] * 14 + [0, 250], shields=[(0, 0)] + [(0, 1)] * 15)[0], ("after they shield", "attack"))
        self.setUp()
        got = self.play([24] * 20 + [0, 36], mine=80, shields=[(0, 0)] + [(1, 0)] * 21)
        self.assertEqual(got[0], ("after being shielded", "jump"))

    def test_reactions_to_my_movement(self):
        self.assertIn(("when I dash in", "attack"), self.play([0, 0, 2], mine=[0, 43, 43], x=(0, 40000)))
        self.setUp()
        self.assertIn(("when I jump", "shield"), self.play([0, 0, 80], mine=[0, 35, 38], x=(0, 40000)))
        self.setUp()
        self.assertIn(("when I back off", "dash"), self.play([0, 0, 43], mine=[0, 46, 46], x=(0, 40000)))

    def test_how_they_defend(self):
        self.assertIn(("against my lows", "crouch block"), self.play([13, 18], mine=[4, 4]))
        self.setUp()
        self.assertIn(("against my jump attacks", "stand block"), self.play([11, 17], mine=[9, 9]))
        self.setUp()
        self.assertIn(("against my lows", "hit"), self.play([0, 607], mine=[4, 4]))
        self.setUp()
        self.assertIn(("against my lows", "shield"), self.play([81, 81], mine=[4, 4], shields=[(0, 0), (0, 1)]))

    def test_favourite_moves_by_range(self):
        got = self.play([0, 251, 251, 0, 251], x=(0, 70000))
        self.assertEqual(got.count(("move from far", 251)), 2)

    def test_moves_i_blocked(self):
        self.assertIn(("blocked by me", 251), self.play([251, 251], mine=[11, 17]))

    def test_the_other_side(self):
        reader = Reader(me=1)
        events = []
        for move in (LYING, UP, RISEN, 13, 251):
            events += reader.see((move, STAND), (0, 0), (0, 20000), (0, 0))
        self.assertIn("wake-up", [e.moment for e in events])


if __name__ == "__main__":
    unittest.main()
