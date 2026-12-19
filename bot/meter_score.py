"""Extra reward for spending meter and for Forced Release (train --meter), the way read scoring works (bot/read_score.py).

Meter spent (the gauge drops by SPENT or more, not by Forced Release): an exchange of WINDOW decisions begins. Who is hurt
first decides it: the opponent -> a bonus KAPPA * (damage dealt - taken, if above 0); the bot -> a penalty KAPPA * (dealt -
taken, if below 0); nobody (blocked, whiffed and not punished) -> nothing.

Forced Release (a move in HEATED begins): WINDOW decisions. A success if the opponent was hurt or the bot ends with more
health than it had (heat heals): bonus KAPPA * (dealt + health gained). Punished if it was hit and ends with less health:
penalty KAPPA * (health lost). Otherwise nothing.

Moon charge: hit while charging -> a penalty MOON_KAPPA * health lost; otherwise nothing.

KAPPA is about what a read is worth (read_score.KAPPA times a usual guess of 0.5). Asked for by the user on 2026-12-18.
"""
KAPPA = 0.25
WINDOW = 30             # decisions: 2 seconds
SPENT = 1000            # meter units (10000 a bar)
HEATED = range(75, 79)  # moves: heat starting (train.HEATED)
HURT = (600, 700)       # moves: hurt (reads.hurt)
MOON = 149              # move: moon charge (Aoko and Akiha, checked in matches/ 2026-12-18)
MOON_KAPPA = 0.5        # hit while moon charging: this much of the damage again, as a penalty (the user, 2026-12-18:
                        # both bots charge in the open since neither punishes it). Charging unhit: nothing.


class Exchange:
    def __init__(self, kind, lives):
        self.kind, self.start, self.age = kind, lives, 0
        self.dealt = self.taken = 0.0
        self.first = None           # "dealt" or "taken"
        self.hit = False
        self.mine = lives[0]

    def see(self, before, after):
        lost_me, lost_them = max(0.0, before[0] - after[0]), max(0.0, before[1] - after[1])
        self.taken += lost_me
        self.dealt += lost_them
        if self.first is None and (lost_me or lost_them):
            self.first = "dealt" if lost_them >= lost_me else "taken"
        self.hit |= lost_me > 0
        self.mine = after[0]
        self.age += 1

    def outcome(self):
        """(extra reward, "good" / "bad" / None)"""
        if self.kind == "meter":
            e = self.dealt - self.taken
            if self.first == "dealt":
                return KAPPA * max(e, 0.0), "good"
            if self.first == "taken":
                return KAPPA * min(e, 0.0), "bad"
            return 0.0, None
        gained = self.mine - self.start[0]
        if self.dealt > 0 or gained > 0:
            return KAPPA * (self.dealt + max(gained, 0.0)), "good"
        if self.hit and gained < 0:
            return KAPPA * gained, "bad"
        return 0.0, None


class MeterScore:
    """One for each player that learns. step() once a decision, after it was played; finish() when the round ends."""

    def __init__(self, me):
        self.me = me
        self.clear()

    def clear(self):
        self.open, self.last_move, self.total = [], None, 0.0
        self.counts = {key: 0 for key in ("meter", "meter_good", "meter_bad", "release", "release_good", "release_bad", "moon", "moon_bad")}

    def close(self, exchange):
        extra, how = exchange.outcome()
        if how:
            self.counts[f"{exchange.kind}_{how}"] += 1
        self.total += extra
        return extra

    def step(self, meter_before, meter_after, lives_before, lives_after, move):
        """lives: (the bot's, the opponent's) as parts of full health. move: the bot's move now."""
        out, mine = 0.0, (lives_before[0], lives_before[1])
        for ex in self.open:
            ex.see(lives_before, lives_after)
        began_release = move in HEATED and self.last_move not in HEATED
        if move == MOON and self.last_move != MOON:
            self.counts["moon"] += 1
        # Moon charge drains its own health: only a hit (now in a hurt move) counts. (21:52 version counted the drain.)
        if self.last_move == MOON and lives_after[0] < lives_before[0] and HURT[0] <= move < HURT[1]:
            lost = lives_before[0] - lives_after[0]
            self.counts["moon_bad"] += 1
            self.total -= MOON_KAPPA * lost
            out -= MOON_KAPPA * lost
        self.last_move = move
        if began_release:
            # the meter it takes is not a meter spend
            fresh = [ex for ex in self.open if ex.kind == "meter" and ex.age <= 2]
            for ex in fresh:
                self.open.remove(ex)
                self.counts["meter"] -= 1
            self.open.append(Exchange("release", mine))
            self.counts["release"] += 1
        elif meter_before - meter_after >= SPENT and move not in HEATED:
            self.open.append(Exchange("meter", mine))
            self.counts["meter"] += 1
        for ex in [ex for ex in self.open if ex.age >= WINDOW]:
            self.open.remove(ex)
            out += self.close(ex)
        return out

    def finish(self):
        out = sum(self.close(ex) for ex in self.open)
        self.open, self.last_move = [], None
        return out
