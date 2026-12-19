"""Extra reward for reads (train --reads): a bonus for a right read that paid off, a penalty for a wrong one that got punished.

Every time the opponent makes a real choice (begins something, or waits a second while free) and the bot could act on a read
(it is not stuck itself), an exchange begins. It lasts until both players are back in neutral, at most CAP decisions. Then

    E = damage dealt - damage taken + ADVANTAGE * (seconds the opponent was stuck - seconds the bot was stuck)

and with q the bot's guess of what the opponent begins next, made just before they chose, o what they chose, g its top guess:

    read right (g == o) and E > 0:  + KAPPA * q[o] * E
    read wrong (g != o) and E < 0:  + KAPPA * q[g] * E          (a penalty: E is below 0)
    anything else:                    0

The usual reward (damage, rounds, the match) stays as it is; this comes on top. Design: the conversation of 2026-12-17,
recorded in docs/superpowers/plans/2026-12-15-progress.md.
"""
import numpy as np

from . import reads

KAPPA = 0.5             # the extra is at most half of what the exchange was worth
ADVANTAGE = 0.05        # health bars a second of having the opponent stuck is worth
CAP = 45                # decisions: an exchange is over after 3 seconds at the latest
PER_DECISION = 1 / 15


def stuck(move):
    """Can not act: being hit, knocked down, getting up, blocking, recovering in the air."""
    return reads.hurt(move) or move in reads.BLOCKING or move in reads.UP or move == reads.RECOVERING


def neutral(move):
    return not stuck(move) and not reads.choice(move)


class Exchange:
    def __init__(self, option, guess):
        top = int(np.argmax(guess))
        self.option, self.right = option, top == option
        self.sure = float(guess[option] if self.right else guess[top])
        self.dealt = self.taken = self.ahead = 0.0
        self.age = 0

    def worth(self):
        return self.dealt - self.taken + ADVANTAGE * self.ahead

    def extra(self):
        e = self.worth()
        if (self.right and e > 0) or (not self.right and e < 0):
            return KAPPA * self.sure * e
        return 0.0


class ReadScore:
    """One for each player that learns. step() once a decision, after it was played."""

    def __init__(self, me):
        self.me, self.other = me, 1 - me
        self.clear()

    def clear(self):
        self.open, self.idle, self.idle_guess = None, 0, None
        self.right = self.wrong = 0
        self.total = 0.0

    def close(self):
        if not self.open:
            return 0.0
        done, self.open = self.open, None
        self.right += done.right
        self.wrong += not done.right
        extra = done.extra()
        self.total += extra
        return extra

    def step(self, was, now, lost, guess):
        """was, now: both players' moves before and after this decision. lost: health each lost in it, in full bars.
        guess: the bot's odds over reads.NEXT made before this decision. Returns the extra reward for this decision."""
        me, other, out = self.me, self.other, 0.0
        if self.open:
            ex = self.open
            ex.dealt += lost[other]
            ex.taken += lost[me]
            ex.ahead += PER_DECISION * (stuck(now[other]) - stuck(now[me]))
            ex.age += 1
            if ex.age >= CAP or (neutral(now[me]) and neutral(now[other])):
                out += self.close()
        free = not stuck(was[me]) and not stuck(now[me])        # hit in the same moment: a combo goes on, no read
        began = now[other] != was[other] and reads.choice(now[other])
        if began and free:
            out += self.close()
            self.open, self.idle = Exchange(reads.choice(now[other]), guess), 0
        elif neutral(now[other]) and free:
            if not self.idle:
                self.idle_guess = guess
            self.idle += 1
            if self.idle >= reads.SOON:            # waiting a whole second is a choice too: "nothing new"
                out += self.close()
                self.open, self.idle = Exchange(0, self.idle_guess), 0
        else:
            self.idle = 0
        return out

    def finish(self, lost):
        """The round is over: what is still open counts with the last damage."""
        if self.open:
            self.open.dealt += lost[self.other]
            self.open.taken += lost[self.me]
        return self.close()
