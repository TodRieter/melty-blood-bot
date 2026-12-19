"""The whole match as a list: every moment, what the opponent chose, what the bot did, and how it went.

Lasts through every round and rematch; bot/moves.py only holds one. Habits are read from it, and the tested counters
will look here too. Filled from bot/reads.py once a decision.
"""
import collections
import dataclasses

from .reads import kind

AFTER = 16                      # decisions a choice is followed for, about a second
# A habit: the same choice in 3 of 3, 4 of 5, 5 of 7 or 6 of the last 8. Chosen by simulation over 12 choices: it sees one
# in 8% of players who choose among five options at random ("3 times and 60%" did in 36%), and in 99% of 85% loyal ones.
RECENT, FEWEST, SHARE = 8, 3, 0.6


def steady(times, out_of):
    """Is this often enough to count on? As if two more choices had been seen, spread over five options."""
    return times >= FEWEST and times + 0.4 >= SHARE * (out_of + 2)


Habit = collections.namedtuple("Habit", "moment option times out_of")
WHEN = {"wake-up": "on wake-up", "jump-in": "jumping in", "recovery": "recovering in the air",
        "after they shield": "after you shield", "after being shielded": "after the bot shields you",
        "when I dash in": "when the bot dashes in", "when I jump": "when the bot jumps",
        "when I back off": "when the bot backs off"}
WORDS = {"straight up": "recover straight up", "forward": "recover forward", "back": "recover backward", "none": "don't recover",
         "early attack": "attack early", "late attack": "attack late", "air shield": "shield", "empty jump": "land without attacking",
         "shield counter": "follow up with the shield counter", "leaping shield counter": "leap out of the shield",
         "stand block": "block standing", "crouch block": "block crouching", "air block": "block in the air", "hit": "get hit"}


@dataclasses.dataclass
class Choice:
    moment: str
    option: object              # a word, or a move number for "move from ..." and "blocked by me"
    move: int
    band: str
    corner: bool
    round: int
    answer: str = None          # the first thing the bot did afterwards
    swing: float = 0.0          # health won minus lost in the second that followed, in life bars


class MatchList:
    def __init__(self):
        self.entries, self.round, self.told = [], 1, {}
        self.open = []          # [entry, decisions left, lead when it began]

    def add(self, events, my_move, lives):
        """One decision: the choices just read, the bot's own move, and (bot, opponent) health as shares."""
        lead, mine = lives[0] - lives[1], kind(my_move)
        for row in self.open:
            entry, _, before = row
            entry.swing = lead - before
            entry.answer = entry.answer or mine
            row[1] -= 1
        self.open = [row for row in self.open if row[1] > 0]
        for event in events:
            entry = Choice(event.moment, event.option, event.move, event.band, event.corner, self.round)
            self.entries.append(entry)
            self.open.append([entry, AFTER, lead])

    def next_round(self):
        self.open = []
        self.round += 1

    def habit(self, moment, band=None):
        """What they keep doing in this moment, or None. At this range if it was seen often enough there."""
        rows = [entry for entry in self.entries if entry.moment == moment]
        here = [entry for entry in rows if entry.band == band]
        rows = (here if len(here) >= FEWEST else rows)[-RECENT:]
        if not rows:
            return None
        option, times = collections.Counter(entry.option for entry in rows).most_common(1)[0]
        return Habit(moment, option, times, len(rows)) if steady(times, len(rows)) else None

    def habits(self):
        return [habit for moment in dict.fromkeys(entry.moment for entry in self.entries) if (habit := self.habit(moment))]

    def summary(self):
        """New or changed habits in plain words. Leaves out moves, which have no names yet."""
        lines, now = [], {}
        for habit in self.habits():
            if not isinstance(habit.option, str) or habit.option == "hit":
                continue
            now[habit.moment] = habit.option
            if self.told.get(habit.moment) != habit.option:
                when = WHEN.get(habit.moment, habit.moment.replace("my ", "the bot's "))
                lines.append(f"{when} you {WORDS.get(habit.option, habit.option)} ({habit.times} of {habit.out_of})")
        self.told = now
        return lines
