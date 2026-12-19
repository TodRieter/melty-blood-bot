"""What makes a bot easier: it sees the fight late, makes mistakes people make, and adapts less to you.

A handicap is one number, 0 (full strength) to 3. It is fully late from 1 on; mistakes go on getting more frequent. runs/levels.json has the handicap of every character at levels 1 to 4,
found with tools/tune_levels.py so that a level means about the same strength for every character. Level 5 is always 0.

The mistakes are rolled when something happens, not at every decision, so the bot plays on as trained in between:
- a hit lands: the combo is dropped, no attack for half a second
- they attack while close: the guard fails for a third of a second. It is the wrong height, or let go, or a button pressed
- its own blocking ends: the chance to hit back is missed
And now and then it hesitates, with no attack for half a second.

SimPaL, the simulated player at level (Ctrl+6): always reacts as late as an average person, and after every round you play
it makes more or fewer mistakes, so that rounds stay close. It remembers where it was for each pair of characters.
"""
import json
import pathlib

import numpy as np

from . import fight, reads

FILE = pathlib.Path(__file__).resolve().parent.parent / "runs" / "levels.json"
SIMPAL = 6
SIMPAL_FILE = FILE.with_name("simpal.json")
SIMPAL_DELAY = 4                    # decisions: 267 ms. People need about a quarter of a second to react to what they see
SIMPAL_START = 0.7
MOST = 3.0
LATEST = 5                          # decisions late at handicap 1, a third of a second
USUAL = {1: 1.5, 2: 1.0, 3: 0.6, 4: 0.3, 5: 0.0}        # for characters that were not measured
ADAPT = {1: 0.0, 2: 0.25, 3: 0.5, 4: 0.75, 5: 1.0, SIMPAL: 0.5}      # share of the full leaning towards what works against you
DROP, GUARD, PUNISH = 8, 5, 5       # decisions a mistake lasts
HESITATE = 0.04                     # chance per decision at handicap 1, then DROP decisions without an attack. Grows with its square
NEAR = reads.MIDDLE
NO_BUTTON, SHIELD = fight.NAMES_OF_BUTTONS.index("no button"), fight.NAMES_OF_BUTTONS.index("shield")
HIGH, LOW = fight.BLOCKS
QUIET = {NO_BUTTON, HIGH, LOW, SHIELD, fight.NAMES_OF_BUTTONS.index("dash"), fight.NAMES_OF_BUTTONS.index("back-dash"),
         fight.NAMES_OF_BUTTONS.index("hold D")}
BACK, DOWN_BACK = 5, 4
# How likely each mistake is at handicap 1: (dropped combo, failed guard, missed punish), then how the guard fails:
# (wrong height, let go, a button pressed). What each character is bad at.
EVEN = (0.6, 0.6, 0.8), (0.4, 0.3, 0.3)
WEAKNESS = {
    12: ((0.8, 0.45, 0.8), (0.4, 0.4, 0.2)),        # Saber drops her combos
    19: ((0.8, 0.9, 0.8), (0.3, 0.6, 0.1)),         # Neco-Arc forgets to block (pressing buttons instead suited her too well)
    0: ((0.5, 0.7, 0.8), (0.2, 0.2, 0.6)),          # Arcueid is reckless too
    20: ((0.6, 0.5, 1.0), (0.4, 0.4, 0.2)),         # Mash blocks well and forgets to hit back
    22: ((0.6, 0.7, 0.8), (0.7, 0.2, 0.1)),         # the Count guesses the wrong height
}


def delay(handicap):
    return int(round(LATEST * min(handicap, 1.0)))


def table(file=FILE):
    """{character: {level: handicap}} as measured."""
    try:
        return {int(c): {int(level): float(h) for level, h in row.items()} for c, row in json.loads(pathlib.Path(file).read_text()).items()}
    except FileNotFoundError:
        return {}


def handicap(character, level, found):
    return 0.0 if level == 5 else found.get(character, {}).get(level, USUAL[level])


class SimPaL:
    """Finds the handicap that keeps rounds close, for each (your character, its character)."""

    def __init__(self, file=SIMPAL_FILE):
        self.file = pathlib.Path(file)
        try:
            self.found = {key: float(value) for key, value in json.loads(self.file.read_text()).items()}
        except (OSError, ValueError):
            self.found = {}

    def handicap(self, you, bot):
        return self.found.get(f"{you}-{bot}", self.found.get("last", SIMPAL_START))

    def round_over(self, you, bot, your_life, bot_life):
        """Health left as shares. A close round changes little, a clear one more. Returns the new handicap."""
        ahead = min(max(bot_life - your_life, -1.0), 1.0)
        step = (0.06 if ahead > 0 else -0.06 if ahead < 0 else 0.0) + 0.2 * ahead
        new = round(min(max(self.handicap(you, bot) + step, 0.0), MOST), 3)
        self.found[f"{you}-{bot}"] = self.found["last"] = new
        try:
            self.file.write_text(json.dumps(self.found))
        except OSError:
            pass                    # it still knows until it is closed
        return new


class Slips:
    """The mistakes of one player."""

    def __init__(self, side, rng):
        self.side, self.rng = side, rng
        self.clear()

    def clear(self):
        self.before, self.idle, self.open, self.way, self.made = None, 0, 0, 0, [0, 0, 0, 0]

    def take(self, record, character, handicap, choice):
        """What is really done instead of choice, (direction, button). Call it at every decision."""
        rows = record.reshape(2, -1)
        mine, move = int(rows[self.side, fight.PATTERN]), int(rows[1 - self.side, fight.PATTERN])
        before, self.before = self.before, (mine, move)
        self.idle, self.open = max(0, self.idle - 1), max(0, self.open - 1)
        if handicap <= 0:
            self.idle = self.open = 0
            return choice
        if before is None:
            return choice
        chances, ways = WEAKNESS.get(character, EVEN)
        my_last, last = before
        if reads.hurt(move) and move != last and not reads.hurt(mine):
            if self.rng.random() < chances[0] * handicap and not self.idle:
                self.idle = DROP
                self.made[0] += 1
        if reads.attacking(move) and move != last and abs(int(rows[0, fight.X]) - int(rows[1, fight.X])) < NEAR:
            if self.rng.random() < chances[1] * handicap and not self.open:
                self.open, self.way = GUARD, int(self.rng.choice(3, p=ways))
                self.made[1] += 1
        if my_last in reads.BLOCKING and mine not in reads.BLOCKING and not reads.hurt(mine):
            if self.rng.random() < chances[2] * handicap and not self.idle:
                self.idle = PUNISH
                self.made[2] += 1
        if not self.idle and not reads.hurt(move) and self.rng.random() < HESITATE * handicap ** 2:
            self.idle = DROP
            self.made[3] += 1
        direction, button = choice
        if self.open and (button in (HIGH, LOW, SHIELD) or (button == NO_BUTTON and direction in (BACK, DOWN_BACK))):
            return self.fail(direction, button)
        if self.idle and button not in QUIET:
            return direction, NO_BUTTON
        return choice

    def fail(self, direction, button):
        if self.way == 0:
            if button in (HIGH, LOW):
                return direction, LOW if button == HIGH else HIGH
            return (BACK if direction == DOWN_BACK else DOWN_BACK), NO_BUTTON
        if self.way == 1:
            return 0, NO_BUTTON
        return 0, 1                     # A, hoping to be faster
