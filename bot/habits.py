"""What one player keeps doing in each moment of a match, as numbers for the network.

bot/reads.py says which moment it is and what they chose. For every moment this keeps what share of their choices went to
each option, newer ones counting more, held back while little has been seen. The network gets those shares, which moments
are open right now, and the score. Nothing here says what to do about a habit: training finds that out.
"""
import json
import pathlib

import numpy as np

from . import reads

OPTIONS = ("attack", "shield", "block", "throw", "jump", "dash", "back-dash", "wait")
GROUND = ("wake-up", "after blocking", "after they shield", "after being shielded", "when I dash in", "when I jump", "when I back off")
GUARDS = ("stand block", "crouch block", "air block", "shield")
MOMENTS = {**{moment: OPTIONS for moment in GROUND},
           "jump-in": ("early attack", "late attack", "air shield", "empty jump"),
           "recovery": ("forward", "back", "straight up", "none"),
           **{f"against my {sort}": GUARDS for sort in ("lows", "jump attacks", "other attacks")}}
SAME = {"shield counter": "attack", "leaping shield counter": "jump"}
PLACE, HABITS = {}, 0
for _moment, _options in MOMENTS.items():
    for _option in _options:
        PLACE[_moment, _option] = HABITS
        HABITS += 1
ROWS = {moment: slice(PLACE[moment, options[0]], PLACE[moment, options[-1]] + 1) for moment, options in MOMENTS.items()}
NAMES = [f"{moment}: {option}" for moment, option in PLACE] + [f"now: {moment}" for moment in GROUND] + ["own rounds", "their rounds"]
SIZE = len(NAMES)
FADE = 0.85                 # what older choices in a moment still count when a new one is seen
DOUBT = 1.0                 # as if this many choices were unknown
BETWEEN = 0.5               # what habits from an earlier session still count


class Book:
    """The habits of the other player, as seen by player `me`."""

    def __init__(self, me):
        self.reader = reads.Reader(me)
        self.clear()

    def clear(self):
        """Somebody new."""
        self.reader.clear()
        self.counts = np.zeros(HABITS, np.float32)

    def expect(self, plan, rng):
        """As if these habits, {moment: option}, had been seen a few times already."""
        for moment, option in plan.items():
            at = PLACE.get((moment, option))
            if at is not None:
                self.counts[at] = rng.uniform(2, 6)

    def next_round(self):
        self.reader.clear()

    def see(self, moves, shields, xs, ys):
        events = self.reader.see(moves, shields, xs, ys)
        for event in events:
            at = PLACE.get((event.moment, SAME.get(event.option, event.option)))
            if at is not None:
                self.counts[ROWS[event.moment]] *= FADE
                self.counts[at] += 1
        return events

    def numbers(self, score=(0, 0), hidden=False):
        out = np.zeros(SIZE, np.float32)
        if not hidden:
            for row in ROWS.values():
                total = self.counts[row].sum()
                if total:
                    out[row] = self.counts[row] / (total + DOUBT)
        waiting = self.reader.waiting()
        for at, moment in enumerate(GROUND):
            out[HABITS + at] = moment in waiting
        out[-2:] = score
        return out

    # --- between sessions ---

    def save(self, file):
        pathlib.Path(file).write_text(json.dumps({NAMES[i]: round(float(v), 3) for i, v in enumerate(self.counts) if v > 0.01}))

    def load(self, file):
        try:
            found = json.loads(pathlib.Path(file).read_text())
        except (OSError, ValueError):
            return
        for at, name in enumerate(NAMES[:HABITS]):
            self.counts[at] = BETWEEN * float(found.get(name, 0.0))
