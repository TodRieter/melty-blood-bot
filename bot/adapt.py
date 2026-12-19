"""Adapting to one opponent while playing, without retraining.

The trained network still makes every choice. On top of it, this keeps a running record of what has worked
against the opponent in front of it: for each situation (near, middle or far, and whether the opponent is
above it), the average swing in health over about half a second after each direction and each button.
Choices that did better than usual in that situation get a bonus on the network's odds, worse ones a
penalty. It starts neutral, keeps learning through every round, and forgets slowly, so it follows a player
who changes. Between sessions it is kept in a file for each matchup (the bot's character and yours).
"""
import collections
import json
import pathlib

import numpy as np

from . import fight

AFTER = 8               # decisions credited to a choice, about half a second
PRIOR = 30.0            # choices seen before a record counts in full
STRENGTH = 1.5          # largest nudge to the network's odds, in logits
FORGET = 0.9995         # per decision: old evidence fades over a few minutes of play
BETWEEN = 0.75          # how much of it still counts in the next session: you may play differently by then
DISTANCE = 2 * fight.PLAYER_FEATURES
HEIGHT = DISTANCE + 1
NAMES_D = ["still", "forward", "down-forward", "crouch", "down-back", "back", "up-back", "jump", "up-forward"]
NAMES_B = fight.NAMES_OF_BUTTONS
SITUATIONS = ["near", "middle", "far"]


def situation(obs):
    distance, above = obs[DISTANCE], obs[HEIGHT] < -0.05
    return (0 if distance < 0.25 else 1 if distance < 0.6 else 2) * 2 + int(above)


class Adapter:
    file = None

    def __init__(self, strength=STRENGTH):
        self.strength = strength
        self.clear()

    def clear(self):
        shape = (6, fight.DIRECTIONS), (6, len(fight.BUTTONS))
        self.count = [np.zeros(s) for s in shape]
        self.total = [np.zeros(s) for s in shape]
        self.pending = collections.deque()
        self.swings = collections.deque()

    def meet(self, file):
        """A fight starts. file: what is remembered of this matchup, opened unless it is open already."""
        self.pending.clear()                # left from a fight that was broken off
        if self.file == pathlib.Path(file):
            return
        self.clear()
        self.file = pathlib.Path(file)
        try:
            found = json.loads(self.file.read_text())
            count, total = ([np.array(part, float) for part in found[key]] for key in ("count", "total"))
            usual, seen = float(found["swing"]), int(found["swings"])
            fits = all(part.shape == own.shape and np.isfinite(part).all() for part, own in zip(count + total, self.count + self.total))
        except (OSError, ValueError, KeyError, TypeError):
            fits = False                    # nothing yet, or not readable: begin anew
        if fits:
            self.count, self.total = [BETWEEN * part for part in count], [BETWEEN * part for part in total]
            self.swings.extend([usual] * min(seen, 1000))
        self.mark()

    def mark(self):
        self.good = [part.copy() for part in self.count + self.total], list(self.swings)

    def keep(self, real):
        """After a round. real: you played it, so it is written down. Otherwise it is forgotten again."""
        if self.file is None:
            return
        if not real:
            parts, swings = self.good
            self.count, self.total = [p.copy() for p in parts[:2]], [p.copy() for p in parts[2:]]
            self.swings = collections.deque(swings)
            return
        self.mark()
        part = self.file.with_suffix(".part")
        part.write_text(json.dumps({"count": [np.round(p, 4).tolist() for p in self.count],
                                    "total": [np.round(p, 6).tolist() for p in self.total],
                                    "swing": float(np.mean(self.swings)) if self.swings else 0.0, "swings": len(self.swings)}))
        part.replace(self.file)

    def lean(self, obs):
        """Nudges to add to the network's direction and button logits for this observation (one side's)."""
        where = situation(obs)
        out = []
        for count, total in zip(self.count, self.total):
            n, s = count[where], total[where]
            if n.sum() < 1:
                out.append(np.zeros(len(n), np.float32))
                continue
            usual = s.sum() / n.sum()
            mean = np.where(n > 0, s / np.maximum(n, 1e-9), usual)
            spread = np.sqrt(np.mean(self.swings)) if self.swings else 1.0
            trust = n / (n + PRIOR)
            out.append(np.clip(self.strength * trust * (mean - usual) / max(spread, 0.02),
                               -self.strength, self.strength).astype(np.float32))
        return out

    def chose(self, obs, direction, button, own_life, their_life):
        """After each decision: what was chosen, and both lives as shares of full health right now."""
        self.pending.append((situation(obs), direction, button, own_life, their_life))
        while len(self.pending) > AFTER:
            self.credit(own_life, their_life)

    def round_over(self, own_life, their_life):
        while self.pending:
            self.credit(own_life, their_life)

    def credit(self, own_life, their_life):
        where, direction, button, own, their = self.pending.popleft()
        swing = (their - their_life) - (own - own_life)
        self.swings.append(swing * swing)
        if len(self.swings) > 2000:
            self.swings.popleft()
        for array in self.count + self.total:
            array *= FORGET
        for count, total, pick in zip(self.count, self.total, (direction, button)):
            count[where, pick] += 1
            total[where, pick] += swing

    def summary(self, top=3):
        """The strongest likes and dislikes so far, in words."""
        rows = []
        for where in range(6):
            fake = np.zeros(fight.OBS, np.float32)
            fake[DISTANCE] = (0.1, 0.4, 0.8)[where // 2]
            fake[HEIGHT] = -0.2 if where % 2 else 0.0
            for lean, names in zip(self.lean(fake), (NAMES_D, NAMES_B)):
                for index, value in enumerate(lean):
                    if abs(value) >= 0.3:
                        place = SITUATIONS[where // 2] + (", you above" if where % 2 else "")
                        rows.append((abs(value), f"{'more' if value > 0 else 'less'} {names[index]} ({place})"))
        rows.sort(reverse=True)
        return [text for _, text in rows[:top]]
