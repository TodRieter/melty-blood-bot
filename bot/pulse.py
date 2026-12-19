"""What a training run tells the window on it (bot/progress_view.py). Sends and forgets: nobody has to be looking, and
looking does not slow the training down.

Every game sends a picture of its fight a few times a second. The run itself writes two files in its folder:
fights.jsonl (one line a fight, for win rates) and pulse.pt (the network as it is now).
"""
import json
import time

import numpy as np

from . import fight, reads

PORT = 8379
PICTURES = 0.25         # seconds between pictures of one game
WEIGHTS = 20            # seconds between copies of the network
WHOLE = 60              # decisions a fight must have to be worth a replay: four seconds


class Pulse:
    """In the program that steers one game. Whatever goes wrong here, the training goes on without it."""

    def __init__(self, run, game, characters, names, feed=None, folder=None):
        from .view import SENT, Feed
        self.run, self.game, self.characters, self.names, self.sent = run, game, list(characters), list(names), SENT
        self.feed, self.next = feed or Feed(PORT), 0.0
        self.folder, self.fight = folder, []            # folder of the run; the fight so far, for a replay

    def keep(self, obs, frames, actions, lives, record, memory=None):
        """Every decision. Only remembers what is there already; nothing is written unless a page asks for a replay."""
        if self.folder is not None:
            self.fight.append((obs, frames, [[int(d), int(b)] for d, b in actions], [float(l) for l in lives],
                               [[int(row[word]) for word in (fight.X, fight.Y, fight.PATTERN)] for row in record.reshape(2, -1)], memory))

    def over(self, against, side, winner=None):
        """The fight is over, or will not be finished. Writes it down if a page waits for a fight of this seat."""
        rows, self.fight = self.fight, []
        if self.folder is None or winner == "none" or len(rows) < WHOLE:
            return
        for seat in (0, 1) if side is None else (side,):
            want = self.folder / f"replay-{self.game}-{seat}.want"
            if want.exists():
                obs, frames, actions, lives, bodies, memory = zip(*rows)
                part, done = want.with_suffix(".part"), want.with_suffix(".npz")
                with open(part, "wb") as file:
                    np.savez(file, obs=np.array([o[seat, :self.sent] for o in obs]), frames=np.array([f[seat, :2] for f in frames]),
                             actions=np.array(actions), lives=np.array(lives), bodies=np.array(bodies),
                             **({} if memory[0] is None else {"memory": np.array([m[seat] for m in memory])}),
                             about=json.dumps({"against": against, "winner": winner, "names": self.names, "characters": self.characters}))
                part.replace(done)
                want.unlink()

    def beat(self, against, side, obs, frames, actions, lives, score, memory=None):
        """side: the one that learns, None if both do."""
        now = time.time()
        if now < self.next:
            return
        self.next = now + PICTURES
        self.feed.send({"run": self.run, "game": self.game, "characters": self.characters, "names": self.names, "against": against,
                        "side": side, "replays": self.folder is not None, "chose": [[int(d), int(b)] for d, b in actions], "lives": [round(float(l), 3) for l in lives],
                        "score": [int(s) for s in score]}, {"obs": obs[:, :self.sent], "frames": frames[:, :2],
                                                          **({} if memory is None else {"memory": memory})})


def careful(pulse, name, *words):
    """Does it, or says once what went wrong and never tries again. Returns the pulse to go on with."""
    if pulse is not None:
        try:
            getattr(pulse, name)(*words)
        except Exception as problem:
            print(f"no more pictures of game {pulse.game}: {type(problem).__name__}: {problem}", flush=True)
            return None
    return pulse


class Openings:
    """How often each player was hit, and how often of those in the middle of its own attack. One fight."""

    def __init__(self):
        self.last, self.hit, self.swinging = [0, 0], [0, 0], [0, 0]

    def see(self, record):
        for side, row in enumerate(record.reshape(2, -1)):
            move = int(row[fight.PATTERN])
            if reads.hurt(move) and not reads.hurt(self.last[side]):        # the first hit of a combo
                self.hit[side] += 1
                self.swinging[side] += bool(reads.attacking(self.last[side]))
            self.last[side] = move


class Diary:
    """In the trainer itself: the two files, and what it is doing right now."""

    def __init__(self, folder, games):
        from .view import Feed
        self.folder, self.feed, self.saved = folder, Feed(PORT), 0.0
        self.fights = open(folder / "fights.jsonl", "a", encoding="utf-8", buffering=1)
        self.say("starting", games=games)

    def say(self, doing, **more):
        self.feed.send({"run": self.folder.name, "doing": doing, **more}, {})

    def write(self, seconds, parts, matchups):
        """parts: for every game the results of its fights."""
        for at, (results, pair) in enumerate(zip(parts, matchups)):
            for row in results:
                self.fights.write(json.dumps({"t": round(seconds, 1), "game": at, "pair": pair, **row}, default=float) + "\n")

    def weights(self, policy):
        if time.time() - self.saved < WEIGHTS:
            return
        self.saved = time.time()
        import torch
        part = self.folder / "pulse.part"
        torch.save({"policy": {name: value.detach().cpu() for name, value in policy.state_dict().items()}}, part)
        try:
            part.replace(self.folder / "pulse.pt")
        except PermissionError:
            pass                        # being read: the next one will do

    def close(self):
        self.say("finished")
        self.fights.close()
