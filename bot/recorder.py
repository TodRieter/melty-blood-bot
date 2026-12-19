"""Saves the rounds a person plays against the bot, one file a round in matches/, for training later. Only on this PC.

A round is kept only if a person played player 1 all the way through: no bot on that side (Ctrl+0, watch mode), not the
game's own CPU, and the controller or keyboard really used. Rounds are kept from the start or the last pause to the knockout.

In a file, once a decision (4 frames): record (the game's memory of both players), seen and moves (what the bots would see,
for both players, `delay` decisions late for the level), bot (its direction and button), frame, history (the game's own
list of player 1's inputs). pads has player 1's input on every frame: frame, direction as on a number pad, raw buttons.
"""
import json
import pathlib
import threading
import time

import numpy as np

import mbenv

FOLDER = pathlib.Path(__file__).resolve().parent.parent / "matches"
HISTORY, HISTORY_BYTES = 0xCABEE0, 0x1F8
CPU = 6                     # byte of a player: played by the game's CPU
CHANGES = 10                # inputs changed this often in a round: somebody is playing
SHORTEST = 30               # decisions, two seconds


class Recorder:
    def __init__(self, game, history, say=print, folder=FOLDER):
        """history(): the bytes of the game's input list of player 1."""
        self.game, self.history, self.say, self.folder = game, history, say, pathlib.Path(folder)
        self.rows, self.pads, self.good, self.on, self.saving = [], [], False, True, None
        self.sampler = threading.Thread(target=self._sample, daemon=True)
        self.sampler.start()

    def _sample(self):
        """Player 1's input on every frame, also the short taps between two decisions."""
        while self.on:
            if self.good:
                try:
                    now = self.game.pad()
                    pads = self.pads
                    if not pads or pads[-1][0] != now[0]:
                        pads.append(now)
                except (OSError, ValueError, mbenv.EnvError):
                    pass
            time.sleep(0.002)

    def start(self):
        self.rows, self.pads, self.good = [], [], True

    def drop(self):
        """Somebody else is playing: nothing of this round is kept."""
        self.rows, self.pads, self.good = [], [], False

    def see(self, obs, moves, action):
        if not self.good:
            return
        record = self.game.record()
        if record.view(np.uint8)[CPU]:
            return self.drop()
        self.rows.append((record.copy(), obs.astype(np.float32), np.asarray(moves).copy(), action, self.game.frame,
                          np.frombuffer(self.history(), np.uint8)))

    def finish(self, **about):
        """The round is over. Returns whether it is being saved."""
        rows, pads, good = self.rows, list(self.pads), self.good
        self.drop()
        changes = sum(a[1:] != b[1:] for a, b in zip(pads, pads[1:]))
        if not good or len(rows) < SHORTEST or changes < CHANGES:
            return False
        about.update(saved=time.strftime("%Y-%m-%d %H:%M:%S"), characters=[int(c) for c in self.game.characters],
                     full=[int(v) for v in self.game.full], delay=self.game.delay, changes=changes)
        self.saving = threading.Thread(target=self._write, args=(rows, pads, about))     # the fight goes on meanwhile
        self.saving.start()
        return True

    def _write(self, rows, pads, about):
        try:
            self.folder.mkdir(parents=True, exist_ok=True)
            name = f"{time.strftime('%Y%m%d-%H%M%S')}-{about['characters'][0]}-vs-{about['characters'][1]}"
            part = self.folder / (name + ".part")
            with open(part, "wb") as file:
                np.savez_compressed(file, about=json.dumps(about), pads=np.array(pads, np.int64),
                                    **{key: np.array([row[i] for row in rows])
                                       for i, key in enumerate(("record", "seen", "moves", "bot", "frame", "history"))})
            part.replace(self.folder / (name + ".npz"))
        except Exception as problem:                # never worth stopping the fight for
            self.say(f"  could not save this round: {problem}")

    def close(self):
        self.on = False
        self.sampler.join()
        if self.saving:
            self.saving.join()
