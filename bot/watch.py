"""Watch the trained bot fight itself in a game window, at normal speed.

    py -3.13 -m bot.watch runs/first [--pid 1234] [--version version-01000.pt]

The copy must have the live-play hook (version 4) and be in a match, held at its first frame or at a round
start saved in slot 0 (tools/launch.py). Each fight starts from the round start; after a knockout the game
plays on for a few seconds, then the next fight begins. Ctrl+C stops and holds the copy at the round start.
"""
import argparse
import ctypes
import pathlib
import time

import numpy as np
import torch

import mbenv
from . import fight
from .model import Fast

PAUSE = 3.0                                   # seconds to look at the knockout before the next fight
NAMES = {"arcueid": "Arcueid", "neco": "Neco-Arc", "aoko": "Aoko"}
NEUTRAL = np.full((fight.REPEAT, 2), mbenv.pad(), np.uint32)


class Live(fight.Fight):
    """A Fight played on the running, drawing game instead of in fast held steps."""

    def __init__(self, pid, **options):
        super().__init__(pid, **options)
        self.env.actors = lambda: self._actors     # look() reads players and objects from the last snapshot
        self.frame = 0

    def open(self):
        self.env.hold()
        try:
            self.env.load(fight.START)
        except mbenv.EnvError:
            # A fresh copy: wait until both players can move and attack, and keep that as the round start.
            mbenv.ready(self.env)
            self.env.watch([(mbenv.PLAYER, mbenv.PLAYER_BYTES * 2)])
            self.env.save(fight.START)
        self.env.view()
        self._record = self.env.regions[0].view("<i4").copy()
        self.full = [self.life(0), self.life(1)]
        self.env.live(True)
        self.env.release()

    def close(self):
        self.env.give(self.frame + 1, NEUTRAL)
        self.env.hold()
        self.env.live(False)
        self.env.load(fight.START)

    def take(self, after=None):
        self.frame, regions, self._actors = self.env.snapshot(after)
        self._record = regions[0].view("<i4")

    def record(self):
        return self._record

    def reset(self, middle=False, same=False):
        self.env.hold()
        self.env.load(fight.START)
        self.env.release()
        self.take()
        self.decisions = 0
        self.history[:] = 0
        self.seen = []
        self.moves.clear()
        self.lives = [self.life(0), self.life(1)]
        return self.observe()

    def wait(self, seconds):
        """Let the game play on with nobody pressing anything."""
        end = time.time() + seconds
        while time.time() < end:
            self.take()
            self.env.give(self.frame + 1, NEUTRAL)

    def step(self, actions):
        record = self.record()
        x = (int(record[fight.X]), int(record[fight.WORDS + fight.X]))
        right = (x[0] <= x[1], x[1] < x[0])
        for side, (direction, button) in enumerate(actions):
            self.inputs[:, side] = fight.ENCODED[int(right[side]), direction, button]
            self.remember(side, direction, button)
        start = self.frame + 1
        self.env.give(start, self.inputs)
        # Decide again one frame before these four inputs run out, so the next ones follow straight on.
        self.take(after=start + fight.REPEAT - 1)
        self.decisions += 1
        lives = [self.life(0), self.life(1)]
        self.lives = lives
        ko = min(lives) <= 0
        done = ko or self.decisions >= self.max_decisions
        info = None
        if done:
            share = [life / full for life, full in zip(lives, self.full)]
            gap = share[0] - share[1]
            info = {"winner": 0 if gap > 0 else 1 if gap < 0 else None, "ko": ko, "share": share}
        return self.observe(), (0.0, 0.0), done, info


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=pathlib.Path)
    parser.add_argument("--pid", type=int, help="which copy; default the first in matchups.txt")
    parser.add_argument("--version", default="latest.pt", help="file in the run folder, such as version-01000.pt")
    parser.add_argument("--fights", type=int, default=0, help="stop after this many, 0 for no end")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    ctypes.WinDLL("winmm").timeBeginPeriod(1)

    saved = torch.load(args.folder / args.version, weights_only=False)
    policy = saved["policy"] if "policy" in saved else saved
    if len(policy["mean"]) != fight.OBS:
        raise SystemExit(f"{args.folder / args.version} is from before the new moves and no longer fits")
    net = Fast(policy)
    pid = args.pid or next(iter(fight.matchups()))
    game = Live(pid, max_decisions=fight.MAX_DECISIONS)
    names = [NAMES[name] for name in game.names]
    rng = np.random.default_rng(args.seed + int(time.time()))
    print(f"{names[0]} (left) vs {names[1]} (right), both played by {args.folder.name}/{args.version}. "
          "Ctrl+C to stop.", flush=True)

    game.open()
    wins, count = [0, 0], 0
    try:
        while not args.fights or count < args.fights:
            net.forget()
            obs, frames = game.reset()
            done = False
            while not done:
                d, b, _, _ = net.act(obs, frames, rng)
                (obs, frames), _, done, info = game.step([(int(d[0]), int(b[0])), (int(d[1]), int(b[1]))])
            count += 1
            winner = info["winner"]
            if winner is None:
                line = "draw"
            else:
                wins[winner] += 1
                how = "by KO" if info["ko"] else "on time"
                line = f"{names[winner]} ({'left' if winner == 0 else 'right'}) wins {how}, " \
                       f"{info['share'][winner]:.0%} health left"
            print(f"fight {count}: {line}.   score {names[0]} {wins[0]} - {wins[1]} {names[1]}", flush=True)
            game.wait(PAUSE)
    except KeyboardInterrupt:
        pass
    finally:
        game.close()
        print("stopped; the copy is held at the round start", flush=True)


if __name__ == "__main__":
    main()
