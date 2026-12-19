"""Finds what handicap makes each level, for every character (bot/levels.py).

    py -3.13 tools/tune_levels.py measure OUT.json [--fights N] [--handicaps 0 0.2 ...]      against the game's hardest CPU
    py -3.13 tools/tune_levels.py mirror OUT.json --levels LEVELS.json [--fights N]          both bots at the same level

Uses every open training copy, one process each. The bots are the ones live play uses. The CPU can only be player 2, so
characters that are only player 2 in the open copies are not in the first table.
"""
import argparse
import json
import multiprocessing as mp
import pathlib
import sys
import time

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from bot import fight, levels, play
from bot.model import Fast

NAMES = play.NAMES


def one_fight(game, nets, slips, handicaps, rng, cpu):
    """Returns player 1's and player 2's health left, as shares."""
    game.delay = tuple(levels.delay(h) for h in handicaps)
    for side in slips:
        side.clear()
    for net in nets:
        net.forget()
    obs, frames = game.reset(middle=False)
    done = False
    while not done:
        actions = [(0, 0), (0, 0)]
        for side in (0,) if cpu else (0, 1):
            d, b, _, _ = nets[side].act(obs[side:side + 1], frames[side:side + 1], rng)
            actions[side] = slips[side].take(game.record(), game.characters[side], handicaps[side], (int(d[0]), int(b[0])))
        (obs, frames), _, done, info = game.step(actions)
    return [life / full for life, full in zip(info["lives"], game.full)]


def work(pid, jobs, cpu, fights, seed, out):
    game = fight.Fight(pid, seed=seed, notes=True, listed=False)      # right for networks with and without habits
    try:
        game.open()
        rng, live = np.random.default_rng(seed), play.Live(busy=lambda: [])
        nets = [Fast(live.state(character)[0]) for character in game.characters]
        slips = [levels.Slips(side, rng) for side in (0, 1)]
        game.cpu(cpu)
        rows = {}
        for number in range(fights):                # in turns, so a partial result is fair too
            for label, handicaps in jobs(game.characters):
                rows.setdefault(label, []).append(one_fight(game, nets, slips, handicaps, rng, cpu))
            if number % 10 == 9 or number == fights - 1:
                out.put((pid, game.characters, rows))
    finally:
        game.cpu(False)
        game.close()
        out.put((pid, None, None))


class Handicaps:
    def __init__(self, values):
        self.values = values

    def __call__(self, characters):
        return [(value, (value, 0.0)) for value in self.values]


class Same:
    """Both at the same level."""

    def __init__(self, found):
        self.found = found

    def __call__(self, characters):
        return [(level, tuple(levels.handicap(c, level, self.found) for c in characters)) for level in range(1, 6)]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("what", choices=["measure", "mirror"])
    parser.add_argument("out", type=pathlib.Path)
    parser.add_argument("--levels", type=pathlib.Path, default=levels.FILE)
    parser.add_argument("--fights", type=int, default=100)
    parser.add_argument("--handicaps", type=float, nargs="+", default=[0, 0.3, 0.6, 0.9, 1.3, 1.7, 2.0])
    args = parser.parse_args()
    cpu = args.what == "measure"
    jobs = Handicaps(args.handicaps) if cpu else Same(levels.table(args.levels))
    queue = mp.Queue()
    pids = list(fight.matchups())
    crew = [mp.Process(target=work, args=(pid, jobs, cpu, args.fights, int(time.time()) + i, queue)) for i, pid in enumerate(pids)]
    for process in crew:
        process.start()
    results, left = {}, set(pids)
    while left:
        try:
            pid, characters, rows = queue.get(timeout=60)
        except Exception:
            left -= {pid for pid, process in zip(pids, crew) if not process.is_alive()}
            continue
        if characters is None:
            left.discard(pid)
            continue
        results[str(pid)] = {"characters": list(characters), "rows": {str(label): row for label, row in rows.items()}}
        args.out.write_text(json.dumps(results))
    for process in crew:
        process.join()
    for pid, found in results.items():
        print(" vs ".join(NAMES.get(c, str(c)) for c in found["characters"]), "(CPU)" if cpu else "",
              "  ".join(f"{label}: {np.mean([a > b for a, b in row]):.0%}" for label, row in found["rows"].items()), flush=True)


if __name__ == "__main__":
    main()
