"""Counts what a network does in real rounds against the hardest CPU: throws, and how it spends its magic circuit.

    py -3.13 tools/usage.py NETWORK.pt [NETWORK.pt ...] [--fights 60]

Metered means the meter fell by 2500 or more within a decision. A move hit if the opponent was hurt within a second after
it, was blocked if they blocked first, and missed otherwise (heat is counted apart: it is not only an attack).
"""
import argparse
import multiprocessing as mp
import pathlib
import sys
import time

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from bot import fight, reads
from bot.measure import load, wants_notes
from bot.model import Fast

AFTER, HEAT = 15, range(75, 79)
KEYS = ["rounds", "won", "throws tried", "throws landed", "metered", "hit", "blocked", "missed", "heat"]


def work(pid, states, fights, seed, out):
    game = fight.Fight(pid, seed=seed, notes=wants_notes(states.values()))
    counts = {}
    try:
        game.open()
        game.cpu(True)
        rng = np.random.default_rng(seed)
        nets = {name: Fast(state) for name, state in states.items()}
        for _ in range(fights):
            for name, net in nets.items():
                c = counts.setdefault(name, dict.fromkeys(KEYS + ["meter at the end"], 0))
                net.forget()
                obs, frames = game.reset(middle=False)
                done, before, open_ = False, None, []
                while not done:
                    d, b, _, _ = net.act(obs[:1], frames[:1], rng)
                    (obs, frames), _, done, info = game.step([(int(d[0]), int(b[0])), (0, 0)])
                    rows = game.record().reshape(2, -1)
                    mine, move, meter = int(rows[0, fight.PATTERN]), int(rows[1, fight.PATTERN]), int(rows[0, fight.METER])
                    if before:
                        c["throws tried"] += mine == 55 and before[0] != 55
                        c["throws landed"] += mine in (56, 57) and before[0] not in (56, 57)
                        if before[1] - meter >= 2500:
                            if mine in HEAT or before[0] in HEAT:
                                c["heat"] += 1
                            else:
                                c["metered"] += 1
                                open_.append([AFTER])
                        for one in list(open_):
                            one[0] -= 1
                            end = "hit" if reads.hurt(move) else "blocked" if move in reads.BLOCKING else "missed" if one[0] <= 0 or done else None
                            if end:
                                c[end] += 1
                                open_.remove(one)
                    before = mine, meter
                c["rounds"] += 1
                c["won"] += info["winner"] == 0
                c["meter at the end"] += before[1]
    finally:
        game.cpu(False)
        game.close()
        out.put((pid, " vs ".join(game.names), counts))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("networks", nargs="+", type=pathlib.Path)
    parser.add_argument("--fights", type=int, default=60)
    args = parser.parse_args()
    states = {f"{p.parent.name}/{p.stem}": load(p) for p in args.networks}
    queue = mp.Queue()
    crew = [mp.Process(target=work, args=(pid, states, args.fights, int(time.time()) + i, queue)) for i, pid in enumerate(fight.matchups())]
    for process in crew:
        process.start()
    for _ in crew:
        pid, names, counts = queue.get(timeout=3000)
        for name, c in counts.items():
            n = c["rounds"]
            print(f"{names:16} {name:28} won {c['won'] / n:4.0%} | a round: " + ", ".join(f"{key} {c[key] / n:.2f}" for key in KEYS[2:])
                  + f", meter left {c['meter at the end'] / n:,.0f}", flush=True)


if __name__ == "__main__":
    main()
