"""Whole best of 3 matches between networks, and what they do with their magic circuit in them. Single rounds (bot.measure)
cannot show whether keeping meter for the next round pays.

    py -3.13 tools/match_test.py NETWORK.pt [NETWORK.pt ...] --against OPPONENT.pt [--matches 30]      matches a copy, each
"""
import argparse
import multiprocessing as mp
import pathlib
import sys
import time

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from bot import fight, reads
from bot.measure import load
from bot.model import Fast

AFTER, HEAT = 15, range(75, 79)


def match(game, nets, side, rng):
    """One match, nets in player order. Counts for the player on `side`."""
    c = dict.fromkeys(("rounds", "rounds won", "metered", "hit", "blocked", "meter left", "two bars", "big", "decisions", "opened", "in its attack"), 0)
    same = False
    for net in nets:
        net.forget()
    while True:
        obs, frames = game.reset(middle=False, same=same)
        done, before, open_, last = False, None, [], 0
        while not done:
            actions = []
            for s in (0, 1):
                d, b, _, _ = nets[s].act(obs[s:s + 1], frames[s:s + 1], rng)
                actions.append((int(d[0]), int(b[0])))
            (obs, frames), _, done, info = game.step(actions)
            if done:
                break                           # the record may be of the next round already
            rows = game.record().reshape(2, -1)
            mine, move, meter = int(rows[side, fight.PATTERN]), int(rows[1 - side, fight.PATTERN]), int(rows[side, fight.METER])
            c["decisions"] += 1
            if reads.hurt(mine) and not reads.hurt(last):       # the first hit of a combo: was it attacking itself?
                c["opened"] += 1
                c["in its attack"] += reads.attacking(last)
            last = mine
            c["two bars"] += meter >= 20000
            if before is not None and before - meter >= 2500 and mine not in HEAT:
                c["metered"] += 1
                c["big"] += before - meter >= 15000
                open_.append([AFTER])
            for one in list(open_):
                one[0] -= 1
                end = "hit" if reads.hurt(move) else "blocked" if move in reads.BLOCKING else "missed" if one[0] <= 0 else None
                if end:
                    c[end] = c.get(end, 0) + 1
                    open_.remove(one)
            before = meter
        c["meter left"] += before or 0
        c["rounds"] += 1
        c["rounds won"] += info["winner"] == side
        if not info["more"]:
            c["won"] = game.score[side] == fight.WINS
            return c
        same = True


def work(pid, states, against, matches, seed, out):
    game, rows = fight.Fight(pid, seed=seed, notes=True, listed=False), []
    try:
        game.open()
        rng, other = np.random.default_rng(seed), Fast(against)
        nets = {name: Fast(state) for name, state in states.items()}
        for number in range(matches):
            for name, net in nets.items():
                side = number % 2
                rows.append((name, " vs ".join(game.names), match(game, [net, other] if side == 0 else [other, net], side, rng)))
    finally:
        game.close()
        out.put(rows)


def shares(copies, matches):
    """{pid: matches it plays}: copies of the same matchup split its matches, so every matchup counts the same."""
    same = {}
    for pid, pair in copies.items():
        same.setdefault(pair, []).append(pid)
    out = {}
    for pids in same.values():
        for i, pid in enumerate(pids):
            out[pid] = matches // len(pids) + (i < matches % len(pids))
    return out


def label(path):
    """The run's folder; another file than latest.pt of it also by its name, so two versions of one run can be measured together."""
    return path.parent.name if path.stem == "latest" else f"{path.parent.name}/{path.stem}"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("networks", nargs="+", type=pathlib.Path)
    parser.add_argument("--against", type=pathlib.Path, required=True)
    parser.add_argument("--matches", type=int, default=30)
    parser.add_argument("--pids", default="", help="only these copies, comma separated")
    args = parser.parse_args()
    chosen = {int(p) for p in args.pids.split(",") if p}
    found = {pid: pair for pid, pair in fight.matchups().items() if not chosen or pid in chosen}
    states = {label(p): load(p) for p in args.networks}
    queue, pids = mp.Queue(), list(found)
    for i, (pid, matches) in enumerate(shares(found, args.matches).items()):
        mp.Process(target=work, args=(pid, states, load(args.against), matches, int(time.time()) + i, queue)).start()
    rows = [row for _ in pids for row in queue.get()]
    for name in states:
        here = [c for n, _, c in rows if n == name]
        add = lambda key: sum(c.get(key, 0) for c in here)
        won, rounds = np.array([c["won"] for c in here], float), add("rounds")
        print(f"{name} vs {args.against.parent.name}: matches won {won.mean():.1%} +-{1.96 * won.std() / len(won) ** .5:.1%} of {len(won)}, "
              f"rounds {add('rounds won') / rounds:.1%} | a round: metered {add('metered') / rounds:.2f} (two bars or more at once {add('big') / rounds:.2f}), "
              f"hit {add('hit') / max(add('metered'), 1):.0%}, blocked {add('blocked') / max(add('metered'), 1):.0%}, "
              f"meter left {add('meter left') / rounds:,.0f} | time with 2 bars or more {add('two bars') / add('decisions'):.1%}"
              f" | opened up {add('opened') / rounds:.1f} times, {add('in its attack') / max(add('opened'), 1):.0%} during its own attack", flush=True)
        print("    " + ", ".join(f"{pair} {np.mean([c['won'] for n, p, c in rows if n == name and p == pair]):.0%}"
                                 for pair in sorted({p for _, p, _ in rows})), flush=True)


if __name__ == "__main__":
    main()
