"""Does the bot use the habits it is shown? Best of 3 matches against the same players, with the habits shown and hidden.

    py -3.13 tools/habit_test.py NETWORK.pt --against OPPONENT.pt [--pairs 20]       pairs of matches a copy

The opponents are OPPONENT with habits planted in it (bot/styles.py Planted), and OPPONENT as it is. Hidden means that the
network sees an empty book, as at the start of a match; everything else is the same.
"""
import argparse
import multiprocessing as mp
import pathlib
import sys
import time

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from bot import fight, styles
from bot.measure import load
from bot.model import Fast
from bot.train import play

DEFENCE = {"wake-up", "after blocking"}         # the other moments begin with something they did: jump in, shield, our dash


def match(game, net, opponent, side, rng):
    """[(health swing, won)] for each round."""
    out, same = [], False
    net.forget()
    while True:
        obs, frames = game.reset(middle=False, same=same)
        if same and isinstance(opponent, styles.Planted):
            opponent.next_round()
        done = False
        while not done:
            d, b, _, _ = net.act(obs[side:side + 1], frames[side:side + 1], rng)
            actions = [None, None]
            actions[side] = int(d[0]), int(b[0])
            actions[1 - side] = play(opponent, obs, frames, 1 - side, rng, game.record())
            (obs, frames), _, done, info = game.step(actions)
        share = [life / full for life, full in zip(info["lives"], game.full)]
        out.append((share[side] - share[1 - side], info["winner"] == side))
        if not info["more"]:
            return out
        same = True


def work(pid, state, against, pairs, seed, out):
    game, rows = fight.Fight(pid, seed=seed, notes=True, listed=False), []
    try:
        game.open()
        net, other, rng = Fast(state), Fast(against), np.random.default_rng(seed)
        for number in range(pairs):
            side, plant = number % 2, int(rng.integers(2 ** 31))
            for kind in ("planted", "plain") if number % 3 == 0 else ("planted",):
                row = {"kind": kind}
                for hidden in (False, True) if number % 4 < 2 else (True, False):
                    opponent = styles.Planted(other, np.random.default_rng(plant), 1 - side) if kind == "planted" else other
                    if kind == "planted":
                        row["defence"] = sum(m in DEFENCE for m in opponent.plan) / len(opponent.plan)
                    game.hidden[side], game.hidden[1 - side] = hidden, False
                    row["hidden" if hidden else "shown"] = match(game, net, opponent, side, rng)
                rows.append(row)
    finally:
        game.hidden = [False, False]
        game.close()
        out.put(rows)


def say(x):
    return f"{np.mean(x):+.3f} +-{1.96 * np.std(x) / max(len(x), 1) ** 0.5:.3f}" if len(x) else "none"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("network", type=pathlib.Path)
    parser.add_argument("--against", type=pathlib.Path, required=True)
    parser.add_argument("--pairs", type=int, default=20)
    args = parser.parse_args()
    queue, pids = mp.Queue(), list(fight.matchups())
    for i, pid in enumerate(pids):
        mp.Process(target=work, args=(pid, load(args.network), load(args.against), args.pairs, int(time.time()) + i, queue)).start()
    rows = [row for _ in pids for row in queue.get()]
    groups = {"all with habits": lambda r: r["kind"] == "planted",
              "  mostly defensive habits": lambda r: r["kind"] == "planted" and r["defence"] >= 0.5,
              "  mostly offensive habits": lambda r: r["kind"] == "planted" and r["defence"] < 0.5,
              "without habits": lambda r: r["kind"] == "plain"}
    for name, pick in groups.items():
        here = [row for row in rows if pick(row)]
        mean = {way: np.array([np.mean([s for s, _ in row[way]]) for row in here]) for way in ("shown", "hidden")}
        won = {way: np.mean([sum(w for _, w in row[way]) == fight.WINS for row in here]) if here else 0 for way in mean}
        # habits have been seen by round 2
        late = [np.mean([s for s, _ in row["shown"][1:]]) - np.mean([s for s, _ in row["hidden"][1:]]) for row in here
                if len(row["shown"]) > 1 and len(row["hidden"]) > 1]
        print(f"{name}: {len(here)} pairs, matches won shown {won['shown']:.1%} hidden {won['hidden']:.1%} | health a round, shown minus hidden "
              f"{say(mean['shown'] - mean['hidden'])} | from round 2 on {say(np.array(late))}")


if __name__ == "__main__":
    main()
