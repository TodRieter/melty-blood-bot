"""Does a memory bot play better when its memory carries over from one match to the next, as with a profile?

Against the same player with habits it plays a series of matches (best of three), twice: once with its memory carried over
(as with a profile), once with a fresh memory each match (as in training). The habit notes are kept in both, as in live play,
so only the network's own memory differs.

    py -3.13 tools/carry_test.py runs/memory/latest.pt [--opponents 48] [--matches 5] [--games 8]

Prints how far ahead in health it ends each round and how many matches it wins, by match number, and how big the memory
is at the start of each match (it never saw anything but an empty one there in training).
"""
import argparse
import copy
import json
import multiprocessing
import os
import pathlib
import sys
import time

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "tools"))


def series(game, net, rng, opponent_kind, seed, side, matches, carry):
    """One player with habits, `matches` matches. Returns rows of (match, health lead a round, won the match, |memory| at start)."""
    from bot import styles
    from bot.train import play
    own = np.random.default_rng(seed)
    opponent = styles.Habits(own) if opponent_kind == 0 else styles.Leaning(net, own)
    rows, books = [], None
    net.forget()
    for match in range(matches):
        if not carry:
            net.forget()
        size = float(np.mean([np.abs(value).mean() for value in net.mind.values()])) if net.mind else 0.0
        wins, leads, number = [0, 0], [], 0
        while max(wins) < 2 and number < 3:
            obs, frames = game.reset(middle=False, same=number > 0)
            if number == 0 and books is not None:
                game.books = copy.deepcopy(books)       # what the notes knew at the end of the last match
            done = False
            while not done:
                d, b, _, _ = net.act(obs, frames, rng)
                actions = [(int(d[s]), int(b[s])) for s in (0, 1)]
                actions[1 - side] = play(opponent, obs, frames, 1 - side, rng)
                (obs, frames), _, done, info = game.step(actions)
            lead = info["lives"][side] / game.full[side] - info["lives"][1 - side] / game.full[1 - side]
            leads.append(lead)
            wins[lead <= 0] += 1
            number += 1
        books = copy.deepcopy(game.books)
        rows.append((match, float(np.mean(leads)), wins[0] == 2, size))
    return rows


def worker(pipe, pid, seed, network, opponents, matches):
    os.environ["OMP_NUM_THREADS"] = "1"
    import torch
    from bot import fight
    from bot.model import Fast
    game = fight.Fight(seed=seed, pid=pid, notes=True, listed=False)
    try:
        game.open()
        saved = torch.load(network, weights_only=False, map_location="cpu")
        net, rng, out = Fast(saved.get("policy", saved)), np.random.default_rng(seed), {"carried": [], "fresh": []}
        if not net.remembers:
            raise SystemExit(f"{network} has no memory of its own")
        for index in range(opponents):
            opponent_seed, side = int(rng.integers(2 ** 31)), index % 2
            for way in out:
                out[way].append(series(game, net, rng, index % 2, opponent_seed, side, matches, way == "carried"))
        pipe.send(("ok", out))
    except Exception:
        import traceback
        pipe.send(("error", traceback.format_exc()))
    finally:
        game.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("network", type=pathlib.Path)
    parser.add_argument("--opponents", type=int, default=48, help="players with habits, in all")
    parser.add_argument("--matches", type=int, default=5, help="matches against each")
    parser.add_argument("--games", type=int, default=8)
    parser.add_argument("--save", type=pathlib.Path)
    args = parser.parse_args()
    from bot.train import copies
    pids, seed = copies(args.games), int(time.time()) % 2 ** 31
    each = -(-args.opponents // len(pids))
    context, pipes, workers = multiprocessing.get_context("spawn"), [], []
    for index, pid in enumerate(pids):
        ours, theirs = context.Pipe()
        process = context.Process(target=worker, args=(theirs, pid, seed + 1000 * index, str(args.network), each, args.matches), daemon=True)
        process.start()
        pipes.append(ours)
        workers.append(process)
    table = {"carried": [], "fresh": []}
    for pipe in pipes:
        status, answer = pipe.recv()
        if status != "ok":
            raise SystemExit("a game copy failed:\n" + answer)
        for way in table:
            table[way] += answer[way]
    for process in workers:
        process.join(30)
    report(table, args.network)
    if args.save:
        args.save.write_text(json.dumps(table))


def report(table, network="the network"):
    arrays = {way: np.array(rows, dtype=float) for way, rows in table.items()}      # [opponents, matches, 4]
    matches = arrays["carried"].shape[1]
    print(f"{network}: {arrays['carried'].shape[0]} players with habits, {matches} matches each")
    for way, rows in arrays.items():
        print(f"{way:8} health lead by match: " + ", ".join(f"{v:+.3f}" for v in rows[:, :, 1].mean(0))
              + " | matches won: " + ", ".join(f"{v:.0%}" for v in rows[:, :, 2].mean(0))
              + " | memory at the start: " + ", ".join(f"{v:.2f}" for v in rows[:, :, 3].mean(0)))
    gain = (arrays["carried"][:, 1:, 1] - arrays["fresh"][:, 1:, 1]).mean(1)
    won = (arrays["carried"][:, 1:, 2] - arrays["fresh"][:, 1:, 2]).mean(1)
    spread = lambda x: 1.96 * x.std(ddof=1) / len(x) ** 0.5 if len(x) > 1 else float("nan")
    print(f"carrying the memory over is worth {gain.mean():+.3f} +-{spread(gain):.3f} of a health bar a round, "
          f"and {won.mean():+.1%} +-{spread(won):.1%} matches won, from the second match on")
    return gain.mean(), spread(gain)


if __name__ == "__main__":
    main()
